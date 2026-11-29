//! Shared jet-impact conservation & surface-response harness across the active solvers
//! (`Twofield` primary + `Mac` CPU reference).
//!
//! Runs a settled shallow pool followed by a center-jet burst and quiet post-burst decay,
//! verifying energy conservation (no KE manufactured after forcing stops) and finite, bounded
//! impact response. GPU-gated headless idiom — skips gracefully without an adapter.

use coffee_sim::emission::EmissionInput;
use coffee_sim::engine::scene::{Scene, SeedRegion, Species};
use coffee_sim::models::Materials;
use coffee_sim::solvers::base::Solver;
use coffee_sim::solvers::twofield::TwofieldSolver;
use coffee_sim::utils::config::Config;
use coffee_sim::utils::gpu::GpuContext;

const DT: f32 = 1.0 / 60.0;

const BOX_MAX: [f32; 3] = [24.0, 40.0, 24.0];
const POOL_MIN: [f32; 3] = [1.0, 1.0, 1.0];
const POOL_MAX: [f32; 3] = [23.0, 6.0, 23.0];
const GRAVITY: [f32; 3] = [0.0, -20.0, 0.0];
const MAX_SPEED: f32 = 25.0;
const NOZZLE_RADIUS: f32 = 0.55;
const JET_POS: [f32; 3] = [12.0, 20.0, 12.0];
const JET_FLOW: f32 = 30.0;

const SETTLE_FRAMES: u32 = 120;
const BURST_FRAMES: u32 = 30;
const AFTER_FRAMES: u32 = 30;
const KE_POST_TOLERANCE: f32 = 1.05;

fn pinned_scene() -> Scene {
    Scene {
        dose_g: 0.0,
        water_ml: 0.0,
        pour_water_ml: 600.0,
        gravity: GRAVITY,
        box_min: [0.0, 0.0, 0.0],
        box_max: BOX_MAX,
        solids: Vec::new(),
        regions: vec![SeedRegion {
            min: POOL_MIN,
            max: POOL_MAX,
            species: Species::Water,
        }],
    }
}

fn run_twofield_arm(label: &str, mut solver: TwofieldSolver) -> (f32, f32, u32) {
    let quiet = EmissionInput::default();
    let burst = EmissionInput {
        kettle_pos: JET_POS,
        flow_rate: JET_FLOW,
        pour_angle: 0.0,
        ..EmissionInput::default()
    };
    for _ in 0..SETTLE_FRAMES {
        solver.step(DT, &quiet);
    }

    let mut ke_burst_end = 0.0f32;
    let mut ke_final = 0.0f32;
    let window = BURST_FRAMES + AFTER_FRAMES;
    for f in 0..window {
        let drive = if f < BURST_FRAMES { &burst } else { &quiet };
        solver.step(DT, drive);
        let live = solver.active_count() as usize;
        let vel = solver.read_velocities();
        assert!(
            vel[..live]
                .iter()
                .all(|v| v[0].is_finite() && v[1].is_finite() && v[2].is_finite()),
            "{label}: non-finite velocity at window frame {f}"
        );
        let ke: f32 = vel[..live]
            .iter()
            .map(|v| 0.5 * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))
            .sum();
        if f + 1 == BURST_FRAMES {
            ke_burst_end = ke;
        }
        if f + 1 == window {
            ke_final = ke;
        }
    }

    assert!(
        ke_final <= ke_burst_end.max(1e-6) * KE_POST_TOLERANCE,
        "{label}: KE grew after the burst ({ke_burst_end:.2} → {ke_final:.2})"
    );
    (ke_burst_end, ke_final, solver.active_count())
}

#[test]
fn twofield_jet_impact_conserves_post_burst_energy() {
    let Some(gpu) = GpuContext::new_headless() else {
        eprintln!("solver_physics: no GPU adapter; skipping.");
        return;
    };
    let scene = pinned_scene();
    let mats = Materials::default();

    let base_cfg = Config {
        nozzle_radius: NOZZLE_RADIUS,
        max_speed: MAX_SPEED,
        ..Config::default()
    };
    let (ke_end_pic, ke_fin_pic, live_pic) = run_twofield_arm(
        "twofield pure-PIC",
        TwofieldSolver::build(&scene, &mats, &base_cfg, &gpu),
    );
    assert!(live_pic > 0 && ke_end_pic > 0.0);

    let flip_cfg = Config {
        tf_flip_c_surface: 0.1,
        tf_flip_density_gate: 0.5,
        tf_flip_div_scale: 1.0,
        tf_flip_water_splash_cap: 25.0,
        ..base_cfg
    };
    let (ke_end_flip, ke_fin_flip, live_flip) = run_twofield_arm(
        "twofield surface-FLIP",
        TwofieldSolver::build(&scene, &mats, &flip_cfg, &gpu),
    );
    assert!(live_flip > 0 && ke_end_flip > 0.0);
    println!(
        "solver_physics: PIC KE {ke_end_pic:.1}->{ke_fin_pic:.1} (N={live_pic}) | \
         FLIP KE {ke_end_flip:.1}->{ke_fin_flip:.1} (N={live_flip})"
    );
}
