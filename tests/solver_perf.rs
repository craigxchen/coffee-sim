//! Shared solver-parameterized performance & dispatch-budget smoke harness across the active
//! GPU solvers (`Twofield` primary + `MacGpu` staggered-grid oracle).
//!
//! Full 200k scaling & real-time gates for `twofield` live in `tests/twofield_perf.rs`.
//! GPU-gated: skips cleanly when no adapter is present.

use coffee_sim::emission::EmissionInput;
use coffee_sim::engine::registry::{build_solver, SolverId};
use coffee_sim::engine::scene::{Scene, SeedRegion, Species};
use coffee_sim::models::Materials;
use coffee_sim::solvers::base::Solver;
use coffee_sim::solvers::twofield::{dispatches_per_frame_for, TwofieldSolver};
use coffee_sim::utils::config::Config;
use coffee_sim::utils::gpu::GpuContext;

const DT: f32 = 1.0 / 60.0;

fn water_impact_scene(edge: f32) -> Scene {
    Scene {
        dose_g: 0.0,
        water_ml: 0.0,
        pour_water_ml: 600.0,
        gravity: [0.0, -20.0, 0.0],
        box_min: [0.0, 0.0, 0.0],
        box_max: [edge, 36.0, edge],
        solids: Vec::new(),
        regions: vec![SeedRegion {
            min: [1.0, 2.0, 1.0],
            max: [edge - 1.0, 16.0, edge - 1.0],
            species: Species::Water,
        }],
    }
}

#[test]
fn twofield_dispatch_budget_matches_recorded_formula() {
    let Some(gpu) = GpuContext::new_headless() else {
        eprintln!("solver_perf: no GPU adapter; skipping.");
        return;
    };
    let scene = water_impact_scene(16.0);
    let mats = Materials::default();
    let cfg = Config::default();
    let mut solver = TwofieldSolver::build(&scene, &mats, &cfg, &gpu);
    let (_, _, dims) = solver.grid_spec();
    solver.step(DT, &EmissionInput::default());
    let expected = dispatches_per_frame_for(dims);
    let got = solver.profile().dispatches_per_frame;
    assert_eq!(
        got, expected,
        "twofield dispatch count {got} drifted from recorded formula {expected}"
    );
}

#[test]
fn active_gpu_solvers_report_positive_dispatches_and_stay_finite() {
    let Some(gpu) = GpuContext::new_headless() else {
        eprintln!("solver_perf: no GPU adapter; skipping.");
        return;
    };
    let scene = Scene {
        box_max: [6.0, 8.0, 6.0],
        regions: vec![
            SeedRegion {
                min: [1.5, 0.5, 1.5],
                max: [4.5, 2.5, 4.5],
                species: Species::Grain,
            },
            SeedRegion {
                min: [2.0, 3.0, 2.0],
                max: [4.0, 5.0, 4.0],
                species: Species::Water,
            },
        ],
        ..Scene::default()
    };
    let mats = Materials {
        particle_spacing: 0.5,
        particle_mass: 0.125,
        support_radius: 1.0,
        grain_diameter: 1.0,
        grain_mass: 0.65,
        ..Materials::default()
    };
    let mut cfg = Config {
        absorb_rate: 0.5,
        extract_rate: 1.0,
        solid_dynamics: true,
        tf_absorb_rate: 0.15,
        ..Config::default()
    };
    cfg.mac.cell_size = 1.0;
    cfg.mac.gpu_particle_capacity = 512;

    for &id in &[SolverId::Twofield, SolverId::MacGpu] {
        let mut solver = build_solver(id, &scene, &mats, &cfg, &gpu);
        for _ in 0..5 {
            solver.step(DT, &EmissionInput::default());
        }
        let prof = solver.profile();
        assert!(
            prof.dispatches_per_frame > 0,
            "{id:?} reported 0 dispatches/frame"
        );
        let m = solver.metrics();
        assert!(m.particle_count > 0, "{id:?} reported 0 live particles");
    }
}
