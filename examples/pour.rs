//! V60 continuous-pour brew (headless) on Unified Two-Field MLS-MPM (`twofield`): water is
//! injected from a pour recipe, threads the deformable grain bed, drains through the cone apex,
//! and pools in the cup. Reports yield/TDS/evenness and emitted vs in-domain+absorbed balance.
//!
//! Run: `cargo run --release --example pour`  (env: `STEPS=`, `FLOW=` mL/s, `SPACING=`).

use coffee_sim::emission::pour::{PourCommand, PourPattern, PourScript};
use coffee_sim::emission::{EmissionInput, PourEvent};
use coffee_sim::engine::Scene;
use coffee_sim::models::Materials;
use coffee_sim::solvers::base::Solver;
use coffee_sim::solvers::twofield::TwofieldSolver;
use coffee_sim::utils::config::Config;
use coffee_sim::utils::gpu::GpuContext;

const ML_PER_SIM_UNIT3: f32 = 5.20;

fn env_f32(key: &str, default: f32) -> f32 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn pour_input(script: &PourScript, t: f32, bed_radius: f32, kettle_y: f32) -> EmissionInput {
    let (nx, nz, flow_ml) = script.sample(t);
    EmissionInput {
        kettle_pos: [nx * bed_radius, kettle_y, nz * bed_radius],
        flow_rate: flow_ml / ML_PER_SIM_UNIT3,
        pour_angle: 0.0,
        event: PourEvent::None,
    }
}

fn main() {
    let Some(gpu) = GpuContext::new_headless() else {
        eprintln!("pour: no GPU adapter; cannot run.");
        return;
    };
    let s = env_f32("SPACING", 0.25).max(0.10);
    let d_grain = 2.0 * s;
    let defaults = Materials::default();
    let v_dry = std::f32::consts::FRAC_PI_6 * d_grain.powi(3);
    let mats = Materials {
        particle_spacing: s,
        support_radius: 2.0 * s,
        particle_mass: s.powi(3),
        grain_diameter: d_grain,
        grain_mass: defaults.rho_ratio * v_dry,
        fines_fraction: env_f32("FINES", 0.05),
        ..defaults
    };
    let cfg = Config {
        absorb_rate: env_f32("ABSORB", 0.5),
        extract_rate: env_f32("EXTRACT", 1.0),
        fines_rate: env_f32("FINES_RATE", 0.5),
        solid_dynamics: true,
        tf_absorb_rate: env_f32("TF_ABSORB", 0.15),
        tf_bloom_delay: 1.0,
        tf_wet_cohesion: 4.0,
        tf_filter_floor: true,
        nozzle_radius: 0.55,
        max_speed: 12.0,
        ..Config::default()
    };
    let steps: u32 = std::env::var("STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(600);
    let flow = env_f32("FLOW", 5.0);

    let script = PourScript {
        commands: vec![
            PourCommand {
                t_start: 0.0,
                t_end: 2.0,
                flow_rate: flow,
                pattern: PourPattern::Center,
            },
            PourCommand {
                t_start: 3.0,
                t_end: 10.0,
                flow_rate: flow,
                pattern: PourPattern::Spiral {
                    freq_hz: 0.6,
                    r_min: 0.1,
                    r_max: 0.7,
                },
            },
        ],
    };

    let scene = Scene::v60_pour();
    let mut solver = TwofieldSolver::build(&scene, &mats, &cfg, &gpu);
    let v_w = s.powi(3);
    let rho_w = mats.particle_mass / v_w;

    println!(
        "V60 pour brew (twofield): water pool {} | tf_absorb={} extract={} flow={flow} mL/s",
        solver.water_pool_capacity(),
        cfg.tf_absorb_rate,
        cfg.extract_rate,
    );
    println!("  step   t(s)  active  yield%   TDS%  | emitted  inDomain+absorbed  balErr%");

    let dt = 1.0 / 60.0;
    let sample_every = (steps / 15).max(1);
    for step in 1..=steps {
        let t = step as f32 * dt;
        solver.step(dt, &pour_input(&script, t, 2.0, 2.5));
        if step % sample_every == 0 || step == steps {
            solver.sample_diagnostics();
            let m = solver.metrics();
            let pos = solver.read_positions();
            let phase = solver.read_phases();
            let emitted_vol = solver.total_emitted_water_mass() / rho_w;
            let mut water_vol = 0.0f32;
            let mut absorbed_vol = 0.0f32;
            for (p, &ph) in pos.iter().zip(&phase) {
                if ph == 0 && p[1] > -1.0e8 {
                    water_vol += p[3] * v_w;
                } else if ph == 1 {
                    absorbed_vol += p[3];
                }
            }
            let in_domain = water_vol + absorbed_vol;
            let bal_err = 100.0 * (in_domain - emitted_vol) / emitted_vol.max(1.0e-9);
            println!(
                "  {step:>5} {:>5.2} {:>6}  {:>5.2}  {:>5.3}  | {emitted_vol:>7.3}  {in_domain:>15.3}  {bal_err:>6.2}",
                t,
                solver.active_count(),
                100.0 * m.extraction_yield,
                100.0 * m.tds,
            );
        }
    }
}
