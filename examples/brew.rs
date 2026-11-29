//! V60 brew (headless) on Unified Two-Field MLS-MPM (`twofield`): runs `Scene::v60()` with
//! deformable bed + wetting/absorption enabled, reporting brew metrics and water-volume balance.
//!
//! Run: `cargo run --release --example brew`
//! Tunables via env: `EXTRACT=<rate>` `ABSORB=<rate>` `STEPS=<n>`.

use coffee_sim::engine::Scene;
use coffee_sim::models::Materials;
use coffee_sim::solvers::base::Solver;
use coffee_sim::solvers::twofield::TwofieldSolver;
use coffee_sim::utils::config::Config;
use coffee_sim::utils::gpu::GpuContext;
use coffee_sim::EmissionInput;

fn env_f32(key: &str, default: f32) -> f32 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn main() {
    let Some(gpu) = GpuContext::new_headless() else {
        eprintln!("brew: no GPU adapter; cannot run.");
        return;
    };
    let spacing = env_f32("SPACING", 0.32).max(0.10);
    let d_grain = 2.0 * spacing;
    let defaults = Materials::default();
    let v_dry = std::f32::consts::FRAC_PI_6 * d_grain.powi(3);
    let mats = Materials {
        particle_spacing: spacing,
        support_radius: 2.0 * spacing,
        particle_mass: spacing.powi(3),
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
        tf_wet_cohesion: 4.0,
        tf_filter_floor: true,
        ..Config::default()
    };
    let steps: u32 = std::env::var("STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(600);

    let scene = Scene::v60();
    let mut solver = TwofieldSolver::build(&scene, &mats, &cfg, &gpu);
    let (n_water, n_grain) = solver.phase_counts();
    let v_w = spacing.powi(3);

    println!(
        "V60 brew (twofield): {n_water} water + {n_grain} grain | absorb={} extract={}",
        cfg.tf_absorb_rate, cfg.extract_rate
    );
    println!("  step    t(s)   yield%    TDS%   even   drawdown  waterVol  absVol");
    let input = EmissionInput::default();
    let sample_every = (steps / 15).max(1);
    for step in 1..=steps {
        solver.step(1.0 / 60.0, &input);
        if step % sample_every == 0 || step == steps {
            solver.sample_diagnostics();
            let m = solver.metrics();
            let pos = solver.read_positions();
            let phase = solver.read_phases();
            let (mut w_vol, mut a_vol) = (0.0f32, 0.0f32);
            for (p, &ph) in pos.iter().zip(&phase) {
                if ph == 0 && p[1] > -1.0e8 {
                    w_vol += p[3] * v_w;
                } else if ph == 1 {
                    a_vol += p[3];
                }
            }
            println!(
                "  {step:>5}  {:>5.2}  {:>6.2}  {:>6.3}  {:>5.2}  {:>8.2}  {w_vol:>8.3}  {a_vol:>6.3}",
                step as f32 / 60.0,
                100.0 * m.extraction_yield,
                100.0 * m.tds,
                m.evenness,
                m.drawdown_time,
            );
        }
    }
}
