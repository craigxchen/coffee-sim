//! Quick headless physics scorecard across the active solver families (`twofield` primary +
//! `mac_gpu` and `mac` staggered-grid reference).
//!
//! Run: `cargo run --release --example physics_scorecard`
//! Tunables: `FRAMES=`, `SPACING=`, `FLOW_ML_S=`.

use coffee_sim::emission::{EmissionInput, PourEvent};
use coffee_sim::engine::state::Metrics;
use coffee_sim::engine::Scene;
use coffee_sim::models::Materials;
use coffee_sim::solvers::base::Solver;
use coffee_sim::solvers::mac::MacSolver;
use coffee_sim::solvers::mac_gpu::MacGpuSolver;
use coffee_sim::solvers::twofield::TwofieldSolver;
use coffee_sim::utils::config::Config;
use coffee_sim::utils::gpu::GpuContext;

const DT: f32 = 1.0 / 60.0;
const ML_PER_SIM_UNIT3: f32 = 5.20;

fn env_f32(key: &str, default: f32) -> f32 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn env_u32(key: &str, default: u32) -> u32 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn v60_mats(spacing: f32) -> Materials {
    let d_grain = 2.0 * spacing;
    let defaults = Materials::default();
    let v_dry = std::f32::consts::FRAC_PI_6 * d_grain.powi(3);
    Materials {
        particle_spacing: spacing,
        support_radius: 2.0 * spacing,
        particle_mass: spacing.powi(3),
        grain_diameter: d_grain,
        grain_mass: defaults.rho_ratio * v_dry,
        fines_fraction: 0.05,
        ..defaults
    }
}

fn twofield_v60_cfg() -> Config {
    Config {
        absorb_rate: 0.5,
        extract_rate: 1.0,
        fines_rate: 0.5,
        solid_dynamics: true,
        tf_absorb_rate: 0.15,
        tf_bloom_delay: 1.0,
        tf_wet_cohesion: 4.0,
        tf_filter_floor: true,
        nozzle_radius: 0.55,
        max_speed: 12.0,
        tf_flip_c_surface: 0.1,
        tf_flip_density_gate: 0.5,
        tf_flip_div_scale: 1.0,
        tf_flip_water_splash_cap: 20.0,
        ..Config::default()
    }
}

fn mac_v60_setup() -> (Materials, Config) {
    let mats = Materials {
        particle_spacing: 0.4,
        particle_mass: 0.4_f32.powi(3),
        support_radius: 0.8,
        grain_diameter: 0.8,
        grain_mass: 0.4,
        ..Materials::default()
    };
    let mut cfg = Config {
        absorb_rate: 0.5,
        extract_rate: 1.0,
        drag_scale: 0.005,
        nozzle_radius: 0.35,
        seed_jitter: 0.0,
        ..Config::default()
    };
    cfg.mac.cell_size = 0.8;
    cfg.mac.contact_iterations = 24;
    cfg.mac.gpu_particle_capacity = 4096;
    (mats, cfg)
}

fn center_pour(flow_ml_s: f32) -> EmissionInput {
    EmissionInput {
        kettle_pos: [0.0, 2.5, 0.0],
        flow_rate: flow_ml_s / ML_PER_SIM_UNIT3,
        pour_angle: 0.0,
        event: PourEvent::None,
    }
}

struct Row {
    solver: &'static str,
    scene: &'static str,
    metrics: Metrics,
    dispatches: u32,
    gpu_us: f32,
}

fn print_row(row: &Row) {
    println!(
        "{:<10} {:<13} {:>7} {:>8} {:>9.1} {:>8.3} {:>8.3} {:>8.3} {:>8.2}",
        row.solver,
        row.scene,
        row.metrics.particle_count,
        row.dispatches,
        row.gpu_us,
        100.0 * row.metrics.extraction_yield,
        100.0 * row.metrics.tds,
        row.metrics.evenness,
        row.metrics.drawdown_time,
    );
}

fn run_twofield(gpu: &GpuContext, frames: u32, spacing: f32, flow_ml_s: f32) -> Row {
    let mats = v60_mats(spacing);
    let cfg = twofield_v60_cfg();
    let mut solver = TwofieldSolver::build(&Scene::v60_pour(), &mats, &cfg, gpu);
    let input = center_pour(flow_ml_s);
    for _ in 0..frames {
        solver.step(DT, &input);
    }
    solver.sample_diagnostics();
    let profile = solver.profile();
    Row {
        solver: "twofield",
        scene: "v60-pour",
        metrics: solver.metrics(),
        dispatches: profile.dispatches_per_frame,
        gpu_us: profile.total_micros(),
    }
}

fn run_mac_gpu(gpu: &GpuContext, frames: u32, flow_ml_s: f32) -> Row {
    let (mats, cfg) = mac_v60_setup();
    let mut solver = MacGpuSolver::build(&Scene::v60_pour(), &mats, &cfg, gpu);
    let input = center_pour(flow_ml_s);
    for _ in 0..frames {
        solver.step(DT, &input);
    }
    let profile = solver.profile();
    Row {
        solver: "mac_gpu",
        scene: "v60-pour",
        metrics: solver.metrics(),
        dispatches: profile.dispatches_per_frame,
        gpu_us: profile.total_micros(),
    }
}

fn run_mac_cpu(gpu: &GpuContext, frames: u32, flow_ml_s: f32) -> Row {
    let (mats, cfg) = mac_v60_setup();
    let mut solver = MacSolver::build(&Scene::v60_pour(), &mats, &cfg, gpu);
    let input = center_pour(flow_ml_s);
    for _ in 0..frames.min(60) {
        solver.step(DT, &input);
    }
    let profile = solver.profile();
    Row {
        solver: "mac",
        scene: "v60-pour",
        metrics: solver.metrics(),
        dispatches: profile.dispatches_per_frame,
        gpu_us: profile.total_micros(),
    }
}

fn main() {
    let Some(gpu) = GpuContext::new_headless() else {
        eprintln!("physics_scorecard: no GPU adapter; cannot run.");
        return;
    };
    let frames = env_u32("FRAMES", 180);
    let spacing = env_f32("SPACING", 0.32).max(0.08);
    let flow_ml_s = env_f32("FLOW_ML_S", 5.0);

    println!("physics scorecard after {frames} frames (spacing={spacing}, flow={flow_ml_s} mL/s)");
    println!(
        "{:<10} {:<13} {:>7} {:>8} {:>9} {:>8} {:>8} {:>8} {:>8}",
        "solver", "scene", "active", "dispatch", "gpu_us", "yield%", "tds%", "even", "drawdown"
    );
    let rows = [
        run_twofield(&gpu, frames, spacing, flow_ml_s),
        run_mac_gpu(&gpu, frames, flow_ml_s),
        run_mac_cpu(&gpu, frames, flow_ml_s),
    ];
    for row in &rows {
        print_row(row);
    }
}
