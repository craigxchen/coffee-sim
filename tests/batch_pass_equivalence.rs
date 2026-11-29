//! Equivalence gate for single-compute-pass dispatch batching (the browser CPU-overhead
//! refactor). When per-pass timestamps are off (the web / no-TIMESTAMP_QUERY path), consecutive
//! compute dispatches batch into one pass; WebGPU/Dawn inserts storage-buffer read-after-write
//! barriers between dependent dispatches automatically.
//!
//! `twofield` is DETERMINISTIC (fixed-point integer grid atomics are commutative), so the batched
//! run must be BIT-IDENTICAL to the per-pass run. GPU-gated: skips cleanly without an adapter.

use coffee_sim::engine::scene::{SeedRegion, Species};
use coffee_sim::engine::Scene;
use coffee_sim::models::Materials;
use coffee_sim::solvers::base::Solver;
use coffee_sim::solvers::twofield::TwofieldSolver;
use coffee_sim::utils::config::Config;
use coffee_sim::utils::gpu::GpuContext;
use coffee_sim::EmissionInput;

const DT: f32 = 1.0 / 60.0;

fn bit_identical(a: &[[f32; 4]], b: &[[f32; 4]]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(ra, rb)| (0..4).all(|c| ra[c].to_bits() == rb[c].to_bits()))
}

fn max_abs_diff(a: &[[f32; 4]], b: &[[f32; 4]]) -> f32 {
    assert_eq!(a.len(), b.len(), "buffer length mismatch");
    let mut m = 0.0f32;
    for (ra, rb) in a.iter().zip(b.iter()) {
        for c in 0..4 {
            let d = (ra[c] - rb[c]).abs();
            m = if d.is_nan() { f32::INFINITY } else { m.max(d) };
        }
    }
    m
}

/// twofield: the center-pour cavity scene (full pipeline — P2G, pressure stack, cavity flood +
/// bubble, coupling BCs, G2P). Settled pool, then a vigorous jet, then quiet.
/// twofield is deterministic, so the batched frame must be BIT-IDENTICAL.
#[test]
fn twofield_batched_is_bit_identical_to_per_pass() {
    let Some(gpu) = GpuContext::new_headless() else {
        eprintln!("batch_pass_equivalence (twofield): no GPU adapter; skipping.");
        return;
    };
    let scene = Scene {
        gravity: [0.0, -20.0, 0.0],
        box_min: [0.0; 3],
        box_max: [24.0, 28.0, 24.0],
        regions: vec![SeedRegion {
            min: [0.5, 0.5, 0.5],
            max: [23.6, 11.6, 23.6],
            species: Species::Water,
        }],
        solids: Vec::new(),
        pour_water_ml: 1300.0,
        ..Scene::default()
    };
    let mats = Materials::default();
    let cfg = Config {
        nozzle_radius: 1.5,
        ..Config::default()
    };
    let pour = EmissionInput {
        kettle_pos: [12.0, 18.0, 12.0],
        flow_rate: 80.0,
        pour_angle: 0.0,
        ..EmissionInput::default()
    };
    let quiet = EmissionInput::default();
    let schedule: Vec<(EmissionInput, u32)> = vec![(quiet, 10), (pour, 40), (quiet, 30)];

    let run = |batched: bool| -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
        let mut s = TwofieldSolver::build(&scene, &mats, &cfg, &gpu);
        if batched {
            s.force_batched_passes_for_test();
        }
        for (input, n) in &schedule {
            for _ in 0..*n {
                s.step(DT, input);
            }
        }
        (s.read_positions(), s.read_velocities())
    };

    let (pos_ref, vel_ref) = run(false);
    let (pos_bat, vel_bat) = run(true);

    let bit = bit_identical(&pos_ref, &pos_bat) && bit_identical(&vel_ref, &vel_bat);
    eprintln!(
        "twofield batch equivalence: {} (max |Δpos| = {:.3e}, max |Δvel| = {:.3e}, N = {})",
        if bit { "BIT-IDENTICAL" } else { "DIFFERS" },
        max_abs_diff(&pos_ref, &pos_bat),
        max_abs_diff(&vel_ref, &vel_bat),
        pos_ref.len()
    );
    assert!(
        bit,
        "twofield batched vs per-pass is NOT bit-identical (Δpos {:.3e}, Δvel {:.3e}) — an \
         intra-pass barrier assumption is wrong for some deterministic buffer/stage",
        max_abs_diff(&pos_ref, &pos_bat),
        max_abs_diff(&vel_ref, &vel_bat),
    );
}
