//! Pour-over coffee brew physics verification for Unified Two-Field MLS-MPM (`twofield`):
//!   1. Moroney double-porosity extraction: fine (350 µm) vs coarse (800 µm) ordering,
//!      bloom/pause `c_pore` buildup & flush, solute mass conservation (< 1%), and live
//!      non-blocking `metrics()` (`extraction_yield > 0`, `tds > 0`).
//!   2. CO₂ bloom degassing & Corey relative permeability: fresh (`freshness = 1.0`) slows
//!      initial percolation vs stale (`freshness = 0.0`) and recovers as CO₂ vents.
//!   3. Conserved capacity-weighted thermal exchange (`cp_grain = 0.38`, `cp_water = 1.0`)
//!      with grains starting at `t_amb` and water at `pour_t`.
//!   4. Conserved fines scour & deep-bed filtration straining.
//!   5. WebGPU storage-buffer cap (`<= 9` per stage) & pure-mechanics zero-overhead gate.

use coffee_sim::emission::EmissionInput;
use coffee_sim::engine::scene::{SeedRegion, Species};
use coffee_sim::engine::Scene;
use coffee_sim::models::{degassing, extraction, Materials};
use coffee_sim::solvers::base::Solver;
use coffee_sim::solvers::twofield::{
    dispatches_per_frame_for, TwofieldSolver, MAX_STORAGE_BUFFERS_PER_ENTRY_POINT,
};
use coffee_sim::utils::config::Config;
use coffee_sim::utils::gpu::GpuContext;

const DT: f32 = 1.0 / 60.0;

fn brew_column_scene() -> Scene {
    Scene {
        dose_g: 0.0,
        water_ml: 0.0,
        pour_water_ml: 200.0,
        gravity: [0.0, -20.0, 0.0],
        box_min: [0.0, 0.0, 0.0],
        box_max: [8.0, 14.0, 8.0],
        solids: Vec::new(),
        regions: vec![
            SeedRegion {
                min: [0.5, 0.5, 0.5],
                max: [7.5, 4.5, 7.5],
                species: Species::Grain,
            },
            SeedRegion {
                min: [0.7, 1.0, 0.7],
                max: [7.3, 8.5, 7.3],
                species: Species::Water,
            },
        ],
    }
}

fn solute_totals(solver: &TwofieldSolver, mats: &Materials) -> (f64, f64, f64, f64) {
    let pos = solver.read_positions();
    let chem = solver.read_chem();
    let (w_cnt, s_cnt) = solver.phase_counts();
    let w_cap = solver.water_pool_capacity() as usize;
    let vp = solver.grain_pore_volume() as f64;
    let mw_base = mats.particle_mass as f64;

    let mut water_sol = 0.0f64;
    for i in 0..(w_cnt as usize).min(pos.len()).min(chem.len()) {
        if pos[i][1] <= -1.0e8 {
            continue;
        }
        let mw = mw_base * (pos[i][3].clamp(0.0, 1.0) as f64);
        water_sol += mw * (chem[i][0].max(0.0) as f64);
    }

    let mut grain_fast = 0.0f64;
    let mut grain_slow = 0.0f64;
    let mut grain_pore = 0.0f64;
    for i in 0..(s_cnt as usize) {
        let ch = chem[w_cap + i];
        grain_fast += ch[0].max(0.0) as f64;
        grain_slow += ch[1].max(0.0) as f64;
        grain_pore += (ch[2].max(0.0) as f64) * vp;
    }
    (water_sol, grain_fast, grain_slow, grain_pore)
}

#[test]
fn storage_buffer_cap_stays_within_webgpu_limit() {
    const {
        assert!(MAX_STORAGE_BUFFERS_PER_ENTRY_POINT <= 9);
    }
    // Sanity check Moroney fast-fraction ordering used at grain seeding.
    assert!(
        extraction::fast_fraction_for_grind(350.0) > extraction::fast_fraction_for_grind(800.0)
    );
    assert!(degassing::corey_rel_perm(0.7, 3.0) < 0.4);
}

#[test]
fn moroney_grind_ordering_conservation_and_live_metrics() {
    let Some(gpu) = GpuContext::new_headless() else {
        eprintln!("twofield_brew: no GPU adapter; skipping.");
        return;
    };
    let scene = brew_column_scene();
    let cfg = Config {
        extract_rate: 1.0,
        tf_filter_floor: false,
        ..Config::default()
    };

    let run_grind = |grind_um: f32| -> (f32, f32, f64, f64, f32, f32) {
        let mats = Materials {
            grind_diameter_um: grind_um,
            freshness: 0.0, // isolate pure Moroney grind kinetics
            h_amb: 0.0,
            ..Materials::default()
        };
        let mut solver = TwofieldSolver::build(&scene, &mats, &cfg, &gpu);
        let (w0, f0, s0, p0) = solute_totals(&solver, &mats);
        let init_total = w0 + f0 + s0 + p0;
        assert!(init_total > 0.0, "grains must be seeded with soluble mass");

        let quiet = EmissionInput::default();
        for _ in 0..180 {
            solver.step(DT, &quiet);
        }
        // Check live async metrics refreshed during step() without blocking sample_diagnostics().
        let live_m = solver.metrics();

        solver.sample_diagnostics();
        let sync_m = solver.metrics();
        let (w1, f1, s1, p1) = solute_totals(&solver, &mats);
        let final_total = w1 + f1 + s1 + p1;
        let rel_err = (final_total - init_total).abs() / init_total.max(1.0e-9);
        println!(
            "twofield brew Moroney ({grind_um:.0} µm): EY={:.2}% TDS={:.3}% (async EY={:.2}% TDS={:.3}%) | solute err={:.4}% (water={w1:.3} fast={f1:.3} slow={s1:.3} pore={p1:.3})",
            100.0 * sync_m.extraction_yield,
            100.0 * sync_m.tds,
            100.0 * live_m.extraction_yield,
            100.0 * live_m.tds,
            100.0 * rel_err,
        );
        (
            sync_m.extraction_yield,
            sync_m.tds,
            rel_err,
            p1,
            live_m.extraction_yield,
            live_m.tds,
        )
    };

    let (ey_fine, tds_fine, err_fine, _, live_ey, live_tds) = run_grind(350.0);
    let (ey_coarse, tds_coarse, err_coarse, _, _, _) = run_grind(800.0);

    assert!(
        ey_fine > 0.01 && tds_fine > 0.001,
        "fine grind must extract meaningfully: EY={ey_fine}, TDS={tds_fine}"
    );
    assert!(
        ey_fine > ey_coarse * 1.20,
        "fine (350 µm) EY {ey_fine:.4} must exceed coarse (800 µm) EY {ey_coarse:.4}"
    );
    assert!(
        tds_fine > tds_coarse * 1.20,
        "fine (350 µm) TDS {tds_fine:.4} must exceed coarse (800 µm) TDS {tds_coarse:.4}"
    );
    assert!(
        err_fine < 0.01 && err_coarse < 0.01,
        "solute mass conservation drift >= 1%: fine={err_fine:.4}, coarse={err_coarse:.4}"
    );
    assert!(
        live_ey > 0.0 && live_tds > 0.0,
        "periodic async metrics() must populate live EY ({live_ey}) and TDS ({live_tds}) during step()"
    );
}

#[test]
fn moroney_bloom_pause_builds_pore_concentration_and_flushes() {
    let Some(gpu) = GpuContext::new_headless() else {
        eprintln!("twofield_brew: no GPU adapter; skipping.");
        return;
    };
    // Grain bed + pour headroom, NO initial water — pre-wetted grains sit in a stationary pause
    // first (building c_pore via flow-independent slow diffusion), then a fresh pour flushes c_pore.
    let scene = Scene {
        dose_g: 0.0,
        water_ml: 0.0,
        pour_water_ml: 400.0,
        gravity: [0.0, -20.0, 0.0],
        box_min: [0.0, 0.0, 0.0],
        box_max: [8.0, 14.0, 8.0],
        solids: Vec::new(),
        regions: vec![SeedRegion {
            min: [0.5, 0.5, 0.5],
            max: [7.5, 4.5, 7.5],
            species: Species::Grain,
        }],
    };
    let mats = Materials {
        grind_diameter_um: 350.0,
        k0_fast: 0.0, // isolate slow -> c_pore buildup and pore -> external flush!
        k0_slow: 0.05,
        k_pore_exch: 1.5,
        freshness: 0.0,
        h_amb: 0.0,
        t_amb: 1.0,
        pour_t: 1.0,
        ..Materials::default()
    };
    let cfg = Config {
        extract_rate: 1.0,
        nozzle_radius: 2.0,
        ..Config::default()
    };
    let mut solver = TwofieldSolver::build(&scene, &mats, &cfg, &gpu);
    // Pre-wet grains so slow internal diffusion proceeds during the zero-flow bloom pause.
    solver.prewet_grains(0.8);
    let (_, f0, s0, p0) = solute_totals(&solver, &mats);
    let init_total = f0 + s0 + p0;
    assert_eq!(p0, 0.0, "c_pore must start at 0");

    let quiet = EmissionInput::default();
    for _ in 0..180 {
        solver.step(DT, &quiet);
    }
    let (w_pause, _, s_pause, p_pause) = solute_totals(&solver, &mats);
    println!(
        "twofield brew bloom pause: water_sol={w_pause:.4} slow={s_pause:.4} pore={p_pause:.4}"
    );
    assert!(
        p_pause > 0.05 * init_total.min(10.0) && p_pause > 0.5,
        "bloom pause must build intragranular c_pore via flow-independent diffusion (got {p_pause:.4})"
    );
    assert_eq!(w_pause, 0.0, "no external water yet during dry bloom pause");

    // Now pour a brief fresh water pulse onto the bloomed bed — c_pore flushes a rich burst!
    let pour = EmissionInput {
        kettle_pos: [4.0, 9.0, 4.0],
        flow_rate: 60.0,
        pour_angle: 0.0,
        ..EmissionInput::default()
    };
    for _ in 0..35 {
        solver.step(DT, &pour);
    }
    let (w_flush, f_flush, s_flush, p_flush) = solute_totals(&solver, &mats);
    let final_total = w_flush + f_flush + s_flush + p_flush;
    let rel_err = (final_total - init_total).abs() / init_total.max(1.0e-9);

    // Control arm: identical pre-wetted bed receiving the exact same 35-frame pour WITHOUT the
    // 180-frame bloom pause. The paused arm (with built-up c_pore) must flush a much richer burst!
    let mut no_pause = TwofieldSolver::build(&scene, &mats, &cfg, &gpu);
    no_pause.prewet_grains(0.8);
    for _ in 0..35 {
        no_pause.step(DT, &pour);
    }
    let (w_no_pause, _, _, _) = solute_totals(&no_pause, &mats);
    println!(
        "twofield brew post-flush: paused water_sol={w_flush:.4} vs no-pause water_sol={w_no_pause:.4} | pore={p_flush:.4} (was {p_pause:.4}) | err={:.4}%",
        100.0 * rel_err
    );
    assert!(
        w_flush > 1.5 * w_no_pause && w_flush > 0.1,
        "bloom-paused bed must flush a richer solute burst than un-paused bed ({w_flush:.4} vs {w_no_pause:.4})"
    );
    assert!(
        rel_err < 0.01,
        "bloom-and-flush solute conservation error {:.3}% >= 1%",
        100.0 * rel_err
    );
}

#[test]
fn co2_bloom_slows_fresh_percolation_and_recovers() {
    let Some(gpu) = GpuContext::new_headless() else {
        eprintln!("twofield_brew: no GPU adapter; skipping.");
        return;
    };
    let scene = Scene {
        dose_g: 0.0,
        water_ml: 0.0,
        pour_water_ml: 0.0,
        gravity: [0.0, -20.0, 0.0],
        box_min: [0.0, 0.0, 0.0],
        box_max: [8.0, 18.0, 8.0],
        solids: Vec::new(),
        regions: vec![
            SeedRegion {
                min: [0.5, 0.5, 0.5],
                max: [7.5, 5.5, 7.5],
                species: Species::Grain,
            },
            SeedRegion {
                min: [0.7, 1.0, 0.7],
                max: [7.3, 12.5, 7.3],
                species: Species::Water,
            },
        ],
    };
    let cfg = Config {
        extract_rate: 1.0,
        tf_filter_floor: true,
        drag_scale: 0.08,
        ..Config::default()
    };

    let run_arm = |freshness: f32, k_degas: f32, steps: u32| -> (u32, f32, f32) {
        let mats = Materials {
            freshness,
            k_degas,
            ..Materials::default()
        };
        let mut solver = TwofieldSolver::build(&scene, &mats, &cfg, &gpu);
        let quiet = EmissionInput::default();
        let mut peak_sgas = 0.0f32;
        for step in 1..=steps {
            solver.step(DT, &quiet);
            if step == 45 || step == steps {
                let gf = solver.read_gas_fines();
                let max_sg = gf.iter().map(|g| g[3]).fold(0.0f32, f32::max);
                peak_sgas = peak_sgas.max(max_sg);
            }
        }
        let pos = solver.read_positions();
        let w_cnt = solver.phase_counts().0 as usize;
        let drained = pos[..w_cnt].iter().filter(|p| p[1] < 0.0).count() as u32;
        let gf = solver.read_gas_fines();
        let end_sgas = gf.iter().map(|g| g[3]).fold(0.0f32, f32::max);
        (drained, peak_sgas, end_sgas)
    };

    // 1. Early bloom window (180 frames = 3 s sim): fresh roast builds CO₂ gas and drains slower.
    let (drained_fresh, peak_sgas_fresh, _) = run_arm(1.0, 0.25, 180);
    let (drained_stale, peak_sgas_stale, _) = run_arm(0.0, 0.25, 180);
    println!(
        "twofield brew CO₂ bloom (180f): fresh drained={drained_fresh} (peak s_gas={peak_sgas_fresh:.3}) vs stale drained={drained_stale} (peak s_gas={peak_sgas_stale:.3})"
    );
    assert_eq!(peak_sgas_stale, 0.0, "stale coffee must produce zero gas");
    assert!(
        peak_sgas_fresh > 0.15,
        "fresh coffee must build trapped pore gas s_gas > 0.15 (got {peak_sgas_fresh:.3})"
    );
    assert!(
        drained_fresh < drained_stale,
        "fresh CO₂ bloom ({drained_fresh} drained) must slow percolation vs stale ({drained_stale} drained)"
    );

    // 2. Degassing recovery: with fast degas constant over a longer run, gas vents and s_gas drops.
    let (_, peak_rec, end_rec) = run_arm(1.0, 1.5, 420);
    println!(
        "twofield brew CO₂ recovery (420f, k_degas=1.5): peak s_gas={peak_rec:.3} -> end s_gas={end_rec:.3}"
    );
    assert!(
        peak_rec > 0.20 && end_rec < 0.5 * peak_rec,
        "CO₂ pore gas must vent and recover after bloom (peak={peak_rec:.3}, end={end_rec:.3})"
    );
}

#[test]
fn thermal_exchange_conserves_enthalpy_and_warms_cold_bed() {
    let Some(gpu) = GpuContext::new_headless() else {
        eprintln!("twofield_brew: no GPU adapter; skipping.");
        return;
    };
    let scene = brew_column_scene();
    let mats = Materials {
        cp_water: 1.0,
        cp_grain: 0.38,
        kappa: 4.0,
        h_amb: 0.0, // adiabatic for exact enthalpy conservation test
        t_amb: 0.85,
        pour_t: 1.0,
        freshness: 0.0,
        ..Materials::default()
    };
    let cfg = Config {
        extract_rate: 1.0,
        ..Config::default()
    };
    let mut solver = TwofieldSolver::build(&scene, &mats, &cfg, &gpu);
    let (w_cnt, s_cnt) = solver.phase_counts();
    let w_cap = solver.water_pool_capacity() as usize;

    let measure_thermal = |s: &TwofieldSolver| -> (f64, f64, f64) {
        let pos = s.read_positions();
        let chem = s.read_chem();
        let (mut cw_sum, mut hw_sum) = (0.0f64, 0.0f64);
        for i in 0..(w_cnt as usize) {
            let cw = mats.particle_mass as f64 * (pos[i][3] as f64) * mats.cp_water as f64;
            cw_sum += cw;
            hw_sum += cw * chem[i][1] as f64;
        }
        let (mut cg_sum, mut hg_sum) = (0.0f64, 0.0f64);
        for i in 0..(s_cnt as usize) {
            let cg = mats.grain_mass as f64 * mats.cp_grain as f64;
            cg_sum += cg;
            hg_sum += cg * chem[w_cap + i][3] as f64;
        }
        (hw_sum + hg_sum, hw_sum / cw_sum, hg_sum / cg_sum)
    };

    let (e0, tw0, tg0) = measure_thermal(&solver);
    assert!(
        (tw0 - 1.0).abs() < 1e-4 && (tg0 - 0.85).abs() < 1e-4,
        "initial temps must be pour_t=1.0 and t_amb=0.85 (got {tw0}, {tg0})"
    );

    let quiet = EmissionInput::default();
    for _ in 0..120 {
        solver.step(DT, &quiet);
    }
    let (e1, tw1, tg1) = measure_thermal(&solver);
    let rel_err = (e1 - e0).abs() / e0.abs().max(1.0e-9);
    println!(
        "twofield brew thermal (120f): T_w {tw0:.4}->{tw1:.4}, T_g {tg0:.4}->{tg1:.4} | enthalpy err={:.4}%",
        100.0 * rel_err
    );
    assert!(
        tg1 > tg0 + 0.03 && tw1 < tw0 - 0.01,
        "hot water must warm cold bed (T_w {tw0:.4}->{tw1:.4}, T_g {tg0:.4}->{tg1:.4})"
    );
    assert!(
        tg1 <= tw0 + 1e-3 && tw1 >= tg0 - 1e-3,
        "temperatures must stay strictly within [t_amb, pour_t] without overshoot"
    );
    assert!(
        rel_err < 0.01,
        "adiabatic enthalpy conservation error {:.3}% >= 1%",
        100.0 * rel_err
    );
}

#[test]
fn fines_migration_conserves_volume_and_strains_on_grains() {
    let Some(gpu) = GpuContext::new_headless() else {
        eprintln!("twofield_brew: no GPU adapter; skipping.");
        return;
    };
    let scene = brew_column_scene();
    let mats = Materials {
        fines_fraction: 0.05,
        fines_crit_flux: 0.15,
        freshness: 0.0,
        ..Materials::default()
    };
    let cfg = Config {
        fines_rate: 2.0,
        tf_filter_floor: true,
        drag_scale: 0.05,
        ..Config::default()
    };
    let mut solver = TwofieldSolver::build(&scene, &mats, &cfg, &gpu);
    let w_cnt = solver.phase_counts().0 as usize;

    let fines_totals = |s: &TwofieldSolver| -> (f64, f64, f64) {
        let chem = s.read_chem();
        let aux = s.read_grain_aux();
        let susp: f64 = chem[..w_cnt].iter().map(|c| c[2].max(0.0) as f64).sum();
        let mobile: f64 = aux.iter().map(|a| a[1].max(0.0) as f64).sum();
        let strained: f64 = aux.iter().map(|a| a[2].max(0.0) as f64).sum();
        (susp, mobile, strained)
    };

    let (s0, m0, st0) = fines_totals(&solver);
    let init_total = s0 + m0 + st0;
    assert!(m0 > 0.0 && st0 == 0.0 && s0 == 0.0);

    let quiet = EmissionInput::default();
    for _ in 0..90 {
        solver.step(DT, &quiet);
    }
    let (s1, m1, st1) = fines_totals(&solver);
    let final_total = s1 + m1 + st1;
    let rel_err = (final_total - init_total).abs() / init_total.max(1.0e-9);
    println!(
        "twofield brew fines (90f): mobile {m0:.3}->{m1:.3}, susp {s1:.4}, strained {st1:.4} | err={:.4}%",
        100.0 * rel_err
    );
    assert!(
        m1 < m0 && (s1 > 0.0 || st1 > 0.0),
        "flowing water must mobilize fines from grains (m0={m0:.3} -> m1={m1:.3}, susp={s1:.4}, strained={st1:.4})"
    );
    assert!(
        st1 > 0.0,
        "deep-bed filtration must strain suspended fines back onto grains"
    );
    assert!(
        rel_err < 0.01,
        "fines volume conservation error {:.3}% >= 1%",
        100.0 * rel_err
    );
}

#[test]
fn pure_mechanics_scene_skips_brew_passes_at_zero_cost() {
    let Some(gpu) = GpuContext::new_headless() else {
        eprintln!("twofield_brew: no GPU adapter; skipping.");
        return;
    };
    let scene = brew_column_scene();
    let mut solver = TwofieldSolver::build(&scene, &Materials::default(), &Config::default(), &gpu);
    let (_, _, dims) = solver.grid_spec();
    solver.step(DT, &EmissionInput::default());
    assert_eq!(
        solver.profile().dispatches_per_frame,
        dispatches_per_frame_for(dims),
        "pure-mechanics scene must skip all brew passes (zero dispatch overhead)"
    );
}

/// Exact browser V60 Center Pour preset (`src/web.rs::v60_bed_setup`, r = 0.22, full brew physics):
/// verifies finite stability, live extraction/TDS, and prints GPU ms/frame & dispatches/frame.
#[test]
fn v60_browser_preset_timing_and_brew_smoke() {
    let Some(gpu) = GpuContext::new_headless() else {
        eprintln!("twofield_brew: no GPU adapter; skipping.");
        return;
    };
    let r = 0.22_f32;
    let d_grain = 2.0 * r;
    let defaults = Materials::default();
    let v_dry = std::f32::consts::FRAC_PI_6 * d_grain.powi(3);
    let mats = Materials {
        particle_spacing: r,
        support_radius: 2.0 * r,
        particle_mass: r.powi(3),
        grain_diameter: d_grain,
        grain_mass: defaults.rho_ratio * v_dry,
        fines_fraction: 0.05,
        ..defaults
    };
    let cfg = Config {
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
    };
    let scene = Scene::v60_pour();
    let mut solver = TwofieldSolver::build(&scene, &mats, &cfg, &gpu);
    let pour = EmissionInput {
        kettle_pos: [0.0, 2.5, 0.0],
        flow_rate: 1.0,
        pour_angle: 0.0,
        ..EmissionInput::default()
    };
    for _ in 0..45 {
        solver.step(DT, &pour);
    }
    let mut frame_ms = Vec::new();
    let mut dispatches = 0u32;
    for _ in 0..15 {
        solver.step(DT, &pour);
        solver.sample_diagnostics();
        let prof = solver.profile();
        dispatches = prof.dispatches_per_frame;
        if prof.total_micros() > 0.0 {
            frame_ms.push(prof.total_micros() / 1000.0);
        }
    }
    frame_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median_ms = frame_ms.get(frame_ms.len() / 2).copied().unwrap_or(0.0);
    let m = solver.metrics();
    println!(
        "twofield V60 browser preset (r=0.22): active={} substeps={} dispatches/frame={} median={:.3} ms | EY={:.2}% TDS={:.3}% even={:.2}",
        m.particle_count,
        solver.substeps_for_dt(DT),
        dispatches,
        median_ms,
        100.0 * m.extraction_yield,
        100.0 * m.tds,
        m.evenness,
    );
    assert!(m.particle_count > 0 && m.extraction_yield.is_finite() && m.tds.is_finite());
    assert!(
        m.extraction_yield > 0.0 && m.tds > 0.0,
        "V60 browser preset must produce live EY ({}) and TDS ({})",
        m.extraction_yield,
        m.tds
    );
}
