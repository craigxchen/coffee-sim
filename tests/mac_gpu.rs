//! Runs the real WGSL passes, not a CPU approximation. Set REQUIRE_GPU=1 in GPU CI.
use coffee_sim::{
    engine::{
        scene::{SeedRegion, Species},
        Scene,
    },
    models::Materials,
    solvers::{
        base::Solver,
        mac::MacSimulation,
        mac_gpu::{GpuParticle, MacGpuSolver},
    },
    utils::{config::Config, gpu::GpuContext},
    EmissionInput,
};
fn gpu() -> Option<GpuContext> {
    let g = GpuContext::new_headless();
    assert!(
        g.is_some() || std::env::var_os("REQUIRE_GPU").is_none(),
        "GPU required"
    );
    g
}
fn setup() -> (Scene, Materials, Config) {
    let scene = Scene {
        box_max: [3.0; 3],
        gravity: [0.0; 3],
        regions: vec![],
        ..Default::default()
    };
    let mats = Materials {
        particle_spacing: 0.25,
        particle_mass: 0.25f32.powi(3),
        grain_diameter: 0.5,
        grain_mass: 0.1,
        ..Default::default()
    };
    let mut cfg = Config {
        seed_jitter: 0.0,
        absorb_rate: 0.5,
        extract_rate: 1.0,
        drag_scale: 0.005,
        ..Default::default()
    };
    cfg.mac.cell_size = 0.5;
    cfg.mac.gpu_particle_capacity = 256;
    cfg.mac.gpu_pressure_iterations = 120;
    (scene, mats, cfg)
}
fn wait(g: &GpuContext) {
    g.device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .unwrap();
}
fn read(g: &GpuContext, s: &MacGpuSolver) -> Vec<GpuParticle> {
    let size = s.capacity() as u64 * 80;
    let b = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut e = g.device.create_command_encoder(&Default::default());
    e.copy_buffer_to_buffer(s.state_buffer(), 0, &b, 0, size);
    g.queue.submit(Some(e.finish()));
    b.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
    wait(g);
    let data = b.slice(..).get_mapped_range();
    let result = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    b.unmap();
    result
}
#[test]
fn gpu_matches_reference_free_fall() {
    let Some(g) = gpu() else { return };
    let (mut scene, mats, mut cfg) = setup();
    scene.gravity = [0.0, -2.0, 0.0];
    scene.regions = vec![SeedRegion {
        min: [1.0; 3],
        max: [1.25; 3],
        species: Species::Water,
    }];
    cfg.mac.thermal_exchange = false;
    let mut cpu = MacSimulation::new(&scene, &mats, &cfg);
    let mut s = MacGpuSolver::build(&scene, &mats, &cfg, &g);
    for _ in 0..20 {
        cpu.advance(1.0 / 120.0, &EmissionInput::default());
        s.step(1.0 / 120.0, &EmissionInput::default());
        wait(&g);
    }
    let p = read(&g, &s);
    let actual = p.iter().find(|p| p.position[3] == 0.0).unwrap();
    let expected = &cpu.water()[0];
    assert!((actual.position[1] as f64 - expected.position.y).abs() < 2e-5);
    assert!((actual.velocity[1] as f64 - expected.velocity.y).abs() < 2e-5);
    assert!(s.profile().dispatches_per_frame > 0);
}
#[test]
fn gpu_exchange_conserves_water_solute_heat_and_matches_reference() {
    let Some(g) = gpu() else { return };
    let (mut scene, mats, mut cfg) = setup();
    scene.regions = vec![
        SeedRegion {
            min: [1.0; 3],
            max: [1.5; 3],
            species: Species::Grain,
        },
        SeedRegion {
            min: [1.0; 3],
            max: [1.5; 3],
            species: Species::Water,
        },
    ];
    cfg.mac.frozen_bed = true;
    cfg.mac.swelling_ratio = 0.0;
    let mut cpu = MacSimulation::new(&scene, &mats, &cfg);
    let heat = cpu.diagnostics().heat;
    let mut s = MacGpuSolver::build(&scene, &mats, &cfg, &g);
    for _ in 0..60 {
        cpu.advance(1.0 / 120.0, &EmissionInput::default());
        s.step(1.0 / 120.0, &EmissionInput::default());
        wait(&g);
    }
    let d = s.diagnostics();
    let c = cpu.diagnostics();
    assert!(d.absorbed_water > 0.0 && d.dissolved_solute > 0.0, "{d:?}");
    assert!(d.water_error.abs() < 2e-6, "{d:?}");
    assert!(d.solute_error.abs() < 2e-6, "{d:?}");
    assert!((d.heat as f64 - heat).abs() < 2e-5, "{d:?}");
    assert!(
        (d.absorbed_water as f64 - c.absorbed_water).abs() < 2e-5,
        "gpu {d:?} cpu {c:?}"
    );
    assert!((d.dissolved_solute as f64 - c.dissolved_solute).abs() < 2e-5);
    for p in read(&g, &s) {
        assert!(p
            .position
            .iter()
            .chain(p.inventory.iter())
            .all(|v| v.is_finite()));
        assert!(p.inventory[0] >= -1e-7 && p.inventory[1] >= -1e-7);
    }
}
#[test]
fn gpu_pool_pressure_reset_and_reused_emission_are_conservative() {
    let Some(g) = gpu() else { return };
    let (mut scene, mats, mut cfg) = setup();
    scene.gravity = [0.0, -2.0, 0.0];
    scene.regions = vec![SeedRegion {
        min: [0.0; 3],
        max: [3.0, 0.5, 3.0],
        species: Species::Water,
    }];
    cfg.mac.gpu_particle_capacity = 600;
    let mut s = MacGpuSolver::build(&scene, &mats, &cfg, &g);
    for _ in 0..30 {
        s.step(1.0 / 120.0, &EmissionInput::default());
        wait(&g);
    }
    let d = s.diagnostics();
    assert!(d.water_error.abs() < 1e-5, "{d:?}");
    assert!(d.pressure_residual < 0.005, "{d:?}");
    for p in read(&g, &s) {
        if p.position[3] == 0.0 {
            assert!(
                p.position[1] >= 0.0 && p.position[1] < 0.7,
                "{:?}",
                p.position
            );
        }
    }
    s.reset(&scene);
    s.step(1.0 / 120.0, &EmissionInput::default());
    wait(&g);
    assert!(s.diagnostics().time < 0.01);
}

#[test]
fn gpu_recycles_only_drained_slots_and_accounts_for_full_pool() {
    let Some(g) = gpu() else { return };
    let (mut scene, mats, mut cfg) = setup();
    scene.gravity = [0.0, -4.0, 0.0];
    cfg.mac.open_bottom = true;
    cfg.mac.gpu_particle_capacity = 16;
    cfg.nozzle_radius = 0.1;
    let mut s = MacGpuSolver::build(&scene, &mats, &cfg, &g);
    let inlet = EmissionInput {
        kettle_pos: [1.5, 0.2, 1.5],
        flow_rate: 1.0,
        ..Default::default()
    };
    for _ in 0..120 {
        s.step(1.0 / 120.0, &inlet);
        wait(&g);
    }
    let d = s.diagnostics();
    assert!(d.drained_water > 0.5, "{d:?}");
    assert!(
        (d.emitted_water + d.pending_water - 1.0).abs() < 2e-5,
        "{d:?}"
    );
    assert!(d.water_error.abs() < 2e-5, "{d:?}");
    // Force a genuinely full pool: one live slot in a closed box cannot be recycled.
    let mut full_cfg = cfg.clone();
    full_cfg.mac.gpu_particle_capacity = 1;
    full_cfg.mac.open_bottom = false;
    let mut full = MacGpuSolver::build(&scene, &mats, &full_cfg, &g);
    for _ in 0..20 {
        full.step(1.0 / 120.0, &inlet);
        wait(&g);
    }
    let f = full.diagnostics();
    assert!(f.pending_water > 0.1, "{f:?}");
    assert!(
        (f.emitted_water + f.pending_water - 20.0 / 120.0).abs() < 2e-6,
        "{f:?}"
    );
    assert!(f.water_error.abs() < 2e-6, "{f:?}");

    // Reset immediately with readback still pending and change the region on the same grid.
    s.step(1.0 / 120.0, &inlet);
    scene.regions.push(SeedRegion {
        min: [1.0; 3],
        max: [1.25; 3],
        species: Species::Water,
    });
    s.reset(&scene);
    s.step(1.0 / 120.0, &EmissionInput::default());
    wait(&g);
    let reset = s.diagnostics();
    assert!(reset.emitted_water == 0.0 && reset.time < 0.01, "{reset:?}");
    assert!((reset.free_water - 0.25f32.powi(3)).abs() < 1e-6);
}

#[test]
fn gpu_mutual_drag_and_contacts_preserve_total_momentum() {
    let Some(g) = gpu() else { return };
    let (mut scene, mats, mut cfg) = setup();
    scene.box_max = [6.0; 3];
    cfg.mac.gpu_particle_capacity = 32;
    cfg.mac.swelling_ratio = 0.0;
    cfg.absorb_rate = 0.0;
    cfg.extract_rate = 0.0;
    cfg.mac.thermal_exchange = false;
    scene.regions = vec![
        SeedRegion {
            min: [2.0; 3],
            max: [3.0, 2.5, 2.5],
            species: Species::Grain,
        },
        SeedRegion {
            min: [2.25; 3],
            max: [2.5; 3],
            species: Species::Water,
        },
    ];
    let mut s = MacGpuSolver::build(&scene, &mats, &cfg, &g);
    let mut particles = read(&g, &s);
    let mut expected = 0.0;
    for p in &mut particles {
        if p.position[3] <= 1.0 {
            p.velocity[0] = if p.position[3] == 1.0 { -0.5 } else { 2.0 };
            let mass = if p.position[3] == 1.0 {
                p.material[3] + p.inventory[1] + p.inventory[3]
            } else {
                p.inventory[0]
            };
            expected += mass * p.velocity[0];
        }
    }
    g.queue
        .write_buffer(s.state_buffer(), 0, bytemuck::cast_slice(&particles));
    for _ in 0..20 {
        s.step(1.0 / 120.0, &EmissionInput::default());
        wait(&g);
    }
    assert!(
        (s.diagnostics().momentum[0] - expected).abs() < 3e-6,
        "{:?}, expected {expected}",
        s.diagnostics()
    );
}

#[test]
fn sparse_jet_keeps_ballistic_acceleration_between_nozzle_and_floor() {
    let Some(g) = gpu() else { return };
    let (mut scene, mats, mut cfg) = setup();
    scene.box_max = [4.0, 8.0, 4.0];
    scene.gravity = [0.0, -4.0, 0.0];
    scene.regions = vec![SeedRegion {
        min: [1.0, 4.0, 1.0],
        max: [1.25, 4.5, 1.25],
        species: Species::Water,
    }];
    cfg.mac.gpu_particle_capacity = 2;
    cfg.mac.thermal_exchange = false;
    let mut s = MacGpuSolver::build(&scene, &mats, &cfg, &g);
    let mut initial = read(&g, &s);
    // A falling jet has a velocity gradient: the leading parcel has fallen farther.
    // Both parcels are far from walls and underfill the grid, but share grid faces.
    initial[0].velocity[1] = -6.0;
    initial[1].velocity[1] = -2.0;
    g.queue
        .write_buffer(s.state_buffer(), 0, bytemuck::cast_slice(&initial));
    for _ in 0..12 {
        s.step(1.0 / 120.0, &EmissionInput::default());
        wait(&g);
    }
    let actual = read(&g, &s);
    for i in 0..2 {
        let expected = initial[i].velocity[1] - 4.0 * 0.1;
        assert!(
            (actual[i].velocity[1] - expected).abs() < 2e-4,
            "parcel {i}: air must not brake a sparse jet: got {}, ballistic {expected}",
            actual[i].velocity[1]
        );
    }
}

#[test]
fn v60_outlet_jet_accelerates_through_the_empty_cup() {
    let Some(g) = gpu() else { return };
    let (_, mats, mut cfg) = setup();
    let mut scene = Scene::v60_pour();
    scene.regions = vec![SeedRegion {
        min: [0.0, -4.5, 0.0],
        max: [0.25, -4.0, 0.25],
        species: Species::Water,
    }];
    cfg.mac.cell_size = 0.8; // actual web grid, including the filter and cup SDFs
    cfg.mac.gpu_particle_capacity = 2;
    let mut s = MacGpuSolver::build(&scene, &mats, &cfg, &g);
    let mut initial = read(&g, &s);
    initial[0].velocity[1] = -6.0;
    initial[1].velocity[1] = -2.0;
    g.queue
        .write_buffer(s.state_buffer(), 0, bytemuck::cast_slice(&initial));
    for _ in 0..36 {
        s.step(1.0 / 120.0, &EmissionInput::default());
        wait(&g);
    }
    let actual = read(&g, &s);
    for i in 0..2 {
        let expected = initial[i].velocity[1] + scene.gravity[1] * 0.3;
        assert!(
            (actual[i].velocity[1] - expected).abs() < 3e-4,
            "premature braking in cup: {:?}, expected velocity {expected}",
            actual[i]
        );
        assert!(
            actual[i].position[1] > -7.6,
            "test must stay clear of floor stencil"
        );
    }
}

#[test]
fn inlet_is_distributed_over_physics_time_instead_of_render_frames() {
    let Some(g) = gpu() else { return };
    let (mut scene, mats, mut cfg) = setup();
    scene.box_max = [4.0, 8.0, 4.0];
    cfg.nozzle_radius = 0.2;
    cfg.mac.thermal_exchange = false;
    // Flow rate large enough to emit multiple whole nominal parcels (0.25^3 = 0.015625) over 1/30 s.
    let inlet = EmissionInput {
        kettle_pos: [2.0, 6.0, 2.0],
        flow_rate: 2.0,
        ..Default::default()
    };
    let mut coarse = MacGpuSolver::build(&scene, &mats, &cfg, &g);
    let mut fine = MacGpuSolver::build(&scene, &mats, &cfg, &g);
    coarse.step(1.0 / 30.0, &inlet);
    for _ in 0..4 {
        fine.step(1.0 / 120.0, &inlet);
        wait(&g);
    }
    wait(&g);
    let centroid = |s: &MacGpuSolver| {
        let particles = read(&g, s);
        let mut volume = 0.0;
        let mut moment = 0.0;
        for p in particles.iter().filter(|p| p.position[3] == 0.0) {
            volume += p.inventory[0];
            moment += p.inventory[0] * p.position[1];
        }
        (volume, moment / volume)
    };
    let a = centroid(&coarse);
    let b = centroid(&fine);
    assert!(a.0 > 0.04, "must emit multiple nominal parcels: {a:?}");
    assert!((a.0 - b.0).abs() < 1e-7, "{a:?} vs {b:?}");
    assert!(
        (a.1 - b.1).abs() < 2e-5,
        "frame-dependent jet: {a:?} vs {b:?}"
    );
}

#[test]
fn cfl_backlog_does_not_inject_future_water_into_the_present() {
    let Some(g) = gpu() else { return };
    let (mut scene, mats, mut cfg) = setup();
    scene.box_max = [4.0, 8.0, 4.0];
    cfg.nozzle_radius = 0.04; // Forces the inlet CFL below the frame dispatch budget.
    cfg.mac.thermal_exchange = false;
    let inlet = EmissionInput {
        kettle_pos: [2.0, 6.0, 2.0],
        flow_rate: 2.0,
        ..Default::default()
    };
    let mut sim = MacGpuSolver::build(&scene, &mats, &cfg, &g);
    sim.step(1.0 / 30.0, &inlet);
    wait(&g);
    let d = sim.diagnostics();
    let nominal = mats.particle_spacing.powi(3);
    let total_requested = inlet.flow_rate * (1.0 / 30.0);
    assert!(d.pending_time > 0.01, "test must exercise overload: {d:?}");
    // Whole-parcel reservoir: emitted <= flow_rate * sim_time (never injects future water),
    // with exact remainder < nominal held in pending_water alongside future_pending.
    assert!(
        d.emitted_water <= inlet.flow_rate * d.time + 1e-6
            && inlet.flow_rate * d.time - d.emitted_water < nominal + 1e-6,
        "{d:?}"
    );
    assert!(
        (d.emitted_water + d.pending_water - total_requested).abs() < 1e-5,
        "{d:?}"
    );
    assert!(d.water_error.abs() < 1e-6, "{d:?}");
}

#[test]
fn gpu_blocked_nozzle_does_not_hoard_pressure_bomb() {
    let Some(g) = gpu() else { return };
    let (mut scene, mats, mut cfg) = setup();
    scene.box_max = [4.0, 6.0, 4.0];
    cfg.nozzle_radius = 0.2;
    cfg.mac.thermal_exchange = false;
    let mut sim = MacGpuSolver::build(&scene, &mats, &cfg, &g);
    // Pour while spout is OUTSIDE the domain for 20 frames.
    let outside = EmissionInput {
        kettle_pos: [9.0, 5.0, 2.0],
        flow_rate: 2.0,
        ..Default::default()
    };
    for _ in 0..20 {
        sim.step(1.0 / 60.0, &outside);
        wait(&g);
    }
    let d_out = sim.diagnostics();
    assert_eq!(d_out.emitted_water, 0.0, "{d_out:?}");
    assert!(
        d_out.pending_water < 1e-5,
        "out-of-bounds water must not hoard in reservoir: {d_out:?}"
    );
    // Move spout back inside for 1 frame: must emit at most ~1 frame of water, not 20 frames!
    let inside = EmissionInput {
        kettle_pos: [2.0, 4.0, 2.0],
        flow_rate: 2.0,
        ..Default::default()
    };
    sim.step(1.0 / 60.0, &inside);
    wait(&g);
    let d_in = sim.diagnostics();
    assert!(
        d_in.emitted_water <= 2.0 / 60.0 + 1e-5,
        "nozzle exploded with hoarded water: {d_in:?}"
    );
    assert!(d_in.water_error.abs() < 1e-6, "{d_in:?}");
}

#[test]
fn gpu_fast_reset_reuses_buffers_and_parks_dormant_particles_below_cull_plane() {
    let Some(g) = gpu() else { return };
    let (mut scene, mats, mut cfg) = setup();
    scene.gravity = [0.0, -4.0, 0.0];
    scene.regions = vec![SeedRegion {
        min: [1.0, 1.0, 1.0],
        max: [1.5, 1.5, 1.5],
        species: Species::Water,
    }];
    cfg.mac.gpu_particle_capacity = 64;
    let mut sim = MacGpuSolver::build(&scene, &mats, &cfg, &g);
    for _ in 0..10 {
        sim.step(1.0 / 60.0, &EmissionInput::default());
        wait(&g);
    }
    // Check exported render positions park unused slots at y <= -1e8 for particles.wgsl culling.
    let pos_buf = sim.particles().position.unwrap();
    let size = sim.capacity() as u64 * 16;
    let staging = g.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = g.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(&pos_buf, 0, &staging, 0, size);
    g.queue.submit(Some(enc.finish()));
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    wait(&g);
    let raw = staging.slice(..).get_mapped_range();
    let exported: &[[f32; 4]] = bytemuck::cast_slice(&raw);
    let parked = exported.iter().filter(|p| p[1] <= -1e8).count();
    assert_eq!(parked, 64 - 8, "unused slots must park at y <= -1e8");
    drop(raw);
    staging.unmap();

    // Fast reset on same grid must cleanly restore time=0 and initial water.
    sim.reset(&scene);
    sim.step(1.0 / 120.0, &EmissionInput::default());
    wait(&g);
    let d = sim.diagnostics();
    assert!(d.time < 0.015 && d.water_error.abs() < 1e-6, "{d:?}");
}

#[test]
fn gpu_granular_repose_and_kozeny_carman_grind_ordering() {
    let Some(g) = gpu() else { return };
    // 1. Repose + wet cohesion on GPU with O(N) spatial-grid contacts.
    let run_heap = |moisture: f64, c_max: f32| {
        let scene = Scene {
            box_max: [8.0, 5.0, 8.0],
            gravity: [0.0, -10.0, 0.0],
            regions: vec![SeedRegion {
                min: [2.5, 0.0, 2.5],
                max: [5.5, 2.0, 5.5],
                species: Species::Grain,
            }],
            ..Default::default()
        };
        let mats = Materials {
            particle_spacing: 0.5,
            grain_diameter: 0.5,
            particle_mass: 0.125,
            grain_mass: 0.15,
            friction_mu: 0.8,
            floor_mu: 0.8,
            c_max,
            s_peak: 0.4,
            ..Default::default()
        };
        let mut cfg = Config {
            seed_jitter: 0.02,
            ..Default::default()
        };
        cfg.mac.cell_size = 0.5;
        cfg.mac.initial_moisture = moisture;
        cfg.mac.swelling_ratio = 0.0;
        cfg.mac.gpu_particle_capacity = 512;
        let mut sim = MacGpuSolver::build(&scene, &mats, &cfg, &g);
        for _ in 0..60 {
            sim.step(1.0 / 60.0, &EmissionInput::default());
            wait(&g);
        }
        let ps = read(&g, &sim);
        let grains: Vec<_> = ps.iter().filter(|p| p.position[3] == 1.0).collect();
        let peak_y = grains.iter().map(|p| p.position[1]).fold(0.0f32, f32::max);
        let mean_y = grains.iter().map(|p| p.position[1]).sum::<f32>() / grains.len() as f32;
        (peak_y, mean_y)
    };
    let (dry_peak, dry_mean) = run_heap(0.0, 0.0);
    let (wet_peak, wet_mean) = run_heap(0.4, 2.5);
    assert!(
        dry_peak > 1.1 && dry_mean > 0.55,
        "GPU dry heap slumped flat: peak={dry_peak}, mean={dry_mean}"
    );
    assert!(
        wet_peak >= dry_peak - 0.08 && wet_mean >= dry_mean - 0.03,
        "GPU wet cohesive heap failed: wet=({wet_peak},{wet_mean}) vs dry=({dry_peak},{dry_mean})"
    );

    // 2. Kozeny-Carman d^-2 grind-size drainage ordering on GPU.
    let run_drain = |grain_diameter: f32| {
        let scene = Scene {
            box_max: [3.0, 5.0, 3.0],
            gravity: [0.0, -8.0, 0.0],
            regions: vec![
                SeedRegion {
                    min: [0.5, 0.0, 0.5],
                    max: [2.5, 1.5, 2.5],
                    species: Species::Grain,
                },
                SeedRegion {
                    min: [0.5, 1.5, 0.5],
                    max: [2.5, 3.0, 2.5],
                    species: Species::Water,
                },
            ],
            ..Default::default()
        };
        let mats = Materials {
            particle_spacing: 0.25,
            particle_mass: 0.25f32.powi(3),
            grain_diameter,
            grain_mass: 0.1,
            ..Default::default()
        };
        let mut cfg = Config {
            seed_jitter: 0.0,
            drag_scale: 0.02,
            absorb_rate: 0.0,
            extract_rate: 0.0,
            ..Default::default()
        };
        cfg.mac.cell_size = 0.5;
        cfg.mac.frozen_bed = true;
        cfg.mac.open_bottom = true;
        cfg.mac.swelling_ratio = 0.0;
        cfg.mac.gpu_particle_capacity = 1024;
        let mut sim = MacGpuSolver::build(&scene, &mats, &cfg, &g);
        for _ in 0..60 {
            sim.step(1.0 / 60.0, &EmissionInput::default());
            wait(&g);
        }
        sim.diagnostics().drained_water
    };
    let fine = run_drain(0.35);
    let coarse = run_drain(0.70);
    assert!(
        coarse > fine * 1.25 && coarse > 0.5,
        "GPU finer grind must drain slower: fine={fine}, coarse={coarse}"
    );
}

#[test]
fn gpu_matches_cpu_on_moving_bed_swelling_capillarity_and_drainage() {
    let Some(g) = gpu() else { return };
    // Full coupled moving-bed test (no nozzle RNG variance: seeded water column over live bed)
    // exercising swelling, capillarity, absorption, extraction, thermal exchange, contacts, and drainage.
    let scene = Scene {
        box_max: [4.0, 6.0, 4.0],
        gravity: [0.0, -6.0, 0.0],
        regions: vec![
            SeedRegion {
                min: [1.0, 0.0, 1.0],
                max: [3.0, 1.5, 3.0],
                species: Species::Grain,
            },
            SeedRegion {
                min: [1.0, 1.5, 1.0],
                max: [3.0, 3.5, 3.0],
                species: Species::Water,
            },
        ],
        ..Default::default()
    };
    let mats = Materials {
        particle_spacing: 0.25,
        particle_mass: 0.25f32.powi(3),
        grain_diameter: 0.5,
        grain_mass: 0.1,
        ..Default::default()
    };
    let mut cfg = Config {
        seed_jitter: 0.0,
        absorb_rate: 0.5,
        extract_rate: 1.0,
        drag_scale: 0.005,
        ..Default::default()
    };
    cfg.mac.cell_size = 0.5;
    cfg.mac.open_bottom = true;
    cfg.mac.swelling_ratio = 0.55;
    cfg.mac.capillary_pressure = 0.02;
    cfg.mac.thermal_exchange = true;
    cfg.mac.gpu_particle_capacity = 1024;
    let mut cpu = MacSimulation::new(&scene, &mats, &cfg);
    let mut gpu_sim = MacGpuSolver::build(&scene, &mats, &cfg, &g);
    for _ in 0..120 {
        cpu.advance(1.0 / 60.0, &EmissionInput::default());
        gpu_sim.step(1.0 / 60.0, &EmissionInput::default());
        wait(&g);
    }
    let cd = cpu.diagnostics();
    let gd = gpu_sim.diagnostics();
    let cpu_sol = cd.dissolved_solute + cd.retained_solute + cd.drained_solute;
    let gpu_sol = (gd.dissolved_solute + gd.retained_solute + gd.drained_solute) as f64;
    eprintln!(
        "CPU vs GPU moving bed (t=2.0s):\n  CPU: free={:.4} abs={:.4} drain={:.4} sol={:.5}\n  GPU: free={:.4} abs={:.4} drain={:.4} sol={:.5}",
        cd.free_water, cd.absorbed_water, cd.drained_water, cpu_sol,
        gd.free_water, gd.absorbed_water, gd.drained_water, gpu_sol
    );
    assert!(
        gd.water_error.abs() < 1e-4 && gd.solute_error.abs() < 1e-4,
        "{gd:?}"
    );
    assert!(gd.absorbed_water > 1.0 && gd.drained_water > 0.5, "{gd:?}");
    assert!(
        (gd.absorbed_water as f64 - cd.absorbed_water).abs() / cd.absorbed_water.max(1e-6) < 0.10,
        "absorbed mismatch: gpu={} vs cpu={}",
        gd.absorbed_water,
        cd.absorbed_water
    );
    assert!(
        (gd.drained_water as f64 - cd.drained_water).abs() / cd.drained_water.max(1e-6) < 0.15,
        "drained mismatch: gpu={} vs cpu={}",
        gd.drained_water,
        cd.drained_water
    );
    assert!(
        (gpu_sol - cpu_sol).abs() / cpu_sol.max(1e-6) < 0.10,
        "solute mismatch: gpu={gpu_sol} vs cpu={cpu_sol}"
    );
}

#[test]
fn gpu_moroney_extraction_and_co2_bloom_match_cpu_reference() {
    let Some(g) = gpu() else { return };
    // 1. Fresh vs stale CO2 bloom obstruction on GPU + tight CPU parity.
    let run_pair = |freshness: f32, grind_um: f32| {
        let scene = Scene {
            box_max: [3.0, 5.0, 3.0],
            gravity: [0.0, -8.0, 0.0],
            regions: vec![
                SeedRegion {
                    min: [0.5, 0.0, 0.5],
                    max: [2.5, 1.5, 2.5],
                    species: Species::Grain,
                },
                SeedRegion {
                    min: [0.5, 1.5, 0.5],
                    max: [2.5, 3.0, 2.5],
                    species: Species::Water,
                },
            ],
            ..Default::default()
        };
        let mats = Materials {
            particle_spacing: 0.25,
            particle_mass: 0.25f32.powi(3),
            grain_diameter: 0.5,
            grain_mass: 0.1,
            grind_diameter_um: grind_um,
            freshness,
            k_degas: 1.5,
            ..Default::default()
        };
        let mut cfg = Config {
            seed_jitter: 0.0,
            drag_scale: 0.03,
            absorb_rate: 0.5,
            extract_rate: 1.0,
            ..Default::default()
        };
        cfg.mac.cell_size = 0.5;
        cfg.mac.frozen_bed = true;
        cfg.mac.open_bottom = true;
        cfg.mac.initial_moisture = 0.5;
        cfg.mac.swelling_ratio = 0.0;
        cfg.mac.gpu_particle_capacity = 1024;
        let mut cpu = MacSimulation::new(&scene, &mats, &cfg);
        let mut gpu_sim = MacGpuSolver::build(&scene, &mats, &cfg, &g);
        for _ in 0..60 {
            cpu.advance(1.0 / 60.0, &EmissionInput::default());
            gpu_sim.step(1.0 / 60.0, &EmissionInput::default());
            wait(&g);
        }
        (cpu.diagnostics(), gpu_sim.diagnostics())
    };

    let (cpu_fresh, gpu_fresh) = run_pair(1.0, 450.0);
    let (cpu_stale, gpu_stale) = run_pair(0.0, 450.0);
    let (cpu_fine, gpu_fine) = run_pair(0.0, 225.0);

    // Fresh CO2 bloom slows GPU percolation via Corey k_r just like CPU.
    assert!(
        gpu_fresh.drained_water < gpu_stale.drained_water * 0.90,
        "GPU fresh CO2 bloom must slow percolation: fresh={} vs stale={}",
        gpu_fresh.drained_water,
        gpu_stale.drained_water
    );
    // Finer grind (225 um vs 450 um) yields higher Moroney extraction on GPU.
    let gpu_ext_med =
        gpu_stale.dissolved_solute + gpu_stale.retained_solute + gpu_stale.drained_solute;
    let gpu_ext_fine =
        gpu_fine.dissolved_solute + gpu_fine.retained_solute + gpu_fine.drained_solute;
    assert!(
        gpu_ext_fine > gpu_ext_med * 1.5,
        "GPU finer grind must extract significantly faster (Moroney 1/d & 1/d^2): fine={gpu_ext_fine} vs med={gpu_ext_med}"
    );
    // Exact solute & water conservation on GPU.
    assert!(gpu_fresh.water_error.abs() < 1e-4 && gpu_fresh.solute_error.abs() < 1e-4);
    assert!(gpu_fine.water_error.abs() < 1e-4 && gpu_fine.solute_error.abs() < 1e-4);

    // Tight CPU-vs-GPU parity across all three arms (fresh bloom, stale medium, stale fine).
    for (label, cd, gd) in [
        ("fresh-450um", cpu_fresh, gpu_fresh),
        ("stale-450um", cpu_stale, gpu_stale),
        ("stale-225um", cpu_fine, gpu_fine),
    ] {
        let c_ext = cd.dissolved_solute + cd.retained_solute + cd.drained_solute;
        let g_ext = (gd.dissolved_solute + gd.retained_solute + gd.drained_solute) as f64;
        eprintln!(
            "Wave B parity [{label}]: CPU(drain={:.4}, ext={:.5}) vs GPU(drain={:.4}, ext={:.5})",
            cd.drained_water, c_ext, gd.drained_water, g_ext
        );
        assert!(
            (gd.drained_water as f64 - cd.drained_water).abs() / cd.drained_water.max(1e-4) < 0.05,
            "[{label}] drain parity mismatch: gpu={} vs cpu={}",
            gd.drained_water,
            cd.drained_water
        );
        assert!(
            (g_ext - c_ext).abs() / c_ext.max(1e-5) < 0.05,
            "[{label}] extraction parity mismatch: gpu={g_ext} vs cpu={c_ext}"
        );
    }
}
