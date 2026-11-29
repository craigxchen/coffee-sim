//! Offscreen visual of the V60 continuous pour on Unified Two-Field MLS-MPM (`twofield`):
//! writes PPM frames to `/tmp/coffee-pour/deep.ppm`.
//!
//! Run: `cargo run --release --example pour_render`  (env: `FLOW=` mL/s, `SPACING=`).

use coffee_sim::emission::pour::{PourCommand, PourPattern, PourScript};
use coffee_sim::emission::{EmissionInput, PourEvent};
use coffee_sim::engine::Scene;
use coffee_sim::models::Materials;
use coffee_sim::solvers::base::Solver;
use coffee_sim::solvers::twofield::TwofieldSolver;
use coffee_sim::ui::{OrbitCamera, Renderer};
use coffee_sim::utils::config::Config;
use coffee_sim::utils::gpu::GpuContext;
use glam::Vec3;

const W: u32 = 768;
const H: u32 = 768;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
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
        eprintln!("pour_render: no GPU adapter; cannot run.");
        return;
    };
    std::fs::create_dir_all("/tmp/coffee-pour").unwrap();

    let s = env_f32("SPACING", 0.22).max(0.10);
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
        absorb_rate: 0.5,
        extract_rate: 1.0,
        fines_rate: env_f32("FINES_RATE", 0.5),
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
    let flow = env_f32("FLOW", 5.0);
    let script = PourScript {
        commands: vec![PourCommand {
            t_start: 0.0,
            t_end: 12.0,
            flow_rate: flow,
            pattern: PourPattern::Center,
        }],
    };

    let scene = Scene::v60_pour();
    let mut solver = TwofieldSolver::build(&scene, &mats, &cfg, &gpu);

    let grain_volume = std::f32::consts::FRAC_PI_6 * mats.grain_diameter.powi(3);
    let v_cap = mats.r_max * mats.rho_ratio * grain_volume;
    let mut renderer = Renderer::new(&gpu, FORMAT, (W, H), 0.5 * mats.particle_spacing);
    renderer.set_grain_radius_scale(mats.grain_diameter / mats.particle_spacing);
    renderer.set_moisture_scale(1.0 / v_cap);
    renderer.set_solids(&scene.solids);

    let mut camera = OrbitCamera::framing(Vec3::new(-3.5, -8.5, -3.5), Vec3::new(3.5, 3.5, 3.5));
    camera.orbit(0.30, -0.18);

    let dt = 1.0 / 60.0;
    let last = env_f32("STEPS", 600.0) as u32;
    let mut max_bubble = 0.0f32;
    for step in 0..=last {
        let t = step as f32 * dt;
        solver.step(dt, &pour_input(&script, t % 12.0, 2.0, 2.5));
        if step % 60 == 0 {
            let vel = solver.read_velocities();
            let pos = solver.read_positions();
            let ph = solver.read_phases();
            let mut bub = 0u32;
            let mut bmax = 0.0f32;
            for ((v, q), &p) in vel.iter().zip(&pos).zip(&ph) {
                if p != 0 || q[1] <= -1.0e8 {
                    continue;
                }
                if q[1] < -3.5 && v[1] > 3.0 {
                    bub += 1;
                    bmax = bmax.max(v[1]);
                }
            }
            max_bubble = max_bubble.max(bmax);
            if step % 300 == 0 || bub > 5 {
                eprintln!(
                    "  t={:>5.1}s active={:>5} cup-bubble(vy>3) count={bub:>3} max={bmax:.1}",
                    t,
                    solver.active_count(),
                );
            }
        }
    }
    dump_frame(
        &gpu,
        &mut renderer,
        &solver,
        &camera,
        "/tmp/coffee-pour/deep.ppm",
    );
    eprintln!("MAX CUP BUBBLE vy = {max_bubble:.1}");
}

fn dump_frame(
    gpu: &GpuContext,
    renderer: &mut Renderer,
    solver: &TwofieldSolver,
    camera: &OrbitCamera,
    path: &str,
) {
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("pour-render"),
        size: wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let bytes_per_row = W * 4;
    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (bytes_per_row * H) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    renderer.render(&view, &solver.particles(), camera);
    let mut enc = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &target,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(H),
            },
        },
        wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit(Some(enc.finish()));
    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = gpu.device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv().unwrap().unwrap();
    let data = slice.get_mapped_range();
    let mut ppm = format!("P6\n{W} {H}\n255\n").into_bytes();
    for px in data.chunks_exact(4) {
        ppm.extend_from_slice(&px[0..3]);
    }
    drop(data);
    readback.unmap();
    std::fs::write(path, &ppm).unwrap();
}
