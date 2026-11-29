//! Offscreen render of water/bed coupling (`pour_over` or `SCENE=dam`) on Unified Two-Field
//! MLS-MPM (`twofield`): writes PPM frames to `/tmp/coffee-coupling/f*.ppm`.
//!
//! Run: `cargo run --release --example coupling_render`

use coffee_sim::engine::Scene;
use coffee_sim::models::Materials;
use coffee_sim::solvers::base::Solver;
use coffee_sim::solvers::twofield::TwofieldSolver;
use coffee_sim::ui::{OrbitCamera, Renderer};
use coffee_sim::utils::config::Config;
use coffee_sim::utils::gpu::GpuContext;
use coffee_sim::EmissionInput;
use glam::Vec3;

const W: u32 = 768;
const H: u32 = 576;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

fn main() {
    let Some(gpu) = GpuContext::new_headless() else {
        eprintln!("no GPU adapter; skipping.");
        return;
    };
    let dam = std::env::var("SCENE").as_deref() == Ok("dam");
    let scene = if dam {
        Scene::dam_through_sand()
    } else {
        Scene::pour_over()
    };
    let mut mats = Materials::default();
    if dam {
        mats.particle_spacing = 0.5;
        mats.support_radius = 1.0;
        mats.grain_diameter = 1.5;
        mats.grain_mass = 40.0;
    }
    if let Some(gm) = std::env::var("GRAIN_MASS")
        .ok()
        .and_then(|s| s.parse().ok())
    {
        mats.grain_mass = gm;
    }
    let mut cfg = Config {
        solid_dynamics: true,
        ..Config::default()
    };
    let wet = std::env::var("WET").is_ok();
    if wet {
        cfg.tf_absorb_rate = 0.15;
        cfg.tf_wet_cohesion = 4.0;
    }
    let mut solver = TwofieldSolver::build(&scene, &mats, &cfg, &gpu);
    let phase = solver.read_phases();
    let input = EmissionInput::default();

    if std::env::var("PROF").is_ok() {
        for _ in 0..30 {
            solver.step(1.0 / 60.0, &input);
        }
        let t0 = std::time::Instant::now();
        let n = 120;
        for _ in 0..n {
            solver.step(1.0 / 60.0, &input);
        }
        let ms = t0.elapsed().as_secs_f32() * 1000.0 / n as f32;
        eprintln!(
            "PROF: {} particles, {ms:.2} ms/step ({:.0} fps)",
            phase.len(),
            1000.0 / ms
        );
        solver.sample_diagnostics();
        let mut passes = solver.profile().passes;
        passes.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        for (label, us) in passes.iter().take(20) {
            eprintln!("  {label:24} {us:8.1} µs");
        }
        return;
    }

    let mut renderer = Renderer::new(&gpu, FORMAT, (W, H), 0.5 * mats.particle_spacing);
    renderer.set_grain_radius_scale(mats.grain_diameter / mats.particle_spacing);
    let v_cap =
        mats.r_max * mats.rho_ratio * std::f32::consts::FRAC_PI_6 * mats.grain_diameter.powi(3);
    let v_w = mats.particle_spacing.powi(3);
    renderer.set_moisture_scale(1.0 / v_cap);
    let mut camera = OrbitCamera::framing(Vec3::from(scene.box_min), Vec3::from(scene.box_max));
    camera.orbit(if dam { 0.25 } else { 0.6 }, -0.18);

    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("offscreen"),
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

    std::fs::create_dir_all("/tmp/coffee-coupling").unwrap();
    let shots: &[u32] = if dam {
        &[30, 90, 180, 300, 480]
    } else {
        &[90, 240, 450, 750]
    };
    let mut next = 0usize;
    let far_x = 21.0f32;
    if wet {
        let p0 = solver.read_positions();
        let vol0: f32 = p0
            .iter()
            .zip(&phase)
            .map(|(p, &ph)| if ph == 0 { p[3] * v_w } else { p[3] })
            .sum();
        eprintln!("  f0: total volume {vol0:.2} (conservation baseline)");
    }

    for f in 0..=*shots.last().unwrap() {
        solver.step(1.0 / 60.0, &input);
        if next < shots.len() && f == shots[next] {
            next += 1;
            let pos = solver.read_positions();
            if dam {
                let through = pos
                    .iter()
                    .zip(&phase)
                    .filter(|(p, &ph)| ph == 0 && p[0] > far_x)
                    .count();
                let total_water = phase.iter().filter(|&&p| p == 0).count();
                eprintln!("  f{f}: water through wall (x>{far_x:.0}): {through}/{total_water}");
            }
            if wet {
                let vol: f32 = pos
                    .iter()
                    .zip(&phase)
                    .map(|(p, &ph)| if ph == 0 { p[3] * v_w } else { p[3] })
                    .sum();
                let (sat_sum, ng) = pos
                    .iter()
                    .zip(&phase)
                    .fold((0.0f32, 0u32), |acc, (p, &ph)| {
                        if ph == 1 {
                            (acc.0 + (p[3] / v_cap).min(1.0), acc.1 + 1)
                        } else {
                            acc
                        }
                    });
                eprintln!(
                    "  f{f}: total volume {vol:.2} | mean grain saturation {:.3}",
                    sat_sum / ng.max(1) as f32
                );
            }
            renderer.render(&view, &solver.particles(), &camera);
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
            let path = format!("/tmp/coffee-coupling/f{f:04}.ppm");
            std::fs::write(&path, &ppm).unwrap();
            println!("wrote {path}");
        }
    }
}
