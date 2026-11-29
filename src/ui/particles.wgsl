// Sphere-impostor particle render: instanced camera-facing quads shaded as lit spheres,
// colored by speed + brew concentration (water) and wetness saturation (grains). Reads the
// canonical particle storage buffers directly.

struct Camera {
    view_proj: mat4x4<f32>,
    right: vec4<f32>,   // camera right in world space (xyz), w = concentration buffer present (>0.5)
    up: vec4<f32>,      // camera up in world space (xyz)
    params: vec4<f32>,  // x = radius, y = inv color-max-speed, z = grain radius scale, w = 1/V_cap (moisture tint)
    clip: vec4<f32>,    // x = z_center, y = half_width, z = slab-enabled, w = normalized moisture present
};

@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> velocities: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> phases: array<u32>;
@group(0) @binding(4) var<storage, read> moisture: array<f32>;
@group(0) @binding(5) var<storage, read> chem: array<vec4<f32>>;

const PHASE_GRAIN: u32 = 1u;

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) speed: f32,
    @location(2) @interpolate(flat) phase: u32,
    @location(3) @interpolate(flat) saturation: f32,
    @location(4) @interpolate(flat) concentration: f32,
};

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    let c = corners[vi];
    let pos4 = positions[ii];
    let p = pos4.xyz;
    let ph = phases[ii];
    // Dormant-pool & empty-ghost-water cull: drop parked pool slots (y <= -1e8 or y >= 1e8)
    // and fully absorbed water parcels (pos.w <= 1e-3).
    if (p.y <= -1.0e8 || p.y >= 1.0e8 || (ph != PHASE_GRAIN && pos4.w <= 1.0e-3)) {
        var dormant: VsOut;
        dormant.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0); // outside NDC → impostor quad discarded
        return dormant;
    }
    // Cross-section slab cull: when enabled (clip.z>0.5), drop instances outside the center z-slab
    // so the inset shows a thin 2D slice. Off (clip.z==0) for the main pass → no effect.
    if (cam.clip.z > 0.5 && abs(p.z - cam.clip.x) > cam.clip.y) {
        var culled: VsOut;
        culled.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0); // outside NDC → impostor quad discarded
        return culled;
    }
    // Scale water billboards subtly by cbrt(f_w) so partially absorbed parcels don't fake full volume.
    let water_scale = pow(clamp(pos4.w, 0.08, 1.5), 1.0 / 3.0);
    // params.z = grain radius scale (grains can be coarser than water).
    let scale = select(water_scale, cam.params.z, ph == PHASE_GRAIN);
    let radius = cam.params.x * scale;
    let world = p + cam.right.xyz * c.x * radius + cam.up.xyz * c.y * radius;

    var out: VsOut;
    out.clip = cam.view_proj * vec4<f32>(world, 1.0);
    out.uv = c;
    out.speed = length(velocities[ii].xyz);
    out.phase = ph;
    // Grain saturation = V_abs / V_cap (pos.w · 1/V_cap); 0 when the tint is disabled (params.w=0).
    out.saturation = clamp(pos4.w * cam.params.w, 0.0, 1.0);
    if (cam.clip.w > 0.5) {
        out.saturation = clamp(moisture[ii], 0.0, 1.0);
    }
    out.concentration = 0.0;
    if (cam.right.w > 0.5 && ph != PHASE_GRAIN) {
        out.concentration = max(chem[ii].x, 0.0);
    }
    return out;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let d2 = dot(in.uv, in.uv);
    if (d2 > 1.0) {
        discard;
    }
    // Sphere normal in view space (impostor).
    let n = normalize(vec3<f32>(in.uv.x, in.uv.y, sqrt(1.0 - d2)));
    let light = normalize(vec3<f32>(0.4, 0.6, 0.7));
    let shade = 0.25 + 0.75 * max(dot(n, light), 0.0);

    let t = clamp(in.speed * cam.params.y, 0.0, 1.0);
    var calm: vec3<f32>;
    var fast: vec3<f32>;
    if (in.phase == PHASE_GRAIN) {
        // Coffee grounds: brown, lightening slightly when disturbed; darkening as they wet.
        let dry = vec3<f32>(0.30, 0.18, 0.10);
        let wet = vec3<f32>(0.13, 0.07, 0.03);
        calm = mix(dry, wet, in.saturation);
        fast = vec3<f32>(0.60, 0.42, 0.26);
        return vec4<f32>(mix(calm, fast, t) * shade, 1.0);
    } else {
        // Water → brewed coffee ramp: clear blue (c=0) → warm amber (~1.4% TDS) → rich espresso brown (c=0.08).
        let brew = clamp(1.0 - exp(-in.concentration * 45.0), 0.0, 1.0);
        let pure_water = vec3<f32>(0.10, 0.34, 0.86);
        let amber = vec3<f32>(0.62, 0.34, 0.10);
        let espresso = vec3<f32>(0.14, 0.06, 0.02);
        if (brew < 0.45) {
            calm = mix(pure_water, amber, brew / 0.45);
        } else {
            calm = mix(amber, espresso, (brew - 0.45) / 0.55);
        }
        fast = mix(vec3<f32>(0.75, 0.92, 1.0), vec3<f32>(0.42, 0.24, 0.12), brew);
        return vec4<f32>(mix(calm, fast, t * (1.0 - 0.5 * brew)) * shade, 1.0);
    }
}
