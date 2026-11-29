// GPU-owned particle inventories and MAC face velocities. All float reductions are
// gathers or workgroup tree reductions; only linked-list insertion uses atomics.
// WebGPU baseline compliant: <= 7 storage buffers per stage, no float-atomic extension.

struct Particle {
    p: vec4<f32>,
    // xyz, phase: water=0, grain=1, drained=2, unused=3
    v: vec4<f32>,
    // xyz = velocity, w = remaining CO2 gas inventory (grains only)
    q: vec4<f32>,
    // water volume / absorbed volume, solute / fast pool, heat, slow pool
    m: vec4<f32>,
    // dry volume, initial mass, absorption capacity, insoluble mass
    e: vec4<f32>,
    // x = retained solute, yzw = pre-move position (for XPBD positional static friction)
}

struct Link {
    next: u32,
    particle: u32,
    weight: f32,
    pad: u32,
}

struct Cell {
    liquid: vec4<f32>,
    // water volume, solute, heat, heat capacity
    momentum: vec4<f32>,
    // liquid momentum, grain absorption demand
    solid: vec4<f32>,
    // external solid volume, grain heat, grain capacity, pore gas saturation S_gas
    release: vec4<f32>,
    // released mass, heat, thermal exchange, allocation scale
    transfer: vec4<f32>,
    // released momentum
    equation: vec4<f32>,
    // rhs, diagonal
}

struct Face {
    mass: vec2<f32>,
    volume: vec2<f32>,
    velocity: vec2<f32>,
    mobility: vec2<f32>,
    // ww, ws
    extra: vec4<f32>,
    // ss, coefficient, pre-force water velocity, density-gated FLIP alpha
}

struct Solid {
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
    d: vec4<f32>,
}

struct Params {
    dims: vec4<u32>,
    // xyz, particle capacity
    origin: vec4<f32>,
    // xyz, h
    high: vec4<f32>,
    // xyz, initial_cup_water
    gravity: vec4<f32>,
    // xyz, rho
    physics: vec4<f32>,
    // grain diameter, drag scale, swelling, capillary
    rates: vec4<f32>,
    // absorb, extract, fast, slow
    thermal: vec4<f32>,
    // cp water, cp grain, kappa, enabled
    kinetics: vec4<f32>,
    // Ea/R, Tref, dref, uhalf
    flags: vec4<u32>,
    // open bottom, frozen bed, solid count, seed
    misc: vec4<f32>,
    // c_sat, grain friction, floor friction, maxdt
    inlet: vec4<f32>,
    // position, volume per frame
    jet: vec4<f32>,
    // velocity, nozzle radius
    control: vec4<f32>,
    // frame dt, nominal particle volume, pour T, CFL
    counts: vec4<u32>,
    // grain count (fixed prefix), has_cup_solid, gas_active, 0
    granular: vec4<f32>,
    // dry_cohesion, c_max, s_peak, rolling_damping
    wet_gate: vec4<f32>,
    // s_on, grind_diameter_um, k_pore_exch, k_degas
}

struct Stencil {
    idx: u32,
    w: f32,
}

struct SdfHit {
    grad: vec3<f32>,
    signed: f32,
    friction: f32,
}

@group(0) @binding(0) var<uniform> cfg: Params;
@group(0) @binding(1) var<storage, read_write> src: array<Particle>;
@group(0) @binding(2) var<storage, read_write> dst: array<Particle>;
@group(0) @binding(3) var<storage, read_write> heads: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> links: array<Link>;
@group(0) @binding(5) var<storage, read_write> cells: array<Cell>;
@group(0) @binding(6) var<storage, read_write> faces: array<Face>;
// Persistent per-cell fields: x = pressure, y = gas volume, z = gas_next, w = gas_sat
@group(0) @binding(7) var<storage, read_write> persist: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> solids: array<Solid>;
@group(0) @binding(9) var<storage, read_write> positions: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> velocities: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read_write> phases: array<u32>;
@group(0) @binding(12) var<storage, read_write> chemistry: array<vec4<f32>>;
@group(0) @binding(13) var<storage, read_write> moisture: array<f32>;
@group(0) @binding(14) var<storage, read_write> stats: array<vec4<f32>>;

const NONE: u32 = 0xffffffffu;
const EPS: f32 = 1.0e-6;
const DIFFUSION_FLOOR: f32 = 0.15;
const DEFAULT_GRIND_UM: f32 = 450.0;
const K_REL_MIN: f32 = 0.05;
const GAS_SHIELD_ALPHA: f32 = 0.65;
const GAS_CONTACT_MIN: f32 = 0.15;
const COHESION_RANGE: f32 = 1.3;
const PSOR_OMEGA: f32 = 1.45;

fn nc() -> u32 {
    return cfg.dims.x * cfg.dims.y * cfg.dims.z;
}

fn fd(a: u32) -> vec3<u32> {
    var d = cfg.dims.xyz;
    d[a] += 1u;
    return d;
}

fn nf(a: u32) -> u32 {
    let d = fd(a);
    return d.x * d.y * d.z;
}

fn offset(a: u32) -> u32 {
    if a == 0u {
        return 0u;
    }
    if a == 1u {
        return nf(0u);
    }
    return nf(0u) + nf(1u);
}

fn count_faces() -> u32 {
    return nf(0u) + nf(1u) + nf(2u);
}

fn coord(i: u32, d: vec3<u32>) -> vec3<u32> {
    return vec3(i % d.x, (i / d.x) % d.y, i / (d.x * d.y));
}

fn index(c: vec3<u32>, d: vec3<u32>) -> u32 {
    return (c.z * d.y + c.y) * d.x + c.x;
}

fn axis(fi: u32) -> u32 {
    if fi < nf(0u) {
        return 0u;
    }
    if fi < offset(2u) {
        return 1u;
    }
    return 2u;
}

fn neighbors(fi: u32) -> vec2<u32> {
    let a = axis(fi);
    let c = coord(fi - offset(a), fd(a));
    var l = NONE;
    var r = NONE;
    if c[a] > 0u {
        var q = c;
        q[a] -= 1u;
        l = index(q, cfg.dims.xyz);
    }
    if c[a] < cfg.dims[a] {
        r = index(c, cfg.dims.xyz);
    }
    return vec2(l, r);
}

fn cellface(i: u32, k: u32) -> u32 {
    let a = k / 2u;
    var c = coord(i, cfg.dims.xyz);
    c[a] += k % 2u;
    return offset(a) + index(c, fd(a));
}

fn mass(p: Particle) -> f32 {
    if p.p.w == 1.0 {
        return p.m.w + p.q.y + p.q.w + p.e.x + cfg.gravity.w * p.q.x;
    }
    return cfg.gravity.w * p.q.x + p.q.y;
}

fn capacity(p: Particle) -> f32 {
    if p.p.w == 1.0 {
        return (mass(p) - cfg.gravity.w * p.q.x) * cfg.thermal.y + cfg.gravity.w * p.q.x * cfg.thermal.x;
    }
    return cfg.gravity.w * p.q.x * cfg.thermal.x + p.q.y * cfg.thermal.y;
}

fn wet(p: Particle) -> f32 {
    return clamp(p.q.x / max(p.m.z, 1e-20), 0.0, 1.0);
}

fn volume(p: Particle) -> f32 {
    if p.p.w == 1.0 {
        return p.m.x * (1.0 + cfg.physics.z * wet(p));
    }
    return p.q.x;
}

fn one_minus_exp_neg(x: f32) -> f32 {
    let v = max(x, 0.0);
    if v < 1e-3 {
        return v * (1.0 - v * (0.5 - v * (1.0 / 6.0)));
    }
    return 1.0 - exp(-v);
}

fn demand(p: Particle) -> f32 {
    return max(0.0, p.m.z - p.q.x) * one_minus_exp_neg(max(cfg.rates.x, 0.0) * max(stats[0].x, 0.0));
}

fn arrhenius_fn(t: f32) -> f32 {
    if t <= EPS {
        return 0.0;
    }
    let t_ref = cfg.kinetics.y;
    if t_ref <= EPS {
        return 1.0;
    }
    return exp(clamp(-cfg.kinetics.x * (1.0 / t - 1.0 / t_ref), -30.0, 30.0));
}

fn gas_contact_fn(s_gas: f32) -> f32 {
    return clamp(1.0 - GAS_SHIELD_ALPHA * clamp(s_gas, 0.0, 1.0), GAS_CONTACT_MIN, 1.0);
}

fn safe_norm2(v: vec2<f32>) -> vec2<f32> {
    let l = length(v);
    if l > EPS {
        return v / l;
    }
    return vec2(0.0);
}

fn safe_norm3(v: vec3<f32>) -> vec3<f32> {
    let l = length(v);
    if l > EPS {
        return v / l;
    }
    return vec3(0.0);
}

fn unit(v: vec3<f32>) -> vec3<f32> {
    let l = length(v);
    if l > 1e-12 {
        return v / l;
    }
    return vec3(0.0);
}

fn cohesion_for_sat(sat_in: f32) -> f32 {
    let c_max = cfg.granular.y;
    if c_max <= 0.0 {
        return 0.0;
    }
    let s = clamp(sat_in, 0.0, 1.0);
    let sp = clamp(cfg.granular.z, 1e-6, 1.0 - 1e-6);
    if s <= sp {
        return c_max * s / sp;
    }
    return c_max * (1.0 - s) / (1.0 - sp);
}

fn wet_gate_fn(sat_in: f32, s_on: f32) -> f32 {
    if s_on <= EPS {
        return select(0.0, 1.0, sat_in > 0.0);
    }
    let t = clamp(sat_in / s_on, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// Mirror of Wave 1 `utils/sdf.rs`: exact 2-segment `t_kink` inner cone wall + closed bottom
// disc + true Euclidean exterior bottom corner for Cylinder & PolyCup.
fn cavity(s: Solid, p: vec3<f32>) -> vec4<f32> {
    let rel = p.xz - s.a.xy;
    let r = length(rel);
    let rh = select(vec2(0.0), rel / r, r >= EPS);
    let floor_y = s.b.x;
    let top_y = s.b.y;
    if p.y > top_y {
        return vec4(0.0, 1.0, 0.0, 1e20);
    }
    if s.a.z == 0.0 {
        let apex_open = s.c.w > 0.0;
        if apex_open && p.y < floor_y {
            return vec4(0.0, -1.0, 0.0, 1e20);
        }
        let raw_apex = s.b.z - s.c.x;
        let raw_top = s.b.w - s.c.x;
        let hole_r = s.c.y;
        let inner_apex = max(raw_apex, hole_r);
        let inner_top = max(raw_top, hole_r);
        let p2 = vec2(r, p.y);
        let height = top_y - floor_y;
        let t_h = select(0.0, (p.y - floor_y) / height, height > EPS);
        let inner = max(mix(s.b.z, s.b.w, t_h) - s.c.x, hole_r);
        let inside = p.y >= floor_y && r <= inner;

        var seg_a: array<vec2<f32>, 3>;
        var seg_b: array<vec2<f32>, 3>;
        var n_segs = 0u;
        let a = vec2(inner_apex, floor_y);
        let b = vec2(inner_top, top_y);
        if !apex_open && inner_apex > EPS {
            seg_a[n_segs] = vec2(0.0, floor_y);
            seg_b[n_segs] = a;
            n_segs += 1u;
        }
        let has_kink = (raw_apex < hole_r && raw_top > hole_r) || (raw_apex > hole_r && raw_top < hole_r);
        if has_kink && abs(raw_top - raw_apex) > EPS {
            let t_kink = clamp((hole_r - raw_apex) / (raw_top - raw_apex), 0.0, 1.0);
            let k = vec2(hole_r, floor_y + height * t_kink);
            if dot(k - a, k - a) > EPS * EPS {
                seg_a[n_segs] = a;
                seg_b[n_segs] = k;
                n_segs += 1u;
            }
            if dot(b - k, b - k) > EPS * EPS {
                seg_a[n_segs] = k;
                seg_b[n_segs] = b;
                n_segs += 1u;
            }
        } else {
            seg_a[n_segs] = a;
            seg_b[n_segs] = b;
            n_segs += 1u;
        }

        var best_cp = a;
        var best_d2 = 1e30;
        var best_interior = false;
        var best_nrm = vec2(0.0);
        var tie_nrm = vec2(0.0);
        var tie_count = 0u;
        for (var idx = 0u; idx < n_segs; idx++) {
            let sa = seg_a[idx];
            let sb = seg_b[idx];
            let ab = sb - sa;
            let len2 = dot(ab, ab);
            var cp = sa;
            var on_int = false;
            if len2 >= EPS {
                let ts = dot(p2 - sa, ab) / len2;
                cp = sa + ab * clamp(ts, 0.0, 1.0);
                on_int = ts > EPS && ts < 1.0 - EPS;
            }
            let d2 = dot(p2 - cp, p2 - cp);
            let nrm = safe_norm2(vec2(-ab.y, ab.x));
            if d2 + 1e-10 < best_d2 {
                best_d2 = d2;
                best_cp = cp;
                best_interior = on_int;
                best_nrm = nrm;
                tie_nrm = nrm;
                tie_count = 1u;
            } else if abs(d2 - best_d2) <= 1e-10 {
                tie_nrm += nrm;
                tie_count += 1u;
            }
        }
        let d2d = sqrt(best_d2);
        let signed = select(-d2d, d2d, inside);
        let dir = p2 - best_cp;
        var n2d = vec2(0.0);
        if length(dir) > EPS {
            n2d = safe_norm2(select(-dir, dir, inside));
        } else if best_interior {
            n2d = best_nrm;
        } else if tie_count > 1u {
            n2d = safe_norm2(tie_nrm);
        }
        let grad = safe_norm3(vec3(n2d.x * rh.x, n2d.y, n2d.x * rh.y));
        return vec4(grad, signed);
    }

    var d_side = s.b.z - r;
    var side_n = vec3(-rh.x, 0.0, -rh.y);
    if s.a.z == 2.0 {
        let sides = max(u32(s.c.z), 3u);
        var max_proj = -1e30;
        var best_nk = vec2(1.0, 0.0);
        for (var k = 0u; k < sides; k++) {
            let ang = 6.2831853 * f32(k) / f32(sides);
            let nk = vec2(cos(ang), sin(ang));
            let proj = dot(rel, nk);
            if proj > max_proj {
                max_proj = proj;
                best_nk = nk;
            }
        }
        d_side = s.b.z - max_proj;
        side_n = vec3(-best_nk.x, 0.0, -best_nk.y);
    }
    let d_floor = p.y - floor_y;
    if d_side < 0.0 && d_floor < 0.0 {
        let out_r = -d_side;
        let out_y = -d_floor;
        let dist = -sqrt(out_r * out_r + out_y * out_y);
        let grad = safe_norm3(vec3(side_n.x * out_r, out_y, side_n.z * out_r));
        return vec4(grad, dist);
    }
    if d_side <= d_floor {
        return vec4(safe_norm3(side_n), d_side);
    }
    return vec4(0.0, 1.0, 0.0, d_floor);
}

fn sdf(p: vec3<f32>, phase: u32) -> SdfHit {
    var best = SdfHit(vec3(0.0, 1.0, 0.0), 1e20, 0.0);
    for (var i = 0u; i < cfg.flags.z; i++) {
        if (u32(solids[i].a.w) & (1u << phase)) == 0u {
            continue;
        }
        let v = cavity(solids[i], p);
        if v.w < best.signed {
            best = SdfHit(v.xyz, v.w, solids[i].d.x);
        }
    }
    return best;
}

fn face_open_fraction(pos: vec3<f32>, a: u32, phase: u32, closed_domain: bool) -> f32 {
    if closed_domain {
        return 0.0;
    }
    if cfg.flags.z == 0u {
        return 1.0;
    }
    let t1 = (a + 1u) % 3u;
    let t2 = (a + 2u) % 3u;
    let h = cfg.origin.w;
    var open = 0.0;
    for (var s1 = 0u; s1 < 2u; s1++) {
        let o1 = select(-0.25, 0.25, s1 == 1u) * h;
        for (var s2 = 0u; s2 < 2u; s2++) {
            let o2 = select(-0.25, 0.25, s2 == 1u) * h;
            var q = pos;
            q[t1] += o1;
            q[t2] += o2;
            if sdf(q, phase).signed >= 0.0 {
                open += 0.25;
            }
        }
    }
    return open;
}

fn collide(p0: Particle) -> Particle {
    var p = p0;
    let grain = p.p.w == 1.0;
    let prev = p.e.yzw;
    let dt_safe = max(stats[0].x, 1e-6);
    let rolling_loss = max(0.0, 1.0 - clamp(cfg.granular.w, 0.0, 1.0));
    let radius = select(0.0, pow(max(3.0 * volume(p) / 12.5663706, 0.0), 1.0 / 3.0), grain);
    for (var a = 0u; a < 3u; a++) {
        let before = p.v[a];
        let lo = cfg.origin[a] + radius;
        let hi = cfg.high[a] - radius - 1e-6;
        var pen = 0.0;
        if p.p[a] < lo && !(a == 1u && cfg.flags.x != 0u && !grain) {
            pen = lo - p.p[a];
            p.p[a] = lo;
            p.v[a] = max(0.0, p.v[a]);
        }
        if p.p[a] > hi {
            pen = max(pen, p.p[a] - hi);
            p.p[a] = hi;
            p.v[a] = min(0.0, p.v[a]);
        }
        if grain && pen > 0.0 {
            var dx_t = p.p.xyz - prev;
            dx_t[a] = 0.0;
            let dx_len = length(dx_t);
            if dx_len > 1e-12 {
                p.p = vec4(p.p.xyz - dx_t * min(1.0, cfg.misc.z * pen / dx_len), p.p.w);
            }
            var tangent = p.v.xyz;
            tangent[a] = 0.0;
            let t_len = length(tangent);
            let normal_load = abs(p.v[a] - before) + pen / dt_safe;
            let loss = min(t_len, cfg.misc.z * normal_load + rolling_loss * t_len);
            p.v = vec4(p.v.xyz - unit(tangent) * loss, p.v.w);
        }
    }
    for (var k = 0u; k < 4u; k++) {
        let hit = sdf(p.p.xyz, u32(p.p.w));
        if hit.signed >= radius {
            break;
        }
        let pen = max(0.0, radius - hit.signed);
        p.p = vec4(p.p.xyz + (pen + 1e-6) * hit.grad, p.p.w);
        let vn = min(dot(p.v.xyz, hit.grad), 0.0);
        p.v = vec4(p.v.xyz - vn * hit.grad, p.v.w);
        if grain {
            let dx = p.p.xyz - prev;
            let dx_t = dx - dot(dx, hit.grad) * hit.grad;
            let dx_len = length(dx_t);
            if dx_len > 1e-12 {
                p.p = vec4(p.p.xyz - dx_t * min(1.0, hit.friction * pen / dx_len), p.p.w);
            }
            let tangent = p.v.xyz - dot(p.v.xyz, hit.grad) * hit.grad;
            let t_len = length(tangent);
            let normal_load = -vn + pen / dt_safe;
            let loss = min(t_len, hit.friction * normal_load + rolling_loss * t_len);
            p.v = vec4(p.v.xyz - unit(tangent) * loss, p.v.w);
        }
    }
    if !grain && cfg.flags.x != 0u && p.p.y < cfg.origin.y {
        p.p.w = 2.0;
    }
    return p;
}

// Trilinear partition of unity with exact u32 indices (no f32 index packing).
fn stencil(p: vec3<f32>, group: u32, corner: u32) -> Stencil {
    var d = cfg.dims.xyz;
    var q = (p - cfg.origin.xyz) / cfg.origin.w - vec3(0.5);
    var off = 0u;
    if group > 0u {
        let a = group - 1u;
        d[a] += 1u;
        q[a] += 0.5;
        off = nc() + offset(a);
    }
    let base = vec3<i32>(floor(q));
    let t = fract(q);
    var sum = 0.0;
    var out_idx = NONE;
    var out_w = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let bit = vec3(k & 1u, (k >> 1u) & 1u, (k >> 2u) & 1u);
        let c = base + vec3<i32>(bit);
        if any(c < vec3(0)) || any(c >= vec3<i32>(d)) {
            continue;
        }
        let wt = mix(vec3(1.0) - t, t, vec3<f32>(bit));
        let w = wt.x * wt.y * wt.z;
        sum += w;
        if k == corner {
            out_idx = off + index(vec3<u32>(c), d);
            out_w = w;
        }
    }
    return Stencil(out_idx, out_w / max(sum, 1e-20));
}

// Clear linked-list heads ONLY (warm-start: pressure persists across substeps).
@compute @workgroup_size(64) fn clear(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i < nc() + count_faces() {
        atomicStore(&heads[i], NONE);
    }
}

@compute @workgroup_size(64) fn clear_grain_heads(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i < nc() {
        atomicStore(&heads[i], NONE);
    }
}

@compute @workgroup_size(64) fn bin(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= cfg.dims.w || src[i].p.w > 1.0 {
        return;
    }
    for (var g = 0u; g < 4u; g++) {
        for (var k = 0u; k < 8u; k++) {
            let s = stencil(src[i].p.xyz, g, k);
            if s.idx == NONE || s.w <= 0.0 {
                continue;
            }
            let li = i * 32u + g * 8u + k;
            links[li] = Link(atomicExchange(&heads[s.idx], li), i, s.w, 0u);
        }
    }
}

// O(N_grains) single-cell spatial hash for granular contacts.
@compute @workgroup_size(64) fn bin_grains(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= cfg.counts.x {
        return;
    }
    let p = src[i];
    if p.p.w != 1.0 {
        return;
    }
    let c = vec3<u32>(clamp(
        floor((p.p.xyz - cfg.origin.xyz) / cfg.origin.w),
        vec3(0.0),
        vec3<f32>(cfg.dims.xyz) - vec3(1.0),
    ));
    let ci = index(c, cfg.dims.xyz);
    links[i] = Link(atomicExchange(&heads[ci], i), i, 1.0, 0u);
}

@compute @workgroup_size(64) fn inventory(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= nc() {
        return;
    }
    var c: Cell;
    var li = atomicLoad(&heads[i]);
    loop {
        if li == NONE {
            break;
        }
        let l = links[li];
        let p = src[l.particle];
        let w = l.weight;
        if p.p.w == 0.0 {
            c.liquid += w * vec4(p.q.xyz, capacity(p));
            c.momentum += vec4(w * mass(p) * p.v.xyz, 0.0);
        } else {
            c.solid += w * vec4(volume(p), p.q.z, capacity(p), 0.0);
            c.momentum.w += w * demand(p);
        }
        li = l.next;
    }
    // Preserve persistent pore gas saturation S_gas across inventory rebuilds.
    c.solid.w = cells[i].solid.w;
    cells[i] = c;
}

@compute @workgroup_size(64) fn absorb(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= cfg.dims.w {
        return;
    }
    var p = src[i];
    if p.p.w > 1.0 {
        dst[i] = p;
        return;
    }
    var gained = vec4(0.0);
    var mom = vec3(0.0);
    var fraction = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let s = stencil(p.p.xyz, 0u, k);
        if s.idx == NONE || s.w <= 0.0 {
            continue;
        }
        let c = cells[s.idx];
        let take = min(c.liquid.x, c.momentum.w);
        if take <= 0.0 {
            continue;
        }
        if p.p.w == 0.0 {
            fraction += s.w * take / max(c.liquid.x, 1e-20);
        } else {
            let v = take * s.w * demand(p) / max(c.momentum.w, 1e-20);
            gained += vec4(v, v * c.liquid.yz / max(c.liquid.x, 1e-20), 0.0);
            mom += v * c.momentum.xyz / max(c.liquid.x, 1e-20);
        }
    }
    if p.p.w == 0.0 {
        p.q *= max(0.0, 1.0 - fraction);
    } else {
        let old = mass(p) * p.v.xyz;
        p.q.x += gained.x;
        p.e.x += gained.y;
        p.q.z += gained.z;
        p.v = vec4((old + mom) / max(mass(p), 1e-20), p.v.w);
    }
    dst[i] = p;
}

// CO2 bloom degassing: compute per-grain gas release into cell pore space (no race with advection).
fn grain_degas_step(p: Particle, c: Cell) -> f32 {
    let g_rem = max(p.v.w, 0.0);
    if g_rem <= 0.0 {
        return 0.0;
    }
    let cell_vol = pow(cfg.origin.w, 3.0);
    let pore_sat = clamp(c.liquid.x / max(cell_vol - c.solid.x, 1e-12), 0.0, 1.0);
    let wetted = wet_gate_fn(max(wet(p), pore_sat), cfg.wet_gate.x);
    if wetted <= 0.0 {
        return 0.0;
    }
    let t = p.q.z / max(capacity(p), 1e-20);
    let arr = arrhenius_fn(t);
    let r = max(cfg.wet_gate.w, 0.0) * arr * wetted * max(stats[0].x, 0.0);
    return clamp(g_rem * one_minus_exp_neg(r), 0.0, g_rem);
}

@compute @workgroup_size(64) fn gas_evolve(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= nc() {
        return;
    }
    let c = cells[i];
    var added = 0.0;
    var li = atomicLoad(&heads[i]);
    loop {
        if li == NONE {
            break;
        }
        let l = links[li];
        let p = src[l.particle];
        if p.p.w == 1.0 {
            added += l.weight * grain_degas_step(p, c) * p.m.x;
        }
        li = l.next;
    }
    persist[i].y += added;
}

@compute @workgroup_size(64) fn gas_release(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= cfg.counts.x {
        return;
    }
    let p = src[i];
    if p.p.w != 1.0 || p.v.w <= 0.0 {
        return;
    }
    var lost = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let s = stencil(p.p.xyz, 0u, k);
        if s.idx == NONE || s.w <= 0.0 {
            continue;
        }
        lost += s.w * grain_degas_step(p, cells[s.idx]);
    }
    src[i].v.w = max(0.0, p.v.w - lost);
}

@compute @workgroup_size(64) fn gas_advect(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= nc() {
        return;
    }
    let dt = max(stats[0].x, 0.0);
    let h = cfg.origin.w;
    let cell_vol = h * h * h;
    let g_mag = length(cfg.gravity.xyz);
    let v_rise = select(0.0, 0.45 * sqrt(g_mag * cfg.physics.x), g_mag > 1e-12);
    let alpha = clamp(v_rise * dt / max(h, 1e-12), 0.0, 0.5);
    let cc = coord(i, cfg.dims.xyz);
    var in_flux = 0.0;
    if cc.y > 0u {
        let below = index(vec3(cc.x, cc.y - 1u, cc.z), cfg.dims.xyz);
        in_flux = alpha * persist[below].y;
    }
    var g_new = max(0.0, persist[i].y * (1.0 - alpha) + in_flux);
    let c = cells[i];
    if c.liquid.x <= 1e-12 && c.solid.x <= 1e-12 {
        g_new = 0.0;
    } else if c.solid.x <= 1e-12 {
        g_new *= exp(-4.0 * dt);
    }
    let pore_vol = max(cell_vol - c.solid.x, 0.05 * cell_vol);
    persist[i].z = min(g_new, pore_vol);
}

@compute @workgroup_size(64) fn gas_commit(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= nc() {
        return;
    }
    let cell_vol = pow(cfg.origin.w, 3.0);
    let pore_vol = max(cell_vol - cells[i].solid.x, 0.05 * cell_vol);
    let g_new = persist[i].z;
    let s_gas = clamp(g_new / pore_vol, 0.0, 1.0);
    persist[i].y = g_new;
    persist[i].w = s_gas;
    cells[i].solid.w = s_gas;
}

// Moroney double-porosity cell request: returns vec3(from_fast, from_slow_to_pore, pore_to_external).
fn request(p: Particle, c: Cell) -> vec3<f32> {
    let dt = max(stats[0].x, 0.0);
    let cell_vol = pow(cfg.origin.w, 3.0);
    let pore_sat = clamp(c.liquid.x / max(cell_vol - c.solid.x, 1e-12), 0.0, 1.0);
    let wg = wet_gate_fn(max(wet(p), pore_sat), cfg.wet_gate.x);
    let t = p.q.z / max(capacity(p), 1e-20);
    let arr = arrhenius_fn(t);
    if wg <= 0.0 || arr <= 0.0 {
        return vec3(0.0);
    }
    let d_um = cfg.wet_gate.y;
    let area_um = select(1.0, DEFAULT_GRIND_UM / d_um, d_um > EPS);
    let diff_um = area_um * area_um;
    let c_sat = clamp(cfg.misc.x, 0.0, 0.99);

    // Step 2: Slow intact-cell interior diffusion -> intragranular pore water (flow-independent, 1/d^2).
    let v_pore = cfg.gravity.w * p.q.x;
    var from_slow = 0.0;
    var c_pore_mid = 0.0;
    if v_pore > EPS {
        let c_pore = p.e.x / v_pore;
        let drv_pore = select(0.0, clamp(1.0 - c_pore / cfg.misc.x, 0.0, 1.0), cfg.misc.x > EPS);
        let k_slow = max(0.0, cfg.rates.y) * cfg.rates.w * diff_um * arr * drv_pore * wg;
        let raw_slow = clamp(p.q.w * one_minus_exp_neg(k_slow * dt), 0.0, max(p.q.w, 0.0));
        let pore_room = max(0.0, c_sat - c_pore) * v_pore;
        from_slow = min(raw_slow, pore_room);
        c_pore_mid = c_pore + from_slow / v_pore;
    }

    if c.liquid.x <= 1e-20 {
        return vec3(0.0, from_slow, 0.0);
    }

    let liq_mass = max(cfg.gravity.w * c.liquid.x + c.liquid.y, 1e-20);
    let concentration = c.liquid.y / liq_mass;
    let u = length(c.momentum.xyz / liq_mass - p.v.xyz);
    let adv = clamp(u / (u + max(cfg.kinetics.w, EPS)), 0.0, 1.0);
    let flow = clamp(DIFFUSION_FLOOR + (1.0 - DIFFUSION_FLOOR) * adv, 0.0, 1.0);
    let shield = select(1.0, gas_contact_fn(c.solid.w), cfg.counts.z != 0u);
    let drv_ext = select(0.0, clamp(1.0 - concentration / cfg.misc.x, 0.0, 1.0), cfg.misc.x > EPS);

    // Step 1: Fast broken-cell wash-off -> external liquid (1/d).
    let k_fast = max(0.0, cfg.rates.y) * cfg.rates.z * area_um * arr * flow * drv_ext * wg * shield;
    let from_fast = clamp(p.q.y * one_minus_exp_neg(k_fast * dt), 0.0, max(p.q.y, 0.0));

    // Step 3: Intragranular pore -> external liquid washout (1/d).
    var pore_to_ext = 0.0;
    if v_pore > EPS {
        let k_exch = max(0.0, cfg.rates.y) * max(0.0, cfg.wet_gate.z) * area_um * flow * wg * shield;
        let frac = one_minus_exp_neg(k_exch * dt);
        let dc = max(0.0, c_pore_mid - max(concentration, 0.0));
        pore_to_ext = clamp(dc * v_pore * frac, 0.0, c_pore_mid * v_pore);
    }

    return vec3(from_fast, from_slow, pore_to_ext);
}

@compute @workgroup_size(64) fn dissolution(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= nc() {
        return;
    }
    var c = cells[i];
    if c.liquid.x <= 1e-20 {
        c.release = vec4(0.0);
        c.transfer = vec4(0.0);
        cells[i] = c;
        return;
    }
    var total = 0.0;
    var heat_sum = 0.0;
    var mom = vec3(0.0);
    var li = atomicLoad(&heads[i]);
    loop {
        if li == NONE {
            break;
        }
        let l = links[li];
        let p = src[l.particle];
        if p.p.w == 1.0 {
            let req = request(p, c) * l.weight;
            // Only external transfers (from_fast + pore_to_ext) compete for external liquid room.
            let amount = req.x + req.z;
            total += amount;
            heat_sum += amount * cfg.thermal.y * p.q.z / max(capacity(p), 1e-20);
            mom += amount * p.v.xyz;
        }
        li = l.next;
    }
    let cs = clamp(cfg.misc.x, 0.0, 0.99);
    let room = max(0.0, cs / (1.0 - cs) * cfg.gravity.w * c.liquid.x - c.liquid.y);
    let scale = min(1.0, room / max(total, 1e-20));
    c.release = vec4(total * scale, heat_sum * scale, 0.0, scale);
    c.transfer = vec4(mom * scale, 0.0);
    cells[i] = c;
}

@compute @workgroup_size(64) fn dissolve(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= cfg.dims.w {
        return;
    }
    var p = src[i];
    if p.p.w > 1.0 {
        dst[i] = p;
        return;
    }
    var lost_fast = 0.0;
    var moved_slow = 0.0;
    var flushed_pore = 0.0;
    var gain = vec2(0.0);
    var mom = vec3(0.0);
    for (var k = 0u; k < 8u; k++) {
        let s = stencil(p.p.xyz, 0u, k);
        if s.idx == NONE || s.w <= 0.0 {
            continue;
        }
        let c = cells[s.idx];
        if p.p.w == 1.0 {
            let req = request(p, c);
            // Internal slow diffusion proceeds even if external water is saturated or absent.
            moved_slow += s.w * req.y;
            if c.liquid.x > 1e-20 {
                lost_fast += s.w * req.x * c.release.w;
                flushed_pore += s.w * req.z * c.release.w;
            }
        } else if c.liquid.x > 1e-20 {
            let share = s.w * p.q.x / c.liquid.x;
            gain += share * c.release.xy;
            mom += share * c.transfer.xyz;
        }
    }
    if p.p.w == 1.0 {
        let ext_out = lost_fast + flushed_pore;
        p.q.z -= ext_out * cfg.thermal.y * p.q.z / max(capacity(p), 1e-20);
        p.q.y = max(0.0, p.q.y - lost_fast);
        p.q.w = max(0.0, p.q.w - moved_slow);
        p.e.x = max(0.0, p.e.x + moved_slow - flushed_pore);
    } else {
        let old = mass(p) * p.v.xyz;
        p.q.y += gain.x;
        p.q.z += gain.y;
        p.v = vec4((old + mom) / max(mass(p), 1e-20), p.v.w);
    }
    dst[i] = p;
}

@compute @workgroup_size(64) fn heat(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= cfg.dims.w {
        return;
    }
    var p = src[i];
    if p.p.w > 1.0 || cfg.thermal.w == 0.0 {
        dst[i] = p;
        return;
    }
    var gain = 0.0;
    let factor = one_minus_exp_neg(max(0.0, cfg.thermal.z) * max(stats[0].x, 0.0));
    for (var k = 0u; k < 8u; k++) {
        let s = stencil(p.p.xyz, 0u, k);
        if s.idx == NONE || s.w <= 0.0 {
            continue;
        }
        let c = cells[s.idx];
        let cw = c.liquid.w;
        let cg = c.solid.z;
        if cw <= 1e-20 || cg <= 1e-20 {
            continue;
        }
        let delta = c.solid.y / cg - c.liquid.z / cw;
        let c_red = cw * cg / (cw + cg);
        let q = c_red * delta * factor;
        gain += select(q * s.w * capacity(p) / cw, -q * s.w * capacity(p) / cg, p.p.w == 1.0);
    }
    p.q.z += gain;
    dst[i] = p;
}

fn suction(i: u32) -> f32 {
    if i == NONE {
        return 0.0;
    }
    let c = cells[i];
    if c.solid.x <= 0.0 {
        return 0.0;
    }
    return -cfg.physics.w * (1.0 - clamp(c.liquid.x / max(pow(cfg.origin.w, 3.0) - c.solid.x, 1e-12), 0.0, 1.0));
}

@compute @workgroup_size(64) fn scatter_faces(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= count_faces() {
        return;
    }
    let a = axis(i);
    let adj = neighbors(i);
    let h = cfg.origin.w;
    let cell_vol = h * h * h;
    let dt = stats[0].x;
    var f: Face;
    var mom = vec2(0.0);
    var li = atomicLoad(&heads[nc() + i]);
    loop {
        if li == NONE {
            break;
        }
        let l = links[li];
        let p = src[l.particle];
        let phase = u32(p.p.w);
        f.mass[phase] += l.weight * mass(p);
        f.volume[phase] += l.weight * volume(p);
        mom[phase] += l.weight * mass(p) * p.v[a];
        li = l.next;
    }
    let raw_vol = f.volume;
    let raw_total = raw_vol.x + raw_vol.y;
    let fill_f = raw_total / cell_vol;
    let t_blend = clamp((fill_f - 0.4) / 0.45, 0.0, 1.0);
    let s_blend = t_blend * t_blend * (3.0 - 2.0 * t_blend);
    let flip_alpha = 1.0 - 0.04 * s_blend;

    let pre_w_vel = mom.x / max(f.mass.x, 1e-20);
    f.extra = vec4(0.0, 0.0, pre_w_vel, flip_alpha);

    let phi = clamp(1.0 - raw_vol.y / cell_vol, 0.02, 0.999);
    var perm = cfg.physics.x * cfg.physics.x * phi * phi * phi / (150.0 * pow(max(1.0 - phi, 1e-4), 2.0));
    if cfg.counts.z != 0u {
        var s_gas_face = 0.0;
        if adj.x != NONE && adj.y != NONE {
            s_gas_face = 0.5 * (cells[adj.x].solid.w + cells[adj.y].solid.w);
        } else if adj.x != NONE {
            s_gas_face = cells[adj.x].solid.w;
        } else if adj.y != NONE {
            s_gas_face = cells[adj.y].solid.w;
        }
        let s_water = clamp(1.0 - s_gas_face, 0.0, 1.0);
        let k_rel = max(s_water * s_water * s_water, K_REL_MIN);
        perm *= k_rel;
    }
    var drag = dt * f.mass.x * cfg.physics.y / max(perm, 1e-9);
    if f.mass.x <= 1e-12 || f.mass.y <= 1e-12 {
        drag = 0.0;
    }

    var pos = vec3<f32>(coord(i - offset(a), fd(a))) + vec3(0.5);
    pos[a] -= 0.5;
    pos = cfg.origin.xyz + h * pos;
    let boundary = adj.x == NONE || adj.y == NONE;
    let drain = cfg.flags.x != 0u && a == 1u && adj.x == NONE;
    let open_w = face_open_fraction(pos, a, 0u, boundary && !drain);
    let open_s = face_open_fraction(pos, a, 1u, boundary);

    // Guard f32 underflow: require mass > 1e-12 and det > 1e-30 before inverting 2x2 Mobility.
    let w = f.mass.x > 1e-12 && open_w > 0.0;
    let s = f.mass.y > 1e-12 && open_s > 0.0 && cfg.flags.y == 0u;
    if w && s {
        let det = f.mass.x * f.mass.y + drag * (f.mass.x + f.mass.y);
        if det > 1e-30 {
            f.mobility = vec2(f.mass.y + drag, drag) / det;
            f.extra.x = (f.mass.x + drag) / det;
        }
    } else if w {
        f.mobility.x = 1.0 / (f.mass.x + drag);
    } else if s {
        f.extra.x = 1.0 / (f.mass.y + drag);
    }

    // Bounded face-volume partition + supersampled cut-cell open fraction (matches CPU core.rs).
    if raw_total > 0.0 {
        let scale = cell_vol / max(raw_total, 0.35 * cell_vol);
        f.volume = vec2(raw_vol.x * scale * open_w, raw_vol.y * scale * open_s);
    } else {
        f.volume = vec2(0.0);
    }

    var force = f.mass * cfg.gravity[a];
    if cfg.physics.w > 0.0 && f.mass.x > 1e-12 && f.mass.y > 1e-12 {
        let solid_gate = min(raw_vol.y / (0.25 * cell_vol), 1.0);
        let cap_vol = min(raw_vol.x, cell_vol) * solid_gate * open_w;
        let cap = -cap_vol / h * (suction(adj.y) - suction(adj.x));
        force += vec2(cap, -cap);
    }
    let rhs = mom + dt * force;
    f.velocity = vec2(dot(f.mobility, rhs), f.mobility.y * rhs.x + f.extra.x * rhs.y);
    let response = vec2(dot(f.mobility, f.volume), f.mobility.y * f.volume.x + f.extra.x * f.volume.y);
    f.extra.y = dt / (h * h) * dot(f.volume, response);
    faces[i] = f;
}

@compute @workgroup_size(64) fn assemble(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= nc() {
        return;
    }
    var div = 0.0;
    var diagonal = 0.0;
    for (var k = 0u; k < 6u; k++) {
        let f = faces[cellface(i, k)];
        div += select(-1.0, 1.0, k % 2u == 1u) * dot(f.volume, f.velocity) / cfg.origin.w;
        diagonal += f.extra.y;
    }
    let rhs = (cells[i].liquid.x + cells[i].solid.x - pow(cfg.origin.w, 3.0)) / max(stats[0].x, 1e-20) - div;
    cells[i].equation = vec4(rhs, diagonal, 0.0, 0.0);
    // Zero dry/degenerate cells so warm-started pressure never lingers in air.
    if cells[i].liquid.x <= 1e-15 || diagonal <= 1e-20 {
        persist[i].x = 0.0;
    }
}

fn solve(i: u32, color: u32) {
    if i >= nc() {
        return;
    }
    let c = coord(i, cfg.dims.xyz);
    if (c.x + c.y + c.z) % 2u != color {
        return;
    }
    if cells[i].liquid.x <= 1e-15 || cells[i].equation.y <= 1e-20 {
        return;
    }
    var b = cells[i].equation.x;
    for (var k = 0u; k < 6u; k++) {
        let fi = cellface(i, k);
        let adj = neighbors(fi);
        let other = select(adj.x, adj.y, adj.x == i);
        if other != NONE {
            b += faces[fi].extra.y * persist[other].x;
        }
    }
    let p_old = persist[i].x;
    let p_gs = b / cells[i].equation.y;
    persist[i].x = max(0.0, p_old + PSOR_OMEGA * (p_gs - p_old));
}

@compute @workgroup_size(64) fn red(@builtin(global_invocation_id) id: vec3<u32>) {
    solve(id.x, 0u);
}

@compute @workgroup_size(64) fn black(@builtin(global_invocation_id) id: vec3<u32>) {
    solve(id.x, 1u);
}

@compute @workgroup_size(64) fn project(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= count_faces() {
        return;
    }
    let adj = neighbors(i);
    var l = 0.0;
    var r = 0.0;
    if adj.x != NONE {
        l = persist[adj.x].x;
    }
    if adj.y != NONE {
        r = persist[adj.y].x;
    }
    var f = faces[i];
    let response = vec2(dot(f.mobility, f.volume), f.mobility.y * f.volume.x + f.extra.x * f.volume.y);
    f.velocity -= stats[0].x / cfg.origin.w * (r - l) * response;
    faces[i] = f;
}

@compute @workgroup_size(64) fn move_particles(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= cfg.dims.w {
        return;
    }
    var p = src[i];
    if p.p.w > 1.0 {
        dst[i] = p;
        return;
    }
    // Save pre-advection position in e.yzw for XPBD positional static friction.
    p.e = vec4(p.e.x, p.p.xyz);
    var vel = vec3(0.0);
    let is_water = p.p.w == 0.0;
    let phase = u32(p.p.w);
    for (var a = 0u; a < 3u; a++) {
        let v_old = p.v[a];
        var va = 0.0;
        for (var k = 0u; k < 8u; k++) {
            let s = stencil(p.p.xyz, a + 1u, k);
            if s.idx != NONE && s.w > 0.0 {
                let face = faces[s.idx - nc()];
                if is_water {
                    va += s.w * (face.velocity.x + face.extra.w * (v_old - face.extra.z));
                } else {
                    va += s.w * face.velocity.y;
                }
            }
        }
        vel[a] = va;
    }
    p.v = vec4(vel, p.v.w);
    if is_water || cfg.flags.y == 0u {
        p.p = vec4(p.p.xyz + stats[0].x * vel, p.p.w);
        if is_water {
            p = collide(p);
        }
    }
    dst[i] = p;
}

// O(N_grains) spatial-grid granular contacts with positional static Coulomb friction,
// wet cohesion, pairwise rolling resistance, and neighbor-count-aware position damping.
@compute @workgroup_size(64) fn contacts(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= cfg.counts.x {
        return;
    }
    var p = src[i];
    if p.p.w != 1.0 || cfg.flags.y != 0u {
        dst[i] = p;
        return;
    }
    let dt_safe = max(stats[0].x, 1e-6);
    let radius = pow(max(3.0 * volume(p) / 12.5663706, 0.0), 1.0 / 3.0);
    let sat_i = wet(p);
    let has_coh = cfg.granular.x > 0.0 || cfg.granular.y > 0.0;
    let coh_range = select(1.0, COHESION_RANGE, has_coh);
    let max_r = 0.5 * cfg.physics.x * pow(1.0 + max(cfg.physics.z, 0.0), 1.0 / 3.0);
    let reach = 2.0 * max_r * coh_range;
    let span = min(max(1, i32(ceil(reach / max(cfg.origin.w, 1e-6)))), 2);
    let rolling_loss = max(0.0, 1.0 - clamp(cfg.granular.w, 0.0, 1.0));
    let mi = mass(p);

    let c0 = vec3<i32>(clamp(
        floor((p.p.xyz - cfg.origin.xyz) / cfg.origin.w),
        vec3(0.0),
        vec3<f32>(cfg.dims.xyz) - vec3(1.0),
    ));
    let d_i32 = vec3<i32>(cfg.dims.xyz);

    var dp = vec3(0.0);
    var dv = vec3(0.0);
    var contact_count = 0u;

    for (var dz = -span; dz <= span; dz++) {
        let cz = c0.z + dz;
        if cz < 0 || cz >= d_i32.z {
            continue;
        }
        for (var dy = -span; dy <= span; dy++) {
            let cy = c0.y + dy;
            if cy < 0 || cy >= d_i32.y {
                continue;
            }
            for (var dx = -span; dx <= span; dx++) {
                let cx = c0.x + dx;
                if cx < 0 || cx >= d_i32.x {
                    continue;
                }
                let ci = index(vec3<u32>(u32(cx), u32(cy), u32(cz)), cfg.dims.xyz);
                var li = atomicLoad(&heads[ci]);
                loop {
                    if li == NONE {
                        break;
                    }
                    let l = links[li];
                    let j = l.particle;
                    li = l.next;
                    if j == i {
                        continue;
                    }
                    let q = src[j];
                    if q.p.w != 1.0 {
                        continue;
                    }
                    let delta = q.p.xyz - p.p.xyz;
                    let dist = length(delta);
                    let r_sum = radius + pow(max(3.0 * volume(q) / 12.5663706, 0.0), 1.0 / 3.0);
                    let overlap = r_sum - dist;
                    let coh = cfg.granular.x + cohesion_for_sat(0.5 * (sat_i + wet(q)));
                    if overlap <= 0.0 && !(coh > 0.0 && dist < coh_range * r_sum) {
                        continue;
                    }
                    var n = unit(delta);
                    if dist < 1e-8 {
                        n = vec3(select(-1.0, 1.0, j > i), 0.0, 0.0);
                    }
                    let mj = mass(q);
                    let m_eff = 1.0 / (1.0 / mi + 1.0 / mj);
                    if overlap > 0.0 {
                        contact_count += 1u;
                        let dp_n = n * overlap;
                        let dx_rel = (q.p.xyz - q.e.yzw) - (p.p.xyz - p.e.yzw);
                        let dx_t = dx_rel - dot(dx_rel, n) * n;
                        let dx_t_len = length(dx_t);
                        let max_static = cfg.misc.y * overlap + coh * dt_safe * dt_safe;
                        var dp_t = vec3(0.0);
                        if dx_t_len > 1e-12 {
                            dp_t = -dx_t * min(1.0, max_static / dx_t_len);
                        }
                        dp -= (dp_n + dp_t) * (m_eff / mi);

                        let rel = q.v.xyz - p.v.xyz;
                        let normal_vel = max(0.0, -dot(rel, n)) * m_eff;
                        let normal_pos = overlap * m_eff / dt_safe;
                        let normal_fric = normal_vel + normal_pos + coh * m_eff * dt_safe;
                        let tangent = rel - dot(rel, n) * n;
                        let t_len = length(tangent);
                        let friction = min(
                            t_len * m_eff,
                            cfg.misc.y * normal_fric + rolling_loss * t_len * m_eff,
                        );
                        let impulse = normal_vel * n - unit(tangent) * friction;
                        dv -= impulse / mi;
                    } else if coh > 0.0 {
                        let gap = dist - r_sum;
                        let max_gap = max((coh_range - 1.0) * r_sum, 1e-12);
                        let bridge = clamp(1.0 - gap / max_gap, 0.0, 1.0);
                        let j_coh = min(coh * bridge * m_eff * dt_safe, 0.25 * gap * m_eff / dt_safe);
                        dv += n * (j_coh / mi);
                    }
                }
            }
        }
    }

    // Neighbor-count-aware position relaxation prevents 3D oscillation at 6-12 contacts
    // while preserving fast convergence (spectral radius <= 0.75 for equal-mass spheres);
    // symmetric velocity relaxation (0.25) preserves exact Newton's 3rd law momentum balance.
    let omega_p = min(1.0, 1.5 / max(f32(contact_count), 1.0));
    p.p = vec4(p.p.xyz + omega_p * dp, p.p.w);
    p.v = vec4(p.v.xyz + 0.25 * dv, p.v.w);
    dst[i] = collide(p);
}

fn random(x: u32) -> f32 {
    var v = x;
    v = (v ^ (v >> 16u)) * 0x7feb352du;
    v = (v ^ (v >> 15u)) * 0x846ca68bu;
    return f32(v ^ (v >> 16u)) / 4294967296.0;
}

@compute @workgroup_size(1) fn begin_frame() {
    stats[0].z += cfg.control.x;
    stats[5].w += cfg.inlet.w;
    // Pending inlet is split into water awaiting simulation time (6.y) and
    // water already due in the nozzle reservoir (6.z).
    stats[6].y += cfg.inlet.w;
}

// Parallel 256-thread workgroup scratch (total < 12 KB, well within WebGPU 16 KB baseline).
var<workgroup> sh_f32: array<f32, 256>;
var<workgroup> sh_flag: array<u32, 256>;
var<workgroup> sh_rank: array<u32, 256>;
var<workgroup> sh_vec4_a: array<vec4<f32>, 256>;
var<workgroup> sh_vec4_b: array<vec4<f32>, 256>;
var<workgroup> sh_emit_wanted: u32;
var<workgroup> sh_emit_base_seq: u32;
var<workgroup> sh_emit_done: u32;
var<workgroup> sh_inlet_ok: u32;
var<workgroup> sh_occ: array<atomic<u32>, 16>;
var<workgroup> sh_flux: array<f32, 16>;
var<workgroup> sh_lo: vec3<f32>;
var<workgroup> sh_hi: vec3<f32>;

@compute @workgroup_size(256) fn timestep(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var local_speed = select(0.0, length(cfg.jet.xyz), tid == 0u);
    for (var i = tid; i < cfg.dims.w; i += 256u) {
        if src[i].p.w <= 1.0 {
            local_speed = max(local_speed, length(src[i].v.xyz));
        }
    }
    sh_f32[tid] = local_speed;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if tid < s {
            sh_f32[tid] = max(sh_f32[tid], sh_f32[tid + s]);
        }
        workgroupBarrier();
    }

    if tid == 0u {
        let speed = sh_f32[0];
        let distance = cfg.control.w * min(cfg.origin.w, cfg.physics.x);
        let g = length(cfg.gravity.xyz);
        let safe = 2.0 * distance / max(speed + sqrt(speed * speed + 2.0 * g * distance), 1e-12);
        let dt = min(stats[0].z, min(cfg.misc.w, safe));
        let due = stats[6].y * min(1.0, dt / max(stats[0].z, 1e-20));
        stats[6].y = max(0.0, stats[6].y - due);
        stats[0].x = dt;
        stats[0].y += dt;
        stats[0].z = max(0.0, stats[0].z - dt);

        let inlet_ok = all(cfg.inlet.xyz >= cfg.origin.xyz)
            && all(cfg.inlet.xyz < cfg.high.xyz)
            && sdf(cfg.inlet.xyz, 0u).signed >= 0.0;
        if inlet_ok {
            stats[6].z += due;
            let nominal = max(cfg.control.y, 1e-12);
            sh_emit_wanted = u32(floor(stats[6].z / nominal));
            sh_inlet_ok = 1u;
        } else {
            // Discard out-of-bounds/blocked nozzle volume instead of hoarding a pressure bomb.
            stats[5].w = max(0.0, stats[5].w - due);
            sh_emit_wanted = 0u;
            sh_inlet_ok = 0u;
        }
        sh_emit_base_seq = u32(stats[0].w);
        sh_emit_done = 0u;
    }
    workgroupBarrier();

    var drained_acc = vec3(0.0);
    let nominal = max(cfg.control.y, 1e-12);
    // Loop bounds come from uniform `cfg`, keeping every workgroupBarrier() in uniform control flow.
    for (var base = cfg.counts.x; base < cfg.dims.w; base += 256u) {
        let do_emit = sh_emit_wanted > 0u && sh_inlet_ok != 0u && sh_emit_done < sh_emit_wanted;
        let idx = base + tid;
        var is_free = 0u;
        if do_emit && idx < cfg.dims.w {
            let old = src[idx];
            if old.p.w == 3.0 || (old.p.w == 0.0 && old.q.x + old.q.y < 1e-20) || old.p.w == 2.0 {
                is_free = 1u;
            }
        }
        sh_flag[tid] = is_free;
        workgroupBarrier();

        // Deterministic exclusive prefix sum over the 256-slot chunk.
        if tid == 0u && do_emit {
            var acc = 0u;
            for (var k = 0u; k < 256u; k++) {
                sh_rank[k] = acc;
                acc += sh_flag[k];
            }
        }
        workgroupBarrier();

        if do_emit {
            let already = sh_emit_done;
            let my_slot = already + sh_rank[tid];
            if is_free == 1u && my_slot < sh_emit_wanted {
                let old = src[idx];
                if old.p.w == 2.0 {
                    drained_acc += vec3(old.q.x, old.q.y, old.q.z);
                }
                let seq = sh_emit_base_seq + my_slot + cfg.flags.w;
                let r = cfg.jet.w * sqrt(random(seq * 2u));
                let angle = 6.2831853 * random(seq * 2u + 1u);
                var pos = cfg.inlet.xyz + vec3(r * cos(angle), 0.0, r * sin(angle));
                if any(pos < cfg.origin.xyz) || any(pos >= cfg.high.xyz) || sdf(pos, 0u).signed < 0.0 {
                    pos = cfg.inlet.xyz;
                }
                var p: Particle;
                p.p = vec4(pos, 0.0);
                p.v = vec4(cfg.jet.xyz, 0.0);
                p.q = vec4(nominal, 0.0, nominal * cfg.gravity.w * cfg.thermal.x * cfg.control.z, 0.0);
                p.e = vec4(0.0, pos);
                src[idx] = p;
            }
        }
        workgroupBarrier();
        if tid == 0u && do_emit {
            let chunk_free = sh_rank[255] + sh_flag[255];
            sh_emit_done = min(sh_emit_wanted, sh_emit_done + chunk_free);
        }
        workgroupBarrier();
    }

    sh_vec4_a[tid] = vec4(drained_acc, 0.0);
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if tid < s {
            sh_vec4_a[tid] += sh_vec4_a[tid + s];
        }
        workgroupBarrier();
    }
    if tid == 0u {
        let emitted_count = sh_emit_done;
        let emitted_vol = f32(emitted_count) * nominal;
        stats[4] += vec4(sh_vec4_a[0].xyz, 0.0);
        stats[0].w += f32(emitted_count);
        stats[5].z += emitted_vol;
        stats[5].w = max(0.0, stats[5].w - emitted_vol);
        stats[6].z = max(0.0, stats[6].z - emitted_vol);
    }
}

@compute @workgroup_size(64) fn export_particles(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= cfg.dims.w {
        return;
    }
    let p = src[i];
    positions[i] = vec4(p.p.xyz, select(p.q.x, p.q.x / max(cfg.control.y, 1e-20), p.p.w == 0.0));
    if p.p.w > 1.0 || (p.p.w == 0.0 && p.q.x + p.q.y < 1e-20) {
        // Park at y = -1e9 so particles.wgsl early-culls dormant/drained slots.
        positions[i] = vec4(0.0, -1e9, 0.0, 0.0);
    }
    velocities[i] = vec4(p.v.xyz, 0.0);
    phases[i] = select(0u, 1u, p.p.w == 1.0);
    moisture[i] = select(0.0, wet(p), p.p.w == 1.0);
    chemistry[i] = select(
        vec4(p.q.y / max(mass(p), 1e-20), p.q.z / max(capacity(p), 1e-20), 0.0, 0.0),
        vec4(p.q.y, p.q.w, p.q.z / max(capacity(p), 1e-20), 0.0),
        p.p.w == 1.0,
    );
}

// Parallel 256-thread diagnostics reduction over all particles and all grid cells.
@compute @workgroup_size(256) fn reduce(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var water = vec4(0.0);
    var solute = vec4(0.0);
    var mom_e = vec4(0.0);
    var cup_ws = vec2(0.0);

    for (var i = tid; i < cfg.dims.w; i += 256u) {
        let p = src[i];
        if p.p.w == 3.0 {
            continue;
        }
        mom_e += vec4(mass(p) * p.v.xyz, p.q.z);
        if p.p.w <= 1.0 {
            water.w += 1.0;
        }
        if p.p.w == 0.0 {
            water.x += p.q.x;
            solute.x += p.q.y;
            for (var j = 0u; j < cfg.flags.z; j++) {
                let solid = solids[j];
                if solid.a.z > 0.0 && p.p.y >= solid.b.x && p.p.y <= solid.b.y && cavity(solid, p.p.xyz).w >= 0.0 {
                    cup_ws += vec2(p.q.x, p.q.y);
                    break;
                }
            }
        } else if p.p.w == 1.0 {
            water.y += p.q.x;
            solute.y += p.e.x;
            solute.z += p.q.y + p.q.w;
        } else {
            water.z += p.q.x;
            solute.w += p.q.y;
        }
    }
    sh_vec4_a[tid] = water;
    sh_vec4_b[tid] = solute;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if tid < s {
            sh_vec4_a[tid] += sh_vec4_a[tid + s];
            sh_vec4_b[tid] += sh_vec4_b[tid + s];
        }
        workgroupBarrier();
    }
    var w_tot = vec4(0.0);
    var s_tot = vec4(0.0);
    if tid == 0u {
        w_tot = sh_vec4_a[0];
        s_tot = sh_vec4_b[0];
    }
    workgroupBarrier();

    sh_vec4_a[tid] = mom_e;
    sh_vec4_b[tid] = vec4(cup_ws, 0.0, 0.0);
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if tid < s {
            sh_vec4_a[tid] += sh_vec4_a[tid + s];
            sh_vec4_b[tid] += sh_vec4_b[tid + s];
        }
        workgroupBarrier();
    }
    var me_tot = vec4(0.0);
    var cup_tot = vec2(0.0);
    if tid == 0u {
        me_tot = sh_vec4_a[0];
        cup_tot = sh_vec4_b[0].xy;
    }
    workgroupBarrier();

    // Parallel grid pressure-residual reduction.
    var local_res = 0.0;
    let total_cells = nc();
    let inv_cell_vol = 1.0 / pow(cfg.origin.w, 3.0);
    let dt = stats[0].x;
    for (var i = tid; i < total_cells; i += 256u) {
        if cells[i].liquid.x <= 1e-15 {
            continue;
        }
        var r = cells[i].equation.x - cells[i].equation.y * persist[i].x;
        for (var k = 0u; k < 6u; k++) {
            let fi = cellface(i, k);
            let adj = neighbors(fi);
            let other = select(adj.x, adj.y, adj.x == i);
            if other != NONE {
                r += faces[fi].extra.y * persist[other].x;
            }
        }
        let viol = select(max(r, 0.0), abs(r), persist[i].x > 0.0);
        local_res = max(local_res, viol * dt * inv_cell_vol);
    }
    sh_f32[tid] = local_res;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if tid < s {
            sh_f32[tid] = max(sh_f32[tid], sh_f32[tid + s]);
        }
        workgroupBarrier();
    }
    var max_res = 0.0;
    if tid == 0u {
        max_res = sh_f32[0];
    }
    workgroupBarrier();

    // Parallel grain AABB reduction for flow evenness.
    var lo = vec3(1e20);
    var hi = vec3(-1e20);
    for (var i = tid; i < cfg.counts.x; i += 256u) {
        let gp = src[i].p.xyz;
        lo = min(lo, gp);
        hi = max(hi, gp);
    }
    sh_vec4_a[tid] = vec4(lo, 0.0);
    sh_vec4_b[tid] = vec4(hi, 0.0);
    if tid < 16u {
        atomicStore(&sh_occ[tid], 0u);
        sh_flux[tid] = 0.0;
    }
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if tid < s {
            sh_vec4_a[tid] = min(sh_vec4_a[tid], sh_vec4_a[tid + s]);
            sh_vec4_b[tid] = max(sh_vec4_b[tid], sh_vec4_b[tid + s]);
        }
        workgroupBarrier();
    }
    if tid == 0u {
        sh_lo = sh_vec4_a[0].xyz;
        sh_hi = sh_vec4_b[0].xyz;
    }
    workgroupBarrier();

    // Parallel 16-bin occupancy & downward flux (excluding out-of-footprint water).
    let glo = sh_lo;
    let ghi = sh_hi;
    var local_flux: array<f32, 16>;
    if cfg.counts.x > 0u {
        for (var i = tid; i < cfg.dims.w; i += 256u) {
            let p = src[i];
            if p.p.w > 1.0 {
                continue;
            }
            if p.p.w == 1.0 {
                let xz = vec2<u32>(clamp(
                    (p.p.xz - glo.xz) / max(ghi.xz - glo.xz, vec2(1e-12)) * 4.0,
                    vec2(0.0),
                    vec2(3.0),
                ));
                atomicOr(&sh_occ[xz.x + 4u * xz.y], 1u);
            } else if p.p.y >= glo.y - cfg.origin.w
                && p.p.y <= ghi.y + cfg.origin.w
                && p.p.x >= glo.x
                && p.p.x <= ghi.x
                && p.p.z >= glo.z
                && p.p.z <= ghi.z
            {
                let xz = vec2<u32>(clamp(
                    (p.p.xz - glo.xz) / max(ghi.xz - glo.xz, vec2(1e-12)) * 4.0,
                    vec2(0.0),
                    vec2(3.0),
                ));
                local_flux[xz.x + 4u * xz.y] += p.q.x * max(0.0, -p.v.y);
            }
        }
    }
    for (var b = 0u; b < 16u; b++) {
        sh_f32[tid] = local_flux[b];
        workgroupBarrier();
        for (var s = 128u; s > 0u; s >>= 1u) {
            if tid < s {
                sh_f32[tid] += sh_f32[tid + s];
            }
            workgroupBarrier();
        }
        if tid == 0u {
            sh_flux[b] = sh_f32[0];
        }
        workgroupBarrier();
    }

    if tid == 0u {
        w_tot.z += stats[4].x;
        s_tot.w += stats[4].y;
        stats[1] = w_tot;
        stats[2] = s_tot;
        stats[3] = vec4(me_tot.xyz, me_tot.w + stats[4].z);
        stats[5].x = max_res;
        stats[7] = vec4(cup_tot.x, cup_tot.y, 0.0, 0.0);

        // Drawdown breakthrough: ignore water pre-seeded directly inside the cup.
        let init_cup = cfg.high.w;
        let newly_in_cup = max(0.0, cup_tot.x - init_cup);
        let non_cup_total = max(0.0, w_tot.x + w_tot.z - init_cup);
        if stats[6].x == 0.0 && stats[0].y > 0.0 && newly_in_cup + w_tot.z > 0.02 * max(non_cup_total, 1e-20) {
            stats[6].x = stats[0].y;
        }

        var sum = 0.0;
        var n_occ = 0.0;
        for (var b = 0u; b < 16u; b++) {
            if atomicLoad(&sh_occ[b]) != 0u {
                sum += sh_flux[b];
                n_occ += 1.0;
            }
        }
        let mean = sum / max(n_occ, 1.0);
        var variance = 0.0;
        for (var b = 0u; b < 16u; b++) {
            if atomicLoad(&sh_occ[b]) != 0u {
                variance += pow(sh_flux[b] - mean, 2.0);
            }
        }
        stats[5].y = 1.0;
        if mean > 1e-12 {
            stats[5].y = 1.0 / (1.0 + sqrt(variance / max(n_occ, 1.0)) / mean);
        }
    }
}
