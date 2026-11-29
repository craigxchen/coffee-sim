// U6 two-field coupling, rigid skeleton (plan 2026-06-09-001 U6 / KTD-3 / KTD-4 / KTD-8):
// thin solid-mass P2G + the Laibe-Price exponential drag fold against the kinematically
// frozen solid field (v_s = 0). Gates: tests/twofield_coupling.rs.
//
// ================================ φ FIELDS (KTD-8) ============================================
// φ_s per node = (Σ_grains V_g·w) / h³ from the quadratic-B-spline scatter of the grain
// sphere volume V_g = π/6·d³ (params.coupling.z), clamped at PHI_S_MAX = 0.95 (mirrors the
// xpbd packing clamp: φ_f never below 0.05, so the mixture operator stays nonsingular).
// φ_f = 1 − φ_s. The field is local and kernel-smoothed — a configured global porosity
// scalar is the rejected anti-pattern.
//
// ================================ DRAG FOLD (KTD-3, exact form) ===============================
// The drag rate β(φ) comes from Kozeny-Carman (mirrors models::permeability — same clamps,
// same 150 coefficient, β = drag_scale/k), blended toward a Wen-Yu-style dilute rate below
// φ_s ≈ 0.2 with the Huilin-Gidaspow smooth arctan transition (constants below). The fold is
// the FORCED exponential integrator for dv/dt = −β·(v − v_s) + g with v_s ≡ 0:
//     v⁺ = v·e^{−βΔt} + g·srcf,        srcf = (1 − e^{−βΔt})/β   (→ Δt as β → 0),
// exact for frozen-coefficient linear drag at ANY stiffness — including its forcing. The
// plain "fold the gravity kick" form v⁺ = (v + gΔt)·e is NOT exact for the forced system:
// at equilibrium it eats (1 − e) of the hydrostatic load into spurious drag reaction, the
// pore-pressure slope collapses to ρg·(1−e)/(βΔt), and the pre-registered buoyancy/undrained
// gates fail at stiff β (measured: the recorded buoyant reaction flips SIGN at β·Δt ≈ 1.9).
//
// The same integrator weight must therefore apply to the pressure force the projection adds
// AFTER this pass: the per-node mobility used by the projection family is scaled by
//     ς = srcf/Δt ∈ (0, 1]   (react.w, folded into M̃⁻¹ by node_setup),
// so the water's velocity correction is Δv = −(Δt_eff/ρ_w)·∇p with Δt_eff = ς·Δt — the
// KTD-4 form with the exponential-integrator step length; φ NEVER scales the correction.
// Steady percolation then satisfies v·(1−e) = srcf·(g − ∇p/ρ) ⇒ v = (g − ∇p/ρ)/β: the
// discrete steady state IS the continuous Darcy balance, at any β·Δt. This is the per-node
// partial-elimination structure production Euler-Euler codes use for stiff interphase drag
// (Fluent PC-SIMPLE / PEA; MFiX-Exa).
//
// REACTION LEDGER: the frozen skeleton has no dynamics, so every impulse it absorbs is
// recorded (never discarded): this pass records the pair-update impulse m·(v_naive − v⁺)
// (v_naive = v + gΔt, the no-drag path); `project` adds the pressure share (the direct
// −φ_s·∇p force on the solid volume plus the (1−ς) fraction of the water-column pressure
// force transmitted through the drag during the fold). At hydrostatic equilibrium the three
// terms net to exactly the displaced-volume weight — the buoyancy gate.
//
// EXACT-ZERO PASSTHROUGH (free-water regression gate): every coupling kernel gates on the
// solid-mass census (decoded grid_sfp = 0), not on β → 0 — zero-solid nodes take the
// byte-identical pre-U6 arithmetic path (no exp(0) rounding in the loop).
//
// This pass also owns the grid forces + grid-node boundary conditions (moved verbatim from
// U2's grid_update, which now only decodes): the fold must integrate the gravity source
// itself, and the BCs must come after all velocity updates. Pipeline order (the U6 HTD):
//   grid_clear → p2g_water → p2g_solid → grid_update(decode) → drag_fold(forces+drag+BC)
//   → node_setup → … pressure … → project → g2p_water.
//
// OPEN BASE (params.coupling.w, dev/test hook for the U6 drained-flux gates; U9 replaces it
// with the phase-selective filter boundary): the y-min face stops being a wall for the water
// field — face nodes keep v_y, below-floor pad nodes stay live, node_setup leaves the y axis
// unconstrained there, escaped particles fall ballistically and stop scattering (p2g/g2p
// guards). The pad-cell row below the floor is geometry-masked (f = 0), so the pressure
// family sees the implicit p = 0 outflow Dirichlet — head-driven Darcy outflow, no penalty.

// --- drag-law constants (KTD-3; CPU twin: twofield::blended_drag_rate) ------------------------
// Mirrors models::permeability::DARCY_VISCOUS_COEFF.
const KC_VISCOUS_COEFF: f32 = 150.0;
// Wen-Yu Stokes-limit coefficient (18 = the classic Stokes per-particle drag aggregated to a
// volumetric rate; the φ_f^−1.65 voidage correction is omitted — the gates exercise the
// packed regime φ_s > 0.35 and the exact-zero free-water limit, and the Huilin blend smooths
// the ≤2.3× mismatch at the 0.2 switch).
const WEN_YU_COEFF: f32 = 18.0;
// Gidaspow switch + Huilin-Gidaspow arctan slope (262.5 = 150·1.75, the literature constant).
const PHI_S_BLEND: f32 = 0.2;
const HUILIN_SLOPE: f32 = 262.5;
const PI_F32: f32 = 3.14159265;
// φ_s clamp = 1 − the φ_f floor 0.05 (mirrors the xpbd porosity_drag_factor clamp).
const PHI_S_MAX: f32 = 0.95;

// Mirrors models::permeability::kozeny_carman (same clamps).
fn kozeny_carman(d: f32, phi: f32) -> f32 {
    let p = clamp(phi, 1.0e-4, 0.999);
    let solid = max(1.0 - p, 1.0e-4);
    return d * d * p * p * p / (KC_VISCOUS_COEFF * solid * solid);
}

// Blended drag rate β(φ) in 1/s (mirrors models::permeability::drag_rate for the packed arm;
// CPU twin twofield::blended_drag_rate is pinned against this by the pair-momentum gate).
fn drag_rate_blended(phi_s: f32, phi_f: f32) -> f32 {
    let d = params.coupling.x;
    let scale = params.coupling.y;
    let packed = scale / max(kozeny_carman(d, phi_f), 1.0e-9);
    let dilute = scale * WEN_YU_COEFF * phi_s / max(d * d, 1.0e-8);
    let psi = atan(HUILIN_SLOPE * (phi_s - PHI_S_BLEND)) / PI_F32 + 0.5;
    return psi * packed + (1.0 - psi) * dilute;
}

// Decoded solid volume at a node (the φ_s carrier).
fn solid_volume_at(n: u32) -> f32 {
    return fp_decode(atomicLoad(&grid_sfp[n]));
}

// Wall-truncated control volume of a node: how many of its 8 adjacent cell slots are inside
// the box and outside the SDF solids for phase `ph` (PHASE_WATER or PHASE_SOLID).
fn node_vis(xp: vec3<f32>, ph: u32) -> f32 {
    var vis = 0.0;
    let h = params.grid_origin.w;
    for (var oz = 0; oz < 2; oz = oz + 1) {
        for (var oy = 0; oy < 2; oy = oy + 1) {
            for (var ox = 0; ox < 2; ox = ox + 1) {
                let cs = corner_sign(vec3<i32>(ox, oy, oz));
                let cc = xp + cs * (0.5 * h);
                var ok = all(cc >= params.box_min.xyz) && all(cc <= params.box_max.xyz);
                if (ok && params.num_solids > 0u) {
                    ok = solid_union(cc, ph).dist >= 0.0;
                }
                if (ok) {
                    vis = vis + 1.0;
                }
            }
        }
    }
    return vis;
}

// φ_f at a node: the B-spline-scattered solid volume over the VISIBLE control volume
// (vis/8·h³). Zero-solid nodes skip everything (exact-zero passthrough: φ_f = 1.0 bitwise).
fn node_phi_f_for_phase(n: u32, xp: vec3<f32>, ph: u32) -> f32 {
    let sv = solid_volume_at(n);
    if (sv <= 0.0) {
        return 1.0;
    }
    let h = params.grid_origin.w;
    let vis = max(node_vis(xp, ph), 1.0);
    return 1.0 - min(sv / (h * h * h * vis / 8.0), PHI_S_MAX);
}

fn node_phi_f(n: u32, xp: vec3<f32>) -> f32 {
    return node_phi_f_for_phase(n, xp, PHASE_WATER);
}

// =================================== p2g_solid =================================================
// Thin solid-mass P2G: scatter each (frozen) grain's sphere volume with the same quadratic
// B-spline weights as the water field, into the single-lane fixed-point solid field. No
// momentum lanes — the skeleton is kinematically frozen in U6 (v_s ≡ 0); the full solid
// field with stress arrives in U5/U7. Budget: one extra binding pair (grid_sfp) instead of
// four more atomic lanes in grid_fp — documented against the KTD-7 vec4-packing rule because
// mass-only needs one lane, not four.
@compute @workgroup_size(256)
fn p2g_solid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.solid_count) {
        return;
    }
    // Solid range sits AFTER the (pool-padded) water range — KTD-1 layout.
    let p = params.particle_count - params.solid_count + i;
    let h = params.grid_origin.w;
    let x = pos[p].xyz;
    let xl = (x - params.grid_origin.xyz) / h;
    var base = vec3<i32>(floor(xl - vec3<f32>(0.5)));
    base = clamp(base, vec3<i32>(0), vec3<i32>(params.grid_dims.xyz) - vec3<i32>(3));
    let fx = xl - vec3<f32>(base);
    var w = bspline_w(fx);
    // U9 swelling (KTD-8): effective external grain volume is V_dry + swelling_fraction * V_abs
    // (models::wetting::effective_volume_swelled; params.box_max.w = Materials::swelling_fraction).
    // With absorption off V_abs ≡ 0 and this is bit-identical to params.coupling.z.
    let vg = params.coupling.z + params.box_max.w * max(pos[p].w, 0.0);
    for (var k = 0; k < 3; k = k + 1) {
        for (var j = 0; j < 3; j = j + 1) {
            for (var i2 = 0; i2 < 3; i2 = i2 + 1) {
                let wijk = w[i2].x * w[j].y * w[k].z;
                let node = base + vec3<i32>(i2, j, k);
                atomicAdd(&grid_sfp[node_index(node)], fp_encode(vg * wijk));
            }
        }
    }
}

// =================================== drag_fold =================================================
// Grid forces + the exponential drag fold + the grid-node boundary conditions (header).
// Dispatched via 4×4×4 active-node-tile indirect workgroups (`active_tiles`, @workgroup_size(64)).
@compute @workgroup_size(256)
fn drag_fold(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let c = active_node_coords(wg.x, lid.x);
    if (any(c >= params.grid_dims.xyz)) {
        return;
    }
    let n = node_index(vec3<i32>(c));
    let gv = grid_vel[n];
    let mass = gv.w;
    if (mass <= params.extra.z) {
        // Empty node (v already 0 from grid_update's mass gate): plain-Δt family, no impulse.
        react[n] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }
    let v0 = gv.xyz;
    var v = v0;
    let g_ext = params.gravity.xyz;
    var g = g_ext;
    let xp = params.grid_origin.xyz + vec3<f32>(f32(c.x), f32(c.y), f32(c.z)) * params.grid_origin.w;
    let sv = solid_volume_at(n);
    // U9 wetting-front capillary suction (3D symmetric Richards matric-potential gradient):
    // a_cap = −a_suction · ∇S_w over the porous bed, where S_w = clamp(m / (φ_f·ρ_rest·h³), 0, 1)
    // is the local pore saturation. Open-air boundaries outside the bed (sv_nb == 0, mass_nb == 0)
    // mirror s_self (Neumann — capillary pores never suck water into open air or across the
    // domain bottom). Vanishes identically in a uniformly saturated bed. Because capillary force
    // is an internal water-solid interaction, the equal-and-opposite reaction is captured in
    // `imp = mass * (v0 + g_ext * dt - v)`.
    let a_suction = params.wet1.x;
    if (a_suction > 0.0 && mass > params.extra.z) {
        let h = params.grid_origin.w;
        let h3 = h * h * h;
        let rho_rest = params.extra.x;
        let phi_self = node_phi_f(n, xp);
        let s_self = clamp(mass / max(phi_self * rho_rest * h3, 1.0e-6), 0.0, 1.0);
        let nd = vec3<i32>(params.grid_dims.xyz);
        let ci = vec3<i32>(c);

        // Capillary suction acts across any face touching porous bed material (sv > 0 or sv_nb > 0),
        // pulling water from wetter pores/pond-interface into drier pores. Faces strictly in open
        // air (sv == 0 && sv_nb == 0) or at the domain bottom mirror s_self (Neumann = 0).
        var sx_m = s_self;
        if (ci.x > 0) {
            let nb = ci + vec3<i32>(-1, 0, 0);
            let idx = node_index(nb);
            let sv_nb = solid_volume_at(idx);
            let m_nb = grid_vel[idx].w;
            if ((sv > 0.0 && (sv_nb > 0.0 || m_nb > params.extra.z)) || sv_nb > 0.0) {
                let x_nb = params.grid_origin.xyz + vec3<f32>(nb) * h;
                let phi_nb = node_phi_f(idx, x_nb);
                sx_m = clamp(m_nb / max(phi_nb * rho_rest * h3, 1.0e-6), 0.0, 1.0);
            }
        }
        var sx_p = s_self;
        if (ci.x + 1 < nd.x) {
            let nb = ci + vec3<i32>(1, 0, 0);
            let idx = node_index(nb);
            let sv_nb = solid_volume_at(idx);
            let m_nb = grid_vel[idx].w;
            if ((sv > 0.0 && (sv_nb > 0.0 || m_nb > params.extra.z)) || sv_nb > 0.0) {
                let x_nb = params.grid_origin.xyz + vec3<f32>(nb) * h;
                let phi_nb = node_phi_f(idx, x_nb);
                sx_p = clamp(m_nb / max(phi_nb * rho_rest * h3, 1.0e-6), 0.0, 1.0);
            }
        }
        var sy_m = s_self;
        if (ci.y > 0) {
            let nb = ci + vec3<i32>(0, -1, 0);
            let idx = node_index(nb);
            let sv_nb = solid_volume_at(idx);
            let m_nb = grid_vel[idx].w;
            if ((sv > 0.0 && (sv_nb > 0.0 || m_nb > params.extra.z)) || sv_nb > 0.0) {
                let x_nb = params.grid_origin.xyz + vec3<f32>(nb) * h;
                let phi_nb = node_phi_f(idx, x_nb);
                sy_m = clamp(m_nb / max(phi_nb * rho_rest * h3, 1.0e-6), 0.0, 1.0);
            }
        }
        var sy_p = s_self;
        if (ci.y + 1 < nd.y) {
            let nb = ci + vec3<i32>(0, 1, 0);
            let idx = node_index(nb);
            let sv_nb = solid_volume_at(idx);
            let m_nb = grid_vel[idx].w;
            if ((sv > 0.0 && (sv_nb > 0.0 || m_nb > params.extra.z)) || sv_nb > 0.0) {
                let x_nb = params.grid_origin.xyz + vec3<f32>(nb) * h;
                let phi_nb = node_phi_f(idx, x_nb);
                sy_p = clamp(m_nb / max(phi_nb * rho_rest * h3, 1.0e-6), 0.0, 1.0);
            }
        }
        var sz_m = s_self;
        if (ci.z > 0) {
            let nb = ci + vec3<i32>(0, 0, -1);
            let idx = node_index(nb);
            let sv_nb = solid_volume_at(idx);
            let m_nb = grid_vel[idx].w;
            if ((sv > 0.0 && (sv_nb > 0.0 || m_nb > params.extra.z)) || sv_nb > 0.0) {
                let x_nb = params.grid_origin.xyz + vec3<f32>(nb) * h;
                let phi_nb = node_phi_f(idx, x_nb);
                sz_m = clamp(m_nb / max(phi_nb * rho_rest * h3, 1.0e-6), 0.0, 1.0);
            }
        }
        var sz_p = s_self;
        if (ci.z + 1 < nd.z) {
            let nb = ci + vec3<i32>(0, 0, 1);
            let idx = node_index(nb);
            let sv_nb = solid_volume_at(idx);
            let m_nb = grid_vel[idx].w;
            if ((sv > 0.0 && (sv_nb > 0.0 || m_nb > params.extra.z)) || sv_nb > 0.0) {
                let x_nb = params.grid_origin.xyz + vec3<f32>(nb) * h;
                let phi_nb = node_phi_f(idx, x_nb);
                sz_p = clamp(m_nb / max(phi_nb * rho_rest * h3, 1.0e-6), 0.0, 1.0);
            }
        }
        // Dimensional match: a_suction = ψ_f·g / h is the capillary acceleration across a 1-cell
        // wetting front (ΔS = 1 over Δx = h) — pure 3D symmetric Richards' law (Neumann at open
        // air and bottom floor, zero in uniformly saturated bed, exact 3rd-law reaction in imp).
        let grad_s = clamp(
            vec3<f32>(sx_p - sx_m, sy_p - sy_m, sz_p - sz_m),
            vec3<f32>(-1.0),
            vec3<f32>(1.0),
        );
        g = g - a_suction * grad_s;
    }
    var sig = 1.0;
    var imp = vec3<f32>(0.0);
    if (sv > 0.0) {
        let phi_f = node_phi_f(n, xp); // truncation-normalized (see node_phi_f)
        var phi_f_eff = phi_f;
        var k_rel = 1.0;
        var s_gas = 0.0;
        // Brew-gated fines clogging + CO₂ Corey relative permeability (models::fines / models::degassing).
        // Pure-mechanics scenes (brew_on == 0 && fines_on == 0) skip this completely (bitwise identical).
        if (chem_params.therm2.z > 0.5 || chem_params.therm2.w > 0.5) {
            let gf = grid_gas_fines[n];
            if (chem_params.therm2.w > 0.5) {
                let h_c = params.grid_origin.w;
                let vis_c = max(node_vis(xp, PHASE_WATER), 1.0);
                let fines_dphi = gf.y / (h_c * h_c * h_c * vis_c / 8.0);
                phi_f_eff = clamp(phi_f - fines_dphi, 0.05, 0.999);
            }
            if (chem_params.therm2.z > 0.5 && chem_params.gas_fines.y > 0.0) {
                s_gas = clamp(gf.w, 0.0, 0.95);
                let s_water = clamp(1.0 - s_gas, 0.0, 1.0);
                k_rel = max(pow(s_water, chem_params.gas_fines2.z), 0.05);
            }
        }
        let phi_s = 1.0 - phi_f_eff;
        let beta = drag_rate_blended(phi_s, phi_f_eff) / k_rel;
        let naive = v0 + g_ext * params.dt; // no-drag, no-internal-capillary water trajectory
        var dynamic_coupled = false;
        if (params.splas0.x > 0.5) {
            let snode = grid_svel[n];
            let m_s = snode.w;
            if (m_s > params.extra.z) {
                // Exact 2×2 implicit coupled drag step conserving m_f·v_f + m_s·v_s:
                //   v_f* = v0 + g·dt,  v_s* = grid_svel (already has g·dt + a_stress·dt)
                //   θ = 1 / (1 + β_rel·dt),  β_rel = β / w_s = β·(1 + m_f/m_s)
                //   v_cm = w_f·v_f* + w_s·v_s*,  u_drag = θ·(v_f* − v_s*)
                //   v_f_drag = v_cm + w_s·u_drag,  v_s_drag = v_cm − w_f·u_drag
                // Paired with exact 2×2 pressure mobilities in node_setup/project so hydrostatic
                // equilibrium (v_f=v_s=0, ∇p=ρ_w·g), Darcy steady flow, and Skempton B=1 hold
                // simultaneously at every drag stiffness β·dt ∈ [0, ∞).
                let v_f_star = v0 + g * params.dt;
                // Gentle CO₂ bloom dome buoyancy when trapped pore gas is present in fresh grounds.
                var v_s_star = snode.xyz;
                if (s_gas > 0.01) {
                    v_s_star = v_s_star - (0.08 * s_gas) * g_ext * solid_dt();
                }
                let m_tot = mass + m_s;
                let w_f = mass / m_tot;
                let w_s = m_s / m_tot;
                let beta_rel = beta / max(w_s, 1.0e-6);
                let theta = 1.0 / (1.0 + beta_rel * params.dt);
                let v_cm = w_f * v_f_star + w_s * v_s_star;
                let u_drag = theta * (v_f_star - v_s_star);
                v = v_cm + w_s * u_drag;
                var v_s_drag = v_cm - w_f * u_drag;
                // Keep post-drag solid velocity non-penetrating on domain box faces so
                // cell_classify's mixture divergence matches node_setup's wall constraints.
                let bc_eps = 1.0e-4;
                if (xp.x <= params.box_min.x + bc_eps && v_s_drag.x < 0.0) { v_s_drag.x = 0.0; }
                if (xp.x >= params.box_max.x - bc_eps && v_s_drag.x > 0.0) { v_s_drag.x = 0.0; }
                if (xp.y <= params.box_min.y + bc_eps && v_s_drag.y < 0.0) { v_s_drag.y = 0.0; }
                if (xp.y >= params.box_max.y - bc_eps && v_s_drag.y > 0.0) { v_s_drag.y = 0.0; }
                if (xp.z <= params.box_min.z + bc_eps && v_s_drag.z < 0.0) { v_s_drag.z = 0.0; }
                if (xp.z >= params.box_max.z - bc_eps && v_s_drag.z > 0.0) { v_s_drag.z = 0.0; }
                grid_svel[n] = vec4<f32>(v_s_drag, m_s);
                sig = theta;
                imp = mass * (naive - v); // exact 3rd-law drag + capillary impulse onto solid
                dynamic_coupled = true;
            }
        }
        if (!dynamic_coupled) {
            let a = beta * params.dt;
            let e = exp(-a);
            var srcf: f32;
            if (a < 1.0e-3) {
                srcf = params.dt * (1.0 - 0.5 * a); // series guard: (1−e)/β without cancellation
            } else {
                srcf = (1.0 - e) / beta;
            }
            v = v0 * e + g * srcf;          // forced exponential integrator, v_s = 0
            sig = srcf / params.dt;
            imp = mass * (naive - v);       // pair-update impulse absorbed by the frozen skeleton
        }
    } else {
        v = v0 + g * params.dt; // exact-zero passthrough: byte-identical pre-U6 gravity path
    }

    // --- grid-node BC (moved verbatim from U2's grid_update; see its original comments) -------
    let eps = 1.0e-4;
    let open_base = params.coupling.w > 0.5;

    // Nodes strictly OUTSIDE the domain box are inside the walls (zero velocity, M̃⁻¹ = 0 in
    // node_setup). The open base exempts the below-floor pad layer: it carries the outflow's
    // B-spline smear and must keep its velocity or near-floor particles gather a zero-drag
    // brake (the same edge-column artifact the original comment records).
    var out_lo = xp < params.box_min.xyz - vec3<f32>(eps);
    if (open_base) {
        out_lo.y = false;
    }
    if (any(out_lo) || any(xp > params.box_max.xyz + vec3<f32>(eps))) {
        grid_vel[n] = vec4<f32>(vec3<f32>(0.0), mass);
        react[n] = vec4<f32>(imp, sig);
        return;
    }
    // Wall BC. The box-face normal components are removed (free slip tangentially), matching the
    // constrained M̃⁻¹; the SDF wall adds its in-band normal(s). Both modes share the SAME basis
    // node_setup builds (operator consistency A = D·M̃⁻¹·G; a one-sided BC here was tried and
    // reverted). The open base keeps the y-min face open for the water field.
    if (!wall_bc_multi()) {
        // SINGLE-NORMAL (default): box-face axis zeroing + the most-penetrated SDF normal, banded,
        // box-orthogonalized — byte-identical to the original BC. In dynamic-bed mode, zero `imp`
        // on constrained box-face axes because the rigid box wall (not grain drag) arrests that
        // component (where `project` also has `dv = 0 ⇒ via = 0`).
        if (xp.x <= params.box_min.x + eps || xp.x >= params.box_max.x - eps) {
            v.x = 0.0;
            if (params.splas0.x > 0.5) { imp.x = 0.0; }
        }
        if ((xp.y <= params.box_min.y + eps && !open_base) || xp.y >= params.box_max.y - eps) {
            v.y = 0.0;
            if (params.splas0.x > 0.5) { imp.y = 0.0; }
        }
        if (xp.z <= params.box_min.z + eps || xp.z >= params.box_max.z - eps) {
            v.z = 0.0;
            if (params.splas0.x > 0.5) { imp.z = 0.0; }
        }
        if (params.num_solids > 0u) {
            let hit = solid_union(xp, PHASE_WATER);
            if (hit.dist < WALL_BAND * params.grid_origin.w) {
                var nrm = hit.grad;
                if (xp.x <= params.box_min.x + eps || xp.x >= params.box_max.x - eps) { nrm.x = 0.0; }
                if ((xp.y <= params.box_min.y + eps && !open_base) || xp.y >= params.box_max.y - eps) { nrm.y = 0.0; }
                if (xp.z <= params.box_min.z + eps || xp.z >= params.box_max.z - eps) { nrm.z = 0.0; }
                let len = length(nrm);
                if (len > SDF_NORMAL_MIN) {
                    nrm = nrm / len;
                    v = v - dot(v, nrm) * nrm;
                }
            }
        }
    } else {
        // MULTI-NORMAL: v ← P·v with P = I − Q·Qᵀ over the active box axes + ALL in-band wall faces
        // — the IDENTICAL basis node_setup builds for M̃⁻¹ = invr·P (exact lockstep). box_mask
        // matches the single path's box-face conditions; faces empty when no solids.
        var box_mask = 0u;
        if (xp.x <= params.box_min.x + eps || xp.x >= params.box_max.x - eps) { box_mask = box_mask | 1u; }
        if ((xp.y <= params.box_min.y + eps && !open_base) || xp.y >= params.box_max.y - eps) { box_mask = box_mask | 2u; }
        if (xp.z <= params.box_min.z + eps || xp.z >= params.box_max.z - eps) { box_mask = box_mask | 4u; }
        var faces: WallFaces;
        faces.count = 0u;
        if (params.num_solids > 0u) {
            faces = wall_binding_faces(xp, PHASE_WATER, WALL_BAND * params.grid_origin.w);
        }
        let cb = build_constraint_basis(box_mask, faces);
        v = cbasis_project_vec(cb, v);
    }
    // Speed-cap backstop (couples to the FP headroom math in common.wgsl). U3: this is the WATER
    // grid (writes grid_vel) and runs BEFORE project/g2p, so it must use the separate splash cap
    // (flip.w) — clipping the water grid at the global 12/max_speed here would defeat the crown.
    // Sentinel ≤ 0 ⇒ global max_speed (byte-identical default). The solid grid clamp lives in
    // solid_update (plasticity.wgsl) and stays on the global max_speed — grain dynamics unperturbed.
    let water_cap = select(params.max_speed, params.flip.w, params.flip.w > 0.0);
    let s = length(v);
    if (s > water_cap) {
        v = v * (water_cap / s);
    }
    grid_vel[n] = vec4<f32>(v, mass);
    react[n] = vec4<f32>(imp, sig);
}

// ============================ U9 MOISTURE PHASE-CHANGE ABSORPTION (KTD-4c) =====================
// GIC-style: water leaving the fluid phase becomes grain volume, conserved 1:1. Grid-projected,
// atomic-free in the gather pass, deterministic and EXACTLY conserving by construction.
//
// p2g_moisture scatters two fixed-point grid lanes with the SAME quadratic B-spline weights as
// the field transfers: the water SUPPLY S_n = Σ_w w·f_w·V_w and the grain DEMAND
// D_n = Σ_g w·demand_g, demand_g = (V_cap − V_abs)·(1 − e^{−k_abs·dt}) (mirrors
// models::wetting::absorb_demand, capped two-sidedly). The transfer at a node is the two-sided
// cap T_n = min(S_n, D_n). g2p_absorb makes:
//   * each WATER lose its weighted share  Σ_n w·(f_w·V_w)·(T_n/S_n),
//   * each GRAIN gain its weighted share  Σ_n w·(demand_g)·(T_n/D_n).
// Σ over particles at node n: water loses Σ_w w·f_w·V_w·(T_n/S_n) = S_n·(T_n/S_n) = T_n, and
// grains gain D_n·(T_n/D_n) = T_n — EXACTLY equal, per node and globally (the conservation
// gate). f_w / V_abs ride pos.w (U1 lane convention). Bloom (KTD-4b): a dry grain's demand is
// scaled by a contact-time ramp (chem.x accumulates wet contact; ramps 0→1 over bloom_delay) so
// the hydrophobic entry delay falls out. Off by default (k_abs = 0 ⇒ CPU-elided in mod.rs).

fn wet_v_cap() -> f32 { return params.wet0.y; }
fn wet_v_water() -> f32 { return params.wet0.z; }
fn wet_roundoff() -> f32 { return params.wet0.w; }
fn wet_sat_cutoff() -> f32 { let c = wet_v_cap(); return c - c * wet_roundoff(); }
fn wet_demand(v_abs: f32) -> f32 {
    if (v_abs >= wet_sat_cutoff()) { return 0.0; }
    return (wet_v_cap() - v_abs) * (1.0 - exp(-params.wet0.x * params.dt));
}
// Bloom factor for a grain (KTD-4b): a smooth ramp of its accumulated wet-contact time
// (chem.x, sim seconds) over bloom_delay. No delay ⇒ factor 1 immediately.
fn bloom_factor(contact_t: f32) -> f32 {
    let bd = params.wet1.y;
    if (bd <= 0.0) { return 1.0; }
    let t = clamp(contact_t / bd, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t); // smoothstep
}

// =================================== p2g_moisture =============================================
@compute @workgroup_size(256)
fn p2g_moisture(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= params.particle_count) {
        return;
    }
    // Water range [0, water_count); solid range [particle_count − solid_count, particle_count).
    let is_water = p < params.water_count;
    let is_solid = p >= (params.particle_count - params.solid_count);
    if (!is_water && !is_solid) {
        return; // dormant pool slot — never scatters
    }
    let h = params.grid_origin.w;
    let x = pos[p].xyz;
    // Ballistic escaped particles (open base): don't scatter (mirror the field-transfer guard).
    if (params.coupling.w > 0.5 && x.y < params.box_min.y) {
        return;
    }
    var quantity = 0.0;
    var lane = 0u;
    if (is_water) {
        let f_w = pos[p].w;
        if (f_w <= wet_roundoff()) { return; } // drained water: nothing to supply
        quantity = f_w * wet_v_water();
        lane = 0u; // SUPPLY
    } else {
        let si = p - (params.particle_count - params.solid_count);
        let v_abs = pos[p].w;
        let demand = wet_demand(v_abs) * bloom_factor(grain_aux[si].w);
        if (demand <= 0.0) { return; } // saturated / unbloomed grain: no demand
        quantity = demand;
        lane = 1u; // DEMAND
    }
    let xl = (x - params.grid_origin.xyz) / h;
    var base = vec3<i32>(floor(xl - vec3<f32>(0.5)));
    base = clamp(base, vec3<i32>(0), vec3<i32>(params.grid_dims.xyz) - vec3<i32>(3));
    let fx = xl - vec3<f32>(base);
    var w = bspline_w(fx);
    for (var k = 0; k < 3; k = k + 1) {
        for (var j = 0; j < 3; j = j + 1) {
            for (var i = 0; i < 3; i = i + 1) {
                let wijk = w[i].x * w[j].y * w[k].z;
                let node = base + vec3<i32>(i, j, k);
                atomicAdd(&grid_moist[node_index(node) * 2u + lane], fp_encode(quantity * wijk));
            }
        }
    }
}

// =================================== g2p_absorb ===============================================
// Gather the node drain/fill fractions and apply the conserved transfer (atomic-free: each
// particle writes only its own pos.w / chem.x). Water shrinks f_w; grain grows V_abs and ticks
// its wet-contact timer (the bloom clock).
@compute @workgroup_size(256)
fn g2p_absorb(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= params.particle_count) {
        return;
    }
    let is_water = p < params.water_count;
    let is_solid = p >= (params.particle_count - params.solid_count);
    if (!is_water && !is_solid) {
        return;
    }
    let h = params.grid_origin.w;
    let x = pos[p].xyz;
    if (params.coupling.w > 0.5 && x.y < params.box_min.y) {
        return; // ballistic escaped water: no transfer
    }
    let xl = (x - params.grid_origin.xyz) / h;
    var base = vec3<i32>(floor(xl - vec3<f32>(0.5)));
    base = clamp(base, vec3<i32>(0), vec3<i32>(params.grid_dims.xyz) - vec3<i32>(3));
    let fx = xl - vec3<f32>(base);
    var w = bspline_w(fx);

    if (is_water) {
        let f_w = pos[p].w;
        if (f_w <= wet_roundoff()) { return; }
        let my_supply = f_w * wet_v_water();
        var loss = 0.0;
        for (var k = 0; k < 3; k = k + 1) {
            for (var j = 0; j < 3; j = j + 1) {
                for (var i = 0; i < 3; i = i + 1) {
                    let wijk = w[i].x * w[j].y * w[k].z;
                    let n = node_index(base + vec3<i32>(i, j, k));
                    let s_n = fp_decode(atomicLoad(&grid_moist[n * 2u + 0u]));
                    let d_n = fp_decode(atomicLoad(&grid_moist[n * 2u + 1u]));
                    if (s_n > 0.0) {
                        let t_n = min(s_n, d_n);   // node transfer (two-sided cap)
                        loss += (wijk * my_supply) * (t_n / s_n); // my weighted drain share
                    }
                }
            }
        }
        // Volume only leaves via the capped share (loss ≤ my_supply by construction).
        let new_f = max(f_w - loss / wet_v_water(), 0.0);
        pos[p] = vec4<f32>(x, new_f);
    } else {
        let si = p - (params.particle_count - params.solid_count);
        let v_abs = pos[p].w;
        let ga = grain_aux[si];
        let demand = wet_demand(v_abs) * bloom_factor(ga.w);
        // Wet-contact clock for the bloom gate: a grain touching water (any local supply) ticks
        // its timer regardless of whether it absorbed this step (it can be saturated yet wet).
        var touching = false;
        var gain = 0.0;
        for (var k = 0; k < 3; k = k + 1) {
            for (var j = 0; j < 3; j = j + 1) {
                for (var i = 0; i < 3; i = i + 1) {
                    let wijk = w[i].x * w[j].y * w[k].z;
                    let n = node_index(base + vec3<i32>(i, j, k));
                    let s_n = fp_decode(atomicLoad(&grid_moist[n * 2u + 0u]));
                    let d_n = fp_decode(atomicLoad(&grid_moist[n * 2u + 1u]));
                    if (s_n > 0.0) { touching = true; }
                    if (demand > 0.0 && d_n > 0.0) {
                        let t_n = min(s_n, d_n);
                        gain += (wijk * demand) * (t_n / d_n); // my weighted fill share
                    }
                }
            }
        }
        pos[p] = vec4<f32>(x, v_abs + gain);
        if (touching) {
            grain_aux[si] = vec4<f32>(ga.x, ga.y, ga.z, ga.w + params.dt);
        }
    }
}
