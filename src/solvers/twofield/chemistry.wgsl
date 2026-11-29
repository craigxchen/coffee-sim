// O(N) Grid-Mediated Pour-Over Coffee Physics (zero neighbor searches, <= 8 storage buffers/stage):
//   - Moroney Double-Porosity Extraction (src/models/extraction.rs): fast 1/d surface wash-off,
//     slow 1/d² flow-independent internal diffusion into c_pore, and pore-to-external flush.
//   - CO₂ Bloom Degassing & Buoyant Venting (src/models/degassing.rs): feeds Corey k_r in drag_fold
//     and gas_contact_factor in extraction.
//   - Conserved Capacity-Weighted Thermal Exchange (src/models/thermal.rs): exact enthalpy balance
//     with cp_grain = 0.38, cp_water = 1.0, plus optional ambient cooling h_amb.
//   - Conserved Fines Scour & Filter-Zone Straining (src/models/fines.rs): feeds Kozeny-Carman
//     effective porosity clogging in drag_fold.
//
// All passes are CPU-gated off when extract_rate == 0 && fines_rate == 0 (zero cost on pure-mechanics).

const CHEM_EPS: f32 = 1.0e-6;
const DIFFUSION_FLOOR: f32 = 0.15;
const GAS_CONTACT_MIN: f32 = 0.15;
// Buoyant CO₂ bubble rise speed in cells/second and background micro-venting rate (1/s).
const GAS_RISE_CELLS_PER_S: f32 = 1.6;
const GAS_MICRO_VENT_RATE: f32 = 0.25;

// Full-frame dt for once-per-frame chemistry/thermal/degas/fines passes (stored in gravity.w).
fn chem_dt() -> f32 {
    return select(params.dt, params.gravity.w, params.gravity.w > 0.0);
}

fn chem_arrhenius(t: f32, ea_over_r: f32, t_ref: f32) -> f32 {
    if (t <= CHEM_EPS) { return 0.0; }
    if (t_ref <= CHEM_EPS) { return 1.0; }
    let arg = clamp(-ea_over_r * (1.0 / t - 1.0 / t_ref), -30.0, 30.0);
    return exp(arg);
}

fn chem_flux_factor(u_rel: f32, u_half: f32) -> f32 {
    let u = max(u_rel, 0.0);
    let adv = clamp(u / (u + max(u_half, CHEM_EPS)), 0.0, 1.0);
    return clamp(DIFFUSION_FLOOR + (1.0 - DIFFUSION_FLOOR) * adv, 0.0, 1.0);
}

fn chem_wet_gate(sat: f32, s_on: f32) -> f32 {
    if (s_on <= CHEM_EPS) {
        return select(0.0, 1.0, sat > 0.0);
    }
    let t = clamp(sat / s_on, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn chem_driving(c: f32, c_sat: f32) -> f32 {
    if (c_sat <= CHEM_EPS) { return 0.0; }
    return clamp(1.0 - c / c_sat, 0.0, 1.0);
}

fn chem_release(pool: f32, k_eff: f32, dt: f32) -> f32 {
    let k = max(k_eff, 0.0);
    let frac = 1.0 - exp(-k * max(dt, 0.0));
    return clamp(pool * frac, 0.0, max(pool, 0.0));
}

fn chem_degas_release(gas_rem: f32, wetted: f32, temp_factor: f32, k_degas: f32, dt: f32) -> f32 {
    let g = max(gas_rem, 0.0);
    let w = clamp(wetted, 0.0, 1.0);
    let r = max(k_degas, 0.0) * max(temp_factor, 0.0) * w * max(dt, 0.0);
    return clamp(g * (1.0 - exp(-r)), 0.0, g);
}

fn chem_gas_contact(s_gas: f32, alpha: f32) -> f32 {
    return clamp(1.0 - max(alpha, 0.0) * clamp(s_gas, 0.0, 1.0), GAS_CONTACT_MIN, 1.0);
}

fn fines_release_thresholded(flux: f32, crit_flux: f32, rate: f32, dt: f32) -> f32 {
    let c = max(crit_flux, CHEM_EPS);
    let excess = max(flux - c, 0.0);
    let x = max(rate, 0.0) * (excess / c) * max(dt, 0.0);
    return 1.0 - exp(-x);
}

fn fines_strain_filtered(flux: f32, crit_flux: f32, rate: f32, dt: f32) -> f32 {
    let u = max(flux, 0.0);
    let c = max(crit_flux, CHEM_EPS);
    let eff = u / (u + c);
    let x = max(rate, 0.0) * eff * max(dt, 0.0);
    return 1.0 - exp(-x);
}

// =================================== chem_clear ================================================
// Zero grid_chem_fp (4 lanes/node) and grid_moist (2 lanes/node, reused for fines after absorption).
// Storage buffers: 2 (grid_moist, grid_chem_fp).
@compute @workgroup_size(256)
fn chem_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = gid.x;
    if (n >= params.grid_dims.w) {
        return;
    }
    atomicStore(&grid_chem_fp[n * 4u + 0u], 0);
    atomicStore(&grid_chem_fp[n * 4u + 1u], 0);
    atomicStore(&grid_chem_fp[n * 4u + 2u], 0);
    atomicStore(&grid_chem_fp[n * 4u + 3u], 0);
    atomicStore(&grid_moist[n * 2u + 0u], 0);
    atomicStore(&grid_moist[n * 2u + 1u], 0);
}

// =================================== chem_p2g ==================================================
// Phase A scatter: water solute mass + thermal enthalpy + suspended fines; grain heat capacity +
// thermal enthalpy + net fines volume deviation.
// Storage buffers: 5 (pos, chem, grid_moist, grain_aux, grid_chem_fp).
@compute @workgroup_size(256)
fn chem_p2g(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= params.particle_count) {
        return;
    }
    let is_water = p < params.water_count;
    let is_solid = p >= (params.particle_count - params.solid_count);
    if (!is_water && !is_solid) {
        return;
    }
    let x = pos[p].xyz;
    if (params.coupling.w > 0.5 && x.y < params.box_min.y) {
        return;
    }
    let h = params.grid_origin.w;
    let xl = (x - params.grid_origin.xyz) / h;
    var base = vec3<i32>(floor(xl - vec3<f32>(0.5)));
    base = clamp(base, vec3<i32>(0), vec3<i32>(params.grid_dims.xyz) - vec3<i32>(3));
    let fx = xl - vec3<f32>(base);
    var w = bspline_w(fx);

    if (is_water) {
        let f_w = pos[p].w;
        if (f_w <= params.wet0.w) {
            return;
        }
        let m_w = params.particle_mass * clamp(f_w, 0.0, 1.0);
        let ch = chem[p];
        let sol_w = m_w * max(ch.x, 0.0);
        let h_w = m_w * chem_params.therm.y * ch.y; // m_w * cp_water * T_w
        let f_susp = max(ch.z, 0.0);
        let do_fines = chem_params.therm2.w > 0.5 && f_susp > 0.0;
        for (var k = 0; k < 3; k = k + 1) {
            for (var j = 0; j < 3; j = j + 1) {
                for (var i = 0; i < 3; i = i + 1) {
                    let wijk = w[i].x * w[j].y * w[k].z;
                    let ni = node_index(base + vec3<i32>(i, j, k));
                    let idx = ni * 4u;
                    atomicAdd(&grid_chem_fp[idx + 0u], fp_encode(sol_w * wijk));
                    atomicAdd(&grid_chem_fp[idx + 1u], fp_encode(h_w * wijk));
                    if (do_fines) {
                        atomicAdd(&grid_moist[ni * 2u + 0u], fp_encode(f_susp * wijk));
                    }
                }
            }
        }
    } else {
        let si = p - (params.particle_count - params.solid_count);
        let v_abs = max(pos[p].w, 0.0);
        // Effective grain thermal capacity: dry grain heat capacity + absorbed water heat capacity.
        let c_g = params.splas1.z * chem_params.therm.z
            + params.extra.x * v_abs * chem_params.therm.y;
        let t_g = chem[p].w;
        let h_g = c_g * t_g;
        let do_fines = chem_params.therm2.w > 0.5;
        var fines_dev = 0.0;
        if (do_fines) {
            let ga = grain_aux[si];
            fines_dev = (ga.y + ga.z) - chem_params.gas_fines2.x;
        }
        for (var k = 0; k < 3; k = k + 1) {
            for (var j = 0; j < 3; j = j + 1) {
                for (var i = 0; i < 3; i = i + 1) {
                    let wijk = w[i].x * w[j].y * w[k].z;
                    let ni = node_index(base + vec3<i32>(i, j, k));
                    let idx = ni * 4u;
                    atomicAdd(&grid_chem_fp[idx + 2u], fp_encode(c_g * wijk));
                    atomicAdd(&grid_chem_fp[idx + 3u], fp_encode(h_g * wijk));
                    if (do_fines) {
                        atomicAdd(&grid_moist[ni * 2u + 1u], fp_encode(fines_dev * wijk));
                    }
                }
            }
        }
    }
}

// =================================== chem_grid_solve ===========================================
// Decode Phase A fields into grid_chem & grid_gas_fines, compute exact capacity-weighted thermal
// exchange (models::thermal) and deep-bed fines straining (models::fines), and zero grid_chem_fp
// in-place (1-to-1 per node, race-free) for Phase B scatter.
// Storage buffers: 8 (grid_vel, nm, grid_sfp, grid_svel, grid_moist, grid_chem_fp, grid_chem, grid_gas_fines).
@compute @workgroup_size(256)
fn chem_grid_solve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = gid.x;
    if (n >= params.grid_dims.w) {
        return;
    }
    let idx = n * 4u;
    let sol_w = fp_decode(atomicLoad(&grid_chem_fp[idx + 0u]));
    let h_w = fp_decode(atomicLoad(&grid_chem_fp[idx + 1u]));
    let c_g = fp_decode(atomicLoad(&grid_chem_fp[idx + 2u]));
    let h_g = fp_decode(atomicLoad(&grid_chem_fp[idx + 3u]));
    let f_susp_n = fp_decode(atomicLoad(&grid_moist[n * 2u + 0u]));
    let fines_dev_n = fp_decode(atomicLoad(&grid_moist[n * 2u + 1u]));

    // Clear grid_chem_fp for Phase B (grain release scatter); 1-to-1 per node so zero race.
    atomicStore(&grid_chem_fp[idx + 0u], 0);
    atomicStore(&grid_chem_fp[idx + 1u], 0);
    atomicStore(&grid_chem_fp[idx + 2u], 0);
    atomicStore(&grid_chem_fp[idx + 3u], 0);

    let gv = grid_vel[n];
    let m_w = gv.w;
    let c_w = m_w * chem_params.therm.y;
    var c_ext = 0.0;
    var t_w = chem_params.therm2.y;
    if (m_w > params.extra.z) {
        c_ext = max(sol_w / m_w, 0.0);
        if (c_w > CHEM_EPS) {
            t_w = h_w / c_w;
        }
    }
    var t_g = chem_params.therm2.x;
    if (c_g > CHEM_EPS) {
        t_g = h_g / c_g;
    }

    let dt_c = chem_dt();
    // Conserved capacity-weighted thermal exchange (models::thermal):
    //   q_n = C_red * (1 - exp(-kappa * dt)) * (T_g - T_w)   (bounded, exact equilibrium cap)
    //   dT_w = +q_n / C_w,  dT_g = -q_n / C_g  =>  C_w * dT_w + C_g * dT_g == 0 identically!
    var dt_w_n = 0.0;
    var dt_g_n = 0.0;
    let kappa = chem_params.therm.x;
    if (kappa > 0.0 && c_w > CHEM_EPS && c_g > CHEM_EPS) {
        let c_red = (c_w * c_g) / (c_w + c_g);
        let frac = 1.0 - exp(-kappa * dt_c);
        let q_n = c_red * frac * (t_g - t_w);
        dt_w_n = q_n / c_w;
        dt_g_n = -q_n / c_g;
    }

    // Fines deep-bed filtration straining (models::fines::strain_fraction_filtered):
    // Water loses f_str_n of suspended fines; grains capture strained_vol_n = f_susp_n * f_str_n
    // weighted by grain volume share V_g / sv_n (exact 1:1 conservation).
    let sv = fp_decode(atomicLoad(&grid_sfp[n]));
    var f_str_n = 0.0;
    var strained_per_sv = 0.0;
    if (chem_params.therm2.w > 0.5 && sv > CHEM_EPS && m_w > params.extra.z && f_susp_n > 0.0) {
        let phi_f = nm[2u * n + 1u].w;
        var v_s = vec3<f32>(0.0);
        if (params.splas0.x > 0.5 && grid_svel[n].w > params.extra.z) {
            v_s = grid_svel[n].xyz;
        }
        let u_darcy = phi_f * length(gv.xyz - v_s);
        // Enhance straining 2× near the filter floor (bottom 2 cells of the domain / outlet).
        let cc = node_coords(n);
        let y_world = params.grid_origin.y + f32(cc.y) * params.grid_origin.w;
        let near_filter = y_world <= params.box_min.y + 2.5 * params.grid_origin.w;
        let rate_eff = chem_params.gas_fines.z * select(1.0, 2.0, near_filter);
        f_str_n = fines_strain_filtered(u_darcy, chem_params.gas_fines.w, rate_eff, dt_c);
        strained_per_sv = (f_susp_n * f_str_n) / sv;
    }

    grid_chem[n] = vec4<f32>(c_ext, dt_w_n, dt_g_n, strained_per_sv);
    let gf_old = grid_gas_fines[n];
    grid_gas_fines[n] = vec4<f32>(gf_old.x, fines_dev_n, f_str_n, gf_old.w);
}

// =================================== chem_grain_step ===========================================
// Per-grain Moroney double-porosity extraction + CO₂ degassing + conserved thermal update +
// thresholded fines scour & strained fines capture.
// Storage buffers: 8 (pos, vel, chem, grid_vel, grain_aux, grid_chem_fp, grid_chem, grid_gas_fines).
@compute @workgroup_size(256)
fn chem_grain_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let si = gid.x;
    if (si >= params.solid_count) {
        return;
    }
    let p = params.particle_count - params.solid_count + si;
    let h = params.grid_origin.w;
    let h3 = h * h * h;
    let x = pos[p].xyz;
    let v_g = vel[p].xyz;
    let xl = (x - params.grid_origin.xyz) / h;
    var base = vec3<i32>(floor(xl - vec3<f32>(0.5)));
    base = clamp(base, vec3<i32>(0), vec3<i32>(params.grid_dims.xyz) - vec3<i32>(3));
    let fx = xl - vec3<f32>(base);
    var w = bspline_w(fx);

    let v_abs = max(pos[p].w, 0.0);
    let vg = params.coupling.z + params.box_max.w * v_abs;

    var w_water_sum = 0.0;
    var c_ext_num = 0.0;
    var v_w_num = vec3<f32>(0.0);
    var m_w_local = 0.0;
    var dt_g = 0.0;
    var s_gas_local = 0.0;
    var fines_gained = 0.0;

    for (var k = 0; k < 3; k = k + 1) {
        for (var j = 0; j < 3; j = j + 1) {
            for (var i = 0; i < 3; i = i + 1) {
                let wijk = w[i].x * w[j].y * w[k].z;
                let ni = node_index(base + vec3<i32>(i, j, k));
                let gv = grid_vel[ni];
                let gc = grid_chem[ni];
                let gf = grid_gas_fines[ni];
                m_w_local = m_w_local + wijk * gv.w;
                dt_g = dt_g + wijk * gc.z;
                s_gas_local = s_gas_local + wijk * gf.w;
                fines_gained = fines_gained + wijk * vg * gc.w;
                if (gv.w > params.extra.z) {
                    w_water_sum = w_water_sum + wijk;
                    c_ext_num = c_ext_num + wijk * gc.x;
                    v_w_num = v_w_num + wijk * gv.xyz;
                }
            }
        }
    }

    let dt_c = chem_dt();
    var ch = chem[p]; // (s_fast, s_slow, c_pore, temp)
    var ga = grain_aux[si]; // (gas_rem, fines_mobile, fines_strained, contact_t)

    // 1. Conserved thermal update + ambient cooling (models::thermal).
    var temp = ch.w + dt_g;
    let h_amb = chem_params.therm.w;
    if (h_amb > 0.0) {
        temp = temp - clamp(h_amb * dt_c, 0.0, 1.0) * (temp - chem_params.therm2.x);
    }

    // Local environment for extraction & degassing.
    var c_ext = 0.0;
    var u_rel = 0.0;
    if (w_water_sum > 1.0e-5) {
        c_ext = c_ext_num / w_water_sum;
        u_rel = length((v_w_num / w_water_sum) - v_g);
    }
    let v_cap = params.wet0.y;
    var s_abs = 0.0;
    if (v_cap > CHEM_EPS) {
        s_abs = clamp(v_abs / v_cap, 0.0, 1.0);
    }
    // Wetness indicator: 0 when dry with no surrounding water, ramps smoothly to 1 when wet.
    let s_water_local = clamp(m_w_local / max(0.25 * params.extra.x * h3, CHEM_EPS), 0.0, 1.0);
    let wetted = max(s_abs, s_water_local);
    let k_t = chem_arrhenius(temp, chem_params.ext1.z, chem_params.ext1.w);
    let gas_contact = chem_gas_contact(s_gas_local, chem_params.gas_fines2.w);

    // 2. Moroney double-porosity extraction (exact formulas from models::extraction).
    var to_external = 0.0;
    var s_fast = ch.x;
    var s_slow = ch.y;
    var c_pore = ch.z;
    if (chem_params.ext2.w > 0.5) {
        let d_um = max(chem_params.ext1.x, CHEM_EPS);
        let d_ref = chem_params.ext1.y;
        let area = d_ref / d_um;
        let diff = area * area;
        let flow = chem_flux_factor(u_rel, chem_params.ext2.x);
        let wet = chem_wet_gate(wetted, chem_params.ext2.y);
        let c_sat = chem_params.ext0.w;
        let v_pore = chem_params.ext2.z;

        // 2a. Fast broken-cell wash-off -> external water (requires local water receiver).
        let k_fast = chem_params.ext0.x * area * k_t * flow * chem_driving(c_ext, c_sat) * wet * gas_contact;
        let from_fast = select(0.0, chem_release(s_fast, k_fast, dt_c), w_water_sum > 1.0e-5);

        // 2b. Slow intact-cell internal diffusion -> c_pore (flow-independent! builds during bloom/pause).
        var from_slow = 0.0;
        var c_pore_mid = c_pore;
        if (v_pore > CHEM_EPS) {
            let k_slow = chem_params.ext0.y * diff * k_t * chem_driving(c_pore, c_sat) * wet;
            let raw_slow = chem_release(s_slow, k_slow, dt_c);
            let pore_room = max(c_sat - c_pore, 0.0) * v_pore;
            from_slow = min(raw_slow, pore_room);
            c_pore_mid = c_pore + from_slow / v_pore;
        }

        // 2c. Pore-to-external flush -> external water (flushes c_pore buildup on fresh pour).
        var pore_to_ext = 0.0;
        var c_pore_next = c_pore_mid;
        if (v_pore > CHEM_EPS && w_water_sum > 1.0e-5) {
            let k_exch = max(chem_params.ext0.z, 0.0) * area * flow * wet * gas_contact;
            let frac_exch = 1.0 - exp(-k_exch * dt_c);
            let dc = max(c_pore_mid - max(c_ext, 0.0), 0.0);
            pore_to_ext = clamp(dc * v_pore * frac_exch, 0.0, c_pore_mid * v_pore);
            c_pore_next = max(c_pore_mid - pore_to_ext / v_pore, 0.0);
        }

        s_fast = max(s_fast - from_fast, 0.0);
        s_slow = max(s_slow - from_slow, 0.0);
        c_pore = c_pore_next;
        to_external = from_fast + pore_to_ext;
    }

    // 3. CO₂ bloom degassing (models::degassing).
    var d_gas_vol = 0.0;
    if (chem_params.therm2.z > 0.5 && chem_params.gas_fines.y > 0.0 && chem_params.gas_fines.x > 0.0) {
        let d_gas = chem_degas_release(ga.x, wetted, k_t, chem_params.gas_fines.x, dt_c);
        ga.x = max(ga.x - d_gas, 0.0);
        d_gas_vol = d_gas * chem_params.gas_fines2.y;
    }

    // 4. Fines scour & capture (models::fines).
    var fines_released = 0.0;
    if (chem_params.therm2.w > 0.5) {
        if (w_water_sum > 1.0e-5 && ga.y > 0.0) {
            let f_rel = fines_release_thresholded(
                0.5 * u_rel,
                chem_params.gas_fines.w,
                chem_params.gas_fines.z,
                dt_c,
            );
            fines_released = ga.y * f_rel;
            ga.y = max(ga.y - fines_released, 0.0);
        }
        ga.z = ga.z + fines_gained;
    }

    chem[p] = vec4<f32>(s_fast, s_slow, c_pore, temp);
    grain_aux[si] = ga;

    // Phase B scatter: solute & scoured fines go ONLY to water-carrying nodes (normalized by
    // w_water_sum so 100% lands on real water particles); CO₂ gas scatters across all 27 nodes.
    let scatter_water = (to_external > 0.0 || fines_released > 0.0) && w_water_sum > 1.0e-5;
    let scatter_gas = d_gas_vol > 0.0;
    if (scatter_water || scatter_gas) {
        let inv_w = select(0.0, 1.0 / w_water_sum, w_water_sum > 1.0e-5);
        for (var k = 0; k < 3; k = k + 1) {
            for (var j = 0; j < 3; j = j + 1) {
                for (var i = 0; i < 3; i = i + 1) {
                    let wijk = w[i].x * w[j].y * w[k].z;
                    let ni = node_index(base + vec3<i32>(i, j, k));
                    let idx = ni * 4u;
                    if (scatter_gas) {
                        atomicAdd(&grid_chem_fp[idx + 1u], fp_encode(d_gas_vol * wijk));
                    }
                    if (scatter_water && grid_vel[ni].w > params.extra.z) {
                        let wn = wijk * inv_w;
                        if (to_external > 0.0) {
                            atomicAdd(&grid_chem_fp[idx + 0u], fp_encode(to_external * wn));
                        }
                        if (fines_released > 0.0) {
                            atomicAdd(&grid_chem_fp[idx + 2u], fp_encode(fines_released * wn));
                        }
                    }
                }
            }
        }
    }
}

// =================================== chem_water_gather =========================================
// Exact conservative gather of released solute, thermal delta (+ ambient loss), and fines
// scour/straining onto water particles.
// Storage buffers: 6 (pos, chem, grid_vel, grid_chem_fp, grid_chem, grid_gas_fines).
@compute @workgroup_size(256)
fn chem_water_gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= params.water_count) {
        return;
    }
    let f_w = pos[p].w;
    if (f_w <= params.wet0.w) {
        return;
    }
    let x = pos[p].xyz;
    if (params.coupling.w > 0.5 && x.y < params.box_min.y) {
        return;
    }
    let h = params.grid_origin.w;
    let xl = (x - params.grid_origin.xyz) / h;
    var base = vec3<i32>(floor(xl - vec3<f32>(0.5)));
    base = clamp(base, vec3<i32>(0), vec3<i32>(params.grid_dims.xyz) - vec3<i32>(3));
    let fx = xl - vec3<f32>(base);
    var w = bspline_w(fx);

    let m_p = params.particle_mass * clamp(f_w, 0.0, 1.0);
    var ch = chem[p]; // (c_ext, temp, fines_susp, 0)
    var d_c = 0.0;
    var dt_w = 0.0;
    var d_fines_gain = 0.0;
    var d_fines_loss = 0.0;
    let do_fines = chem_params.therm2.w > 0.5;

    for (var k = 0; k < 3; k = k + 1) {
        for (var j = 0; j < 3; j = j + 1) {
            for (var i = 0; i < 3; i = i + 1) {
                let wijk = w[i].x * w[j].y * w[k].z;
                let ni = node_index(base + vec3<i32>(i, j, k));
                let m_w_n = grid_vel[ni].w;
                let gc = grid_chem[ni];
                dt_w = dt_w + wijk * gc.y;
                if (m_w_n > params.extra.z) {
                    let d_sol_n = fp_decode(atomicLoad(&grid_chem_fp[ni * 4u + 0u]));
                    d_c = d_c + wijk * (d_sol_n / m_w_n);
                    if (do_fines) {
                        let d_frel_n = fp_decode(atomicLoad(&grid_chem_fp[ni * 4u + 2u]));
                        d_fines_gain = d_fines_gain + wijk * (m_p / m_w_n) * d_frel_n;
                        let f_str_n = grid_gas_fines[ni].z;
                        d_fines_loss = d_fines_loss + wijk * ch.z * f_str_n;
                    }
                }
            }
        }
    }

    let dt_c = chem_dt();
    var temp = ch.y + dt_w;
    let h_amb = chem_params.therm.w;
    if (h_amb > 0.0) {
        temp = temp - clamp(h_amb * dt_c, 0.0, 1.0) * (temp - chem_params.therm2.x);
    }
    let c_next = max(ch.x + d_c, 0.0);
    let fines_next = max(ch.z - d_fines_loss + d_fines_gain, 0.0);
    chem[p] = vec4<f32>(c_next, temp, fines_next, ch.w);
}

// =================================== gas_advect_vent ===========================================
// Buoyant upward CO₂ gas advection + free-surface venting + pore gas saturation s_gas update.
// Ping-pongs grid_gas_fines -> grid_gas_fines_dst.
// Storage buffers: 6 (grid_vel, nm, grid_sfp, grid_chem_fp, grid_gas_fines, grid_gas_fines_dst).
@compute @workgroup_size(256)
fn gas_advect_vent(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = gid.x;
    if (n >= params.grid_dims.w) {
        return;
    }
    let c = node_coords(n);
    let nd = params.grid_dims.xyz;
    let gf_cur = grid_gas_fines[n];
    let gas_here = gf_cur.x;
    var gas_below = 0.0;
    if (c.y > 0u) {
        let nb = node_index(vec3<i32>(i32(c.x), i32(c.y) - 1, i32(c.z)));
        gas_below = grid_gas_fines[nb].x;
    }
    let dt_c = chem_dt();
    let alpha = clamp(GAS_RISE_CELLS_PER_S * dt_c, 0.0, 0.5);
    let d_gas_n = fp_decode(atomicLoad(&grid_chem_fp[n * 4u + 1u]));
    var gas_new = (1.0 - alpha) * gas_here + alpha * gas_below + d_gas_n;
    // Gentle micro-venting decay so trapped pockets under a flat pond still vent over bloom duration.
    gas_new = gas_new * exp(-GAS_MICRO_VENT_RATE * dt_c);

    let h = params.grid_origin.w;
    let h3 = h * h * h;
    let sv = fp_decode(atomicLoad(&grid_sfp[n]));
    let m_w = grid_vel[n].w;
    // Free-surface / open-air venting: above the bed in air (no solid and low water) or at box top.
    let at_top = c.y + 2u >= nd.y;
    let in_air = sv <= 0.0 && m_w < 0.25 * params.extra.x * h3;
    if (at_top || in_air) {
        gas_new = 0.0;
    }

    let phi_f = max(nm[2u * n + 1u].w, 0.05);
    let vis = max(nm[2u * n + 1u].z, 1.0);
    let v_pore_node = max(phi_f * h3 * (vis / 8.0), 1.0e-6);
    // Physical pore-volume cap: free CO₂ bubbles exceeding 90% of local pore volume immediately
    // escape upward rather than stockpiling >100% gas saturation at 1 atm.
    gas_new = min(gas_new, 0.90 * v_pore_node);
    let s_gas = clamp(gas_new / v_pore_node, 0.0, 0.90);
    grid_gas_fines_dst[n] = vec4<f32>(gas_new, gf_cur.y, gf_cur.z, s_gas);
}
