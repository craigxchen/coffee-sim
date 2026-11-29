//! Extraction kinetics shared by solvers (CPU reference) — the **two-pool** dissolution model.
//!
//! Coffee solute lives in a fast pool (surfaces, fines, broken cells) and a slow pool (intact
//! interiors). A wet grain dissolves solute into the surrounding water at a rate
//! `k_eff = k0 · k_T(T) · area(d) · driving(c) · flux(|u_rel|) · wet(s)`, and per substep releases a
//! **bounded** fraction `pool·(1 − e^{−k_eff·dt})` (never overshoots the pool, at any `dt`). These pure
//! functions are the CPU mirror of the GPU dissolution pass, so the kinetics are unit-tested here first.
//! Released solute moves to overlapping water particles' concentration `c`; the transfer is
//! conservation-exact (the GPU pass mirrors the Phase-1.4 atomic-free two-sided allocation). Reference
//! constants + the yield/TDS target band: `KEEP.md` §1/§5 (re-validate, not gospel).

/// Below this a denominator is treated as degenerate (guards divides for degenerate params).
const EPS: f32 = 1.0e-6;

/// Diffusive Sherwood baseline at zero relative flow so stationary immersion/bloom extracts
/// rather than shutting off completely. `flux_factor(0, u_half) == DIFFUSION_FLOOR`.
pub const DIFFUSION_FLOOR: f32 = 0.15;

/// Typical roasted coffee cell diameter (µm) used by Moroney's double-porosity broken-shell
/// model (`fast_fraction_for_grind`).
pub const COFFEE_CELL_DIAMETER_UM: f32 = 40.0;

/// Reference medium-fine pour-over grind diameter (µm) matching `KEEP.md` §1.
pub const DEFAULT_GRIND_DIAMETER_UM: f32 = 450.0;

/// Default intragranular pore → external liquid washout mass-transfer rate (1/s) at `d_ref`.
pub const DEFAULT_K_PORE_EXCH: f32 = 0.35;

/// Arrhenius temperature factor, **normalized so it returns 1 at `t_ref`**:
/// `exp(−(Ea/R)·(1/T − 1/T_ref))`. Increases with temperature (hotter extracts faster). The exponent
/// is clamped so an extreme `T` returns a finite value rather than overflowing. At `t <= EPS`
/// (absolute zero), extraction halts and returns `0.0`; a non-positive `t_ref` returns `1.0`.
#[inline]
pub fn arrhenius(t: f32, ea_over_r: f32, t_ref: f32) -> f32 {
    if t <= EPS {
        return 0.0;
    }
    if t_ref <= EPS {
        return 1.0;
    }
    let arg = -ea_over_r * (1.0 / t - 1.0 / t_ref);
    arg.clamp(-30.0, 30.0).exp()
}

/// Specific-surface-area factor from grind size: surface ∝ 1/diameter, normalized to `d_ref`
/// (`area(d_ref) = 1`). Finer grind (smaller `d_p`) → more surface → faster extraction.
#[inline]
pub fn area_factor(d_p: f32, d_ref: f32) -> f32 {
    if d_p <= EPS {
        return 1.0;
    }
    d_ref / d_p
}

/// Saturating flow→extraction bridge with diffusive baseline:
/// `DIFFUSION_FLOOR + (1 − DIFFUSION_FLOOR) · u / (u + u_half)` ∈ `[DIFFUSION_FLOOR, 1)`.
/// Nonzero at rest (molecular diffusion during bloom/immersion), rises with water↔grain relative
/// velocity, and saturates at `1.0` (advective surface renewal cannot exceed the surface limit).
#[inline]
pub fn flux_factor(u_rel: f32, u_half: f32) -> f32 {
    let u = u_rel.max(0.0);
    let denom = u + u_half.max(EPS);
    let adv = (u / denom).clamp(0.0, 1.0);
    (DIFFUSION_FLOOR + (1.0 - DIFFUSION_FLOOR) * adv).clamp(0.0, 1.0)
}

/// Moisture gate: `smoothstep(0, s_on, saturation)`. A dry grain (`saturation ≈ 0`) doesn't extract;
/// the gate ramps to 1 as the grain wets past `s_on`.
#[inline]
pub fn wet_gate(saturation: f32, s_on: f32) -> f32 {
    if s_on <= EPS {
        return if saturation > 0.0 { 1.0 } else { 0.0 };
    }
    let t = (saturation / s_on).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Concentration-gradient driving force `max(1 − c/c_sat, 0)`: extraction slows as the local water
/// approaches saturation `c_sat`, and stops at it (a slow pour over-saturates a region).
#[inline]
pub fn driving(c: f32, c_sat: f32) -> f32 {
    if c_sat <= EPS {
        return 0.0;
    }
    (1.0 - c / c_sat).clamp(0.0, 1.0)
}

/// Bounded per-step release from a pool: `pool·(1 − e^{−k_eff·dt})`, clamped to `[0, pool]`. The
/// `(1 − e^{−k·dt})` factor is in `[0, 1)` for any non-negative `k_eff·dt`, so the release never
/// exceeds the remaining pool — no overshoot even at a large `dt`.
#[inline]
pub fn release(pool: f32, k_eff: f32, dt: f32) -> f32 {
    let k = k_eff.max(0.0);
    let frac = 1.0 - (-k * dt.max(0.0)).exp();
    (pool * frac).clamp(0.0, pool.max(0.0))
}

/// Split a grain's extractable solute into the fast and slow pools by `fast_fraction ∈ [0,1]`.
/// Conserves: `s_f + s_s == extractable`.
#[inline]
pub fn split(extractable: f32, fast_fraction: f32) -> (f32, f32) {
    let f = fast_fraction.clamp(0.0, 1.0);
    (extractable * f, extractable * (1.0 - f))
}

// --- Moroney double-porosity pour-over kinetics --------------------------------------------------

/// Surface-area scaling factor for fast broken-cell wash-off (`d_ref / d`, $1/d$ scaling).
#[inline]
pub fn surface_area_factor(d: f32, d_ref: f32) -> f32 {
    area_factor(d, d_ref)
}

/// Intragranular diffusion rate scaling factor (`(d_ref / d)²`, $1/d^2$ scaling from
/// $\tau_{\text{diff}} \propto R^2 / D_{\text{eff}}$). Independent of external flow velocity.
#[inline]
pub fn diffusion_rate_factor(d: f32, d_ref: f32) -> f32 {
    if d <= EPS {
        return 1.0;
    }
    let ratio = d_ref / d;
    ratio * ratio
}

/// Broken surface-cell shell fraction (fast-pool fraction) as a function of physical grind
/// diameter `d_um` (µm): `1 - (1 - min(2·d_cell / max(d_um, d_cell), 1))³`, clamped to `[0.15, 0.85]`.
///
/// Gives ~0.78 for 200 µm espresso, ~0.44 for 450 µm medium-fine, and ~0.27 for 800 µm coarse.
#[inline]
pub fn fast_fraction_for_grind(d_um: f32) -> f32 {
    let shell_ratio = (2.0 * COFFEE_CELL_DIAMETER_UM / d_um.max(COFFEE_CELL_DIAMETER_UM)).min(1.0);
    (1.0 - (1.0 - shell_ratio).powi(3)).clamp(0.15, 0.85)
}

/// Per-grain Moroney double-porosity solute state: broken surface-cell fast pool (`s_fast`),
/// intact interior-cell slow pool (`s_slow`), and intragranular pore concentration (`c_pore`).
#[derive(Clone, Copy, Debug, Default)]
pub struct MoroneyState {
    pub s_fast: f32,
    pub s_slow: f32,
    pub c_pore: f32,
}

/// Kinetic & local environment inputs for one [`moroney_pore_step`].
#[derive(Clone, Copy, Debug)]
pub struct MoroneyParams {
    pub k0_fast: f32,
    pub k0_slow: f32,
    pub k_pore_exch: f32,
    pub d_um: f32,
    pub d_ref_um: f32,
    pub temp: f32,
    pub ea_over_r: f32,
    pub t_ref: f32,
    pub c_sat: f32,
    pub u_rel: f32,
    pub u_half: f32,
    pub saturation: f32,
    pub s_on: f32,
    /// Liquid-grain contact factor from [`crate::models::degassing::gas_contact_factor`] ∈ `(0, 1]`.
    pub gas_contact: f32,
}

/// Output of one conservative [`moroney_pore_step`].
#[derive(Clone, Copy, Debug)]
pub struct MoroneyStep {
    pub next: MoroneyState,
    /// Total solute mass released into the external liquid (`from_fast + pore_to_external`).
    pub to_external: f32,
    /// Solute mass washed directly from the broken surface-cell fast pool to external liquid.
    pub from_fast: f32,
    /// Solute mass diffused from intact interior cells into intragranular pore water.
    pub from_slow_to_pore: f32,
    /// Solute mass flushed from intragranular pore water into external liquid.
    pub pore_to_external: f32,
}

/// Advance one conservative Moroney double-porosity step on a grain:
/// 1. Fast broken-cell wash-off (`k0_fast · (d_ref/d) · k_T · flux · driving(c_ext) · wet · gas_contact`)
///    moves solute directly to external water.
/// 2. Slow intact-cell internal diffusion (`k0_slow · (d_ref/d)² · k_T · driving(c_pore) · wet`)
///    moves solute into intragranular pore water `c_pore` (flow-independent, so bloom/pause builds up `c_pore`).
/// 3. Pore-to-external exchange (`k_pore_exch · (d_ref/d) · flux · wet · gas_contact`) flushes
///    excess `c_pore − c_ext` into the external water when fresh pour arrives.
///
/// Exact mass conservation: `(next.s_fast + next.s_slow + next.c_pore·v_pore) + to_external ==
/// (state.s_fast + state.s_slow + state.c_pore·v_pore)` for `v_pore > EPS`.
pub fn moroney_pore_step(
    state: MoroneyState,
    c_ext: f32,
    v_pore: f32,
    p: &MoroneyParams,
    dt: f32,
) -> MoroneyStep {
    let dt = dt.max(0.0);
    let k_t = arrhenius(p.temp, p.ea_over_r, p.t_ref);
    let area = surface_area_factor(p.d_um, p.d_ref_um);
    let diff = diffusion_rate_factor(p.d_um, p.d_ref_um);
    let flow = flux_factor(p.u_rel, p.u_half);
    let wet = wet_gate(p.saturation, p.s_on);
    let shield = p.gas_contact.clamp(0.0, 1.0);

    // 1. Fast broken-cell surface wash-off directly to external liquid.
    let k_fast = p.k0_fast * area * k_t * flow * driving(c_ext, p.c_sat) * wet * shield;
    let from_fast = release(state.s_fast, k_fast, dt);

    // 2. Slow intact-cell diffusion into intragranular pores (flow-independent, 1/d² scaling).
    let (from_slow_to_pore, c_pore_mid) = if v_pore > EPS {
        let k_slow = p.k0_slow * diff * k_t * driving(state.c_pore, p.c_sat) * wet;
        let raw_slow = release(state.s_slow, k_slow, dt);
        let pore_room = (p.c_sat - state.c_pore).max(0.0) * v_pore;
        let moved = raw_slow.min(pore_room);
        (moved, state.c_pore + moved / v_pore)
    } else {
        (0.0, state.c_pore)
    };

    // 3. Intragranular pore → external liquid exchange (flushed on fresh flow).
    let (pore_to_external, c_pore_next) = if v_pore > EPS {
        let k_exch = p.k_pore_exch.max(0.0) * area * flow * wet * shield;
        let frac = 1.0 - (-k_exch * dt).exp();
        let dc = (c_pore_mid - c_ext.max(0.0)).max(0.0);
        let flushed = (dc * v_pore * frac).clamp(0.0, c_pore_mid * v_pore);
        (flushed, (c_pore_mid - flushed / v_pore).max(0.0))
    } else {
        (0.0, c_pore_mid)
    };

    MoroneyStep {
        next: MoroneyState {
            s_fast: (state.s_fast - from_fast).max(0.0),
            s_slow: (state.s_slow - from_slow_to_pore).max(0.0),
            c_pore: c_pore_next,
        },
        to_external: from_fast + pore_to_external,
        from_fast,
        from_slow_to_pore,
        pore_to_external,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f32 = 1.0e-5;

    #[test]
    fn release_is_bounded_and_never_exceeds_the_pool() {
        let pool = 2.0;
        // huge dt → approaches but never exceeds the pool
        let huge = release(pool, 5.0, 1.0e6);
        assert!(huge <= pool + TOL && huge > pool - 0.01, "huge {huge}");
        // dt = 0 → nothing
        assert_eq!(release(pool, 5.0, 0.0), 0.0);
        // depleted pool → nothing
        assert_eq!(release(0.0, 5.0, 1.0 / 60.0), 0.0);
        // normal step → strictly between 0 and the pool
        let n = release(pool, 0.18, 1.0 / 60.0);
        assert!(n > 0.0 && n < pool);
    }

    #[test]
    fn arrhenius_is_one_at_ref_zero_at_zero_and_monotone_in_t() {
        let (ea, tr) = (4.0, 1.0);
        assert_eq!(arrhenius(0.0, ea, tr), 0.0, "0 at T=0");
        assert_eq!(arrhenius(-1.0, ea, tr), 0.0, "0 at negative T");
        assert!((arrhenius(tr, ea, tr) - 1.0).abs() < TOL, "1 at t_ref");
        assert!(arrhenius(1.2, ea, tr) > 1.0, "hotter extracts faster");
        assert!(arrhenius(0.8, ea, tr) < 1.0, "cooler extracts slower");
        // monotone increasing in T
        assert!(arrhenius(1.3, ea, tr) > arrhenius(1.1, ea, tr));
    }

    #[test]
    fn flux_has_diffusion_floor_at_rest_is_monotone_and_saturates() {
        let uh = 0.5;
        assert!((flux_factor(0.0, uh) - DIFFUSION_FLOOR).abs() < TOL);
        assert!(flux_factor(0.2, uh) > flux_factor(0.0, uh));
        assert!(flux_factor(1.0, uh) > flux_factor(0.2, uh)); // monotone
        assert!(flux_factor(1.0e6, uh) <= 1.0 && flux_factor(1.0e6, uh) > 0.99);
        // saturates → 1
    }

    #[test]
    fn wet_gate_dry_is_zero_wet_is_one() {
        let s_on = 0.1;
        assert_eq!(wet_gate(0.0, s_on), 0.0); // dry grain: no extraction
        assert!((wet_gate(0.2, s_on) - 1.0).abs() < TOL); // past s_on: full
        assert!(wet_gate(0.05, s_on) > 0.0 && wet_gate(0.05, s_on) < 1.0); // ramp
    }

    #[test]
    fn driving_is_one_at_zero_and_zero_at_saturation() {
        let c_sat = 0.08;
        assert!((driving(0.0, c_sat) - 1.0).abs() < TOL);
        assert_eq!(driving(c_sat, c_sat), 0.0);
        assert_eq!(driving(2.0 * c_sat, c_sat), 0.0); // clamped ≥0 above saturation
    }

    #[test]
    fn split_conserves_and_respects_fast_fraction() {
        let (sf, ss) = split(1.0, 0.3);
        assert!((sf + ss - 1.0).abs() < TOL);
        assert!((sf - 0.3).abs() < TOL && (ss - 0.7).abs() < TOL);
    }

    #[test]
    fn degenerate_params_stay_finite() {
        // extreme temperature: clamped exponent, finite
        assert!(arrhenius(1.0e6, 50.0, 1.0).is_finite());
        assert!(arrhenius(1.0e-9, 50.0, 1.0).is_finite());
        // u_half = 0: guarded divide
        assert!(flux_factor(1.0, 0.0).is_finite());
        // c_sat = 0: no driving (avoid divide)
        assert_eq!(driving(0.5, 0.0), 0.0);
        // d_p = 0: guarded
        assert!(area_factor(0.0, 0.45).is_finite());
    }

    #[test]
    fn moroney_grind_scaling_and_fast_fraction_ordering() {
        // Surface wash-off scales as 1/d; intragranular diffusion scales as 1/d².
        let a_fine = surface_area_factor(225.0, 450.0);
        let d_fine = diffusion_rate_factor(225.0, 450.0);
        assert!((a_fine - 2.0).abs() < TOL, "1/d scaling: {a_fine}");
        assert!((d_fine - 4.0).abs() < TOL, "1/d² scaling: {d_fine}");

        // Broken surface-cell fraction: espresso (200 µm) > medium (450 µm) > coarse (800 µm).
        let f_esp = fast_fraction_for_grind(200.0);
        let f_med = fast_fraction_for_grind(450.0);
        let f_crs = fast_fraction_for_grind(800.0);
        assert!((f_esp - 0.784).abs() < 0.01, "espresso {f_esp}");
        assert!((f_med - 0.444).abs() < 0.01, "medium {f_med}");
        assert!((f_crs - 0.271).abs() < 0.01, "coarse {f_crs}");
        assert!(f_esp > f_med && f_med > f_crs);
    }

    #[test]
    fn moroney_bloom_builds_pore_concentration_and_pulse_flushes_it() {
        let v_pore = 1.0;
        let mut p = MoroneyParams {
            k0_fast: 0.18,
            k0_slow: 0.018,
            k_pore_exch: DEFAULT_K_PORE_EXCH,
            d_um: 450.0,
            d_ref_um: 450.0,
            temp: 1.0,
            ea_over_r: 6.0,
            t_ref: 1.0,
            c_sat: 0.08,
            u_rel: 0.0, // stationary bloom pause
            u_half: 1.0,
            saturation: 0.8,
            s_on: 0.1,
            gas_contact: 1.0,
        };
        let mut st = MoroneyState {
            s_fast: 0.1,
            s_slow: 0.2,
            c_pore: 0.0,
        };
        let initial_solute = st.s_fast + st.s_slow + st.c_pore * v_pore;
        let mut exported = 0.0_f32;

        // During a zero-flow pause with saturated external water (c_ext = c_sat), slow diffusion
        // still builds up intragranular c_pore (flow-independent!).
        for _ in 0..60 {
            let step = moroney_pore_step(st, p.c_sat, v_pore, &p, 0.5);
            assert_eq!(step.from_fast, 0.0);
            assert_eq!(step.pore_to_external, 0.0);
            exported += step.to_external;
            st = step.next;
        }
        assert!(
            st.c_pore > 0.04,
            "bloom pause should build up c_pore via flow-independent diffusion, got {}",
            st.c_pore
        );

        // Next pour pulse arrives with fresh water (c_ext = 0, u_rel = 2.0) and flushes c_pore out!
        p.u_rel = 2.0;
        let flush = moroney_pore_step(st, 0.0, v_pore, &p, 1.0);
        exported += flush.to_external;
        let final_solute = flush.next.s_fast + flush.next.s_slow + flush.next.c_pore * v_pore;
        assert!(
            flush.pore_to_external > 0.005 && flush.next.c_pore < st.c_pore,
            "fresh pulse should flush c_pore: flushed={} c_pore {} -> {}",
            flush.pore_to_external,
            st.c_pore,
            flush.next.c_pore
        );
        assert!(
            (final_solute + exported - initial_solute).abs() < 1.0e-5,
            "Moroney step must conserve total solute mass: {} + {} vs {}",
            final_solute,
            exported,
            initial_solute
        );
    }
}
