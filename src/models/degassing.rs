//! CO₂ bloom degassing and Corey relative-permeability model shared by solvers.
//!
//! Freshly roasted coffee retains pressurized CO₂ inside its cellular matrix. When hot water wets
//! the bed, gas evolves into the pore space (`degas_release`), displacing water (reducing water
//! saturation `S_w = 1 - S_g`), lowering hydraulic conductivity via Corey's relative-permeability
//! power law (`corey_rel_perm`), and partially shielding grain surfaces from liquid extraction
//! (`gas_contact_factor`). As gas vents during the bloom (~35–45 s), permeability and surface
//! contact recover.

/// Default initial dimensionless CO₂ gas inventory per grain for a fresh roast (`freshness = 1.0`).
/// Stale coffee (~`freshness = 0.2`) carries proportionally less gas and produces a muted bloom.
pub const DEFAULT_GAS_INITIAL: f32 = 1.0;

/// Default CO₂ degassing rate constant (1/s) at reference brew temperature (~17 s e-folding,
/// ~35–45 s bloom duration).
pub const DEFAULT_K_DEGAS: f32 = 0.06;

/// Corey relative-permeability exponent for the wetting (water) phase: `k_rw(S_w) = S_w^n`.
/// At `n = 3.0`, 20–35% trapped gas (`S_w ∈ [0.65, 0.80]`) cuts permeability by ~2–3.6×.
pub const COREY_EXPONENT: f32 = 3.0;

/// Lower floor on relative permeability so extreme gas buildup slows percolation sharply without
/// causing singular Darcy drag or completely freezing drainage.
pub const K_REL_MIN: f32 = 0.05;

/// Surface-shielding strength `α` of trapped pore gas: `contact = clamp(1 − α·S_g, 0.15, 1.0)`.
pub const GAS_SHIELD_ALPHA: f32 = 0.65;

/// Minimum liquid-grain contact factor under full gas shielding.
pub const GAS_CONTACT_MIN: f32 = 0.15;

/// Initial per-grain CO₂ gas inventory scaled by coffee `freshness ∈ [0, 1]`.
#[inline]
pub fn initial_gas(freshness: f32) -> f32 {
    DEFAULT_GAS_INITIAL * freshness.clamp(0.0, 1.0)
}

/// Bounded per-step CO₂ gas release from a grain:
/// `gas_rem · (1 − exp(−k_degas · temp_factor · wetted · dt))`.
///
/// Zero when dry (`wetted == 0`) or depleted (`gas_rem == 0`), never exceeds `gas_rem` at any `dt`,
/// and accelerates with temperature (`temp_factor`, e.g. Arrhenius factor).
#[inline]
pub fn degas_release(gas_rem: f32, wetted: f32, temp_factor: f32, k_degas: f32, dt: f32) -> f32 {
    let g = gas_rem.max(0.0);
    let w = wetted.clamp(0.0, 1.0);
    let r = k_degas.max(0.0) * temp_factor.max(0.0) * w * dt.max(0.0);
    (g * (1.0 - (-r).exp())).clamp(0.0, g)
}

/// Corey wetting-phase relative permeability: `max(clamp(S_w, 0, 1)^exponent, K_REL_MIN)`.
///
/// Reduces effective bed permeability (`k_eff = k_sat · corey_rel_perm(1 - S_g, COREY_EXPONENT)`)
/// when evolved CO₂ occupies pore space during bloom.
#[inline]
pub fn corey_rel_perm(s_water: f32, exponent: f32) -> f32 {
    s_water
        .clamp(0.0, 1.0)
        .powf(exponent.max(0.0))
        .max(K_REL_MIN)
}

/// Liquid-grain contact factor under pore gas saturation `s_gas ∈ [0, 1]`:
/// `clamp(1 − alpha · clamp(s_gas, 0, 1), 0.15, 1.0)`.
///
/// Gas bubbles partially shield the grain surface during early bloom and release as CO₂ vents.
#[inline]
pub fn gas_contact_factor(s_gas: f32, alpha: f32) -> f32 {
    (1.0 - alpha.max(0.0) * s_gas.clamp(0.0, 1.0)).clamp(GAS_CONTACT_MIN, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f32 = 1.0e-5;

    #[test]
    fn initial_gas_scales_with_freshness() {
        assert!((initial_gas(1.0) - DEFAULT_GAS_INITIAL).abs() < TOL);
        assert!((initial_gas(0.2) - 0.2 * DEFAULT_GAS_INITIAL).abs() < TOL);
        assert_eq!(initial_gas(0.0), 0.0);
        assert!((initial_gas(2.0) - DEFAULT_GAS_INITIAL).abs() < TOL);
        assert_eq!(initial_gas(-0.5), 0.0);
    }

    #[test]
    fn degas_release_is_bounded_and_requires_wetting() {
        assert_eq!(degas_release(1.0, 0.0, 1.0, DEFAULT_K_DEGAS, 1.0), 0.0);
        assert_eq!(degas_release(0.0, 1.0, 1.0, DEFAULT_K_DEGAS, 1.0), 0.0);
        assert_eq!(degas_release(1.0, 1.0, 1.0, DEFAULT_K_DEGAS, 0.0), 0.0);

        let cool = degas_release(1.0, 1.0, 0.6, DEFAULT_K_DEGAS, 1.0);
        let hot = degas_release(1.0, 1.0, 1.2, DEFAULT_K_DEGAS, 1.0);
        assert!(hot > cool && cool > 0.0, "hot {hot} > cool {cool} > 0");

        let huge = degas_release(0.8, 1.0, 1.0, DEFAULT_K_DEGAS, 1.0e6);
        assert!(huge <= 0.8 + TOL && huge > 0.79, "bounded release: {huge}");

        // Fresh roast releases more total CO₂ than stale coffee under identical wetting.
        let fresh_rel = degas_release(initial_gas(1.0), 1.0, 1.0, DEFAULT_K_DEGAS, 10.0);
        let stale_rel = degas_release(initial_gas(0.2), 1.0, 1.0, DEFAULT_K_DEGAS, 10.0);
        assert!(fresh_rel > 4.0 * stale_rel);
    }

    #[test]
    fn corey_rel_perm_is_monotone_reduces_in_bloom_and_respects_floor() {
        assert!((corey_rel_perm(1.0, COREY_EXPONENT) - 1.0).abs() < TOL);
        assert!((corey_rel_perm(0.0, COREY_EXPONENT) - K_REL_MIN).abs() < TOL);

        // 20–35% trapped gas → 2–4× permeability drop (k_r in [0.25, 0.52]).
        let kr_20 = corey_rel_perm(0.80, COREY_EXPONENT);
        let kr_35 = corey_rel_perm(0.65, COREY_EXPONENT);
        assert!((0.45..=0.55).contains(&kr_20), "20% gas kr={kr_20}");
        assert!((0.25..=0.30).contains(&kr_35), "35% gas kr={kr_35}");
        assert!(kr_20 > kr_35);

        // Monotonicity across [0, 1].
        let mut prev = corey_rel_perm(0.0, COREY_EXPONENT);
        for i in 1..=20 {
            let sw = i as f32 / 20.0;
            let kr = corey_rel_perm(sw, COREY_EXPONENT);
            assert!(kr >= prev - TOL && kr >= K_REL_MIN - TOL);
            prev = kr;
        }
    }

    #[test]
    fn gas_contact_factor_shields_early_bloom_and_recovers_as_gas_vents() {
        let dry_gas_free = gas_contact_factor(0.0, GAS_SHIELD_ALPHA);
        let bloom_peak = gas_contact_factor(0.5, GAS_SHIELD_ALPHA);
        let full_gas = gas_contact_factor(1.0, GAS_SHIELD_ALPHA);
        assert!((dry_gas_free - 1.0).abs() < TOL);
        assert!(bloom_peak < dry_gas_free && bloom_peak > full_gas);
        assert!((full_gas - (1.0 - GAS_SHIELD_ALPHA)).abs() < TOL);
        // Floor check for aggressive alpha > 1.
        assert!((gas_contact_factor(1.0, 2.0) - GAS_CONTACT_MIN).abs() < TOL);
    }
}
