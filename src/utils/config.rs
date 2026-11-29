//! Solver/simulation configuration: the deterministic seed + solver numerics.

/// Declarative configuration handed to a solver at build time.
///
/// Carries the deterministic `seed` (determinism is load-bearing for reproducible runs and
/// fair cross-solver comparison) and solver numerics for the primary Unified Two-Field MLS-MPM
/// (`twofield`) solver and the staggered-grid `mac` / `mac_gpu` reference solvers. Physical
/// material params live in [`crate::models::Materials`]; scene geometry/gravity live in
/// [`crate::engine::Scene`].
#[derive(Clone, Debug)]
pub struct Config {
    pub seed: u64,

    /// Numerics for the independent MAC porous-mixture reference solver (`mac` / `mac_gpu`).
    pub mac: crate::solvers::mac::MacConfig,

    // --- stability / seeding ---
    /// Velocity clamp `‖v‖ ≤ max_speed` (CFL + anti-blow-up backstop).
    pub max_speed: f32,
    /// Initial position jitter as a fraction of particle spacing (breaks lattice symmetry).
    pub seed_jitter: f32,

    // --- water/bed coupling (shared) ---
    /// Solid-fraction packing clamp on `α_s` (~0.64 random close packing).
    pub packing_limit: f32,
    /// Reduced-unit Darcy drag scale multiplying `150·(1−ε)²/(ε³·d²)`.
    pub drag_scale: f32,
    /// Two-field dynamic solid phase gate: when `true`, the granular bed runs Klar Drucker-Prager
    /// elastoplasticity + compaction cap (`solvers/twofield/plasticity.wgsl`); `false` keeps a
    /// kinematically frozen skeleton for isolated percolation tests.
    pub solid_dynamics: bool,

    // --- wetting / extraction / fines gates ---
    /// Absorption rate constant `k_abs` (1/s) in the bounded uptake `(1−e^{−k·dt})`.
    pub absorb_rate: f32,
    /// Remaining-volume floor: a water particle is deactivated only when `f_w ≤ this`.
    pub absorb_roundoff: f32,
    /// Extraction/thermal opt-in gate. `0` disables dissolution kinetics.
    pub extract_rate: f32,
    /// Fines erosion/deposition rate scale + opt-in gate (1/s). `0` disables fines migration.
    pub fines_rate: f32,

    // --- pour emission (spout settings) ---
    /// Pour spout nozzle radius (scene units). With `discharge_coeff` it sets the effective
    /// flux area `A_eff = π·r²·discharge_coeff`.
    pub nozzle_radius: f32,
    /// Orifice discharge coefficient `∈ (0,1]` (vena-contracta loss). Folded into `A_eff`.
    pub discharge_coeff: f32,

    // --- two-field infiltration & effective-stress coupling ---
    /// Two-field moisture phase-change absorption gate + rate `k_abs` (1/s, reduced sim units).
    pub tf_absorb_rate: f32,
    /// Two-field wetting-front capillary suction body force (Green–Ampt magnitude, reduced units).
    pub tf_suction_accel: f32,
    /// Two-field bloom delay (reduced sim seconds): ramps hydrophobic dry grains to wet uptake.
    pub tf_bloom_delay: f32,
    /// Two-field phase-selective filter floor: water drains through the y-min face, solids retained.
    pub tf_filter_floor: bool,
    /// Two-field wet-cohesion peak `c_max` (stress units) fed into Drucker-Prager yield apex.
    pub tf_wet_cohesion: f32,
    /// Saturation at which the wet-cohesion bump peaks (`models::cohesion::for_saturation`).
    pub tf_cohesion_speak: f32,

    // --- two-field surface-weighted velocity-averaging dissipation (`g2p_water`) ---
    /// Free-surface smoothing strength `c` in `v = mix(v_own, v_grid, c)`. `1.0` = pure PIC.
    pub tf_flip_c_surface: f32,
    /// Local-density gate (units of rest-packed cell) above which bulk dissipation ramps in.
    pub tf_flip_density_gate: f32,
    /// Merge-discriminator scale (compressive-`div` / approach term). `≤ 0` disables it.
    pub tf_flip_div_scale: f32,
    /// Separate water/splash velocity cap. `≤ 0` falls back to global `max_speed`.
    pub tf_flip_water_splash_cap: f32,
    /// Two-field tempered density-target divisor `K` (`≤ 0` keeps legacy 30-frame relief +
    /// single-normal wall BC; `> 0`, e.g. `6.0`, enables multi-normal cup/cone wall BCs and crisp
    /// `e/(K·dt)` incompressible water response).
    pub tf_density_rate_k: f32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            mac: crate::solvers::mac::MacConfig::default(),
            seed: 0x00C0_FFEE_5EED,
            max_speed: 50.0,
            seed_jitter: 0.1,
            packing_limit: 0.64,
            drag_scale: 0.30,
            solid_dynamics: false,
            absorb_rate: 0.0,
            absorb_roundoff: 1.0e-3,
            extract_rate: 0.0,
            fines_rate: 0.0,
            nozzle_radius: 0.5,
            discharge_coeff: 1.0,
            tf_absorb_rate: 0.0,
            tf_suction_accel: 0.0,
            tf_bloom_delay: 0.0,
            tf_filter_floor: false,
            tf_wet_cohesion: 0.0,
            tf_cohesion_speak: 0.4,
            tf_flip_c_surface: 1.0,
            tf_flip_density_gate: 0.5,
            tf_flip_div_scale: 0.0,
            tf_flip_water_splash_cap: 0.0,
            tf_density_rate_k: 0.0,
        }
    }
}
