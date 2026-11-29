//! Conservative cell-local transactions. Allocation is simultaneous within each pass:
//! each particle contributes a partition of its inventory, never its entire inventory
//! to every neighboring cell. Thus arbitrary overlap cannot overdraw a donor.

use glam::DVec3;

use crate::models::{degassing, extraction, wetting};

use super::core::MacSimulation;

type Bins = Vec<Vec<(usize, f64)>>;

impl MacSimulation {
    fn exchange_bins(&self) -> (Bins, Bins) {
        let mut water = vec![Vec::new(); self.grid.cells.len()];
        let mut grains = vec![Vec::new(); self.grid.cells.len()];
        for (i, p) in self.water.iter().enumerate() {
            for (c, w) in self.grid.stencil(p.position, None) {
                water[c].push((i, w));
            }
        }
        for (i, p) in self.grains.iter().enumerate() {
            for (c, w) in self.grid.stencil(p.position, None) {
                grains[c].push((i, w));
            }
        }
        (water, grains)
    }

    pub(super) fn exchange(&mut self, dt: f64) {
        if self.grains.is_empty() {
            return;
        }
        let (water, grains) = self.exchange_bins();
        if self.cfg.absorb_rate > 0.0 && !self.water.is_empty() {
            self.absorb(dt, &water, &grains);
        }
        if self.mats.freshness > 0.0 && self.mats.k_degas > 0.0 {
            self.degas(dt, &water, &grains);
        }
        if self.cfg.extract_rate > 0.0 {
            self.dissolve(dt, &water, &grains);
        }
        if self.cfg.mac.thermal_exchange && !self.water.is_empty() {
            self.exchange_heat(dt, &water, &grains);
        }
    }

    fn absorb(&mut self, dt: f64, water: &Bins, grains: &Bins) {
        let rho = self.rho();
        let demand: Vec<f64> = self
            .grains
            .iter()
            .map(|g| {
                wetting::absorb_demand(
                    g.absorbed as f32,
                    g.capacity as f32,
                    self.cfg.absorb_rate,
                    dt as f32,
                ) as f64
            })
            .enumerate()
            .map(|(i, v)| v.min((self.grains[i].capacity - self.grains[i].absorbed).max(0.0)))
            .collect();
        let mut removed = vec![0.0; self.water.len()];
        let mut gained = vec![(0.0, 0.0, 0.0, DVec3::ZERO); self.grains.len()];
        for (ws, gs) in water.iter().zip(grains) {
            let volume: f64 = ws.iter().map(|&(i, w)| w * self.water[i].volume).sum();
            let wanted: f64 = gs.iter().map(|&(i, w)| w * demand[i]).sum();
            if volume <= 0.0 || wanted <= 0.0 {
                continue;
            }
            let take = wanted.min(volume);
            let solute: f64 = ws.iter().map(|&(i, w)| w * self.water[i].solute).sum();
            let heat: f64 = ws.iter().map(|&(i, w)| w * self.water[i].heat).sum();
            let momentum: DVec3 = ws
                .iter()
                .map(|&(i, w)| w * self.water_mass(&self.water[i]) * self.water[i].velocity)
                .sum();
            for &(i, w) in ws {
                removed[i] += w * take / volume;
            }
            for &(i, w) in gs {
                let v = take * w * demand[i] / wanted;
                gained[i].0 += v;
                gained[i].1 += v / volume * solute;
                gained[i].2 += v / volume * heat;
                gained[i].3 += v / volume * momentum;
            }
        }
        for (p, fraction) in self.water.iter_mut().zip(removed) {
            let remaining = (1.0 - fraction).max(0.0);
            p.volume *= remaining;
            p.solute *= remaining;
            p.heat *= remaining;
        }
        for (g, (volume, solute, heat, momentum)) in self.grains.iter_mut().zip(gained) {
            let old_momentum = g.mass(rho) * g.velocity;
            g.absorbed += volume;
            g.retained_solute += solute;
            g.heat += heat;
            g.velocity = (old_momentum + momentum) / g.mass(rho);
        }
    }

    /// CO₂ bloom degassing: wetted fresh grains evolve CO₂ gas into local pores, gas rises
    /// buoyantly upward (+Y upwind) and vents at the free surface, updating cell `gas_sat`.
    fn degas(&mut self, dt: f64, water: &Bins, grains: &Bins) {
        let cell_vol = self.grid.h.powi(3);
        let nc = self.grid.cells.len();
        let mut cell_water = vec![0.0; nc];
        let mut cell_solid = vec![0.0; nc];
        let mut released_grain = vec![0.0; self.grains.len()];
        let mut gas_pre: Vec<f64> = self.grid.cells.iter().map(|c| c.gas).collect();

        for (c_idx, (ws, gs)) in water.iter().zip(grains).enumerate() {
            let vol_w: f64 = ws.iter().map(|&(i, w)| w * self.water[i].volume).sum();
            let vol_s: f64 = gs
                .iter()
                .map(|&(i, w)| w * self.grain_volume(&self.grains[i]))
                .sum();
            cell_water[c_idx] = vol_w;
            cell_solid[c_idx] = vol_s;
            if gs.is_empty() {
                continue;
            }
            let pore_sat = (vol_w / (cell_vol - vol_s).max(1e-12)).clamp(0.0, 1.0);
            for &(i, w) in gs {
                let g = &self.grains[i];
                if g.gas_rem <= 0.0 {
                    continue;
                }
                let wetted =
                    extraction::wet_gate(g.moisture().max(pore_sat) as f32, self.mats.s_on);
                if wetted <= 0.0 {
                    continue;
                }
                let t = g.heat / self.grain_heat_capacity(g).max(1e-30);
                let arr =
                    extraction::arrhenius(t as f32, self.mats.ea_over_r, self.mats.t_ref) as f64;
                let rate = self.mats.k_degas.max(0.0) as f64 * arr * (wetted as f64) * dt.max(0.0);
                let dg = w * (g.gas_rem * -(-rate).exp_m1()).clamp(0.0, g.gas_rem);
                released_grain[i] += dg;
                gas_pre[c_idx] += dg * g.dry_volume;
            }
        }
        for (g, dg) in self.grains.iter_mut().zip(released_grain) {
            g.gas_rem = (g.gas_rem - dg).max(0.0);
        }

        // Upwind buoyant rise (+Y) and free-surface venting.
        let g_mag = DVec3::from_array(self.scene.gravity.map(f64::from)).length();
        let v_rise = if g_mag > 1e-12 {
            0.45 * (g_mag * self.mats.grain_diameter as f64).sqrt()
        } else {
            0.0
        };
        let alpha_rise = (v_rise * dt / self.grid.h).clamp(0.0, 0.5);
        let [nx, ny, nz] = self.grid.dims;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let idx = (z * ny + y) * nx + x;
                    let in_flux = if y > 0 {
                        alpha_rise * gas_pre[(z * ny + (y - 1)) * nx + x]
                    } else {
                        0.0
                    };
                    let mut g_new = (gas_pre[idx] * (1.0 - alpha_rise) + in_flux).max(0.0);
                    let w_v = cell_water[idx];
                    let s_v = cell_solid[idx];
                    if w_v <= 1e-12 && s_v <= 1e-12 {
                        // Open air above bed: instant atmospheric venting.
                        g_new = 0.0;
                    } else if s_v <= 1e-12 {
                        // Free water above bed: rapid bubble escape.
                        g_new *= (-4.0 * dt).exp();
                    }
                    let pore_vol = (cell_vol - s_v).max(0.05 * cell_vol);
                    g_new = g_new.min(pore_vol);
                    self.grid.cells[idx].gas = g_new;
                    self.grid.cells[idx].gas_sat = (g_new / pore_vol).clamp(0.0, 1.0);
                }
            }
        }
    }

    /// Moroney double-porosity extraction:
    /// 1. Fast broken-cell wash-off (`1/d * flux * arr * driving(c_ext) * wet * gas_contact`) -> external water.
    /// 2. Slow interior diffusion (`1/d² * arr * driving(c_pore) * wet`, flow-independent) -> grain `retained_solute`.
    /// 3. Pore-to-external flush (`k_pore_exch * (1/d) * flux * wet * gas_contact * (c_pore - c_ext)`) -> external water.
    fn dissolve(&mut self, dt: f64, water: &Bins, grains: &Bins) {
        let rho = self.rho();
        let cell_vol = self.grid.h.powi(3);
        let mut lost_fast = vec![0.0; self.grains.len()];
        let mut moved_slow = vec![0.0; self.grains.len()];
        let mut flushed_pore = vec![0.0; self.grains.len()];
        let mut gained = vec![(0.0, 0.0, DVec3::ZERO); self.water.len()];
        let c_sat = (self.mats.c_sat as f64).clamp(0.0, 0.99);
        let d_um = self.mats.grind_diameter_um;
        let d_ref_um = extraction::DEFAULT_GRIND_DIAMETER_UM;
        let area_um = extraction::surface_area_factor(d_um, d_ref_um) as f64;
        let diff_um = extraction::diffusion_rate_factor(d_um, d_ref_um) as f64;
        let gas_active = self.mats.freshness > 0.0 && self.mats.k_degas > 0.0;

        for (c_idx, (ws, gs)) in water.iter().zip(grains).enumerate() {
            if gs.is_empty() {
                continue;
            }
            let volume: f64 = ws.iter().map(|&(i, w)| w * self.water[i].volume).sum();
            let solid_vol: f64 = gs
                .iter()
                .map(|&(i, w)| w * self.grain_volume(&self.grains[i]))
                .sum();
            let pore_sat = (volume / (cell_vol - solid_vol).max(1e-12)).clamp(0.0, 1.0);
            let has_liquid = volume > 1e-30;
            let solute: f64 = if has_liquid {
                ws.iter().map(|&(i, w)| w * self.water[i].solute).sum()
            } else {
                0.0
            };
            let liq_mass = rho * volume + solute;
            let concentration = if has_liquid { solute / liq_mass } else { 0.0 };
            let room = if has_liquid {
                (c_sat / (1.0 - c_sat) * rho * volume - solute).max(0.0)
            } else {
                0.0
            };
            let velocity: DVec3 = if has_liquid {
                ws.iter()
                    .map(|&(i, w)| w * self.water_mass(&self.water[i]) * self.water[i].velocity)
                    .sum::<DVec3>()
                    / liq_mass.max(1e-30)
            } else {
                DVec3::ZERO
            };
            let gas_contact = if gas_active {
                degassing::gas_contact_factor(
                    self.grid.cells[c_idx].gas_sat as f32,
                    degassing::GAS_SHIELD_ALPHA,
                ) as f64
            } else {
                1.0
            };

            let mut ext_requests = Vec::with_capacity(gs.len());
            let mut total_ext = 0.0;
            for &(i, w) in gs {
                let g = &self.grains[i];
                let t = g.heat / self.grain_heat_capacity(g).max(1e-30);
                let arr =
                    extraction::arrhenius(t as f32, self.mats.ea_over_r, self.mats.t_ref) as f64;
                let wet =
                    extraction::wet_gate(g.moisture().max(pore_sat) as f32, self.mats.s_on) as f64;
                if wet <= 0.0 || arr <= 0.0 {
                    continue;
                }
                // Step 2: Slow interior diffusion into intragranular pore water (flow-independent, 1/d²).
                let v_pore = rho * g.absorbed;
                let (from_slow, c_pore_mid) = if v_pore > 1e-6 {
                    let c_pore = g.retained_solute / v_pore;
                    let k_slow = self.cfg.extract_rate as f64
                        * self.mats.k0_slow as f64
                        * diff_um
                        * arr
                        * extraction::driving(c_pore as f32, self.mats.c_sat) as f64
                        * wet;
                    let raw_slow = (g.slow * -(-k_slow.max(0.0) * dt).exp_m1()).clamp(0.0, g.slow);
                    let pore_room = (c_sat - c_pore).max(0.0) * v_pore;
                    let moved = raw_slow.min(pore_room);
                    (moved, c_pore + moved / v_pore)
                } else {
                    (0.0, 0.0)
                };
                moved_slow[i] += w * from_slow;

                if !has_liquid || room <= 0.0 {
                    continue;
                }
                let flow = extraction::flux_factor(
                    (velocity - g.velocity).length() as f32,
                    self.mats.u_half,
                ) as f64;
                // Step 1: Fast broken-cell surface wash-off directly to external liquid (1/d).
                let k_fast = self.cfg.extract_rate as f64
                    * self.mats.k0_fast as f64
                    * area_um
                    * arr
                    * flow
                    * extraction::driving(concentration as f32, self.mats.c_sat) as f64
                    * wet
                    * gas_contact;
                let from_fast = w * (g.fast * -(-k_fast.max(0.0) * dt).exp_m1()).clamp(0.0, g.fast);
                // Step 3: Intragranular pore -> external liquid washout (1/d).
                let pore_to_ext = if v_pore > 1e-6 {
                    let k_exch = self.cfg.extract_rate as f64
                        * (self.mats.k_pore_exch.max(0.0) as f64)
                        * area_um
                        * flow
                        * wet
                        * gas_contact;
                    let frac = -(-k_exch.max(0.0) * dt).exp_m1();
                    let dc = (c_pore_mid - concentration.max(0.0)).max(0.0);
                    w * (dc * v_pore * frac).clamp(0.0, c_pore_mid * v_pore)
                } else {
                    0.0
                };
                let sum_ext = from_fast + pore_to_ext;
                if sum_ext > 0.0 {
                    total_ext += sum_ext;
                    ext_requests.push((i, from_fast, pore_to_ext));
                }
            }
            if total_ext <= 0.0 {
                continue;
            }
            let scale = (room / total_ext).min(1.0);
            let mut heat = 0.0;
            let mut momentum = DVec3::ZERO;
            for (i, r_fast, r_pore) in ext_requests {
                let df = scale * r_fast;
                let dp = scale * r_pore;
                let amount = df + dp;
                lost_fast[i] += df;
                flushed_pore[i] += dp;
                let g = &self.grains[i];
                heat += amount * self.mats.cp_grain as f64 * g.heat
                    / self.grain_heat_capacity(g).max(1e-30);
                momentum += amount * g.velocity;
            }
            for &(i, w) in ws {
                let share = w * self.water[i].volume / volume;
                gained[i].0 += share * total_ext * scale;
                gained[i].1 += share * heat;
                gained[i].2 += share * momentum;
            }
        }
        let cp = self.mats.cp_grain as f64;
        let temperatures: Vec<f64> = self
            .grains
            .iter()
            .map(|g| g.heat / self.grain_heat_capacity(g).max(1e-30))
            .collect();
        for (i, g) in self.grains.iter_mut().enumerate() {
            let df = lost_fast[i];
            let ds = moved_slow[i];
            let dp = flushed_pore[i];
            g.fast = (g.fast - df).max(0.0);
            g.slow = (g.slow - ds).max(0.0);
            g.retained_solute = (g.retained_solute + ds - dp).max(0.0);
            g.heat -= (df + dp) * cp * temperatures[i];
        }
        for (p, (solute, heat, momentum)) in self.water.iter_mut().zip(gained) {
            let old_momentum = (rho * p.volume + p.solute) * p.velocity;
            p.solute += solute;
            p.heat += heat;
            if rho * p.volume + p.solute > 0.0 {
                p.velocity = (old_momentum + momentum) / (rho * p.volume + p.solute);
            }
        }
    }

    fn exchange_heat(&mut self, dt: f64, water: &Bins, grains: &Bins) {
        let wc: Vec<f64> = self
            .water
            .iter()
            .map(|p| self.water_heat_capacity(p))
            .collect();
        let gc: Vec<f64> = self
            .grains
            .iter()
            .map(|g| self.grain_heat_capacity(g))
            .collect();
        let mut dw = vec![0.0; wc.len()];
        let mut dg = vec![0.0; gc.len()];
        for (ws, gs) in water.iter().zip(grains) {
            let cw: f64 = ws.iter().map(|&(i, w)| w * wc[i]).sum();
            let cg: f64 = gs.iter().map(|&(i, w)| w * gc[i]).sum();
            if cw <= 0.0 || cg <= 0.0 {
                continue;
            }
            let tw = ws.iter().map(|&(i, w)| w * self.water[i].heat).sum::<f64>() / cw;
            let tg = gs
                .iter()
                .map(|&(i, w)| w * self.grains[i].heat)
                .sum::<f64>()
                / cg;
            // Mass/contact-scaled thermal relaxation: scales with reduced cell heat capacity
            // c_red = cw*cg/(cw+cg) so equilibration time tau = 1/kappa is invariant under grid
            // refinement and parcel mass scaling, never overshoots, and conserves enthalpy.
            let c_red = cw * cg / (cw + cg);
            let q = c_red * (tg - tw) * (1.0 - (-self.mats.kappa.max(0.0) as f64 * dt).exp());
            for &(i, w) in ws {
                dw[i] += q * w * wc[i] / cw;
            }
            for &(i, w) in gs {
                dg[i] -= q * w * gc[i] / cg;
            }
        }
        for (p, q) in self.water.iter_mut().zip(dw) {
            p.heat += q;
        }
        for (g, q) in self.grains.iter_mut().zip(dg) {
            g.heat += q;
        }
    }
}
