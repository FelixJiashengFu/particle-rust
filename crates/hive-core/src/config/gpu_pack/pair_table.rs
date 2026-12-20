//! GPU pairwise interaction table packing and shared invariant precomputation.

use crate::gpu_types::{
    PairInteractionGpu, PAIR_BUCKINGHAM, PAIR_GAUSSIAN, PAIR_HARMONIC, PAIR_LENNARD_JONES,
    PAIR_MIE, PAIR_MORSE, PAIR_STILLINGER_WEBER, PAIR_TERSOFF_SIMPLE, PAIR_WCA, PAIR_YUKAWA,
};
use crate::potentials::{mie_validated_norm, yukawa_v_shift, PairCutoff};

use super::super::reflection::{get_param_any, get_param_opt};
use super::super::schema::{ForceKind, PairwiseForceRule, SimulationConfig};
use super::super::MAX_SPECIES_COUNT;

impl SimulationConfig {
    pub fn to_gpu_pair_table(&self) -> Vec<PairInteractionGpu> {
        self.try_to_gpu_pair_table()
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// Builds the `n * n` GPU pairwise interaction table with species-limit and overflow guards.
    pub fn try_to_gpu_pair_table(&self) -> anyhow::Result<Vec<PairInteractionGpu>> {
        let n = self.particles.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if n > MAX_SPECIES_COUNT {
            anyhow::bail!(
                "Species count ({n}) exceeds the maximum allowed species count ({MAX_SPECIES_COUNT})."
            );
        }
        let total = n
            .checked_mul(n)
            .ok_or_else(|| anyhow::anyhow!("Pair table size overflow for {n} species."))?;
        let mut table = Vec::new();
        table.try_reserve_exact(total).map_err(|e| {
            anyhow::anyhow!("Failed to allocate pair table for {n} species ({total} entries): {e}")
        })?;
        table.resize(total, PairInteractionGpu::default());

        self.pack_pairwise_rules(&mut table, n);
        self.pack_stillinger_weber_rules(&mut table, n);
        self.pack_bond_rules(&mut table, n);
        precompute_pair_invariants(&mut table);

        Ok(table)
    }

    fn pack_pairwise_rules(&self, table: &mut [PairInteractionGpu], n: usize) {
        for rule in &self.pairwise {
            let (Some(a), Some(b)) = (
                self.species_index(&rule.pair[0]),
                self.species_index(&rule.pair[1]),
            ) else {
                continue;
            };
            let qa = self.particles[a].def.charge;
            let qb = self.particles[b].def.charge;
            for idx in symmetric_pair_indices(n, a, b) {
                pack_pairwise_rule(
                    &mut table[idx],
                    rule,
                    qa,
                    qb,
                    self.simulation.cutoff_r,
                    self.simulation.cutoff_d,
                );
            }
        }
    }

    fn pack_stillinger_weber_rules(&self, table: &mut [PairInteractionGpu], n: usize) {
        // Stillinger-Weber parameters apply to matching triplets or globally across species
        for rule in &self.three_body {
            if rule.kind != ForceKind::StillingerWeber {
                continue;
            }
            let sw_two = [
                get_param_any(&rule.params, &["epsilon"], 1.0),
                get_param_any(&rule.params, &["sigma"], 2.0),
                get_param_any(&rule.params, &["a", "a_cut", "cutoffFactor"], 1.8),
                get_param_any(&rule.params, &["A", "bigA"], 7.049_556),
            ];
            let sw_three = [
                get_param_any(&rule.params, &["B", "bigB"], 0.602_224_6),
                get_param_any(&rule.params, &["p"], 4.0),
                get_param_any(&rule.params, &["q"], 0.0),
                get_param_any(&rule.params, &["lambda"], 21.0),
            ];
            let sw_gamma = get_param_any(&rule.params, &["gamma"], 1.2);
            let sw_cos_theta0 =
                get_param_any(&rule.params, &["cosTheta0", "cos_theta0"], -1.0 / 3.0);

            let apply_sw = |entry: &mut PairInteractionGpu| {
                entry.meta[0] |= PAIR_STILLINGER_WEBER;
                entry.sw_two = sw_two;
                entry.sw_three = sw_three;
                entry.sw_angle[0] = sw_gamma;
                entry.sw_angle[1] = sw_cos_theta0;
            };

            match &rule.triplet {
                None => {
                    for entry in table.iter_mut() {
                        apply_sw(entry);
                    }
                }
                Some([t0, t1, t2]) => {
                    if let (Some(i0), Some(i1), Some(i2)) = (
                        self.species_index(t0),
                        self.species_index(t1),
                        self.species_index(t2),
                    ) {
                        for arm in [i1, i2] {
                            for idx in symmetric_pair_indices(n, i0, arm) {
                                apply_sw(&mut table[idx]);
                            }
                        }
                    }
                }
            }
        }
    }

    fn pack_bond_rules(&self, table: &mut [PairInteractionGpu], n: usize) {
        // Bond visualization rules
        for bond in self.resolve_bond_rules() {
            for idx in symmetric_pair_indices(n, bond.species_a, bond.species_b) {
                let entry = &mut table[idx];
                entry.meta[1] = bond.style.to_u32();
                entry.meta[2] = 1;
                entry.bond_params = [bond.cutoff, bond.radius, 0.0, 0.0];
                entry.bond_color = bond.color;
            }
        }
    }
}

fn symmetric_pair_indices(n: usize, a: usize, b: usize) -> impl Iterator<Item = usize> {
    Some(a * n + b)
        .into_iter()
        .chain((a != b).then_some(b * n + a))
}

fn pack_pairwise_rule(
    entry: &mut PairInteractionGpu,
    rule: &PairwiseForceRule,
    qa: f32,
    qb: f32,
    default_cutoff_r: f32,
    default_cutoff_d: f32,
) {
    let p = &rule.params;
    match rule.kind {
        ForceKind::LennardJones => {
            entry.meta[0] |= PAIR_LENNARD_JONES;
            entry.lj_wca[0] = get_param_any(p, &["sigma"], 1.0);
            entry.lj_wca[1] = get_param_any(p, &["epsilon"], 1.0);
            // Reuse a reserved lane without changing the 240-byte shader ABI.
            entry.harm_gauss[2] = get_param_any(p, &["shiftedForceCutoff"], 0.0);
        }
        ForceKind::Wca => {
            entry.meta[0] |= PAIR_WCA;
            entry.lj_wca[2] = get_param_any(p, &["sigma"], 1.0);
            entry.lj_wca[3] = get_param_any(p, &["epsilon"], 1.0);
        }
        ForceKind::Morse => {
            entry.meta[0] |= PAIR_MORSE;
            entry.morse = [
                get_param_any(p, &["De", "de"], 1.0),
                get_param_any(p, &["a", "alpha"], 1.0),
                get_param_any(p, &["re", "r0"], 1.0),
                0.0,
            ];
        }
        ForceKind::TersoffSimple => {
            entry.meta[0] |= PAIR_TERSOFF_SIMPLE;
            entry.tersoff_a = [
                get_param_any(p, &["A", "a"], 3264.7),
                get_param_any(p, &["B", "b"], 95.373),
                get_param_any(p, &["lambda1", "lambda_1"], 3.2394),
                get_param_any(p, &["lambda2", "lambda_2"], 1.3258),
            ];
            entry.tersoff_b = [
                get_param_any(p, &["beta"], 0.33675),
                get_param_any(p, &["n"], 22.956),
                get_param_any(p, &["cutoffR", "cutoffStart", "cutoff_r"], default_cutoff_r),
                get_param_any(p, &["cutoffD", "cutoffEnd", "cutoff_d"], default_cutoff_d),
            ];
        }
        ForceKind::Yukawa => {
            entry.meta[0] |= PAIR_YUKAWA;
            let strength = get_param_opt(p, &["strength", "A", "amplitude"])
                .unwrap_or_else(|| get_param_any(p, &["k", "coulombK", "ke"], 1.0) * qa * qb);
            entry.yukawa_harm[0] = strength;
            entry.yukawa_harm[1] = get_param_any(p, &["kappa", "screening"], 0.0);
            entry.yukawa_harm[2] = get_param_any(p, &["cutoff", "rcut"], 0.0);
        }
        ForceKind::Harmonic => {
            entry.meta[0] |= PAIR_HARMONIC;
            entry.yukawa_harm[3] = get_param_any(p, &["k", "stiffness"], 10.0);
            entry.harm_gauss[0] = get_param_any(p, &["r0", "re"], 2.0);
            entry.harm_gauss[1] = get_param_any(p, &["cutoff", "rcut"], 0.0);
        }
        ForceKind::Gaussian => {
            entry.meta[0] |= PAIR_GAUSSIAN;
            entry.gaussian = [
                get_param_any(p, &["A", "a", "amplitude", "epsilon"], 1.0),
                get_param_any(p, &["sigma", "width"], 1.0),
                get_param_any(p, &["r0", "center"], 0.0),
                0.0,
            ];
        }
        ForceKind::Mie => {
            entry.meta[0] |= PAIR_MIE;
            entry.mie_gauss = [
                get_param_any(p, &["sigma"], 1.0),
                get_param_any(p, &["epsilon"], 1.0),
                get_param_any(p, &["n", "repulsiveExp"], 12.0),
                get_param_any(p, &["m", "attractiveExp"], 6.0),
            ];
        }
        ForceKind::Buckingham => {
            entry.meta[0] |= PAIR_BUCKINGHAM;
            entry.buckingham = [
                get_param_any(p, &["A", "a"], 100.0),
                get_param_any(p, &["B", "b", "rho_inv"], 2.0),
                get_param_any(p, &["C", "c"], 10.0),
                get_param_any(p, &["r_min", "rMin"], 0.5),
            ];
        }
        _ => {}
    }
}

fn precompute_pair_invariants(table: &mut [PairInteractionGpu]) {
    // Precompute Yukawa energy shift, Mie normalization constant, and pair-level max_cutoff_sq
    // in unused padding lanes without altering the 240-byte PairInteractionGpu ABI.
    for entry in table {
        let flags = entry.meta[0];
        if flags == 0 {
            continue;
        }
        if flags & PAIR_YUKAWA != 0 {
            entry.harm_gauss[3] = yukawa_v_shift(
                entry.yukawa_harm[0],
                entry.yukawa_harm[1],
                entry.yukawa_harm[2],
            );
        }
        if flags & PAIR_MIE != 0 {
            let (n, m, c) = mie_validated_norm(entry.mie_gauss[2], entry.mie_gauss[3]);
            entry.mie_gauss[2] = n;
            entry.mie_gauss[3] = m;
            entry.gaussian[3] = c;
        }
        entry.morse[3] = PairCutoff::from_entry(entry).to_gpu_max_cutoff_sq();
    }
}
