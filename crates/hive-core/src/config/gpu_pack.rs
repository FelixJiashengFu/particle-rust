use std::collections::BTreeMap;

use crate::gpu_types::{
    sw_triplet_index, PairInteractionGpu, ReactionRuleGpu, SimUniformsGpu, SpeciesGpu,
    SwTripletGpu, INDIV_ELECTRIC, INDIV_GRAVITY, INDIV_HARMONIC_TRAP, INDIV_MAGNETIC, INDIV_VORTEX,
    PAIR_BUCKINGHAM, PAIR_GAUSSIAN, PAIR_HARMONIC, PAIR_LENNARD_JONES, PAIR_MIE, PAIR_MORSE,
    PAIR_STILLINGER_WEBER, PAIR_TERSOFF_SIMPLE, PAIR_WCA, PAIR_YUKAWA,
};
use crate::potentials::{EXP_CLAMP_MAX, EXP_CLAMP_MIN, R_SAFE_MIN};

use super::reflection::{get_param_any, get_param_opt, normalize_ident};
use super::schema::{ForceKind, SimulationConfig};
use super::MAX_SPECIES_COUNT;

impl SimulationConfig {
    /// Counts reactions whose reactant and product species all resolve, matching `to_gpu_reactions().len()`.
    pub fn gpu_reaction_count(&self) -> usize {
        self.reactions
            .iter()
            .filter(|r| {
                self.species_index(&r.reactants[0]).is_some()
                    && self.species_index(&r.reactants[1]).is_some()
                    && self.species_index(&r.products[0]).is_some()
                    && self.species_index(&r.products[1]).is_some()
            })
            .count()
    }

    pub fn to_gpu_uniforms(&self, step_index: u64, rng_seed: u32) -> SimUniformsGpu {
        // Shaders derive exact per-axis widths from `box_size.xyz / grid_cells.xyz`; the scalar
        // slot carries the narrowest one.
        let (cell_size, cells) = self.effective_grid();
        let grid_size = if self.simulation.three_dimensions {
            cell_size[0].min(cell_size[1]).min(cell_size[2])
        } else {
            cell_size[0].min(cell_size[1])
        };
        let total_cells = cells[0].saturating_mul(cells[1]).saturating_mul(cells[2]);
        let box_arr = self
            .simulation
            .size
            .as_array(self.simulation.three_dimensions);
        SimUniformsGpu {
            grid_cells: [cells[0], cells[1], cells[2], total_cells],
            counts: [
                self.simulation.count,
                self.particles.len() as u32,
                u32::from(self.simulation.three_dimensions),
                self.simulation.boundary.to_u32(),
            ],
            modes: [
                self.simulation.integrator.to_u32(),
                self.simulation.thermostat.to_u32(),
                step_index as u32,
                rng_seed,
            ],
            flags: [
                0, // brush_mode
                u32::from(self.has_stillinger_weber()),
                u32::from(self.requires_local_count()),
                self.gpu_reaction_count() as u32,
            ],
            box_size: [box_arr[0], box_arr[1], box_arr[2], grid_size],
            step_params: [
                self.simulation.dt,
                self.simulation.max_velocity,
                self.simulation.max_force,
                self.simulation.langevin_gamma,
            ],
            thermo_params: [
                self.simulation.target_velocity,
                self.simulation.target_velocity_strength,
                self.simulation.min_grid_size * 0.25,
                100.0,
            ],
            wall_cutoff: [
                self.simulation.wall_sigma,
                self.simulation.wall_epsilon,
                self.simulation.cutoff_r,
                self.simulation.cutoff_d,
            ],
            ..Default::default()
        }
    }

    pub fn to_gpu_species(&self) -> Vec<SpeciesGpu> {
        let box_arr = self
            .simulation
            .size
            .as_array(self.simulation.three_dimensions);
        self.particles
            .iter()
            .enumerate()
            .map(|(idx, sp)| {
                let mass = sp.def.mass.max(1e-4);
                let (conv_type, conv_chance) = sp
                    .def
                    .convert_to
                    .as_ref()
                    .map(|c| {
                        (
                            self.species_index(&c.target_type).map_or(-1, |i| i as i32),
                            c.chance.clamp(0.0, 1.0),
                        )
                    })
                    .unwrap_or((-1, 0.0));

                let mut indiv_flags = 0u32;
                let mut grav = [0.0f32; 4];
                let mut elec = [0.0f32; 4];
                let mut mag = [0.0f32; 4];
                let mut vortex = [box_arr[0] * 0.5, box_arr[1] * 0.5, box_arr[2] * 0.5, 0.0];
                let mut trap = [box_arr[0] * 0.5, box_arr[1] * 0.5, box_arr[2] * 0.5, 0.0];

                for rule in &self.individual {
                    let applies = match &rule.target {
                        None => true,
                        Some(t) => t == &sp.name || self.species_index(t) == Some(idx),
                    };
                    if !applies {
                        continue;
                    }
                    let p = &rule.params;
                    match rule.kind {
                        ForceKind::Gravity => {
                            indiv_flags |= INDIV_GRAVITY;
                            add_vec3(&mut grav, extract_gravity_vec(p));
                        }
                        ForceKind::ElectricField => {
                            indiv_flags |= INDIV_ELECTRIC;
                            add_vec3(&mut elec, extract_vec3(p, "ex", "ey", "ez", "e"));
                        }
                        ForceKind::MagneticField => {
                            indiv_flags |= INDIV_MAGNETIC;
                            add_vec3(&mut mag, extract_vec3(p, "bx", "by", "bz", "b"));
                        }
                        ForceKind::Vortex => {
                            indiv_flags |= INDIV_VORTEX;
                            let c = extract_center(p, box_arr);
                            let s = get_param_any(p, &["strength", "omega", "force"], 1.0);
                            vortex = [c[0], c[1], c[2], s];
                            grav[3] += get_param_any(p, &["inward", "pull"], 0.0);
                        }
                        ForceKind::HarmonicTrap => {
                            indiv_flags |= INDIV_HARMONIC_TRAP;
                            let c = extract_center(p, box_arr);
                            let k = get_param_any(p, &["k", "stiffness", "strength"], 1.0);
                            trap = [c[0], c[1], c[2], k];
                        }
                        _ => {}
                    }
                }

                SpeciesGpu {
                    color: sp.def.color_rgba(),
                    phys: [sp.def.radius, mass, 1.0 / mass, sp.def.charge],
                    convert_meta: [conv_type, indiv_flags as i32, 0, 0],
                    convert_params: [conv_chance, 0.0, 0.0, 0.0],
                    gravity_vec: grav,
                    electric_vec: elec,
                    magnetic_vec: mag,
                    vortex_params: vortex,
                    trap_params: trap,
                }
            })
            .collect()
    }

    pub fn to_gpu_pair_table(&self) -> Vec<PairInteractionGpu> {
        self.try_to_gpu_pair_table()
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// Builds the `n * n` GPU pairwise interaction table with species-limit and overflow guards.
    #[expect(
        clippy::too_many_lines,
        reason = "legacy function predating workspace too_many_lines gate"
    )]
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

        for rule in &self.pairwise {
            let (Some(a), Some(b)) = (
                self.species_index(&rule.pair[0]),
                self.species_index(&rule.pair[1]),
            ) else {
                continue;
            };
            let qa = self.particles[a].def.charge;
            let qb = self.particles[b].def.charge;
            let p = &rule.params;

            for idx in symmetric_pair_indices(n, a, b) {
                let entry = &mut table[idx];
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
                            get_param_any(
                                p,
                                &["cutoffR", "cutoffStart", "cutoff_r"],
                                self.simulation.cutoff_r,
                            ),
                            get_param_any(
                                p,
                                &["cutoffD", "cutoffEnd", "cutoff_d"],
                                self.simulation.cutoff_d,
                            ),
                        ];
                    }
                    ForceKind::Yukawa => {
                        entry.meta[0] |= PAIR_YUKAWA;
                        let strength = get_param_opt(p, &["strength", "A", "amplitude"])
                            .unwrap_or_else(|| {
                                get_param_any(p, &["k", "coulombK", "ke"], 1.0) * qa * qb
                            });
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
        }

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

            match &rule.triplet {
                None => {
                    for entry in &mut table {
                        entry.meta[0] |= PAIR_STILLINGER_WEBER;
                        entry.sw_two = sw_two;
                        entry.sw_three = sw_three;
                        entry.sw_angle[0] = sw_gamma;
                        entry.sw_angle[1] = sw_cos_theta0;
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
                                let entry = &mut table[idx];
                                entry.meta[0] |= PAIR_STILLINGER_WEBER;
                                entry.sw_two = sw_two;
                                entry.sw_three = sw_three;
                                entry.sw_angle[0] = sw_gamma;
                                entry.sw_angle[1] = sw_cos_theta0;
                            }
                        }
                    }
                }
            }
        }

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

        // Precompute Yukawa energy shift, Mie normalization constant, and pair-level max_cutoff_sq
        // in unused padding lanes without altering the 240-byte PairInteractionGpu ABI.
        for entry in &mut table {
            let flags = entry.meta[0];
            if flags == 0 {
                continue;
            }
            if flags & PAIR_YUKAWA != 0 {
                let strength = entry.yukawa_harm[0];
                let kappa = entry.yukawa_harm[1].max(0.0);
                let cutoff = entry.yukawa_harm[2];
                entry.harm_gauss[3] = if cutoff > 0.0 {
                    strength * (-kappa * cutoff).clamp(-60.0, 0.0).exp() / cutoff
                } else {
                    0.0
                };
            }
            if flags & PAIR_MIE != 0 {
                let (n, m) = sanitize_mie_exponents(entry.mie_gauss[2], entry.mie_gauss[3]);
                entry.mie_gauss[2] = n;
                entry.mie_gauss[3] = m;
                entry.gaussian[3] = compute_mie_normalization(n, m);
            }
            entry.morse[3] = compute_pair_max_cutoff_sq(entry);
        }

        Ok(table)
    }

    pub fn to_gpu_sw_triplets(&self) -> Vec<SwTripletGpu> {
        self.try_to_gpu_sw_triplets()
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// Builds the symmetric `n * n * (n + 1) / 2` Stillinger-Weber 3-body angular triplet table
    /// indexed by `(apex, min(arm_a, arm_b), max(arm_a, arm_b))`.
    /// Returns an empty table for pairwise-only models to avoid cubic storage.
    pub fn try_to_gpu_sw_triplets(&self) -> anyhow::Result<Vec<SwTripletGpu>> {
        let n = self.particles.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if n > MAX_SPECIES_COUNT {
            anyhow::bail!(
                "Species count ({n}) exceeds the maximum allowed species count ({MAX_SPECIES_COUNT})."
            );
        }
        if !self.has_stillinger_weber() {
            return Ok(Vec::new());
        }
        let arm_pairs = n
            .checked_mul(n.checked_add(1).ok_or_else(|| {
                anyhow::anyhow!("SW triplet table size overflow for {n} species.")
            })?)
            .ok_or_else(|| anyhow::anyhow!("SW triplet table size overflow for {n} species."))?
            / 2;
        let total = n
            .checked_mul(arm_pairs)
            .ok_or_else(|| anyhow::anyhow!("SW triplet table size overflow for {n} species."))?;
        let mut table = Vec::new();
        table.try_reserve_exact(total).map_err(|e| {
            anyhow::anyhow!(
                "Failed to allocate SW triplet table for {n} species ({total} entries): {e}"
            )
        })?;
        table.resize(total, SwTripletGpu::default());

        for rule in &self.three_body {
            if rule.kind != ForceKind::StillingerWeber {
                continue;
            }
            let epsilon = get_param_any(&rule.params, &["epsilon"], 1.0);
            let lambda = get_param_any(&rule.params, &["lambda"], 21.0);
            let cos_theta0 = get_param_any(&rule.params, &["cosTheta0", "cos_theta0"], -1.0 / 3.0);
            let entry = SwTripletGpu {
                params: [epsilon, lambda, cos_theta0, 1.0],
            };

            match &rule.triplet {
                None => {
                    table.fill(entry);
                }
                Some([t0, t1, t2]) => {
                    if let (Some(i0), Some(i1), Some(i2)) = (
                        self.species_index(t0),
                        self.species_index(t1),
                        self.species_index(t2),
                    ) {
                        table[sw_triplet_index(i0, i1, i2, n)] = entry;
                    }
                }
            }
        }

        Ok(table)
    }

    pub fn to_gpu_reactions(&self) -> Vec<ReactionRuleGpu> {
        self.reactions
            .iter()
            .filter_map(|r| {
                let ra = self.species_index(&r.reactants[0])? as u32;
                let rb = self.species_index(&r.reactants[1])? as u32;
                let pa = self.species_index(&r.products[0])? as u32;
                let pb = self.species_index(&r.products[1])? as u32;
                Some(ReactionRuleGpu {
                    types: [ra, rb, pa, pb],
                    params: [
                        r.cutoff,
                        r.probability.clamp(0.0, 1.0),
                        r.energy_barrier,
                        0.0,
                    ],
                })
            })
            .collect()
    }
}

fn sanitize_mie_exponents(n: f32, m: f32) -> (f32, f32) {
    if (n - m).abs() < 1e-3 || n <= 0.0 || m <= 0.0 {
        (12.0, 6.0)
    } else {
        (n, m)
    }
}

fn compute_mie_normalization(n: f32, m: f32) -> f32 {
    (n / (n - m))
        * ((m / (n - m)) * (n / m).ln())
            .clamp(EXP_CLAMP_MIN, EXP_CLAMP_MAX)
            .exp()
}

fn compute_pair_max_cutoff_sq(entry: &PairInteractionGpu) -> f32 {
    let flags = entry.meta[0];
    if flags == 0 {
        return 0.0;
    }
    // Any unbounded potential disables early cutoff rejection.
    if flags & (PAIR_MORSE | PAIR_BUCKINGHAM | PAIR_MIE | PAIR_GAUSSIAN) != 0 {
        return 0.0;
    }

    let mut max_r = 0.0f32;
    let mut has_finite = false;

    if flags & PAIR_LENNARD_JONES != 0 {
        let rc = entry.harm_gauss[2];
        if rc > 0.0 && rc.is_finite() {
            max_r = max_r.max(rc);
            has_finite = true;
        } else {
            return 0.0;
        }
    }
    if flags & PAIR_TERSOFF_SIMPLE != 0 {
        let upper = entry.tersoff_b[2] + entry.tersoff_b[3].max(1e-5);
        if upper > 0.0 && upper.is_finite() {
            max_r = max_r.max(upper);
            has_finite = true;
        } else {
            return 0.0;
        }
    }
    if flags & PAIR_YUKAWA != 0 {
        let cutoff = entry.yukawa_harm[2];
        if cutoff > 0.0 && cutoff.is_finite() {
            max_r = max_r.max(cutoff);
            has_finite = true;
        } else {
            return 0.0;
        }
    }
    if flags & PAIR_WCA != 0 {
        // 2^(1/6) = 1.122462048309373, matching potentials::wca and eval_wca.
        let r_cut = 1.122_462_1 * entry.lj_wca[2];
        if r_cut > 0.0 && r_cut.is_finite() {
            max_r = max_r.max(r_cut);
            has_finite = true;
        } else {
            return 0.0;
        }
    }
    if flags & PAIR_HARMONIC != 0 {
        let cutoff = entry.harm_gauss[1];
        if cutoff > 0.0 && cutoff.is_finite() {
            max_r = max_r.max(cutoff);
            has_finite = true;
        } else {
            return 0.0;
        }
    }
    if flags & PAIR_STILLINGER_WEBER != 0 {
        let sig = entry.sw_two[1].max(R_SAFE_MIN);
        let r_cut = entry.sw_two[2] * sig;
        if r_cut > 0.0 && r_cut.is_finite() {
            max_r = max_r.max(r_cut);
            has_finite = true;
        } else {
            return 0.0;
        }
    }

    if !has_finite {
        return 0.0;
    }
    let max_sq = max_r * max_r;
    if max_sq.is_finite() {
        max_sq
    } else {
        0.0
    }
}

fn add_vec3(dst: &mut [f32; 4], src: [f32; 3]) {
    dst[0] += src[0];
    dst[1] += src[1];
    dst[2] += src[2];
}

fn symmetric_pair_indices(n: usize, a: usize, b: usize) -> impl Iterator<Item = usize> {
    Some(a * n + b)
        .into_iter()
        .chain((a != b).then_some(b * n + a))
}

fn extract_gravity_vec(params: &BTreeMap<String, f32>) -> [f32; 3] {
    let has_xyz = params
        .keys()
        .any(|k| matches!(k.as_str(), "fx" | "fy" | "fz" | "gx" | "gy" | "gz"));
    if has_xyz {
        [
            get_param_any(params, &["fx", "gx"], 0.0),
            get_param_any(params, &["fy", "gy", "force"], 0.0),
            get_param_any(params, &["fz", "gz"], 0.0),
        ]
    } else {
        // Matches 0ffz/particle-hive ConstantForce: scalar `force` acts along Y.
        [0.0, get_param_any(params, &["force", "g"], -0.05), 0.0]
    }
}

fn extract_vec3(
    params: &BTreeMap<String, f32>,
    kx: &str,
    ky: &str,
    kz: &str,
    scalar_k: &str,
) -> [f32; 3] {
    let has_components = params.keys().any(|k| {
        let nk = normalize_ident(k);
        nk == kx || nk == ky || nk == kz
    });
    if has_components {
        [
            get_param_any(params, &[kx], 0.0),
            get_param_any(params, &[ky], 0.0),
            get_param_any(params, &[kz], 0.0),
        ]
    } else {
        [
            0.0,
            get_param_any(params, &[scalar_k, "strength", "force"], 0.0),
            0.0,
        ]
    }
}

fn extract_center(params: &BTreeMap<String, f32>, box_arr: [f32; 3]) -> [f32; 3] {
    [
        get_param_any(params, &["cx", "x"], box_arr[0] * 0.5),
        get_param_any(params, &["cy", "y"], box_arr[1] * 0.5),
        get_param_any(params, &["cz", "z"], box_arr[2] * 0.5),
    ]
}
