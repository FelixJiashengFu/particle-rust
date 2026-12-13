use glam::Vec3;
use rayon::prelude::*;

use crate::config::{
    BoundaryMode, IntegratorMode, RuntimeOverrides, SimulationConfig, ThermostatMode,
    MAX_GRID_CELLS, MAX_SPECIES_COUNT,
};
use crate::gpu_types::{
    sw_triplet_index, AuxParticleGpu, GpuStatsOut, PairInteractionGpu, ParticleGpu,
    ReactionRuleGpu, SpeciesGpu, SwTripletGpu, PAIR_TERSOFF_SIMPLE,
};
use crate::init::{init_particles, try_init_particles};
use crate::potentials::{
    derive_rng_seed, eval_individual_forces, eval_pairwise_entry_cached, eval_soft_wall_forces,
    rand_f32, rand_normal3, stillinger_weber_three_body_precomputed, tersoff_b_ij, tersoff_cutoff,
    CachedPairInvariants, SwPrecomputedPair, SOFT_WALL_CLAMP_EPS,
};
use crate::state::ParticleSnapshot;
use crate::yaml_compat::{OverrideUpdateError, ValidatedConfig};

#[inline]
fn wrap_coord(x: f32, size: f32) -> f32 {
    let s = size.max(1e-3);
    let w = x - (x / s).floor() * s;
    w.clamp(0.0, (s - 1e-6).max(0.0))
}

#[inline]
fn reflect_axis(position: f32, velocity: f32, size: f32) -> (f32, f32) {
    let size = size.max(1e-3);
    let (position, velocity) = if !(position <= 0.0 || position >= size) {
        (position, velocity)
    } else if position.is_infinite() {
        (0.0, -velocity.abs())
    } else {
        let mut phase = position.abs();
        // Only multiple-crossing steps need a remainder. This comparison also
        // keeps 2*size finite for an overshoot in a very large box.
        if phase - size >= size {
            phase %= 2.0 * size;
        }
        if phase >= size {
            (size - (phase - size), -velocity.abs())
        } else {
            (phase, velocity.abs())
        }
    };
    (position.clamp(1e-5, size - 1e-5), velocity)
}

#[inline]
fn pos_to_cell_coords(
    pos: [f32; 4],
    box_size: [f32; 3],
    cell_size: [f32; 3],
    cells: [u32; 3],
    is_3d: bool,
    is_pbc: bool,
) -> [i32; 3] {
    let px = if is_pbc {
        wrap_coord(pos[0], box_size[0])
    } else {
        pos[0]
    };
    let py = if is_pbc {
        wrap_coord(pos[1], box_size[1])
    } else {
        pos[1]
    };
    let pz = if is_3d {
        if is_pbc {
            wrap_coord(pos[2], box_size[2])
        } else {
            pos[2]
        }
    } else {
        0.0
    };

    let cx = ((px / cell_size[0]).floor() as i32).clamp(0, cells[0] as i32 - 1);
    let cy = ((py / cell_size[1]).floor() as i32).clamp(0, cells[1] as i32 - 1);
    let cz = if is_3d {
        ((pz / cell_size[2]).floor() as i32).clamp(0, cells[2] as i32 - 1)
    } else {
        0
    };
    [cx, cy, cz]
}

/// Minimum particle count to enable parallel spatial grid hashing, counting, and scatter.
/// Below this threshold, serial counting sort avoids thread synchronization overhead.
const PARALLEL_GRID_THRESHOLD: usize = 2048;

/// Upper bound on histogram chunks so `chunk_offsets` stays bounded even at `MAX_GRID_CELLS` (262,144).
const MAX_HISTOGRAM_CHUNKS: usize = 32;

/// Wrapper for a raw mutable pointer into a pre-allocated slice that is written at
/// strictly disjoint indices across Rayon worker threads.
#[derive(Copy, Clone)]
struct SendPtr<T> {
    ptr: *mut T,
    #[cfg(debug_assertions)]
    len: usize,
}

// SAFETY: Callers guarantee each thread writes only to strictly disjoint indices within `0..len`.
unsafe impl<T: Send> Send for SendPtr<T> {}
// SAFETY: Callers guarantee each thread writes only to strictly disjoint indices within `0..len`.
unsafe impl<T: Send> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    #[inline]
    fn from_mut_slice(slice: &mut [T]) -> Self {
        Self {
            ptr: slice.as_mut_ptr(),
            #[cfg(debug_assertions)]
            len: slice.len(),
        }
    }

    /// # Safety
    /// Caller must ensure `idx < len` and no other thread concurrently reads or writes `idx`.
    #[inline]
    unsafe fn write(&self, idx: usize, val: T) {
        #[cfg(debug_assertions)]
        debug_assert!(
            idx < self.len,
            "SendPtr::write out of bounds: {idx} >= {}",
            self.len
        );
        // SAFETY: Disjointness and bounds are guaranteed by caller.
        unsafe {
            self.ptr.add(idx).write(val);
        }
    }
}

#[derive(Copy, Clone)]
struct SwNeighbor {
    idx: usize,
    type_id: usize,
    u: Vec3,
    pre: SwPrecomputedPair,
}

/// Persistent per-chunk force workspace reused across steps to avoid per-step heap
/// allocations during half-shell pairwise scatter and single-pass Stillinger-Weber apex scatter.
struct ForceChunkScratch {
    forces: Vec<Vec3>,
    pe: Vec<f32>,
    neighbors: Vec<SwNeighbor>,
}

impl ForceChunkScratch {
    fn new(n: usize) -> Self {
        Self {
            forces: vec![Vec3::ZERO; n],
            pe: vec![0.0; n],
            neighbors: Vec::with_capacity(32),
        }
    }

    fn ensure_len(&mut self, n: usize) {
        if self.forces.len() != n {
            self.forces.resize(n, Vec3::ZERO);
            self.pe.resize(n, 0.0);
        }
    }
}

/// Persistent spatial grid workspace partitioning sorted particle buffers by grid cell.
struct SpatialGrid {
    box_size: [f32; 3],
    cell_size: [f32; 3],
    cells: [u32; 3],
    cell_starts: Vec<u32>,
    cell_ends: Vec<u32>,
    /// Compact per-particle cell key (`u32`, safe since `total_cells <= MAX_GRID_CELLS`).
    keys: Vec<u32>,
    /// Per-cell counts / write cursors reused on the serial path.
    counts: Vec<u32>,
    /// Flattened per-chunk histograms / disjoint write offsets (`actual_chunks * total_cells`).
    chunk_offsets: Vec<u32>,
    /// Reusable double buffer for sorted `ParticleGpu` records.
    scratch_particles: Vec<ParticleGpu>,
    /// Reusable double buffer for sorted `AuxParticleGpu` records.
    scratch_aux: Vec<AuxParticleGpu>,
}

impl SpatialGrid {
    fn new() -> Self {
        Self {
            box_size: [1.0; 3],
            cell_size: [1.0; 3],
            cells: [1, 1, 1],
            cell_starts: Vec::new(),
            cell_ends: Vec::new(),
            keys: Vec::new(),
            counts: Vec::new(),
            chunk_offsets: Vec::new(),
            scratch_particles: Vec::new(),
            scratch_aux: Vec::new(),
        }
    }

    fn rebuild(
        &mut self,
        particles: &mut Vec<ParticleGpu>,
        aux: &mut Vec<AuxParticleGpu>,
        cfg: &SimulationConfig,
    ) {
        self.rebuild_with_threshold(particles, aux, cfg, PARALLEL_GRID_THRESHOLD);
    }

    fn rebuild_with_threshold(
        &mut self,
        particles: &mut Vec<ParticleGpu>,
        aux: &mut Vec<AuxParticleGpu>,
        cfg: &SimulationConfig,
        parallel_threshold: usize,
    ) {
        let (cell_size, cells) = cfg.effective_grid();
        let max_cells = MAX_GRID_CELLS as usize;
        let total_cells = (cells[0] as usize)
            .checked_mul(cells[1] as usize)
            .and_then(|xy| xy.checked_mul(cells[2] as usize))
            .unwrap_or(max_cells)
            .clamp(1, max_cells);
        let n = particles.len();
        let is_3d = cfg.simulation.three_dimensions;
        let is_pbc = cfg.simulation.boundary == BoundaryMode::Periodic;
        let box_arr = cfg.simulation.size.as_array(is_3d);
        let box_size = [box_arr[0], box_arr[1], if is_3d { box_arr[2] } else { 1.0 }];

        self.box_size = box_size;
        self.cell_size = cell_size;
        self.cells = cells;

        if self.cell_starts.len() != total_cells {
            self.cell_starts.resize(total_cells, 0);
            self.cell_ends.resize(total_cells, 0);
            self.counts.resize(total_cells, 0);
        }
        if self.keys.len() != n {
            self.keys.resize(n, 0);
        }
        if self.scratch_particles.len() != n {
            self.scratch_particles.resize(n, ParticleGpu::default());
        }
        if self.scratch_aux.len() != n {
            self.scratch_aux.resize(n, AuxParticleGpu::default());
        }

        if n == 0 {
            self.cell_starts.fill(0);
            self.cell_ends.fill(0);
            return;
        }

        let num_threads = rayon::current_num_threads();
        if n < parallel_threshold || num_threads <= 1 {
            // Serial counting sort reusing persistent buffers.
            self.counts.fill(0);
            for (p, key) in particles.iter().zip(self.keys.iter_mut()) {
                let cid = pos_to_cell_id(p.pos_radius, box_size, cell_size, cells, is_3d, is_pbc);
                *key = cid as u32;
                self.counts[cid] += 1;
            }

            let mut offset = 0u32;
            for c in 0..total_cells {
                self.cell_starts[c] = offset;
                offset += self.counts[c];
                self.cell_ends[c] = offset;
                // Reuse `self.counts` in place as write cursors.
                self.counts[c] = self.cell_starts[c];
            }

            for i in 0..n {
                let c = self.keys[i] as usize;
                let dst = self.counts[c] as usize;
                self.counts[c] += 1;
                self.scratch_particles[dst] = particles[i];
                self.scratch_aux[dst] = aux[i];
            }
        } else {
            // Parallel deterministic counting sort across Rayon chunks.
            let num_chunks = num_threads.clamp(2, MAX_HISTOGRAM_CHUNKS).min(n);
            let chunk_size = n.div_ceil(num_chunks);
            let actual_chunks = n.div_ceil(chunk_size);
            let hist_len = actual_chunks * total_cells;
            if self.chunk_offsets.len() != hist_len {
                self.chunk_offsets.resize(hist_len, 0);
            }

            // Phase A: Hash particles to cell keys and build per-chunk histograms in parallel.
            particles
                .par_chunks(chunk_size)
                .zip(self.keys.par_chunks_mut(chunk_size))
                .zip(self.chunk_offsets.par_chunks_mut(total_cells))
                .for_each(|((p_chunk, key_chunk), hist)| {
                    hist.fill(0);
                    for (p, key) in p_chunk.iter().zip(key_chunk.iter_mut()) {
                        let cid =
                            pos_to_cell_id(p.pos_radius, box_size, cell_size, cells, is_3d, is_pbc);
                        *key = cid as u32;
                        hist[cid] += 1;
                    }
                });

            // Phase B: Prefix sum across cells and chunks in chunk-index order,
            // preserving the exact deterministic particle order of serial counting sort.
            let mut offset = 0u32;
            for c in 0..total_cells {
                self.cell_starts[c] = offset;
                for chunk in 0..actual_chunks {
                    let idx = chunk * total_cells + c;
                    let cnt = self.chunk_offsets[idx];
                    self.chunk_offsets[idx] = offset;
                    offset += cnt;
                }
                self.cell_ends[c] = offset;
            }

            // Phase C: Scatter particles and aux records into disjoint destination slots in parallel.
            let dst_particles = SendPtr::from_mut_slice(&mut self.scratch_particles);
            let dst_aux = SendPtr::from_mut_slice(&mut self.scratch_aux);
            particles
                .par_chunks(chunk_size)
                .zip(aux.par_chunks(chunk_size))
                .zip(self.keys.par_chunks(chunk_size))
                .zip(self.chunk_offsets.par_chunks_mut(total_cells))
                .for_each(|(((p_chunk, a_chunk), key_chunk), offsets)| {
                    for ((p, a), &key) in p_chunk.iter().zip(a_chunk.iter()).zip(key_chunk.iter()) {
                        let c = key as usize;
                        let dst = offsets[c] as usize;
                        offsets[c] += 1;
                        // SAFETY: Phase B assigns each (chunk, cell) a strictly disjoint range
                        // in `0..n` whose length equals the exact count of `key == c` in this chunk.
                        unsafe {
                            dst_particles.write(dst, *p);
                            dst_aux.write(dst, *a);
                        }
                    }
                });
        }

        std::mem::swap(particles, &mut self.scratch_particles);
        std::mem::swap(aux, &mut self.scratch_aux);
    }

    #[inline]
    fn cell_coords(&self, pos: [f32; 4], is_3d: bool, is_pbc: bool) -> [i32; 3] {
        pos_to_cell_coords(
            pos,
            self.box_size,
            self.cell_size,
            self.cells,
            is_3d,
            is_pbc,
        )
    }

    #[inline]
    fn linear_cell(&self, cx: i32, cy: i32, cz: i32) -> usize {
        (cx as usize)
            + (cy as usize) * (self.cells[0] as usize)
            + (cz as usize) * (self.cells[0] as usize) * (self.cells[1] as usize)
    }

    #[inline]
    fn neighbor_offsets(&self, axis: usize, is_pbc: bool) -> std::ops::RangeInclusive<i32> {
        let nc = self.cells[axis] as i32;
        if is_pbc {
            if nc == 1 {
                0..=0
            } else if nc == 2 {
                0..=1
            } else {
                -1..=1
            }
        } else {
            -1..=1
        }
    }

    #[inline]
    fn resolve_neighbor_cell(
        &self,
        c: [i32; 3],
        off: [i32; 3],
        is_3d: bool,
        is_pbc: bool,
    ) -> Option<usize> {
        let mut nx = c[0] + off[0];
        let mut ny = c[1] + off[1];
        let mut nz = if is_3d { c[2] + off[2] } else { 0 };
        if is_pbc {
            nx = nx.rem_euclid(self.cells[0] as i32);
            ny = ny.rem_euclid(self.cells[1] as i32);
            if is_3d {
                nz = nz.rem_euclid(self.cells[2] as i32);
            }
        } else {
            if nx < 0 || nx >= self.cells[0] as i32 || ny < 0 || ny >= self.cells[1] as i32 {
                return None;
            }
            if is_3d && (nz < 0 || nz >= self.cells[2] as i32) {
                return None;
            }
        }
        Some(self.linear_cell(nx, ny, nz))
    }
}

#[inline]
pub(crate) fn pos_to_cell_id(
    pos: [f32; 4],
    box_size: [f32; 3],
    cell_size: [f32; 3],
    cells: [u32; 3],
    is_3d: bool,
    is_pbc: bool,
) -> usize {
    let [cx, cy, cz] = pos_to_cell_coords(pos, box_size, cell_size, cells, is_3d, is_pbc);
    (cx as usize)
        + (cy as usize) * (cells[0] as usize)
        + (cz as usize) * (cells[0] as usize) * (cells[1] as usize)
}

#[inline]
fn min_image_vec(a: Vec3, b: Vec3, box_arr: [f32; 3], is_3d: bool, is_pbc: bool) -> Vec3 {
    let mut d = a - b;
    if !is_3d {
        d.z = 0.0;
    }
    if is_pbc {
        d.x -= (d.x / box_arr[0]).round() * box_arr[0];
        d.y -= (d.y / box_arr[1]).round() * box_arr[1];
        if is_3d {
            d.z -= (d.z / box_arr[2]).round() * box_arr[2];
        }
    }
    d
}

/// CPU-only cached pair invariants and per-species Tersoff flags synchronized with `pair_table`.
struct CpuPairCache {
    entries: Vec<CachedPairInvariants>,
    has_tersoff: Vec<bool>,
}

impl CpuPairCache {
    fn from_pair_table(pair_table: &[PairInteractionGpu], n_species: usize) -> Self {
        let entries: Vec<CachedPairInvariants> = pair_table
            .iter()
            .map(CachedPairInvariants::from_entry)
            .collect();
        let mut has_tersoff = vec![false; n_species];
        for (type_i, has_flag) in has_tersoff.iter_mut().enumerate() {
            let row_start = type_i * n_species;
            let row_end = (row_start + n_species).min(entries.len());
            if row_start < row_end {
                *has_flag = entries[row_start..row_end]
                    .iter()
                    .any(|c| (c.flags & PAIR_TERSOFF_SIMPLE) != 0);
            }
        }
        Self {
            entries,
            has_tersoff,
        }
    }
}

#[inline]
fn precompute_tersoff_b_row(
    pair_cache: &CpuPairCache,
    pair_table: &[PairInteractionGpu],
    type_i: usize,
    n_species: usize,
    lc_i: f32,
) -> Option<[f32; MAX_SPECIES_COUNT]> {
    if !pair_cache.has_tersoff.get(type_i).copied().unwrap_or(false) {
        return None;
    }
    let mut row = [1.0f32; MAX_SPECIES_COUNT];
    let row_start = type_i * n_species;
    let limit = n_species.min(MAX_SPECIES_COUNT);
    for (type_j, slot) in row.iter_mut().enumerate().take(limit) {
        let pair_idx = row_start + type_j;
        if let Some(entry) = pair_table.get(pair_idx) {
            if (entry.meta[0] & PAIR_TERSOFF_SIMPLE) != 0 {
                *slot = tersoff_b_ij(lc_i, entry.tersoff_b[0], entry.tersoff_b[1]);
            }
        }
    }
    Some(row)
}

/// Rayon-parallel CPU molecular dynamics reference simulator.
pub struct CpuSimulation {
    base_config: SimulationConfig,
    effective_config: SimulationConfig,
    overrides: RuntimeOverrides,
    particles: Vec<ParticleGpu>,
    aux: Vec<AuxParticleGpu>,
    grid: SpatialGrid,
    force_scratch: Vec<[f32; 4]>,
    chunk_scratch: Vec<ForceChunkScratch>,
    species_gpu: Vec<SpeciesGpu>,
    pair_table: Vec<PairInteractionGpu>,
    pair_cache: CpuPairCache,
    sw_triplets: Vec<SwTripletGpu>,
    reactions_gpu: Vec<ReactionRuleGpu>,
    step: u64,
    sim_time: f64,
    seed: u64,
    nose_hoover_xi: f32,
    last_virial: f32,
}

impl CpuSimulation {
    pub fn new(config: &SimulationConfig, seed: u64) -> Self {
        Self::try_new(config, seed).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Creates a `CpuSimulation` while enforcing particle/species limits and fallible allocations.
    pub fn try_new(config: &SimulationConfig, seed: u64) -> anyhow::Result<Self> {
        let init = try_init_particles(config, seed)?;
        Self::try_from_particles(config, init.particles, init.aux, seed)
    }

    /// Creates a `CpuSimulation` from explicit particle buffers (deterministic test setups).
    pub fn from_particles(
        config: &SimulationConfig,
        particles: Vec<ParticleGpu>,
        aux: Vec<AuxParticleGpu>,
        seed: u64,
    ) -> Self {
        Self::try_from_particles(config, particles, aux, seed).unwrap_or_else(|e| panic!("{e}"))
    }

    fn try_from_particles(
        config: &SimulationConfig,
        particles: Vec<ParticleGpu>,
        aux: Vec<AuxParticleGpu>,
        seed: u64,
    ) -> anyhow::Result<Self> {
        let pair_table = config.try_to_gpu_pair_table()?;
        let sw_triplets = config.try_to_gpu_sw_triplets()?;
        let mut sim = Self {
            base_config: config.clone(),
            effective_config: config.clone(),
            overrides: RuntimeOverrides::default(),
            particles,
            aux,
            grid: SpatialGrid::new(),
            force_scratch: Vec::new(),
            chunk_scratch: Vec::new(),
            species_gpu: config.to_gpu_species(),
            pair_cache: CpuPairCache::from_pair_table(&pair_table, config.particles.len()),
            pair_table,
            sw_triplets,
            reactions_gpu: config.to_gpu_reactions(),
            step: 0,
            sim_time: 0.0,
            seed,
            nose_hoover_xi: 0.0,
            last_virial: 0.0,
        };
        sim.initialize_forces();
        Ok(sim)
    }

    pub fn config(&self) -> &SimulationConfig {
        &self.effective_config
    }

    pub fn base_config(&self) -> &SimulationConfig {
        &self.base_config
    }

    pub fn step_count(&self) -> u64 {
        self.step
    }

    pub fn sim_time(&self) -> f64 {
        self.sim_time
    }

    pub fn update_overrides(
        &mut self,
        overrides: &RuntimeOverrides,
    ) -> Result<(), OverrideUpdateError> {
        if self.overrides == *overrides {
            return Ok(());
        }
        let effective = ValidatedConfig::try_new(self.base_config.apply_overrides(overrides))
            .map_err(|err| {
                log::warn!(
                    "Rejected invalid RuntimeOverrides in CpuSimulation::update_overrides: {err}"
                );
                OverrideUpdateError::InvalidConfig(err)
            })?
            .into_inner();
        let refresh_forces = self.effective_config.force_parameters_differ(&effective);
        let refresh_particle_phys = self.effective_config.particles.len()
            != effective.particles.len()
            || self
                .effective_config
                .particles
                .iter()
                .zip(effective.particles.iter())
                .any(|(prev, next)| {
                    prev.def.radius != next.def.radius || prev.def.mass != next.def.mass
                });
        let pair_table = effective
            .try_to_gpu_pair_table()
            .map_err(|err| OverrideUpdateError::InteractionTable(format!("{err:#}")))?;
        let sw_triplets = effective
            .try_to_gpu_sw_triplets()
            .map_err(|err| OverrideUpdateError::InteractionTable(format!("{err:#}")))?;
        self.overrides = overrides.clone();
        self.effective_config = effective;
        self.species_gpu = self.effective_config.to_gpu_species();
        self.pair_table = pair_table;
        self.pair_cache = CpuPairCache::from_pair_table(&self.pair_table, self.species_gpu.len());
        self.sw_triplets = sw_triplets;
        self.reactions_gpu = self.effective_config.to_gpu_reactions();
        if refresh_particle_phys {
            let species_gpu = &self.species_gpu;
            for p in &mut self.particles {
                if let Some(sp) = species_gpu.get(p.meta[0] as usize) {
                    p.pos_radius[3] = sp.phys[0];
                    p.vel_inv_mass[3] = sp.phys[2];
                }
            }
        }
        if refresh_forces {
            self.initialize_forces();
        }
        Ok(())
    }

    pub fn reload_config(&mut self, config: &SimulationConfig, seed: u64) {
        self.base_config = config.clone();
        self.effective_config =
            match ValidatedConfig::try_new(config.apply_overrides(&self.overrides)) {
                Ok(eff) => eff.into_inner(),
                Err(err) => {
                    log::warn!(
                    "Clearing incompatible RuntimeOverrides in CpuSimulation::reload_config: {err}"
                );
                    self.overrides.clear();
                    config.clone()
                }
            };
        self.seed = seed;
        let init = init_particles(&self.effective_config, seed);
        self.particles = init.particles;
        self.aux = init.aux;
        self.species_gpu = self.effective_config.to_gpu_species();
        self.pair_table = self.effective_config.to_gpu_pair_table();
        self.pair_cache = CpuPairCache::from_pair_table(&self.pair_table, self.species_gpu.len());
        self.sw_triplets = self.effective_config.to_gpu_sw_triplets();
        self.reactions_gpu = self.effective_config.to_gpu_reactions();
        self.step = 0;
        self.sim_time = 0.0;
        self.nose_hoover_xi = 0.0;
        self.last_virial = 0.0;
        if self.effective_config.requires_local_count()
            && !self.effective_config.has_stillinger_weber()
        {
            self.chunk_scratch.clear();
        } else {
            self.force_scratch.clear();
        }
        self.initialize_forces();
    }

    /// Rebuilds the grid and cached forces before integrating from the current positions.
    fn initialize_forces(&mut self) {
        self.grid
            .rebuild(&mut self.particles, &mut self.aux, &self.effective_config);
        if self.particles.is_empty() {
            self.force_scratch.clear();
            self.chunk_scratch.clear();
            return;
        }
        self.compute_local_counts();
        self.last_virial = self.compute_all_forces();
    }

    pub fn step(&mut self, passes: u32) {
        if self.particles.is_empty() {
            for _ in 0..passes {
                self.step = self.step.saturating_add(1);
                self.sim_time += self.effective_config.simulation.dt as f64;
            }
            return;
        }

        for _ in 0..passes {
            self.single_step();
        }
    }

    fn effective_target_thermostat(&self) -> (f32, f32) {
        self.effective_config
            .resolve_thermostat_targets(self.step, &self.overrides)
    }

    fn single_step(&mut self) {
        let cfg = &self.effective_config;
        let dt = cfg.simulation.dt;
        let is_3d = cfg.simulation.three_dimensions;
        let boundary = cfg.simulation.boundary;
        let integrator = cfg.simulation.integrator;
        let thermostat = cfg.simulation.thermostat;
        let box_arr = cfg.simulation.size.as_array(is_3d);
        let (target_v2, target_strength) = self.effective_target_thermostat();
        let dof_per_particle = if is_3d { 3.0 } else { 2.0 };
        let target_kt = (target_v2 / dof_per_particle).max(0.0);
        let gamma = cfg.simulation.langevin_gamma.max(0.0);
        let c1 = (-(gamma * dt).clamp(0.0, 40.0)).exp();
        let step_idx = self.step as u32;
        let rng_seed = derive_rng_seed(self.seed);
        let max_vel = cfg.simulation.max_velocity.max(1e-3);

        // Stage 1: Half-step / position integration & boundary enforcement
        self.particles
            .par_iter_mut()
            .zip(self.aux.par_iter_mut())
            .for_each(|(p, a)| {
                let mut pos = Vec3::new(p.pos_radius[0], p.pos_radius[1], p.pos_radius[2]);
                let mut vel = sanitize_vec3(Vec3::new(
                    p.vel_inv_mass[0],
                    p.vel_inv_mass[1],
                    p.vel_inv_mass[2],
                ));
                let inv_mass = p.vel_inv_mass[3];
                let force =
                    sanitize_vec3(Vec3::new(p.force_pot[0], p.force_pot[1], p.force_pot[2]));
                let acc = force * inv_mass;
                let old_pos = pos;

                match integrator {
                    IntegratorMode::VelocityVerlet => {
                        vel += acc * (0.5 * dt);
                        pos += vel * dt;
                    }
                    IntegratorMode::Langevin => {
                        // BAOAB: B (half) -> A (half) -> O -> A (half)
                        vel += acc * (0.5 * dt);
                        vel = vel.clamp_length_max(max_vel);
                        pos += vel * (0.5 * dt);
                        let sigma_v = ((1.0 - c1 * c1) * target_kt * inv_mass).max(0.0).sqrt();
                        let noise = rand_normal3(
                            p.meta[1] ^ step_idx.wrapping_mul(747_796_405) ^ rng_seed,
                            is_3d,
                        );
                        vel = vel * c1 + noise * sigma_v;
                        vel = vel.clamp_length_max(max_vel);
                        if !is_3d {
                            vel.z = 0.0;
                        }
                        pos += vel * (0.5 * dt);
                    }
                    IntegratorMode::Minimize => {
                        let max_disp = (max_vel * dt).min(cfg.simulation.min_grid_size * 0.25);
                        let disp = clamp_vec3_finite(acc * dt, max_disp);
                        pos += disp;
                        vel = Vec3::ZERO;
                    }
                }

                if !is_3d {
                    pos.z = 0.0;
                    vel.z = 0.0;
                }

                // Update continuous unwrapped position before applying periodic wrapping
                let mut unwrapped = Vec3::new(
                    a.unwrapped_local[0],
                    a.unwrapped_local[1],
                    a.unwrapped_local[2],
                ) + (pos - old_pos);

                match boundary {
                    BoundaryMode::Periodic => {
                        pos.x = pos.x.rem_euclid(box_arr[0]);
                        pos.y = pos.y.rem_euclid(box_arr[1]);
                        if is_3d {
                            pos.z = pos.z.rem_euclid(box_arr[2]);
                        }
                    }
                    BoundaryMode::SoftWall => {
                        let eps = SOFT_WALL_CLAMP_EPS;
                        pos.x = pos.x.clamp(eps, (box_arr[0] - eps).max(eps));
                        pos.y = pos.y.clamp(eps, (box_arr[1] - eps).max(eps));
                        if is_3d {
                            pos.z = pos.z.clamp(eps, (box_arr[2] - eps).max(eps));
                        }
                        unwrapped = pos;
                    }
                    BoundaryMode::Reflect => {
                        for axis in 0..if is_3d { 3 } else { 2 } {
                            (pos[axis], vel[axis]) =
                                reflect_axis(pos[axis], vel[axis], box_arr[axis]);
                        }
                        unwrapped = pos;
                    }
                }

                p.pos_radius[0] = pos.x;
                p.pos_radius[1] = pos.y;
                p.pos_radius[2] = pos.z;
                p.vel_inv_mass[0] = vel.x;
                p.vel_inv_mass[1] = vel.y;
                p.vel_inv_mass[2] = vel.z;
                a.unwrapped_local[0] = unwrapped.x;
                a.unwrapped_local[1] = unwrapped.y;
                a.unwrapped_local[2] = unwrapped.z;
            });

        // Rebuild spatial hash grid after particle positions moved
        self.grid
            .rebuild(&mut self.particles, &mut self.aux, &self.effective_config);
        self.compute_local_counts();
        self.last_virial = self.compute_all_forces();

        // Stage 2: Second velocity half-step, thermostat, and velocity clamp
        let cfg = &self.effective_config;
        let max_v = cfg.simulation.max_velocity.max(1e-4);

        // First complete B half-step
        self.particles.par_iter_mut().for_each(|p| {
            let mut vel = sanitize_vec3(Vec3::new(
                p.vel_inv_mass[0],
                p.vel_inv_mass[1],
                p.vel_inv_mass[2],
            ));
            let inv_mass = p.vel_inv_mass[3];
            let force = sanitize_vec3(Vec3::new(p.force_pot[0], p.force_pot[1], p.force_pot[2]));
            match integrator {
                IntegratorMode::VelocityVerlet | IntegratorMode::Langevin => {
                    vel += force * (inv_mass * 0.5 * dt);
                }
                IntegratorMode::Minimize => {
                    vel = Vec3::ZERO;
                }
            }
            if !is_3d {
                vel.z = 0.0;
            }
            p.vel_inv_mass[0] = vel.x;
            p.vel_inv_mass[1] = vel.y;
            p.vel_inv_mass[2] = vel.z;
        });

        // Apply thermostat when integrator is not Minimize or BAOAB Langevin
        if integrator == IntegratorMode::VelocityVerlet {
            match thermostat {
                ThermostatMode::None => {}
                ThermostatMode::Berendsen => {
                    if target_strength > 0.0 {
                        let (sum_v2, finite_count) = self
                            .particles
                            .par_iter()
                            .map(|p| {
                                let vx = p.vel_inv_mass[0] as f64;
                                let vy = p.vel_inv_mass[1] as f64;
                                let vz = p.vel_inv_mass[2] as f64;
                                let v2 = vx * vx + vy * vy + vz * vz;
                                if v2.is_finite() {
                                    (v2, 1u64)
                                } else {
                                    (0.0, 0u64)
                                }
                            })
                            .reduce(|| (0.0, 0u64), |a, b| (a.0 + b.0, a.1 + b.1));
                        if sum_v2.is_finite() && finite_count > 0 {
                            let avg_v2 = (sum_v2 / (finite_count as f64)) as f32;
                            if avg_v2.is_finite() {
                                let factor = (1.0
                                    + (dt * target_strength) * (target_v2 / avg_v2.max(0.1) - 1.0))
                                    .max(0.01)
                                    .sqrt();
                                if factor.is_finite() {
                                    self.particles.par_iter_mut().for_each(|p| {
                                        p.vel_inv_mass[0] *= factor;
                                        p.vel_inv_mass[1] *= factor;
                                        if is_3d {
                                            p.vel_inv_mass[2] *= factor;
                                        }
                                    });
                                }
                            }
                        }
                    }
                }
                ThermostatMode::Langevin => {
                    self.particles.par_iter_mut().for_each(|p| {
                        let inv_mass = p.vel_inv_mass[3];
                        let sigma_v = ((1.0 - c1 * c1) * target_kt * inv_mass).max(0.0).sqrt();
                        let noise = rand_normal3(
                            p.meta[1] ^ step_idx.wrapping_mul(747_796_405) ^ rng_seed ^ 0x517c_c1b7,
                            is_3d,
                        );
                        let mut vel =
                            Vec3::new(p.vel_inv_mass[0], p.vel_inv_mass[1], p.vel_inv_mass[2]);
                        vel = vel * c1 + noise * sigma_v;
                        if !is_3d {
                            vel.z = 0.0;
                        }
                        p.vel_inv_mass[0] = vel.x;
                        p.vel_inv_mass[1] = vel.y;
                        p.vel_inv_mass[2] = vel.z;
                    });
                }
                ThermostatMode::NoseHoover => {
                    let (sum_ke, finite_count) = self
                        .particles
                        .par_iter()
                        .map(|p| {
                            let vx = p.vel_inv_mass[0] as f64;
                            let vy = p.vel_inv_mass[1] as f64;
                            let vz = p.vel_inv_mass[2] as f64;
                            let v2 = vx * vx + vy * vy + vz * vz;
                            let inv_m = f64::from(p.vel_inv_mass[3]);
                            let ke = 0.5 * v2 / inv_m;
                            if ke.is_finite() {
                                (ke, 1u64)
                            } else {
                                (0.0, 0u64)
                            }
                        })
                        .reduce(|| (0.0, 0u64), |a, b| (a.0 + b.0, a.1 + b.1));
                    if sum_ke.is_finite() && finite_count > 0 {
                        let dof = dof_per_particle * (finite_count as f32).max(1.0);
                        let q = (dof * target_kt.max(0.05)) * 10.0;
                        let dxi = (2.0 * (sum_ke as f32) - dof * target_kt) / q.max(1.0);
                        if dxi.is_finite() {
                            let prev_xi = if self.nose_hoover_xi.is_finite() {
                                self.nose_hoover_xi
                            } else {
                                0.0
                            };
                            let next_xi = (prev_xi + dt * dxi).clamp(-10.0, 10.0);
                            if next_xi.is_finite() {
                                self.nose_hoover_xi = next_xi;
                            }
                        }
                    }
                    let scale = if self.nose_hoover_xi.is_finite() {
                        (-self.nose_hoover_xi * dt).clamp(-0.5, 0.5).exp()
                    } else {
                        self.nose_hoover_xi = 0.0;
                        1.0
                    };
                    if scale.is_finite() {
                        self.particles.par_iter_mut().for_each(|p| {
                            p.vel_inv_mass[0] *= scale;
                            p.vel_inv_mass[1] *= scale;
                            if is_3d {
                                p.vel_inv_mass[2] *= scale;
                            }
                        });
                    }
                }
            }
        }

        // Clamp velocity magnitude (overflow-safe, zeroes non-finite vectors)
        self.particles.par_iter_mut().for_each(|p| {
            let v = Vec3::new(p.vel_inv_mass[0], p.vel_inv_mass[1], p.vel_inv_mass[2]);
            let vc = clamp_vec3_finite(v, max_v);
            p.vel_inv_mass[0] = vc.x;
            p.vel_inv_mass[1] = vc.y;
            p.vel_inv_mass[2] = vc.z;
        });

        self.step = self.step.saturating_add(1);
        self.sim_time += dt as f64;

        // Spontaneous conversions and proximity pair reactions
        if cfg.should_run_reactions_at_step(self.step) && self.apply_reactions() {
            // The next half-kick and snapshot must use forces for the new species.
            self.last_virial = self.compute_all_forces();
        }
    }

    fn compute_local_counts(&mut self) {
        let cfg = &self.effective_config;
        if !cfg.requires_local_count() {
            return;
        }
        let is_3d = cfg.simulation.three_dimensions;
        let is_pbc = cfg.simulation.boundary == BoundaryMode::Periodic;
        let box_arr = cfg.simulation.size.as_array(is_3d);
        let cutoff_r = cfg.simulation.cutoff_r;
        let cutoff_d = cfg.simulation.cutoff_d;
        let d = cutoff_d.max(1e-5);
        let lower = cutoff_r - d;
        let upper = cutoff_r + d;
        let lower_sq = if lower > 0.0 {
            (lower * lower).next_down()
        } else {
            0.0
        };
        let upper_sq = if upper > 0.0 {
            (upper * upper).next_up()
        } else {
            0.0
        };
        let particles = &self.particles;
        let grid = &self.grid;

        self.aux.par_iter_mut().enumerate().for_each(|(i, a)| {
            let pos_i = Vec3::new(
                particles[i].pos_radius[0],
                particles[i].pos_radius[1],
                particles[i].pos_radius[2],
            );
            let c = grid.cell_coords(particles[i].pos_radius, is_3d, is_pbc);
            let ox = grid.neighbor_offsets(0, is_pbc);
            let oy = grid.neighbor_offsets(1, is_pbc);
            let oz = if is_3d {
                grid.neighbor_offsets(2, is_pbc)
            } else {
                0..=0
            };
            let mut lc = 0.0f32;
            for dx in ox.clone() {
                for dy in oy.clone() {
                    for dz in oz.clone() {
                        if let Some(nc) = grid.resolve_neighbor_cell(c, [dx, dy, dz], is_3d, is_pbc)
                        {
                            let start = grid.cell_starts[nc] as usize;
                            let end = grid.cell_ends[nc] as usize;
                            for (j, p_j) in particles.iter().enumerate().take(end).skip(start) {
                                if j == i {
                                    continue;
                                }
                                let pos_j = Vec3::new(
                                    p_j.pos_radius[0],
                                    p_j.pos_radius[1],
                                    p_j.pos_radius[2],
                                );
                                let dr = min_image_vec(pos_i, pos_j, box_arr, is_3d, is_pbc);
                                let r2 = dr.length_squared();
                                if r2 < 1e-10 || r2 > upper_sq {
                                    continue;
                                }
                                if lower > 0.0 && r2 <= lower_sq {
                                    lc += 1.0;
                                } else {
                                    lc += tersoff_cutoff(r2.sqrt(), cutoff_r, cutoff_d).0;
                                }
                            }
                        }
                    }
                }
            }
            a.unwrapped_local[3] = lc;
        });
    }

    fn compute_all_forces(&mut self) -> f32 {
        if self.particles.is_empty() {
            return 0.0;
        }

        let cfg = &self.effective_config;
        let is_3d = cfg.simulation.three_dimensions;
        let is_pbc = cfg.simulation.boundary == BoundaryMode::Periodic;
        let is_soft_wall = cfg.simulation.boundary == BoundaryMode::SoftWall;
        let box_arr = cfg.simulation.size.as_array(is_3d);
        let max_force = cfg.simulation.max_force.max(1e-3);
        let wall_sigma = cfg.simulation.wall_sigma;
        let wall_epsilon = cfg.simulation.wall_epsilon;
        let has_sw = cfg.has_stillinger_weber();
        let symmetric_pairwise = !cfg.requires_local_count();
        let n_species = self.species_gpu.len();
        let n = self.particles.len();

        let finalize_force = |pos_i: Vec3, mut net_force: Vec3, mut pe_i: f32| -> (Vec3, f32) {
            if is_soft_wall {
                let (wall_pe, wall_force) = eval_soft_wall_forces(
                    pos_i,
                    box_arr,
                    is_3d,
                    wall_sigma,
                    wall_epsilon,
                    max_force,
                );
                net_force += wall_force;
                pe_i += wall_pe;
            }

            if !is_3d {
                net_force.z = 0.0;
            }
            net_force = clamp_vec3_finite(net_force, max_force);
            let pe_safe = if pe_i.is_finite() { pe_i } else { 0.0 };
            (net_force, pe_safe)
        };

        // Asymmetric pairwise path (e.g. tersoff_simple where force depends on per-particle local_count):
        // keep full-shell 3^d traversal so each particle evaluates using its own local_count.
        if !has_sw && !symmetric_pairwise {
            if self.force_scratch.len() != n {
                self.force_scratch.resize(n, [0.0; 4]);
            }

            let particles = &self.particles;
            let aux = &self.aux;
            let species_gpu = &self.species_gpu;
            let pair_table = &self.pair_table;
            let pair_cache = &self.pair_cache;
            let grid = &self.grid;

            let total_virial: f64 = self
                .force_scratch
                .par_iter_mut()
                .enumerate()
                .map(|(i, force_out)| {
                    let p_i = &particles[i];
                    let pos_i = Vec3::new(p_i.pos_radius[0], p_i.pos_radius[1], p_i.pos_radius[2]);
                    let vel_i = Vec3::new(
                        p_i.vel_inv_mass[0],
                        p_i.vel_inv_mass[1],
                        p_i.vel_inv_mass[2],
                    );
                    let type_i = p_i.meta[0] as usize;
                    let lc_i = aux[i].unwrapped_local[3];
                    let tersoff_b_row =
                        precompute_tersoff_b_row(pair_cache, pair_table, type_i, n_species, lc_i);

                    let mut net_force = Vec3::ZERO;
                    let mut pe_i = 0.0f32;
                    let mut virial_i = 0.0f32;

                    // Individual forces
                    if let Some(sp) = species_gpu.get(type_i) {
                        let (pe_ind, f_ind) = eval_individual_forces(sp, pos_i, vel_i, is_3d);
                        pe_i += pe_ind;
                        net_force += f_ind;
                    }

                    // Pairwise forces over 3^d neighborhood
                    let c = grid.cell_coords(p_i.pos_radius, is_3d, is_pbc);
                    let ox = grid.neighbor_offsets(0, is_pbc);
                    let oy = grid.neighbor_offsets(1, is_pbc);
                    let oz = if is_3d {
                        grid.neighbor_offsets(2, is_pbc)
                    } else {
                        0..=0
                    };

                    for dx in ox.clone() {
                        for dy in oy.clone() {
                            for dz in oz.clone() {
                                if let Some(nc) =
                                    grid.resolve_neighbor_cell(c, [dx, dy, dz], is_3d, is_pbc)
                                {
                                    let start = grid.cell_starts[nc] as usize;
                                    let end = grid.cell_ends[nc] as usize;
                                    for (j, p_j) in
                                        particles.iter().enumerate().take(end).skip(start)
                                    {
                                        if j == i {
                                            continue;
                                        }
                                        let type_j = p_j.meta[0] as usize;
                                        if type_i >= n_species || type_j >= n_species {
                                            continue;
                                        }
                                        let pair_idx = type_i * n_species + type_j;
                                        let cache = &pair_cache.entries[pair_idx];
                                        if cache.flags == 0 {
                                            continue;
                                        }
                                        let pos_j = Vec3::new(
                                            p_j.pos_radius[0],
                                            p_j.pos_radius[1],
                                            p_j.pos_radius[2],
                                        );
                                        let dr =
                                            min_image_vec(pos_i, pos_j, box_arr, is_3d, is_pbc);
                                        let r2 = dr.length_squared();
                                        if r2 < 1e-10 || r2 > cache.max_r_cut_sq {
                                            continue;
                                        }
                                        let r = r2.sqrt();
                                        {
                                            let entry = &pair_table[pair_idx];
                                            let (v_pair, f_scalar) = eval_pairwise_entry_cached(
                                                entry,
                                                cache,
                                                r,
                                                tersoff_b_row
                                                    .as_ref()
                                                    .map_or(0.0, |row| row[type_j]),
                                                max_force,
                                            );
                                            if f_scalar != 0.0 || v_pair != 0.0 {
                                                net_force += (dr / r) * f_scalar;
                                                pe_i += 0.5 * v_pair;
                                                virial_i += 0.5 * r * f_scalar;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    let (net_force, pe_i) = finalize_force(pos_i, net_force, pe_i);
                    *force_out = [net_force.x, net_force.y, net_force.z, pe_i];
                    if virial_i.is_finite() {
                        virial_i as f64
                    } else {
                        0.0
                    }
                })
                .sum();

            self.particles
                .par_iter_mut()
                .zip(self.force_scratch.par_iter())
                .for_each(|(p, &force_pot)| {
                    p.force_pot = force_pot;
                });

            return total_virial as f32;
        }

        // Persistent per-chunk scatter-reduce workspaces (zero steady-state allocs).
        // Used by both the half-shell symmetric pairwise branch and the Stillinger-Weber branch.
        let num_chunks = rayon::current_num_threads()
            .clamp(1, MAX_HISTOGRAM_CHUNKS)
            .min(n);
        let chunk_size = n.div_ceil(num_chunks);
        let actual_chunks = n.div_ceil(chunk_size);

        while self.chunk_scratch.len() < actual_chunks {
            self.chunk_scratch.push(ForceChunkScratch::new(n));
        }
        for scratch in &mut self.chunk_scratch[..actual_chunks] {
            scratch.ensure_len(n);
        }

        let particles = &self.particles;
        let aux = &self.aux;
        let species_gpu = &self.species_gpu;
        let pair_table = &self.pair_table;
        let pair_cache = &self.pair_cache;
        let sw_triplets = &self.sw_triplets;
        let grid = &self.grid;

        let total_virial: f64 = if !has_sw {
            // Half-shell symmetric pairwise traversal: visit each unordered adjacent cell pair once.
            // Because SpatialGrid::rebuild sorts particles by cell index, visit j > i for nc == c,
            // visit all j for nc > c, and skip nc < c.
            self.chunk_scratch[..actual_chunks]
                .par_iter_mut()
                .enumerate()
                .map(|(chunk_idx, scratch)| {
                    scratch.forces.fill(Vec3::ZERO);
                    scratch.pe.fill(0.0);
                    let mut chunk_virial = 0.0f64;

                    let start_i = chunk_idx * chunk_size;
                    let end_i = (start_i + chunk_size).min(n);

                    for i in start_i..end_i {
                        let p_i = &particles[i];
                        let pos_i =
                            Vec3::new(p_i.pos_radius[0], p_i.pos_radius[1], p_i.pos_radius[2]);
                        let vel_i = Vec3::new(
                            p_i.vel_inv_mass[0],
                            p_i.vel_inv_mass[1],
                            p_i.vel_inv_mass[2],
                        );
                        let type_i = p_i.meta[0] as usize;

                        let mut net_force_i = Vec3::ZERO;
                        let mut pe_i = 0.0f32;
                        let mut virial_i = 0.0f32;

                        // Individual forces
                        if let Some(sp) = species_gpu.get(type_i) {
                            let (pe_ind, f_ind) = eval_individual_forces(sp, pos_i, vel_i, is_3d);
                            pe_i += pe_ind;
                            net_force_i += f_ind;
                        }

                        let c = grid.cell_coords(p_i.pos_radius, is_3d, is_pbc);
                        let c_lin = grid.linear_cell(c[0], c[1], c[2]);
                        let ox = grid.neighbor_offsets(0, is_pbc);
                        let oy = grid.neighbor_offsets(1, is_pbc);
                        let oz = if is_3d {
                            grid.neighbor_offsets(2, is_pbc)
                        } else {
                            0..=0
                        };

                        for dx in ox.clone() {
                            for dy in oy.clone() {
                                for dz in oz.clone() {
                                    let Some(nc) =
                                        grid.resolve_neighbor_cell(c, [dx, dy, dz], is_3d, is_pbc)
                                    else {
                                        continue;
                                    };
                                    if nc < c_lin {
                                        continue;
                                    }
                                    let start = if nc == c_lin {
                                        i + 1
                                    } else {
                                        grid.cell_starts[nc] as usize
                                    };
                                    let end = grid.cell_ends[nc] as usize;
                                    if start >= end {
                                        continue;
                                    }
                                    for (offset, p_j) in particles[start..end].iter().enumerate() {
                                        let j = start + offset;
                                        let type_j = p_j.meta[0] as usize;
                                        if type_i >= n_species || type_j >= n_species {
                                            continue;
                                        }
                                        let pair_idx = type_i * n_species + type_j;
                                        let cache = &pair_cache.entries[pair_idx];
                                        if cache.flags == 0 {
                                            continue;
                                        }
                                        let pos_j = Vec3::new(
                                            p_j.pos_radius[0],
                                            p_j.pos_radius[1],
                                            p_j.pos_radius[2],
                                        );
                                        let dr =
                                            min_image_vec(pos_i, pos_j, box_arr, is_3d, is_pbc);
                                        let r2 = dr.length_squared();
                                        if r2 < 1e-10 || r2 > cache.max_r_cut_sq {
                                            continue;
                                        }
                                        let r = r2.sqrt();
                                        {
                                            let entry = &pair_table[pair_idx];
                                            let (v_pair, f_scalar) = eval_pairwise_entry_cached(
                                                entry, cache, r, 0.0, max_force,
                                            );
                                            if f_scalar != 0.0 || v_pair != 0.0 {
                                                let f_vec = (dr / r) * f_scalar;
                                                let half_v = 0.5 * v_pair;
                                                net_force_i += f_vec;
                                                pe_i += half_v;
                                                scratch.forces[j] -= f_vec;
                                                scratch.pe[j] += half_v;
                                                virial_i += r * f_scalar;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        scratch.forces[i] += net_force_i;
                        scratch.pe[i] += pe_i;
                        if virial_i.is_finite() {
                            chunk_virial += virial_i as f64;
                        }
                    }

                    chunk_virial
                })
                .sum()
        } else {
            // Single-pass 3-body Stillinger-Weber with half-shell 2-body evaluation (when symmetric).
            self.chunk_scratch[..actual_chunks]
                .par_iter_mut()
                .enumerate()
                .map(|(chunk_idx, scratch)| {
                    scratch.forces.fill(Vec3::ZERO);
                    scratch.pe.fill(0.0);
                    let mut chunk_virial = 0.0f64;

                    let start_i = chunk_idx * chunk_size;
                    let end_i = (start_i + chunk_size).min(n);

                    for i in start_i..end_i {
                        let p_i = &particles[i];
                        let pos_i =
                            Vec3::new(p_i.pos_radius[0], p_i.pos_radius[1], p_i.pos_radius[2]);
                        let vel_i = Vec3::new(
                            p_i.vel_inv_mass[0],
                            p_i.vel_inv_mass[1],
                            p_i.vel_inv_mass[2],
                        );
                        let type_i = p_i.meta[0] as usize;
                        let lc_i = aux[i].unwrapped_local[3];
                        let tersoff_b_row = precompute_tersoff_b_row(
                            pair_cache, pair_table, type_i, n_species, lc_i,
                        );

                        let mut net_force_i = Vec3::ZERO;
                        let mut pe_i = 0.0f32;
                        let mut virial_i = 0.0f32;

                        // Individual forces
                        if let Some(sp) = species_gpu.get(type_i) {
                            let (pe_ind, f_ind) = eval_individual_forces(sp, pos_i, vel_i, is_3d);
                            pe_i += pe_ind;
                            net_force_i += f_ind;
                        }

                        scratch.neighbors.clear();

                        // Pairwise forces (half-shell when symmetric) and full SW neighbor collection over 3^d neighborhood
                        let c = grid.cell_coords(p_i.pos_radius, is_3d, is_pbc);
                        let ox = grid.neighbor_offsets(0, is_pbc);
                        let oy = grid.neighbor_offsets(1, is_pbc);
                        let oz = if is_3d {
                            grid.neighbor_offsets(2, is_pbc)
                        } else {
                            0..=0
                        };

                        for dx in ox.clone() {
                            for dy in oy.clone() {
                                for dz in oz.clone() {
                                    if let Some(nc) =
                                        grid.resolve_neighbor_cell(c, [dx, dy, dz], is_3d, is_pbc)
                                    {
                                        let start = grid.cell_starts[nc] as usize;
                                        let end = grid.cell_ends[nc] as usize;
                                        for (j, p_j) in
                                            particles.iter().enumerate().take(end).skip(start)
                                        {
                                            if j == i {
                                                continue;
                                            }
                                            let type_j = p_j.meta[0] as usize;
                                            if type_i >= n_species || type_j >= n_species {
                                                continue;
                                            }
                                            let pair_idx = type_i * n_species + type_j;
                                            let cache = &pair_cache.entries[pair_idx];
                                            if cache.flags == 0 {
                                                continue;
                                            }
                                            let pos_j = Vec3::new(
                                                p_j.pos_radius[0],
                                                p_j.pos_radius[1],
                                                p_j.pos_radius[2],
                                            );
                                            let dr =
                                                min_image_vec(pos_i, pos_j, box_arr, is_3d, is_pbc);
                                            let r2 = dr.length_squared();
                                            if r2 < 1e-10 || r2 > cache.max_r_cut_sq {
                                                continue;
                                            }
                                            {
                                                let entry = &pair_table[pair_idx];
                                                let is_sw_pair = (entry.meta[0]
                                                    & crate::gpu_types::PAIR_STILLINGER_WEBER)
                                                    != 0;
                                                if symmetric_pairwise {
                                                    if j > i {
                                                        let r = r2.sqrt();
                                                        let (v_pair, f_scalar) =
                                                            eval_pairwise_entry_cached(
                                                                entry, cache, r, 0.0, max_force,
                                                            );
                                                        if f_scalar != 0.0 || v_pair != 0.0 {
                                                            let f_vec = (dr / r) * f_scalar;
                                                            let half_v = 0.5 * v_pair;
                                                            net_force_i += f_vec;
                                                            pe_i += half_v;
                                                            scratch.forces[j] -= f_vec;
                                                            scratch.pe[j] += half_v;
                                                            virial_i += r * f_scalar;
                                                        }
                                                        if is_sw_pair {
                                                            let u = -dr;
                                                            if let Some(pre) =
                                                                SwPrecomputedPair::new(
                                                                    u,
                                                                    r,
                                                                    entry.sw_two[1],
                                                                    entry.sw_two[2],
                                                                    entry.sw_angle[0],
                                                                )
                                                            {
                                                                scratch.neighbors.push(
                                                                    SwNeighbor {
                                                                        idx: j,
                                                                        u,
                                                                        pre,
                                                                        type_id: type_j,
                                                                    },
                                                                );
                                                            }
                                                        }
                                                    } else if is_sw_pair {
                                                        let sig = entry.sw_two[1].max(1e-4);
                                                        let r_cut = entry.sw_two[2] * sig;
                                                        if r_cut > 0.0 && r2 < r_cut * r_cut {
                                                            let r = r2.sqrt();
                                                            let u = -dr;
                                                            if let Some(pre) =
                                                                SwPrecomputedPair::new(
                                                                    u,
                                                                    r,
                                                                    entry.sw_two[1],
                                                                    entry.sw_two[2],
                                                                    entry.sw_angle[0],
                                                                )
                                                            {
                                                                scratch.neighbors.push(
                                                                    SwNeighbor {
                                                                        idx: j,
                                                                        u,
                                                                        pre,
                                                                        type_id: type_j,
                                                                    },
                                                                );
                                                            }
                                                        }
                                                    }
                                                } else {
                                                    let r = r2.sqrt();
                                                    let (v_pair, f_scalar) =
                                                        eval_pairwise_entry_cached(
                                                            entry,
                                                            cache,
                                                            r,
                                                            tersoff_b_row
                                                                .as_ref()
                                                                .map_or(0.0, |row| row[type_j]),
                                                            max_force,
                                                        );
                                                    if f_scalar != 0.0 || v_pair != 0.0 {
                                                        net_force_i += (dr / r) * f_scalar;
                                                        pe_i += 0.5 * v_pair;
                                                        virial_i += 0.5 * r * f_scalar;
                                                    }
                                                    if is_sw_pair {
                                                        let u = -dr;
                                                        if let Some(pre) = SwPrecomputedPair::new(
                                                            u,
                                                            r,
                                                            entry.sw_two[1],
                                                            entry.sw_two[2],
                                                            entry.sw_angle[0],
                                                        ) {
                                                            scratch.neighbors.push(SwNeighbor {
                                                                idx: j,
                                                                u,
                                                                pre,
                                                                type_id: type_j,
                                                            });
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Single-pass 3-body Stillinger-Weber: evaluate each physical triplet once at apex i
                        let n_nb = scratch.neighbors.len();
                        for a in 0..n_nb {
                            let na = scratch.neighbors[a];
                            for b in (a + 1)..n_nb {
                                let nb = scratch.neighbors[b];
                                let Some(&triplet) = sw_triplets.get(sw_triplet_index(
                                    type_i, na.type_id, nb.type_id, n_species,
                                )) else {
                                    continue;
                                };
                                if triplet.params[3] <= 0.0 {
                                    continue;
                                }
                                let (v3, f_center, f_arm_a, f_arm_b) =
                                    stillinger_weber_three_body_precomputed(
                                        &na.pre,
                                        &nb.pre,
                                        triplet.params[0],
                                        triplet.params[1],
                                        triplet.params[2],
                                    );
                                let pe_share = v3 / 3.0;
                                net_force_i += f_center;
                                pe_i += pe_share;
                                scratch.forces[na.idx] += f_arm_a;
                                scratch.pe[na.idx] += pe_share;
                                scratch.forces[nb.idx] += f_arm_b;
                                scratch.pe[nb.idx] += pe_share;
                                virial_i += na.u.dot(f_arm_a) + nb.u.dot(f_arm_b);
                            }
                        }

                        scratch.forces[i] += net_force_i;
                        scratch.pe[i] += pe_i;
                        if virial_i.is_finite() {
                            chunk_virial += virial_i as f64;
                        }
                    }

                    chunk_virial
                })
                .sum()
        };

        let chunk_scratch = &self.chunk_scratch[..actual_chunks];
        self.particles
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, p)| {
                let mut net_force = Vec3::ZERO;
                let mut pe_i = 0.0f32;
                for scratch in chunk_scratch {
                    net_force += scratch.forces[i];
                    pe_i += scratch.pe[i];
                }
                let pos_i = Vec3::new(p.pos_radius[0], p.pos_radius[1], p.pos_radius[2]);
                let (f, pe) = finalize_force(pos_i, net_force, pe_i);
                p.force_pot = [f.x, f.y, f.z, pe];
            });

        if total_virial.is_finite() {
            total_virial as f32
        } else {
            0.0
        }
    }

    fn apply_reactions(&mut self) -> bool {
        let cfg = &self.effective_config;
        let n = self.particles.len();
        let is_3d = cfg.simulation.three_dimensions;
        let is_pbc = cfg.simulation.boundary == BoundaryMode::Periodic;
        let box_arr = cfg.simulation.size.as_array(is_3d);
        let grid = &self.grid;
        let species_gpu = &self.species_gpu;

        // Reactions run at the end of step `step_idx` (matching GPU `uniforms.modes.z`).
        let step_idx = self.step.saturating_sub(1) as u32;
        let rng_seed = derive_rng_seed(self.seed);
        let mut claimed = vec![false; n];
        let mut species_changed = false;

        // 1. Pair proximity reactions (atomic claim semantics via `claimed`)
        if !self.reactions_gpu.is_empty() {
            for i in 0..n {
                if claimed[i] {
                    continue;
                }
                let p_i = self.particles[i];
                let pos_i = Vec3::new(p_i.pos_radius[0], p_i.pos_radius[1], p_i.pos_radius[2]);
                let vel_i = Vec3::new(
                    p_i.vel_inv_mass[0],
                    p_i.vel_inv_mass[1],
                    p_i.vel_inv_mass[2],
                );
                let ti = p_i.meta[0];
                let c = grid.cell_coords(p_i.pos_radius, is_3d, is_pbc);
                let ox = grid.neighbor_offsets(0, is_pbc);
                let oy = grid.neighbor_offsets(1, is_pbc);
                let oz = if is_3d {
                    grid.neighbor_offsets(2, is_pbc)
                } else {
                    0..=0
                };
                let mut salt = 1u32;

                'rxn_search: for dz in oz.clone() {
                    for dy in oy.clone() {
                        for dx in ox.clone() {
                            if let Some(nc) =
                                grid.resolve_neighbor_cell(c, [dx, dy, dz], is_3d, is_pbc)
                            {
                                let start = grid.cell_starts[nc] as usize;
                                let end = grid.cell_ends[nc] as usize;
                                for j in start..end {
                                    if j <= i || claimed[j] {
                                        continue;
                                    }
                                    let p_j = self.particles[j];
                                    let tj = p_j.meta[0];
                                    let pos_j = Vec3::new(
                                        p_j.pos_radius[0],
                                        p_j.pos_radius[1],
                                        p_j.pos_radius[2],
                                    );
                                    let dr = min_image_vec(pos_i, pos_j, box_arr, is_3d, is_pbc);
                                    let d2 = dr.length_squared();

                                    for rxn in &self.reactions_gpu {
                                        let forward = rxn.types[0] == ti && rxn.types[1] == tj;
                                        let swapped = rxn.types[1] == ti && rxn.types[0] == tj;
                                        if (!forward && !swapped)
                                            || d2 > rxn.params[0] * rxn.params[0]
                                        {
                                            continue;
                                        }
                                        if rxn.params[2] > 0.0 {
                                            let vel_j = Vec3::new(
                                                p_j.vel_inv_mass[0],
                                                p_j.vel_inv_mass[1],
                                                p_j.vel_inv_mass[2],
                                            );
                                            let inv_reduced_mass =
                                                p_i.vel_inv_mass[3] + p_j.vel_inv_mass[3];
                                            let ke_rel = 0.5 * (vel_i - vel_j).length_squared()
                                                / inv_reduced_mass;
                                            if ke_rel < rxn.params[2] {
                                                continue;
                                            }
                                        }
                                        salt = salt.wrapping_add(1);
                                        let u = rand_f32(
                                            p_i.meta[1]
                                                ^ p_j.meta[1].wrapping_mul(1_664_525)
                                                ^ step_idx.wrapping_mul(747_796_405)
                                                ^ rng_seed
                                                ^ salt,
                                        );
                                        if rxn.params[1] > 0.0 && u <= rxn.params[1] {
                                            let (new_ti, new_tj) = if forward {
                                                (rxn.types[2], rxn.types[3])
                                            } else {
                                                (rxn.types[3], rxn.types[2])
                                            };
                                            species_changed |= new_ti != ti || new_tj != tj;
                                            claimed[i] = true;
                                            claimed[j] = true;
                                            set_particle_species(
                                                &mut self.particles,
                                                species_gpu,
                                                i,
                                                new_ti,
                                            );
                                            set_particle_species(
                                                &mut self.particles,
                                                species_gpu,
                                                j,
                                                new_tj,
                                            );
                                            break 'rxn_search;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Spontaneous per-species `convertTo` (skip particles claimed by pair reactions)
        for (i, &is_claimed) in claimed.iter().enumerate().take(n) {
            if is_claimed {
                continue;
            }
            let ti = self.particles[i].meta[0] as usize;
            if let Some(sp) = species_gpu.get(ti) {
                let target = sp.convert_meta[0];
                let chance = sp.convert_params[0];
                if target >= 0 && chance > 0.0 {
                    let u = rand_f32(
                        self.particles[i].meta[1]
                            ^ step_idx.wrapping_mul(2_654_435_761)
                            ^ rng_seed
                            ^ 0x6c07_8965,
                    );
                    if u <= chance {
                        species_changed |= target as usize != ti;
                        set_particle_species(&mut self.particles, species_gpu, i, target as u32);
                    }
                }
            }
        }
        species_changed
    }

    pub fn stats(&self) -> GpuStatsOut {
        let mut sum_v2 = 0.0f64;
        let mut sum_ke = 0.0f64;
        let mut sum_pe = 0.0f64;
        for p in &self.particles {
            let vx = p.vel_inv_mass[0] as f64;
            let vy = p.vel_inv_mass[1] as f64;
            let vz = p.vel_inv_mass[2] as f64;
            let v2 = vx * vx + vy * vy + vz * vz;
            if v2.is_finite() {
                let inv_m = f64::from(p.vel_inv_mass[3]);
                let mass = 1.0 / inv_m;
                let ke = 0.5 * mass * v2;
                sum_v2 += v2;
                if ke.is_finite() {
                    sum_ke += ke;
                }
            }
            let pe = p.force_pot[3] as f64;
            if pe.is_finite() {
                sum_pe += pe;
            }
        }
        GpuStatsOut {
            sum_v2: sum_v2 as f32,
            sum_ke: sum_ke as f32,
            sum_pe: sum_pe as f32,
            sum_virial: if self.last_virial.is_finite() {
                self.last_virial
            } else {
                0.0
            },
        }
    }

    pub fn snapshot(&self) -> ParticleSnapshot {
        let cfg = &self.effective_config;
        let is_3d = cfg.simulation.three_dimensions;
        let box_size = cfg.simulation.size.as_array(is_3d);
        let n = self.particles.len();
        let mut positions = Vec::with_capacity(n);
        let mut velocities = Vec::with_capacity(n);
        let mut forces = Vec::with_capacity(n);
        let mut potential_energies = Vec::with_capacity(n);
        let mut unwrapped_positions = Vec::with_capacity(n);
        let mut types = Vec::with_capacity(n);
        let mut orig_ids = Vec::with_capacity(n);
        let mut local_counts = Vec::with_capacity(n);
        let mut cluster_ids = Vec::with_capacity(n);
        let mut any_cluster = false;

        for (p, a) in self.particles.iter().zip(self.aux.iter()) {
            positions.push([p.pos_radius[0], p.pos_radius[1], p.pos_radius[2]]);
            velocities.push([p.vel_inv_mass[0], p.vel_inv_mass[1], p.vel_inv_mass[2]]);
            forces.push([p.force_pot[0], p.force_pot[1], p.force_pot[2]]);
            potential_energies.push(p.force_pot[3]);
            unwrapped_positions.push([
                a.unwrapped_local[0],
                a.unwrapped_local[1],
                a.unwrapped_local[2],
            ]);
            types.push(p.meta[0]);
            orig_ids.push(p.meta[1]);
            local_counts.push(a.unwrapped_local[3]);
            if p.meta[2] != u32::MAX {
                any_cluster = true;
            }
            cluster_ids.push(p.meta[2]);
        }

        ParticleSnapshot {
            positions,
            velocities,
            forces,
            potential_energies,
            unwrapped_positions,
            types,
            orig_ids,
            local_counts,
            cluster_ids: if any_cluster { Some(cluster_ids) } else { None },
            step: self.step,
            sim_time: self.sim_time,
            box_size,
            is_3d,
            boundary: cfg.simulation.boundary,
            species_names: cfg.species_names().into(),
            species_masses: cfg.particles.iter().map(|s| s.def.mass).collect(),
            species_radii: cfg.particles.iter().map(|s| s.def.radius).collect(),
        }
    }
}

#[inline]
fn set_particle_species(
    particles: &mut [ParticleGpu],
    species_gpu: &[SpeciesGpu],
    idx: usize,
    new_type: u32,
) {
    if let Some(sp) = species_gpu.get(new_type as usize) {
        particles[idx].meta[0] = new_type;
        particles[idx].pos_radius[3] = sp.phys[0];
        particles[idx].vel_inv_mass[3] = sp.phys[2];
    }
}

#[inline]
fn sanitize_vec3(v: Vec3) -> Vec3 {
    if v.is_finite() {
        v
    } else {
        Vec3::ZERO
    }
}

#[inline]
fn clamp_vec3_finite(v: Vec3, max_len: f32) -> Vec3 {
    if !v.is_finite() {
        return Vec3::ZERO;
    }
    let max_comp = v.x.abs().max(v.y.abs()).max(v.z.abs());
    if max_comp == 0.0 {
        return v;
    }
    let scaled = v / max_comp;
    let s_len = scaled.length();
    let len = s_len * max_comp;
    if !len.is_finite() {
        return if s_len > 0.0 && s_len.is_finite() {
            (scaled / s_len) * max_len
        } else {
            Vec3::ZERO
        };
    }
    if len > max_len {
        (scaled / s_len) * max_len
    } else {
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::potentials::eval_pairwise_entry;
    use crate::yaml_compat::parse_yaml_config;

    #[test]
    fn parallel_spatial_grid_matches_serial_order_exactly() {
        for (is_3d, boundary) in [
            (false, "periodic"),
            (false, "reflect"),
            (false, "softWall"),
            (true, "periodic"),
            (true, "reflect"),
            (true, "softWall"),
        ] {
            let yaml = format!(
                r#"
simulation:
  count: 513
  minGridSize: 8.0
  dT: 0.005
  threeDimensions: {is_3d}
  boundary: {boundary}
  size: {{ width: 64, height: 64, depth: 64 }}
particles:
  A: {{ color: "ff0000", radius: 1.0, distribution: 1 }}
interactions: {{}}
"#
            );
            let cfg = parse_yaml_config(&yaml).expect("valid config");
            let init = init_particles(&cfg, 12345);

            let mut p_serial = init.particles.clone();
            let mut a_serial = init.aux.clone();
            let mut grid_serial = SpatialGrid::new();
            grid_serial.rebuild_with_threshold(&mut p_serial, &mut a_serial, &cfg, usize::MAX);

            let mut p_par = init.particles.clone();
            let mut a_par = init.aux.clone();
            let mut grid_par = SpatialGrid::new();
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .expect("rayon pool");
            pool.install(|| {
                grid_par.rebuild_with_threshold(&mut p_par, &mut a_par, &cfg, 0);
            });

            assert_eq!(grid_serial.cell_starts, grid_par.cell_starts);
            assert_eq!(grid_serial.cell_ends, grid_par.cell_ends);
            assert_eq!(p_serial.len(), p_par.len());
            for (ps, pp) in p_serial.iter().zip(p_par.iter()) {
                assert_eq!(bytemuck::bytes_of(ps), bytemuck::bytes_of(pp));
            }
            for (as_, ap) in a_serial.iter().zip(a_par.iter()) {
                assert_eq!(bytemuck::bytes_of(as_), bytemuck::bytes_of(ap));
            }
        }
    }

    #[test]
    fn clamp_vec3_finite_handles_large_vectors_and_non_finite_values() {
        let huge = Vec3::new(3e25, 4e25, 0.0);
        let clamped = clamp_vec3_finite(huge, 10.0);
        assert!(clamped.is_finite());
        assert!((clamped.length() - 10.0).abs() < 1e-4, "{clamped:?}");
        assert!((clamped.x - 6.0).abs() < 1e-4 && (clamped.y - 8.0).abs() < 1e-4);

        let near_max = Vec3::new(f32::MAX, f32::MAX, f32::MAX);
        let clamped_max = clamp_vec3_finite(near_max, 5.0);
        assert!(clamped_max.is_finite());
        assert!((clamped_max.length() - 5.0).abs() < 1e-4, "{clamped_max:?}");

        assert_eq!(
            clamp_vec3_finite(Vec3::new(f32::NAN, 1.0, 0.0), 10.0),
            Vec3::ZERO
        );
        assert_eq!(
            clamp_vec3_finite(Vec3::new(f32::INFINITY, 1.0, 0.0), 10.0),
            Vec3::ZERO
        );
        assert_eq!(
            clamp_vec3_finite(Vec3::new(1.0, f32::NEG_INFINITY, 0.0), 10.0),
            Vec3::ZERO
        );
    }

    #[test]
    fn cpu_sim_zeroes_injected_nan_and_protects_thermostats() {
        for thermostat in ["berendsen", "noseHoover"] {
            let yaml = format!(
                r#"
simulation:
  count: 16
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: {thermostat}
  targetVelocity: 2.0
  targetVelocityStrength: 5.0
  initTemperature: 0.8
  size: {{ width: 40, height: 40, depth: 40 }}
particles:
  A: {{ color: "38bdf8", radius: 1.0, distribution: 1 }}
interactions:
  lennardJones:
    A-A: {{ sigma: 2.0, epsilon: 1.0 }}
"#
            );
            let cfg = parse_yaml_config(&yaml).unwrap();
            let mut sim = CpuSimulation::new(&cfg, 42);
            sim.particles[0].vel_inv_mass[0] = f32::NAN;
            sim.particles[1].force_pot[1] = f32::NAN;
            sim.particles[2].vel_inv_mass[0] = 1e25;
            sim.particles[2].vel_inv_mass[1] = 1e25;

            sim.step(5);

            assert!(sim.nose_hoover_xi.is_finite());
            let stats = sim.stats();
            assert!(
                stats.sum_v2.is_finite()
                    && stats.sum_ke.is_finite()
                    && stats.sum_pe.is_finite()
                    && stats.sum_virial.is_finite(),
                "non-finite stats under {thermostat}: {stats:?}"
            );
            let snap = sim.snapshot();
            for i in 0..snap.len() {
                for d in 0..3 {
                    assert!(
                        snap.positions[i][d].is_finite(),
                        "{thermostat}: non-finite pos at {i}[{d}]"
                    );
                    assert!(
                        snap.velocities[i][d].is_finite(),
                        "{thermostat}: non-finite vel at {i}[{d}]"
                    );
                    assert!(
                        snap.forces[i][d].is_finite(),
                        "{thermostat}: non-finite force at {i}[{d}]"
                    );
                }
                assert!(snap.potential_energies[i].is_finite());
            }
        }
    }

    #[test]
    fn update_overrides_syncs_cached_mass_and_radius_and_preserves_state() {
        let yaml = r#"
simulation:
  count: 16
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 1.5
  size: { width: 30, height: 30, depth: 30 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
  B: { color: "f97316", radius: 1.5, mass: 2.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 0.5 }
    A-B: { sigma: 2.0, epsilon: 0.5 }
    B-B: { sigma: 2.0, epsilon: 0.5 }
"#;
        let cfg = parse_yaml_config(yaml).unwrap();
        let mut sim = CpuSimulation::new(&cfg, 123);
        sim.step(5);

        let before_step = sim.step_count();
        let before_time = sim.sim_time();
        let mut before_by_orig = vec![([0.0f32; 3], [0.0f32; 3]); sim.particles.len()];
        for p in &sim.particles {
            let oid = p.meta[1] as usize;
            before_by_orig[oid] = (
                [p.pos_radius[0], p.pos_radius[1], p.pos_radius[2]],
                [p.vel_inv_mass[0], p.vel_inv_mass[1], p.vel_inv_mass[2]],
            );
        }

        // Verify force_parameters_differ triggers on mass-only and radius-only changes.
        let mut mass_only = RuntimeOverrides::default();
        mass_only.params.insert("particles.A.mass".into(), 4.0);
        assert!(cfg.force_parameters_differ(&cfg.apply_overrides(&mass_only)));
        let mut radius_only = RuntimeOverrides::default();
        radius_only.params.insert("particles.B.radius".into(), 2.75);
        assert!(cfg.force_parameters_differ(&cfg.apply_overrides(&radius_only)));

        // Apply live mass override on A and radius override on B.
        let mut overrides = RuntimeOverrides::default();
        overrides.params.insert("particles.A.mass".into(), 4.0);
        overrides.params.insert("particles.B.radius".into(), 2.75);
        sim.update_overrides(&overrides).expect("valid overrides");

        assert_eq!(sim.step_count(), before_step);
        assert_eq!(sim.sim_time(), before_time);

        let mut expected_ke = 0.0f64;
        for p in &sim.particles {
            let oid = p.meta[1] as usize;
            let (prev_pos, prev_vel) = before_by_orig[oid];
            assert_eq!(
                [p.pos_radius[0], p.pos_radius[1], p.pos_radius[2]],
                prev_pos
            );
            assert_eq!(
                [p.vel_inv_mass[0], p.vel_inv_mass[1], p.vel_inv_mass[2]],
                prev_vel
            );
            match p.meta[0] {
                0 => {
                    assert!((p.pos_radius[3] - 1.0).abs() < 1e-6);
                    assert!((p.vel_inv_mass[3] - 0.25).abs() < 1e-6);
                    let v2 = (prev_vel[0] as f64).powi(2)
                        + (prev_vel[1] as f64).powi(2)
                        + (prev_vel[2] as f64).powi(2);
                    expected_ke += 0.5 * 4.0 * v2;
                }
                1 => {
                    assert!((p.pos_radius[3] - 2.75).abs() < 1e-6);
                    assert!((p.vel_inv_mass[3] - 0.5).abs() < 1e-6);
                    let v2 = (prev_vel[0] as f64).powi(2)
                        + (prev_vel[1] as f64).powi(2)
                        + (prev_vel[2] as f64).powi(2);
                    expected_ke += 0.5 * 2.0 * v2;
                }
                other => panic!("unexpected species id {other}"),
            }
        }

        let stats = sim.stats();
        assert!(
            (stats.sum_ke as f64 - expected_ke).abs() <= 1e-4 * expected_ke.max(1.0),
            "KE mismatch after live mass override: stats={} expected={}",
            stats.sum_ke,
            expected_ke
        );

        // Verify mass floor clamping at 1e-4 (inv_mass = 1e4).
        overrides.params.insert("particles.A.mass".into(), 0.0);
        sim.update_overrides(&overrides).expect("valid overrides");
        for p in &sim.particles {
            if p.meta[0] == 0 {
                assert!(p.vel_inv_mass[3].is_finite());
                assert!((p.vel_inv_mass[3] - 1e4).abs() < 1e-1);
            }
        }
    }

    #[test]
    fn cpu_gravity_after_live_mass_override_accelerates_at_g() {
        let yaml = r#"
simulation:
  count: 1
  minGridSize: 10.0
  dT: 0.01
  maxVelocity: 100.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 50, height: 50, depth: 50 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
interactions:
  gravity:
    global: { gy: -9.8 }
"#;
        let cfg = parse_yaml_config(yaml).unwrap();
        let mut sim = CpuSimulation::new(&cfg, 7);
        sim.step(2);

        let mut overrides = RuntimeOverrides::default();
        overrides.params.insert("particles.A.mass".into(), 5.0);
        sim.update_overrides(&overrides).expect("valid overrides");

        let vy_before = sim.particles[0].vel_inv_mass[1];
        let fy = sim.particles[0].force_pot[1];
        assert!(
            (fy - (-9.8 * 5.0)).abs() < 1e-4,
            "expected gravitational force -49.0, got {fy}"
        );

        let steps = 10u32;
        sim.step(steps);
        let vy_after = sim.particles[0].vel_inv_mass[1];
        let accel_y = (vy_after - vy_before) / (steps as f32 * cfg.simulation.dt);
        assert!(
            (accel_y - (-9.8)).abs() < 1e-3,
            "expected vertical acceleration -9.8 after mass override, got {accel_y}"
        );
    }

    /// Reference full-shell force, potential energy, and virial evaluator over the `3^d`
    /// neighborhood (matching the pre-half-shell `compute_all_forces` semantics).
    fn reference_full_shell_forces(sim: &CpuSimulation) -> (Vec<[f32; 4]>, f32) {
        let cfg = &sim.effective_config;
        let is_3d = cfg.simulation.three_dimensions;
        let is_pbc = cfg.simulation.boundary == BoundaryMode::Periodic;
        let is_soft_wall = cfg.simulation.boundary == BoundaryMode::SoftWall;
        let box_arr = cfg.simulation.size.as_array(is_3d);
        let max_force = cfg.simulation.max_force.max(1e-3);
        let wall_sigma = cfg.simulation.wall_sigma;
        let wall_epsilon = cfg.simulation.wall_epsilon;
        let has_sw = cfg.has_stillinger_weber();
        let n_species = sim.species_gpu.len();
        let sw_triplets = &sim.sw_triplets;
        let n = sim.particles.len();

        let mut forces = vec![Vec3::ZERO; n];
        let mut pe = vec![0.0f32; n];
        let mut total_virial = 0.0f64;

        for i in 0..n {
            let p_i = &sim.particles[i];
            let pos_i = Vec3::new(p_i.pos_radius[0], p_i.pos_radius[1], p_i.pos_radius[2]);
            let vel_i = Vec3::new(
                p_i.vel_inv_mass[0],
                p_i.vel_inv_mass[1],
                p_i.vel_inv_mass[2],
            );
            let type_i = p_i.meta[0] as usize;
            let lc_i = sim.aux[i].unwrapped_local[3];

            let mut net_force_i = Vec3::ZERO;
            let mut pe_i = 0.0f32;
            let mut virial_i = 0.0f32;
            let mut sw_neighbors = Vec::new();

            if let Some(sp) = sim.species_gpu.get(type_i) {
                let (pe_ind, f_ind) = eval_individual_forces(sp, pos_i, vel_i, is_3d);
                pe_i += pe_ind;
                net_force_i += f_ind;
            }

            let c = sim.grid.cell_coords(p_i.pos_radius, is_3d, is_pbc);
            let ox = sim.grid.neighbor_offsets(0, is_pbc);
            let oy = sim.grid.neighbor_offsets(1, is_pbc);
            let oz = if is_3d {
                sim.grid.neighbor_offsets(2, is_pbc)
            } else {
                0..=0
            };

            for dx in ox.clone() {
                for dy in oy.clone() {
                    for dz in oz.clone() {
                        if let Some(nc) =
                            sim.grid
                                .resolve_neighbor_cell(c, [dx, dy, dz], is_3d, is_pbc)
                        {
                            let start = sim.grid.cell_starts[nc] as usize;
                            let end = sim.grid.cell_ends[nc] as usize;
                            for (j, p_j) in sim.particles.iter().enumerate().take(end).skip(start) {
                                if j == i {
                                    continue;
                                }
                                let pos_j = Vec3::new(
                                    p_j.pos_radius[0],
                                    p_j.pos_radius[1],
                                    p_j.pos_radius[2],
                                );
                                let dr = min_image_vec(pos_i, pos_j, box_arr, is_3d, is_pbc);
                                let r2 = dr.length_squared();
                                if r2 < 1e-10 {
                                    continue;
                                }
                                let r = r2.sqrt();
                                let type_j = p_j.meta[0] as usize;
                                let pair_idx = type_i * n_species + type_j;
                                if let Some(entry) = sim.pair_table.get(pair_idx) {
                                    let (v_pair, f_scalar) =
                                        eval_pairwise_entry(entry, r, lc_i, max_force);
                                    if f_scalar != 0.0 || v_pair != 0.0 {
                                        net_force_i += (dr / r) * f_scalar;
                                        pe_i += 0.5 * v_pair;
                                        virial_i += 0.5 * r * f_scalar;
                                    }
                                    if has_sw
                                        && (entry.meta[0] & crate::gpu_types::PAIR_STILLINGER_WEBER)
                                            != 0
                                    {
                                        let u = -dr;
                                        if let Some(pre) = SwPrecomputedPair::new(
                                            u,
                                            r,
                                            entry.sw_two[1],
                                            entry.sw_two[2],
                                            entry.sw_angle[0],
                                        ) {
                                            sw_neighbors.push(SwNeighbor {
                                                idx: j,
                                                u,
                                                pre,
                                                type_id: type_j,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if has_sw {
                for (a, &na) in sw_neighbors.iter().enumerate() {
                    for &nb in &sw_neighbors[(a + 1)..] {
                        let Some(&triplet) = sw_triplets
                            .get(sw_triplet_index(type_i, na.type_id, nb.type_id, n_species))
                        else {
                            continue;
                        };
                        if triplet.params[3] <= 0.0 {
                            continue;
                        }
                        let (v3, f_center, f_arm_a, f_arm_b) =
                            stillinger_weber_three_body_precomputed(
                                &na.pre,
                                &nb.pre,
                                triplet.params[0],
                                triplet.params[1],
                                triplet.params[2],
                            );
                        let pe_share = v3 / 3.0;
                        net_force_i += f_center;
                        pe_i += pe_share;
                        forces[na.idx] += f_arm_a;
                        pe[na.idx] += pe_share;
                        forces[nb.idx] += f_arm_b;
                        pe[nb.idx] += pe_share;
                        virial_i += na.u.dot(f_arm_a) + nb.u.dot(f_arm_b);
                    }
                }
            }

            forces[i] += net_force_i;
            pe[i] += pe_i;
            if virial_i.is_finite() {
                total_virial += virial_i as f64;
            }
        }

        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let p_i = &sim.particles[i];
            let pos_i = Vec3::new(p_i.pos_radius[0], p_i.pos_radius[1], p_i.pos_radius[2]);
            let mut net_force = forces[i];
            let mut pe_i = pe[i];
            if is_soft_wall {
                let (wall_pe, wall_force) = eval_soft_wall_forces(
                    pos_i,
                    box_arr,
                    is_3d,
                    wall_sigma,
                    wall_epsilon,
                    max_force,
                );
                net_force += wall_force;
                pe_i += wall_pe;
            }
            if !is_3d {
                net_force.z = 0.0;
            }
            net_force = clamp_vec3_finite(net_force, max_force);
            let pe_safe = if pe_i.is_finite() { pe_i } else { 0.0 };
            out.push([net_force.x, net_force.y, net_force.z, pe_safe]);
        }

        let virial = if total_virial.is_finite() {
            total_virial as f32
        } else {
            0.0
        };
        (out, virial)
    }

    fn assert_matches_reference_full_shell(label: &str, sim: &CpuSimulation, tol: f32) {
        let (ref_force_pot, ref_virial) = reference_full_shell_forces(sim);
        assert_eq!(sim.particles.len(), ref_force_pot.len());

        for (i, (p, expected)) in sim.particles.iter().zip(ref_force_pot.iter()).enumerate() {
            let f_actual = Vec3::new(p.force_pot[0], p.force_pot[1], p.force_pot[2]);
            let f_exp = Vec3::new(expected[0], expected[1], expected[2]);
            let force_scale = f_actual.length().max(f_exp.length()).max(1.0);
            let f_rel = (f_actual - f_exp).length() / force_scale;
            assert!(
                f_rel <= tol,
                "{label}: particle {i} force mismatch: actual={f_actual:?} expected={f_exp:?} rel={f_rel}"
            );

            let pe_scale = p.force_pot[3].abs().max(expected[3].abs()).max(1.0);
            let pe_rel = (p.force_pot[3] - expected[3]).abs() / pe_scale;
            assert!(
                pe_rel <= tol,
                "{label}: particle {i} pe mismatch: actual={} expected={} rel={pe_rel}",
                p.force_pot[3],
                expected[3]
            );
        }

        let vir_scale = sim.last_virial.abs().max(ref_virial.abs()).max(1.0);
        let vir_rel = (sim.last_virial - ref_virial).abs() / vir_scale;
        assert!(
            vir_rel <= tol,
            "{label}: virial mismatch: actual={} expected={} rel={vir_rel}",
            sim.last_virial,
            ref_virial
        );
    }

    #[test]
    fn half_shell_matches_full_shell_across_all_symmetric_potentials_and_sw() {
        let potential_blocks: &[(&str, &str)] = &[
            (
                "lennard_jones",
                "  lennardJones:\n    A-A: { sigma: 2.0, epsilon: 1.0 }\n    A-B: { sigma: 2.2, epsilon: 1.4 }\n    B-B: { sigma: 2.4, epsilon: 0.8 }",
            ),
            (
                "lennard_jones_shifted_force",
                "  lennardJones:\n    A-A: { sigma: 2.0, epsilon: 1.0, shiftedForceCutoff: 5.0 }\n    A-B: { sigma: 2.2, epsilon: 1.4, shiftedForceCutoff: 5.5 }\n    B-B: { sigma: 2.4, epsilon: 0.8, shiftedForceCutoff: 6.0 }",
            ),
            (
                "morse",
                "  morse:\n    A-A: { De: 2.5, a: 1.1, re: 3.0 }\n    A-B: { De: 4.0, a: 1.0, re: 3.2 }\n    B-B: { De: 1.8, a: 1.2, re: 3.4 }",
            ),
            (
                "yukawa",
                "  yukawa:\n    A-A: { strength: 8.0, kappa: 0.4, cutoff: 7.0 }\n    A-B: { strength: -10.0, kappa: 0.35, cutoff: 7.0 }\n    B-B: { strength: 6.0, kappa: 0.45, cutoff: 7.0 }",
            ),
            (
                "wca",
                "  wca:\n    A-A: { sigma: 2.2, epsilon: 1.5 }\n    A-B: { sigma: 2.4, epsilon: 1.2 }\n    B-B: { sigma: 2.6, epsilon: 1.0 }",
            ),
            (
                "buckingham",
                "  buckingham:\n    A-A: { A: 120.0, B: 2.2, C: 15.0, r_min: 0.6 }\n    A-B: { A: 140.0, B: 2.4, C: 18.0, r_min: 0.65 }\n    B-B: { A: 100.0, B: 2.0, C: 12.0, r_min: 0.55 }",
            ),
            (
                "harmonic",
                "  harmonic:\n    A-A: { k: 10.0, r0: 2.5, cutoff: 5.0 }\n    A-B: { k: 14.0, r0: 2.8, cutoff: 5.5 }\n    B-B: { k: 8.0, r0: 3.0, cutoff: 5.0 }",
            ),
            (
                "mie",
                "  mie:\n    A-A: { sigma: 2.0, epsilon: 1.2, n: 10.0, m: 5.0 }\n    A-B: { sigma: 2.2, epsilon: 1.5, n: 12.0, m: 6.0 }\n    B-B: { sigma: 2.4, epsilon: 0.9, n: 8.0, m: 4.0 }",
            ),
            (
                "gaussian",
                "  gaussian:\n    A-A: { A: 4.5, sigma: 1.5, r0: 0.0 }\n    A-B: { A: -3.5, sigma: 1.2, r0: 2.5 }\n    B-B: { A: 3.0, sigma: 1.8, r0: 1.0 }",
            ),
            (
                "stillinger_weber",
                "  stillinger_weber:\n    A-A: { epsilon: 2.168, sigma: 2.0951, a: 1.80, A: 7.049556, B: 0.6022246, p: 4.0, q: 0.0, lambda: 21.0, gamma: 1.20, cosTheta0: -0.33333334 }\n    A-B: { epsilon: 1.8, sigma: 2.1, a: 1.80, A: 7.049556, B: 0.6022246, p: 4.0, q: 0.0, lambda: 18.0, gamma: 1.20, cosTheta0: -0.33333334 }\n    B-B: { epsilon: 2.0, sigma: 2.0, a: 1.80, A: 7.049556, B: 0.6022246, p: 4.0, q: 0.0, lambda: 20.0, gamma: 1.20, cosTheta0: -0.33333334 }",
            ),
        ];

        for &(name, interaction_block) in potential_blocks {
            for is_3d in [false, true] {
                let yaml = format!(
                    r#"
simulation:
  count: 48
  minGridSize: 6.0
  dT: 0.002
  conversionRate: 0
  maxVelocity: 10.0
  maxForce: 5000.0
  threeDimensions: {is_3d}
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: {{ width: 24, height: 24, depth: 24 }}
particles:
  A: {{ color: "ff4444", radius: 1.0, distribution: 1 }}
  B: {{ color: "4499ff", radius: 1.1, distribution: 1 }}
interactions:
{interaction_block}
"#
                );
                let cfg = parse_yaml_config(&yaml)
                    .unwrap_or_else(|e| panic!("failed parsing {name}: {e}"));
                let mut sim = CpuSimulation::new(&cfg, 31415);
                sim.step(2);
                assert_matches_reference_full_shell(
                    &format!("{name}_{}", if is_3d { "3d" } else { "2d" }),
                    &sim,
                    1e-5,
                );
            }
        }
    }

    #[test]
    fn half_shell_matches_full_shell_on_small_grids_and_all_boundaries() {
        for is_3d in [false, true] {
            for boundary in ["periodic", "reflect", "softWall"] {
                for cell_count in 1u32..=3 {
                    let min_grid = 8.0f32;
                    let box_len = min_grid * cell_count as f32;
                    let yaml = format!(
                        r#"
simulation:
  count: 36
  minGridSize: {min_grid}
  dT: 0.002
  conversionRate: 0
  maxVelocity: 10.0
  maxForce: 5000.0
  threeDimensions: {is_3d}
  boundary: {boundary}
  integrator: velocityVerlet
  thermostat: none
  size: {{ width: {box_len}, height: {box_len}, depth: {box_len} }}
particles:
  A: {{ color: "ff4444", radius: 1.0, distribution: 1 }}
  B: {{ color: "4499ff", radius: 1.0, distribution: 1 }}
interactions:
  morse:
    A-A: {{ De: 2.0, a: 1.1, re: 3.0 }}
    A-B: {{ De: 3.0, a: 1.0, re: 3.2 }}
    B-B: {{ De: 1.5, a: 1.2, re: 2.8 }}
"#
                    );
                    let cfg = parse_yaml_config(&yaml).unwrap();
                    let mut sim = CpuSimulation::new(&cfg, 2026);
                    assert_eq!(sim.grid.cells[0], cell_count);
                    assert_eq!(sim.grid.cells[1], cell_count);
                    if is_3d {
                        assert_eq!(sim.grid.cells[2], cell_count);
                    }
                    sim.step(2);
                    let label = format!(
                        "small_grid_{}_{boundary}_cells{cell_count}",
                        if is_3d { "3d" } else { "2d" }
                    );
                    assert_matches_reference_full_shell(&label, &sim, 1e-5);
                }
            }
        }
    }

    #[test]
    fn tersoff_simple_keeps_full_shell_path_bit_identical() {
        let preset_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../presets/05_tersoff_covalent.yml");
        let yaml = std::fs::read_to_string(&preset_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", preset_path.display()));
        let cfg = parse_yaml_config(&yaml).expect("valid tersoff preset");
        assert!(cfg.requires_local_count());
        assert!(!cfg.has_stillinger_weber());

        let mut sim = CpuSimulation::new(&cfg, 42);
        sim.step(5);

        assert!(
            sim.chunk_scratch.is_empty(),
            "tersoff_simple should use the asymmetric full-shell path, not chunk_scratch"
        );

        let (ref_force_pot, ref_virial) = reference_full_shell_forces(&sim);
        assert_eq!(sim.particles.len(), ref_force_pot.len());
        for (i, (p, expected)) in sim.particles.iter().zip(ref_force_pot.iter()).enumerate() {
            for d in 0..4 {
                assert_eq!(
                    p.force_pot[d].to_bits(),
                    expected[d].to_bits(),
                    "tersoff_simple particle {i} force_pot[{d}] differed from full-shell reference"
                );
            }
        }
        assert!(
            (sim.last_virial - ref_virial).abs() <= 1e-6 * ref_virial.abs().max(1.0),
            "tersoff_simple virial mismatch: actual={} expected={}",
            sim.last_virial,
            ref_virial
        );
    }

    #[test]
    fn pair_cache_stays_consistent_after_update_overrides_and_reload_config() {
        let yaml = r#"
simulation:
  count: 24
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.5
  size: { width: 20, height: 20, depth: 20 }
particles:
  Na: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
  Cl: { color: "f97316", radius: 1.0, mass: 1.0, distribution: 1 }
interactions:
  wca:
    Na-Na: { sigma: 1.6, epsilon: 1.0 }
    Na-Cl: { sigma: 1.6, epsilon: 1.0 }
    Cl-Cl: { sigma: 1.6, epsilon: 1.0 }
  yukawa:
    Na-Na: { strength: 6.0, kappa: 0.3, cutoff: 4.5 }
    Na-Cl: { strength: -6.0, kappa: 0.3, cutoff: 4.5 }
    Cl-Cl: { strength: 6.0, kappa: 0.3, cutoff: 4.5 }
"#;
        let cfg = parse_yaml_config(yaml).unwrap();
        let mut sim = CpuSimulation::new(&cfg, 99);
        sim.step(5);

        // Apply live override changing Yukawa strength and cutoff.
        let mut overrides = RuntimeOverrides::default();
        overrides
            .params
            .insert("interactions.yukawa.Na-Cl.strength".into(), -15.0);
        overrides
            .params
            .insert("interactions.yukawa.Na-Cl.cutoff".into(), 7.5);
        overrides
            .params
            .insert("interactions.wca.Na-Na.sigma".into(), 2.1);
        sim.update_overrides(&overrides)
            .expect("valid cache test override");

        // Build a fresh reference simulation from the exact same particles and effective config.
        let ref_sim =
            CpuSimulation::from_particles(sim.config(), sim.particles.clone(), sim.aux.clone(), 99);

        let stats = sim.stats();
        let ref_stats = ref_sim.stats();
        let rel_close = |a: f32, b: f32| (a - b).abs() <= 1e-5 * a.abs().max(b.abs()).max(1.0);
        assert!(
            rel_close(stats.sum_pe, ref_stats.sum_pe),
            "PE mismatch after update_overrides: got={} ref={}",
            stats.sum_pe,
            ref_stats.sum_pe
        );
        assert!(
            rel_close(stats.sum_virial, ref_stats.sum_virial),
            "Virial mismatch after update_overrides: got={} ref={}",
            stats.sum_virial,
            ref_stats.sum_virial
        );
        for (p, rp) in sim.particles.iter().zip(ref_sim.particles.iter()) {
            for k in 0..4 {
                assert!(
                    rel_close(p.force_pot[k], rp.force_pot[k]),
                    "force_pot[{k}] mismatch after update_overrides: got={} ref={}",
                    p.force_pot[k],
                    rp.force_pot[k]
                );
            }
        }

        // Reload a different config with Tersoff + different species count.
        let tersoff_yaml = r#"
simulation:
  count: 20
  minGridSize: 6.0
  dT: 0.001
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.4
  cutoffR: 2.8
  cutoffD: 0.3
  size: { width: 16, height: 16, depth: 16 }
particles:
  C: { color: "94a3b8", radius: 1.0, mass: 1.0, distribution: 1 }
interactions:
  tersoffSimple:
    C-C: { A: 1400.0, B: 350.0, lambda1: 2.5, lambda2: 1.4, beta: 0.2, n: 0.8, cutoffR: 2.8, cutoffD: 0.3 }
"#;
        let tersoff_cfg = parse_yaml_config(tersoff_yaml).unwrap();
        sim.reload_config(&tersoff_cfg, 77);
        sim.step(3);

        let mut fresh_tersoff = CpuSimulation::new(&tersoff_cfg, 77);
        fresh_tersoff.step(3);

        let s1 = sim.stats();
        let s2 = fresh_tersoff.stats();
        assert!(
            rel_close(s1.sum_pe, s2.sum_pe),
            "PE mismatch after reload_config: got={} ref={}",
            s1.sum_pe,
            s2.sum_pe
        );
        assert!(
            rel_close(s1.sum_virial, s2.sum_virial),
            "Virial mismatch after reload_config: got={} ref={}",
            s1.sum_virial,
            s2.sum_virial
        );
        for (p, rp) in sim.particles.iter().zip(fresh_tersoff.particles.iter()) {
            for k in 0..4 {
                assert!(
                    rel_close(p.force_pot[k], rp.force_pot[k]),
                    "force_pot[{k}] mismatch after reload_config: got={} ref={}",
                    p.force_pot[k],
                    rp.force_pot[k]
                );
            }
        }
    }
}
