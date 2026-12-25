use std::mem::size_of;

use hive_core::{
    AuxParticleGpu, GpuStatsOut, PairInteractionGpu, ParticleGpu, ReactionRuleGpu, SimUniformsGpu,
    SpeciesGpu, SwTripletGpu, MAX_GRID_CELLS,
};

use crate::compute::BATCH_UNIFORM_SLOTS;
use crate::limits::{GpuLimitError, GpuLimitsValidator};
use crate::readback::{PickParamsGpu, PickedParticleGpu, StatsAndSteps};
use crate::types::{
    BondInstanceGpu, DrawIndirectArgsGpu, SwBondGpu, ThermoStateGpu, VisualUniformsGpu,
    MAX_GPU_BONDS, SW_MAX_BONDS_PER_PARTICLE,
};

/// Header size in bytes for the indirect dispatch arguments stored at the front of
/// `reaction_claims_and_dispatch`.
pub(crate) const REACTION_CLAIMS_HEADER_BYTES: u64 = 12;
/// Size of the `Claim` of one particle in `reactions.wgsl`.
pub(crate) const REACTION_CLAIM_BYTES: u64 = 12;

/// Minimum byte size enforced by `create_rw_storage` for storage buffers.
pub(crate) const MIN_STORAGE_BUFFER_BYTES: u64 = 64;

/// Which `wgpu::Limits` checks apply to a planned GPU buffer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BufferValidationKind {
    /// Uniform or staging buffer validated against `max_buffer_size`.
    Buffer,
    /// Storage buffer validated against `max_buffer_size` and `max_storage_buffer_binding_size`.
    Storage,
}

/// Canonical label, byte size, and validation kind for one planned GPU buffer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BufferPlanEntry {
    pub label: &'static str,
    pub size_bytes: u64,
    pub validation: BufferValidationKind,
}

impl BufferPlanEntry {
    pub const fn buffer(label: &'static str, size_bytes: u64) -> Self {
        Self {
            label,
            size_bytes,
            validation: BufferValidationKind::Buffer,
        }
    }

    pub const fn storage(label: &'static str, size_bytes: u64) -> Self {
        Self {
            label,
            size_bytes,
            validation: BufferValidationKind::Storage,
        }
    }

    pub const fn rw_storage(label: &'static str, size_bytes: u64) -> Self {
        let clamped = if size_bytes < MIN_STORAGE_BUFFER_BYTES {
            MIN_STORAGE_BUFFER_BYTES
        } else {
            size_bytes
        };
        Self::storage(label, clamped)
    }
}

/// Computes the symmetric Stillinger-Weber triplet table entry count
/// `species_count * species_count * (species_count + 1) / 2` using checked `u64` arithmetic.
///
/// Matches `hive_core::sw_triplet_count` for all non-overflowing inputs while reporting
/// [`GpuLimitError::Overflow`] instead of saturating.
pub fn checked_sw_triplet_count(species_count: usize) -> Result<u64, GpuLimitError> {
    let s = species_count as u64;
    let ovf = || GpuLimitError::Overflow {
        context: "sw_triplets_entries",
    };
    let s_plus_1 = s.checked_add(1).ok_or_else(ovf)?;
    let arm_pairs = if s.is_multiple_of(2) {
        (s / 2).checked_mul(s_plus_1).ok_or_else(ovf)?
    } else {
        s.checked_mul(s_plus_1 / 2).ok_or_else(ovf)?
    };
    s.checked_mul(arm_pairs).ok_or_else(ovf)
}

/// Pure-data sizing and labeling plan for all 28 core simulation GPU buffers.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SimulationBufferPlan {
    pub particle_cap: usize,
    pub species_cap: usize,
    pub reaction_cap: usize,
    pub cell_cap: u32,
    pub particle_wg_64: u32,
    pub particle_wg_256: u32,
    pub grid_wg_64: u32,
    pub uniform_stride: u64,

    pub uniform_ring: BufferPlanEntry,
    pub uniform_static: BufferPlanEntry,
    pub visual_uniforms: BufferPlanEntry,

    pub pick_params: BufferPlanEntry,
    pub picked_out: BufferPlanEntry,

    pub particles_a: BufferPlanEntry,
    pub particles_b: BufferPlanEntry,
    pub aux_a: BufferPlanEntry,
    pub aux_b: BufferPlanEntry,
    pub particle_colors: BufferPlanEntry,
    pub order_params: BufferPlanEntry,
    pub cluster_upload: BufferPlanEntry,
    pub virial: BufferPlanEntry,

    pub cell_counts: BufferPlanEntry,
    pub cell_offsets: BufferPlanEntry,
    pub cell_cursor: BufferPlanEntry,
    pub cell_items: BufferPlanEntry,

    pub species: BufferPlanEntry,
    pub pair_table: BufferPlanEntry,
    pub reactions: BufferPlanEntry,
    pub reaction_claims: BufferPlanEntry,

    pub partial_stats: BufferPlanEntry,
    pub partial_minmax: BufferPlanEntry,
    pub stats_out: BufferPlanEntry,
    pub stats_readback: BufferPlanEntry,
    pub thermo_state: BufferPlanEntry,

    pub bond_instances: BufferPlanEntry,
    pub bond_indirect: BufferPlanEntry,
}

fn compute_uniform_stride_and_ring(
    min_uniform_buffer_offset_alignment: u32,
) -> Result<(u64, u64, u64), GpuLimitError> {
    let align = (min_uniform_buffer_offset_alignment as u64).max(256);
    let sim_u_sz = size_of::<SimUniformsGpu>() as u64;
    let uniform_stride = align.max(GpuLimitsValidator::checked_buffer_bytes(
        sim_u_sz.div_ceil(align),
        align,
        "uniform_stride",
    )?);
    let ring_b = GpuLimitsValidator::checked_buffer_bytes(
        uniform_stride,
        BATCH_UNIFORM_SLOTS as u64,
        "sim_uniform_ring",
    )?;
    Ok((sim_u_sz, uniform_stride, ring_b))
}

fn compute_interaction_sizes(
    species_cap: usize,
    reaction_cap: usize,
) -> Result<(u64, u64, u64), GpuLimitError> {
    let s_u64 = species_cap as u64;
    let species_b = GpuLimitsValidator::checked_buffer_bytes(
        s_u64,
        size_of::<SpeciesGpu>() as u64,
        "species_buf",
    )?;
    let pair_n = s_u64.checked_mul(s_u64).ok_or(GpuLimitError::Overflow {
        context: "pair_table_entries",
    })?;
    let pair_b = GpuLimitsValidator::checked_buffer_bytes(
        pair_n,
        size_of::<PairInteractionGpu>() as u64,
        "pair_table_buf",
    )?;
    let reactions_b = GpuLimitsValidator::checked_buffer_bytes(
        reaction_cap as u64,
        size_of::<ReactionRuleGpu>() as u64,
        "reactions_buf",
    )?;
    Ok((species_b, pair_b, reactions_b))
}

struct ParticleSizes {
    particles: u64,
    aux: u64,
    colors: u64,
    scalars: u64,
    cell_items: u64,
    reaction_claims: u64,
    partial_stats: u64,
    partial_minmax: u64,
}

fn compute_particle_sizes(cap: u64, num_wg_256: u64) -> Result<ParticleSizes, GpuLimitError> {
    let particles = GpuLimitsValidator::checked_buffer_bytes(
        cap,
        size_of::<ParticleGpu>() as u64,
        "particles",
    )?;
    let aux =
        GpuLimitsValidator::checked_buffer_bytes(cap, size_of::<AuxParticleGpu>() as u64, "aux")?;
    let colors = GpuLimitsValidator::checked_buffer_bytes(
        cap,
        size_of::<[f32; 4]>() as u64,
        "particle_colors",
    )?;
    let scalars = GpuLimitsValidator::checked_buffer_bytes(cap, 4, "particle_scalars")?;
    let cell_items = GpuLimitsValidator::checked_buffer_bytes(cap, 8, "cell_items")?;
    let reaction_claims = GpuLimitsValidator::checked_buffer_bytes(
        cap,
        REACTION_CLAIM_BYTES,
        "reaction_claims_and_dispatch",
    )?
    .checked_add(REACTION_CLAIMS_HEADER_BYTES)
    .ok_or(GpuLimitError::Overflow {
        context: "reaction_claims_and_dispatch",
    })?;
    let partial_stats = GpuLimitsValidator::checked_buffer_bytes(num_wg_256, 16, "partial_stats")?;
    let partial_minmax = GpuLimitsValidator::checked_buffer_bytes(num_wg_256, 8, "partial_minmax")?;
    Ok(ParticleSizes {
        particles,
        aux,
        colors,
        scalars,
        cell_items,
        reaction_claims,
        partial_stats,
        partial_minmax,
    })
}

impl SimulationBufferPlan {
    /// Computes checked byte sizes, uniform stride alignment, workgroup counts, and canonical
    /// labels for all 28 core simulation buffers without requiring a `wgpu::Device`.
    pub fn new(
        particle_count: usize,
        species_count: usize,
        reaction_count: usize,
        total_cells: u32,
        min_uniform_buffer_offset_alignment: u32,
    ) -> Result<Self, GpuLimitError> {
        if total_cells > MAX_GRID_CELLS {
            return Err(GpuLimitError::GridCellsExceeded {
                requested: total_cells,
                max_supported: MAX_GRID_CELLS,
            });
        }
        let particle_cap = particle_count.max(64);
        let cap_u32 = u32::try_from(particle_cap).map_err(|_| GpuLimitError::Overflow {
            context: "particle_count",
        })?;
        let species_cap = species_count.max(1);
        let reaction_cap = reaction_count.max(1);
        let cell_cap = total_cells.max(1);

        let particle_wg_64 = cap_u32.div_ceil(64).max(1);
        let particle_wg_256 = cap_u32.div_ceil(256).max(1);
        let grid_wg_64 = cell_cap.div_ceil(64).max(1);

        let (sim_u_sz, uniform_stride, ring_b) =
            compute_uniform_stride_and_ring(min_uniform_buffer_offset_alignment)?;
        let (species_b, pair_b, reactions_b) =
            compute_interaction_sizes(species_cap, reaction_cap)?;
        let ps = compute_particle_sizes(cap_u32 as u64, particle_wg_256 as u64)?;
        let grid_b = GpuLimitsValidator::checked_buffer_bytes(
            MAX_GRID_CELLS as u64,
            4,
            "spatial_grid_cells",
        )?;
        let stats_b = size_of::<GpuStatsOut>() as u64;
        let bonds_b = GpuLimitsValidator::checked_buffer_bytes(
            MAX_GPU_BONDS as u64,
            size_of::<BondInstanceGpu>() as u64,
            "bond_instances",
        )?;

        Ok(Self {
            particle_cap,
            species_cap,
            reaction_cap,
            cell_cap,
            particle_wg_64,
            particle_wg_256,
            grid_wg_64,
            uniform_stride,
            uniform_ring: BufferPlanEntry::buffer("sim_uniform_ring", ring_b),
            uniform_static: BufferPlanEntry::buffer("sim_uniform_static", sim_u_sz),
            visual_uniforms: BufferPlanEntry::buffer(
                "visual_uniforms",
                size_of::<VisualUniformsGpu>() as u64,
            ),
            pick_params: BufferPlanEntry::buffer("pick_params", size_of::<PickParamsGpu>() as u64),
            picked_out: BufferPlanEntry::rw_storage(
                "picked_out",
                size_of::<PickedParticleGpu>() as u64,
            ),
            particles_a: BufferPlanEntry::rw_storage("particles_a", ps.particles),
            particles_b: BufferPlanEntry::rw_storage("particles_b", ps.particles),
            aux_a: BufferPlanEntry::rw_storage("aux_a", ps.aux),
            aux_b: BufferPlanEntry::rw_storage("aux_b", ps.aux),
            particle_colors: BufferPlanEntry::rw_storage("particle_colors", ps.colors),
            order_params: BufferPlanEntry::rw_storage("order_params", ps.scalars),
            cluster_upload: BufferPlanEntry::rw_storage("cluster_upload", ps.scalars),
            virial: BufferPlanEntry::rw_storage("virial", ps.scalars),
            cell_counts: BufferPlanEntry::rw_storage("cell_counts", grid_b),
            cell_offsets: BufferPlanEntry::rw_storage("cell_offsets", grid_b),
            cell_cursor: BufferPlanEntry::rw_storage("cell_cursor", grid_b),
            cell_items: BufferPlanEntry::rw_storage("cell_items", ps.cell_items),
            species: BufferPlanEntry::rw_storage("species_buf", species_b),
            pair_table: BufferPlanEntry::rw_storage("pair_table_buf", pair_b),
            reactions: BufferPlanEntry::rw_storage("reactions_buf", reactions_b),
            reaction_claims: BufferPlanEntry::rw_storage(
                "reaction_claims_and_dispatch",
                ps.reaction_claims,
            ),
            partial_stats: BufferPlanEntry::rw_storage("partial_stats", ps.partial_stats),
            partial_minmax: BufferPlanEntry::rw_storage("partial_minmax", ps.partial_minmax),
            stats_out: BufferPlanEntry::rw_storage("stats_out", stats_b),
            stats_readback: BufferPlanEntry::buffer("stats_readback", StatsAndSteps::BYTES),
            thermo_state: BufferPlanEntry::storage(
                "thermo_state",
                size_of::<ThermoStateGpu>() as u64,
            ),
            bond_instances: BufferPlanEntry::rw_storage("bond_instances", bonds_b),
            bond_indirect: BufferPlanEntry::storage(
                "bond_indirect",
                size_of::<DrawIndirectArgsGpu>() as u64,
            ),
        })
    }

    /// Returns all 28 core simulation buffer entries in validation order.
    pub fn all_buffers(&self) -> [BufferPlanEntry; 28] {
        [
            self.particles_a,
            self.particles_b,
            self.aux_a,
            self.aux_b,
            self.particle_colors,
            self.order_params,
            self.cluster_upload,
            self.virial,
            self.reaction_claims,
            self.partial_stats,
            self.partial_minmax,
            self.stats_out,
            self.stats_readback,
            self.thermo_state,
            self.species,
            self.pair_table,
            self.reactions,
            self.cell_counts,
            self.cell_offsets,
            self.cell_cursor,
            self.cell_items,
            self.bond_instances,
            self.bond_indirect,
            self.uniform_ring,
            self.uniform_static,
            self.visual_uniforms,
            self.pick_params,
            self.picked_out,
        ]
    }
}

/// Pure-data sizing and labeling plan for the 3 lazily allocated Stillinger-Weber GPU buffers.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SwBufferPlan {
    pub particle_cap: usize,
    pub species_cap: usize,
    pub triplet_entries: u64,
    pub sw_bonds: BufferPlanEntry,
    pub sw_counts: BufferPlanEntry,
    pub sw_triplets: BufferPlanEntry,
}

impl SwBufferPlan {
    /// Computes checked byte sizes and canonical labels for `sw_bonds`, `sw_counts`, and
    /// `sw_triplets_buf` without requiring a `wgpu::Device`.
    pub fn new(particle_count: usize, species_count: usize) -> Result<Self, GpuLimitError> {
        let particle_cap = particle_count.max(64);
        let cap = particle_cap as u64;
        let slots = GpuLimitsValidator::checked_buffer_bytes(
            cap,
            SW_MAX_BONDS_PER_PARTICLE as u64,
            "sw_bonds_slots",
        )?;
        let sw_bonds_b = GpuLimitsValidator::checked_buffer_bytes(
            slots,
            size_of::<SwBondGpu>() as u64,
            "sw_bonds",
        )?;
        let sw_counts_b = GpuLimitsValidator::checked_buffer_bytes(cap, 4, "sw_counts")?;

        let species_cap = species_count.max(1);
        let triplet_entries = checked_sw_triplet_count(species_cap)?;
        let sw_triplets_b = GpuLimitsValidator::checked_buffer_bytes(
            triplet_entries,
            size_of::<SwTripletGpu>() as u64,
            "sw_triplets_buf",
        )?;

        Ok(Self {
            particle_cap,
            species_cap,
            triplet_entries,
            sw_bonds: BufferPlanEntry::rw_storage("sw_bonds", sw_bonds_b),
            sw_counts: BufferPlanEntry::rw_storage("sw_counts", sw_counts_b),
            sw_triplets: BufferPlanEntry::rw_storage("sw_triplets_buf", sw_triplets_b),
        })
    }

    /// Returns all 3 Stillinger-Weber buffer entries in validation order.
    pub fn all_buffers(&self) -> [BufferPlanEntry; 3] {
        [self.sw_bonds, self.sw_counts, self.sw_triplets]
    }
}
