use std::fmt;

use hive_core::{
    AuxParticleGpu, GpuStatsOut, PairInteractionGpu, ParticleGpu, ReactionRuleGpu, SimUniformsGpu,
    SpeciesGpu, SwTripletGpu, MAX_GRID_CELLS, MAX_PARTICLE_COUNT,
};

use crate::compute::BATCH_UNIFORM_SLOTS;
use crate::types::{BondInstanceGpu, SwBondGpu, MAX_GPU_BONDS, SW_MAX_BONDS_PER_PARTICLE};

/// Maximum number of elements supported by the 3-level Blelloch prefix sum (`512^3`).
pub const PREFIX_SUM_BLOCK_ELEMS: u32 = 512;
pub const MAX_PREFIX_SUM_ELEMENTS: u32 =
    PREFIX_SUM_BLOCK_ELEMS * PREFIX_SUM_BLOCK_ELEMS * PREFIX_SUM_BLOCK_ELEMS;

/// Structured error returned when a requested GPU allocation, dispatch, or render target
/// exceeds the active `wgpu::Device` hardware limits or overflows buffer size arithmetic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuLimitError {
    Overflow {
        context: &'static str,
    },
    BufferSizeExceeded {
        label: &'static str,
        requested_bytes: u64,
        limit_bytes: u64,
    },
    StorageBindingSizeExceeded {
        label: &'static str,
        requested_bytes: u64,
        limit_bytes: u64,
    },
    WorkgroupsExceeded {
        label: &'static str,
        requested_workgroups: u32,
        limit_workgroups: u32,
    },
    PrefixSumElementsExceeded {
        requested: u32,
        max_supported: u32,
    },
    GridCellsExceeded {
        requested: u32,
        max_supported: u32,
    },
    InvalidTextureDimension {
        width: u32,
        height: u32,
    },
    TextureDimensionExceeded {
        width: u32,
        height: u32,
        max_dimension: u32,
    },
}

impl fmt::Display for GpuLimitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Overflow { context } => {
                write!(f, "GPU size calculation overflowed for `{context}`")
            }
            Self::BufferSizeExceeded {
                label,
                requested_bytes,
                limit_bytes,
            } => write!(
                f,
                "GPU buffer `{label}` requires {requested_bytes} bytes, exceeding device max_buffer_size ({limit_bytes} bytes)"
            ),
            Self::StorageBindingSizeExceeded {
                label,
                requested_bytes,
                limit_bytes,
            } => write!(
                f,
                "GPU storage buffer `{label}` requires {requested_bytes} bytes, exceeding device max_storage_buffer_binding_size ({limit_bytes} bytes)"
            ),
            Self::WorkgroupsExceeded {
                label,
                requested_workgroups,
                limit_workgroups,
            } => write!(
                f,
                "Compute dispatch `{label}` requires {requested_workgroups} workgroups, exceeding device max_compute_workgroups_per_dimension ({limit_workgroups})"
            ),
            Self::PrefixSumElementsExceeded {
                requested,
                max_supported,
            } => write!(
                f,
                "Prefix sum requested {requested} elements, exceeding maximum supported ({max_supported})"
            ),
            Self::GridCellsExceeded {
                requested,
                max_supported,
            } => write!(
                f,
                "Spatial grid requested {requested} cells, exceeding maximum supported ({max_supported})"
            ),
            Self::InvalidTextureDimension { width, height } => write!(
                f,
                "Invalid render dimensions {width}x{height}: width and height must be at least 1"
            ),
            Self::TextureDimensionExceeded {
                width,
                height,
                max_dimension,
            } => write!(
                f,
                "Requested render dimensions {width}x{height} exceed device max_texture_dimension_2d ({max_dimension})"
            ),
        }
    }
}

impl std::error::Error for GpuLimitError {}

/// Centralized validator for `wgpu::Device` hardware limits before buffer allocation,
/// compute dispatch, prefix-sum setup, or offscreen PNG export.
#[derive(Debug, Clone)]
pub struct GpuLimitsValidator {
    limits: wgpu::Limits,
}

impl GpuLimitsValidator {
    pub fn new(limits: wgpu::Limits) -> Self {
        Self { limits }
    }

    pub fn from_device(device: &wgpu::Device) -> Self {
        Self::new(device.limits())
    }

    pub fn limits(&self) -> &wgpu::Limits {
        &self.limits
    }

    /// Computes `count * elem_size` using checked `u64` arithmetic.
    pub fn checked_buffer_bytes(
        count: u64,
        elem_size: u64,
        context: &'static str,
    ) -> Result<u64, GpuLimitError> {
        count
            .checked_mul(elem_size)
            .ok_or(GpuLimitError::Overflow { context })
    }

    /// Validates a buffer size against `device.limits().max_buffer_size`.
    pub fn validate_buffer_size(
        &self,
        label: &'static str,
        size_bytes: u64,
    ) -> Result<(), GpuLimitError> {
        if size_bytes > self.limits.max_buffer_size {
            return Err(GpuLimitError::BufferSizeExceeded {
                label,
                requested_bytes: size_bytes,
                limit_bytes: self.limits.max_buffer_size,
            });
        }
        Ok(())
    }

    /// Validates a storage buffer size against both `max_buffer_size` and
    /// `max_storage_buffer_binding_size`.
    pub fn validate_storage_buffer(
        &self,
        label: &'static str,
        size_bytes: u64,
    ) -> Result<(), GpuLimitError> {
        self.validate_buffer_size(label, size_bytes)?;
        let max_binding = self.limits.max_storage_buffer_binding_size;
        if size_bytes > max_binding {
            return Err(GpuLimitError::StorageBindingSizeExceeded {
                label,
                requested_bytes: size_bytes,
                limit_bytes: max_binding,
            });
        }
        Ok(())
    }

    /// Validates a staging/readback buffer size against `max_buffer_size`.
    pub fn validate_staging_buffer(
        &self,
        label: &'static str,
        size_bytes: u64,
    ) -> Result<(), GpuLimitError> {
        self.validate_buffer_size(label, size_bytes)
    }

    /// Validates a 1D compute workgroup count against `max_compute_workgroups_per_dimension`.
    pub fn validate_workgroups(
        &self,
        label: &'static str,
        workgroups: u32,
    ) -> Result<(), GpuLimitError> {
        let limit = self.limits.max_compute_workgroups_per_dimension;
        if workgroups > limit {
            return Err(GpuLimitError::WorkgroupsExceeded {
                label,
                requested_workgroups: workgroups,
                limit_workgroups: limit,
            });
        }
        Ok(())
    }

    /// Computes and validates a 1D compute dispatch workgroup count for `elements` items.
    pub fn validate_dispatch_1d(
        &self,
        label: &'static str,
        elements: u32,
        workgroup_size: u32,
    ) -> Result<u32, GpuLimitError> {
        let wg_size = workgroup_size.max(1);
        let wg = elements.div_ceil(wg_size).max(1);
        self.validate_workgroups(label, wg)?;
        Ok(wg)
    }

    /// Validates a multi-level Blelloch prefix sum for `count` elements (up to `max_elements`
    /// and `512^3`), checking L1/L2 workgroup counts and internal storage buffer sizes.
    /// Returns `(num_l1, num_l2)` on success.
    pub fn validate_prefix_sum(
        &self,
        count: u32,
        max_elements: u32,
    ) -> Result<(u32, u32), GpuLimitError> {
        let effective_max = max_elements.min(MAX_PREFIX_SUM_ELEMENTS);
        if count > effective_max {
            return Err(GpuLimitError::PrefixSumElementsExceeded {
                requested: count,
                max_supported: effective_max,
            });
        }
        let n = count.max(1);
        let num_l1 = n.div_ceil(PREFIX_SUM_BLOCK_ELEMS);
        let num_l2 = num_l1.div_ceil(PREFIX_SUM_BLOCK_ELEMS);
        let num_l3 = num_l2.div_ceil(PREFIX_SUM_BLOCK_ELEMS);
        if num_l3 > 1 {
            return Err(GpuLimitError::PrefixSumElementsExceeded {
                requested: count,
                max_supported: MAX_PREFIX_SUM_ELEMENTS,
            });
        }

        self.validate_workgroups("prefix_sum_l0", num_l1)?;
        self.validate_workgroups("prefix_sum_l1", num_l2)?;

        let l1_bytes = Self::checked_buffer_bytes(num_l1 as u64, 4, "prefix_sum_l1")?;
        let l2_bytes = Self::checked_buffer_bytes(num_l2 as u64, 4, "prefix_sum_l2")?;
        self.validate_storage_buffer("prefix_sum_l1", l1_bytes)?;
        self.validate_storage_buffer("prefix_sum_l2", l2_bytes)?;
        self.validate_storage_buffer("prefix_sum_l3", 16)?;

        Ok((num_l1, num_l2))
    }

    /// Computes the maximum `particle_cap` supported on this device for pairwise
    /// (`sw_enabled == false`) or Stillinger-Weber (`sw_enabled == true`) workloads,
    /// bounded by `MAX_PARTICLE_COUNT`, compute workgroup limits, and storage buffer limits.
    pub fn max_particle_cap(&self, sw_enabled: bool) -> usize {
        let max_storage = self
            .limits
            .max_buffer_size
            .min(self.limits.max_storage_buffer_binding_size);
        let max_by_wg =
            (self.limits.max_compute_workgroups_per_dimension as u64).saturating_mul(64);
        let max_by_particles = max_storage / (std::mem::size_of::<ParticleGpu>() as u64);
        let max_by_reaction_claims = max_storage.saturating_sub(12) / 4;
        let mut cap = (MAX_PARTICLE_COUNT as u64)
            .min(max_by_wg)
            .min(max_by_particles)
            .min(max_by_reaction_claims);
        if sw_enabled {
            let sw_bytes_per_particle =
                (SW_MAX_BONDS_PER_PARTICLE as u64) * (std::mem::size_of::<SwBondGpu>() as u64);
            cap = cap.min(max_storage / sw_bytes_per_particle);
        }
        usize::try_from(cap).unwrap_or(usize::MAX)
    }

    /// Validates the lazily allocated Stillinger-Weber buffers (`sw_bonds`, `sw_counts`, and
    /// `sw_triplets_buf`) for `particle_count` particles and `species_count` species against
    /// `max_buffer_size` and `max_storage_buffer_binding_size`.
    pub fn validate_sw_buffers(
        &self,
        particle_count: usize,
        species_count: usize,
    ) -> Result<(), GpuLimitError> {
        let particle_cap = particle_count.max(64);
        let particle_cap_u64 =
            u64::try_from(particle_cap).map_err(|_| GpuLimitError::Overflow {
                context: "sw_particle_count",
            })?;
        let bond_slots = Self::checked_buffer_bytes(
            particle_cap_u64,
            SW_MAX_BONDS_PER_PARTICLE as u64,
            "sw_bonds_slots",
        )?;
        let sw_bonds_bytes = Self::checked_buffer_bytes(
            bond_slots,
            std::mem::size_of::<SwBondGpu>() as u64,
            "sw_bonds",
        )?;
        let sw_counts_bytes = Self::checked_buffer_bytes(particle_cap_u64, 4, "sw_counts")?;
        self.validate_storage_buffer("sw_bonds", sw_bonds_bytes.max(64))?;
        self.validate_storage_buffer("sw_counts", sw_counts_bytes.max(64))?;

        let species_cap = species_count.max(1) as u64;
        let arm_pairs = species_cap
            .checked_mul(species_cap.checked_add(1).ok_or(GpuLimitError::Overflow {
                context: "sw_triplets_entries",
            })?)
            .ok_or(GpuLimitError::Overflow {
                context: "sw_triplets_entries",
            })?
            / 2;
        let triplet_entries =
            species_cap
                .checked_mul(arm_pairs)
                .ok_or(GpuLimitError::Overflow {
                    context: "sw_triplets_entries",
                })?;
        let sw_triplets_bytes = Self::checked_buffer_bytes(
            triplet_entries,
            std::mem::size_of::<SwTripletGpu>() as u64,
            "sw_triplets_buf",
        )?;
        self.validate_storage_buffer("sw_triplets_buf", sw_triplets_bytes.max(64))?;
        Ok(())
    }

    /// Validates all storage buffers, staging buffers, uniform ring buffers, prefix-sum
    /// levels, and compute workgroup counts required for a simulation workload.
    pub fn validate_simulation_workload(
        &self,
        particle_count: usize,
        species_count: usize,
        reaction_count: usize,
        total_cells: u32,
    ) -> Result<(), GpuLimitError> {
        self.validate_simulation_workload_with_sw(
            particle_count,
            species_count,
            reaction_count,
            total_cells,
            false,
        )
    }

    /// Validates all storage buffers, staging buffers, uniform ring buffers, prefix-sum
    /// levels, compute workgroup counts, and optional Stillinger-Weber neighbor buffers
    /// required for a simulation workload.
    #[expect(
        clippy::too_many_lines,
        reason = "legacy function predating workspace too_many_lines gate"
    )]
    pub fn validate_simulation_workload_with_sw(
        &self,
        particle_count: usize,
        species_count: usize,
        reaction_count: usize,
        total_cells: u32,
        sw_enabled: bool,
    ) -> Result<(), GpuLimitError> {
        let particle_cap = particle_count.max(64);
        let particle_cap_u32 =
            u32::try_from(particle_cap).map_err(|_| GpuLimitError::Overflow {
                context: "particle_count",
            })?;
        let particle_cap_u64 = particle_cap_u32 as u64;

        // Particle workgroups (64-thread main passes and 256-thread reductions)
        self.validate_dispatch_1d("particle_compute_64", particle_cap_u32, 64)?;
        let num_wg_256 =
            self.validate_dispatch_1d("particle_reduce_256", particle_cap_u32, 256)? as u64;

        // Particle storage & readback buffers
        let p_bytes = Self::checked_buffer_bytes(
            particle_cap_u64,
            std::mem::size_of::<ParticleGpu>() as u64,
            "particles",
        )?;
        let a_bytes = Self::checked_buffer_bytes(
            particle_cap_u64,
            std::mem::size_of::<AuxParticleGpu>() as u64,
            "aux",
        )?;
        let c_bytes = Self::checked_buffer_bytes(
            particle_cap_u64,
            std::mem::size_of::<[f32; 4]>() as u64,
            "particle_colors",
        )?;
        let f_bytes = Self::checked_buffer_bytes(particle_cap_u64, 4, "particle_scalars")?;

        self.validate_storage_buffer("particles_a", p_bytes.max(64))?;
        self.validate_storage_buffer("particles_b", p_bytes.max(64))?;
        self.validate_storage_buffer("aux_a", a_bytes.max(64))?;
        self.validate_storage_buffer("aux_b", a_bytes.max(64))?;
        self.validate_storage_buffer("particle_colors", c_bytes.max(64))?;
        self.validate_storage_buffer("order_params", f_bytes.max(64))?;
        self.validate_storage_buffer("cluster_upload", f_bytes.max(64))?;
        self.validate_storage_buffer("virial", f_bytes.max(64))?;
        self.validate_storage_buffer("reaction_claims", (12 + f_bytes).max(64))?;

        let partial_stats_bytes =
            Self::checked_buffer_bytes(num_wg_256, 16, "partial_stats")?.max(64);
        let partial_minmax_bytes =
            Self::checked_buffer_bytes(num_wg_256, 8, "partial_minmax")?.max(64);
        self.validate_storage_buffer("partial_stats", partial_stats_bytes)?;
        self.validate_storage_buffer("partial_minmax", partial_minmax_bytes)?;
        self.validate_storage_buffer(
            "stats_out",
            (std::mem::size_of::<GpuStatsOut>() as u64).max(64),
        )?;
        self.validate_staging_buffer("stats_readback", std::mem::size_of::<GpuStatsOut>() as u64)?;

        // Species and N^2 pair interaction table
        let species_cap = species_count.max(1) as u64;
        let species_bytes = Self::checked_buffer_bytes(
            species_cap,
            std::mem::size_of::<SpeciesGpu>() as u64,
            "species_buf",
        )?;
        self.validate_storage_buffer("species_buf", species_bytes.max(64))?;

        let pair_entries = species_cap
            .checked_mul(species_cap)
            .ok_or(GpuLimitError::Overflow {
                context: "pair_table_entries",
            })?;
        let pair_bytes = Self::checked_buffer_bytes(
            pair_entries,
            std::mem::size_of::<PairInteractionGpu>() as u64,
            "pair_table_buf",
        )?;
        self.validate_storage_buffer("pair_table_buf", pair_bytes.max(64))?;

        // Reactions table
        let reaction_cap = reaction_count.max(1) as u64;
        let reaction_bytes = Self::checked_buffer_bytes(
            reaction_cap,
            std::mem::size_of::<ReactionRuleGpu>() as u64,
            "reactions_buf",
        )?;
        self.validate_storage_buffer("reactions_buf", reaction_bytes.max(64))?;

        // Spatial grid cells + prefix sum
        if total_cells > MAX_GRID_CELLS {
            return Err(GpuLimitError::GridCellsExceeded {
                requested: total_cells,
                max_supported: MAX_GRID_CELLS,
            });
        }
        let cell_cap = total_cells.max(1);
        self.validate_dispatch_1d("spatial_hash_cells", cell_cap, 64)?;
        let grid_bytes =
            Self::checked_buffer_bytes(MAX_GRID_CELLS as u64, 4, "spatial_grid_cells")?;
        self.validate_storage_buffer("cell_counts", grid_bytes.max(64))?;
        self.validate_storage_buffer("cell_offsets", grid_bytes.max(64))?;
        self.validate_storage_buffer("cell_cursor", grid_bytes.max(64))?;
        self.validate_prefix_sum(cell_cap, MAX_GRID_CELLS)?;

        // Bond instances & uniform ring
        let bond_bytes = Self::checked_buffer_bytes(
            MAX_GPU_BONDS as u64,
            std::mem::size_of::<BondInstanceGpu>() as u64,
            "bond_instances",
        )?;
        self.validate_storage_buffer("bond_instances", bond_bytes.max(64))?;

        let align = (self.limits.min_uniform_buffer_offset_alignment as u64).max(256);
        let sim_u_sz = std::mem::size_of::<SimUniformsGpu>() as u64;
        let uniform_stride = align.max(sim_u_sz.div_ceil(align).checked_mul(align).ok_or(
            GpuLimitError::Overflow {
                context: "uniform_stride",
            },
        )?);
        let uniform_ring_bytes = Self::checked_buffer_bytes(
            uniform_stride,
            BATCH_UNIFORM_SLOTS as u64,
            "sim_uniform_ring",
        )?;
        self.validate_buffer_size("sim_uniform_ring", uniform_ring_bytes)?;

        if sw_enabled {
            self.validate_sw_buffers(particle_count, species_count)?;
        }

        Ok(())
    }

    /// Clamps interactive offscreen render target dimensions to `1..=max_texture_dimension_2d`.
    pub fn clamp_offscreen_dimensions(&self, width: u32, height: u32) -> (u32, u32) {
        let max_dim = self.limits.max_texture_dimension_2d.max(1);
        (width.clamp(1, max_dim), height.clamp(1, max_dim))
    }

    /// Validates offscreen PNG export dimensions and computes `(padded_bytes_per_row, staging_bytes)`
    /// using checked `u64` arithmetic. Rejects zero or oversized dimensions and oversized staging buffers.
    pub fn validate_texture_export(
        &self,
        width: u32,
        height: u32,
    ) -> Result<(u32, u64), GpuLimitError> {
        if width == 0 || height == 0 {
            return Err(GpuLimitError::InvalidTextureDimension { width, height });
        }
        let max_dim = self.limits.max_texture_dimension_2d;
        if width > max_dim || height > max_dim {
            return Err(GpuLimitError::TextureDimensionExceeded {
                width,
                height,
                max_dimension: max_dim,
            });
        }

        let unpadded_bpr = Self::checked_buffer_bytes(width as u64, 4, "png_unpadded_bpr")?;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as u64;
        let padded_bpr_u64 =
            unpadded_bpr
                .div_ceil(align)
                .checked_mul(align)
                .ok_or(GpuLimitError::Overflow {
                    context: "png_padded_bpr",
                })?;
        let padded_bpr = u32::try_from(padded_bpr_u64).map_err(|_| GpuLimitError::Overflow {
            context: "png_padded_bpr_u32",
        })?;
        let readback_size =
            Self::checked_buffer_bytes(padded_bpr_u64, height as u64, "png_readback_buffer")?;
        self.validate_staging_buffer("png_readback_buffer", readback_size)?;

        Ok((padded_bpr, readback_size))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_validator() -> GpuLimitsValidator {
        GpuLimitsValidator::new(wgpu::Limits::default())
    }

    #[test]
    fn valid_simulation_workload_passes() {
        let v = default_validator();
        v.validate_simulation_workload(10_000, 4, 8, 4096)
            .expect("standard workload should pass");
    }

    #[test]
    fn oversized_particle_count_returns_structured_error() {
        let v = default_validator();
        // Default max_compute_workgroups_per_dimension is 65535 -> 65535 * 64 = 4_194_240 particles.
        let err = v
            .validate_simulation_workload(5_000_000, 2, 1, 1024)
            .expect_err("oversized particle count must fail");
        assert!(matches!(
            err,
            GpuLimitError::WorkgroupsExceeded { .. }
                | GpuLimitError::StorageBindingSizeExceeded { .. }
                | GpuLimitError::BufferSizeExceeded { .. }
        ));
    }

    #[test]
    fn oversized_species_pair_table_returns_structured_error() {
        let v = default_validator();
        // 4096^2 * size_of::<PairInteractionGpu>() far exceeds 128 MiB storage binding limit.
        let err = v
            .validate_simulation_workload(100, 4096, 1, 1024)
            .expect_err("oversized species pair table must fail");
        assert!(matches!(
            err,
            GpuLimitError::StorageBindingSizeExceeded {
                label: "pair_table_buf",
                ..
            } | GpuLimitError::BufferSizeExceeded {
                label: "pair_table_buf",
                ..
            }
        ));
    }

    #[test]
    fn oversized_reaction_table_returns_structured_error() {
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: 128 * 1024 * 1024,
            ..Default::default()
        };
        let v = GpuLimitsValidator::new(limits);
        let err = v
            .validate_simulation_workload(100, 2, 10_000_000, 1024)
            .expect_err("oversized reaction table must fail");
        assert!(matches!(
            err,
            GpuLimitError::StorageBindingSizeExceeded {
                label: "reactions_buf",
                ..
            } | GpuLimitError::BufferSizeExceeded {
                label: "reactions_buf",
                ..
            }
        ));
    }

    #[test]
    fn oversized_grid_cells_returns_structured_error() {
        let v = default_validator();
        let err = v
            .validate_simulation_workload(100, 2, 1, MAX_GRID_CELLS + 1)
            .expect_err("grid cells beyond MAX_GRID_CELLS must fail");
        assert_eq!(
            err,
            GpuLimitError::GridCellsExceeded {
                requested: MAX_GRID_CELLS + 1,
                max_supported: MAX_GRID_CELLS,
            }
        );
    }

    #[test]
    fn oversized_prefix_sum_returns_structured_error() {
        let v = default_validator();
        let err = v
            .validate_prefix_sum(MAX_PREFIX_SUM_ELEMENTS + 1, u32::MAX)
            .expect_err("prefix sum above 512^3 must fail");
        assert_eq!(
            err,
            GpuLimitError::PrefixSumElementsExceeded {
                requested: MAX_PREFIX_SUM_ELEMENTS + 1,
                max_supported: MAX_PREFIX_SUM_ELEMENTS,
            }
        );

        let err2 = v
            .validate_prefix_sum(1025, 1024)
            .expect_err("prefix sum above max_elements must fail");
        assert_eq!(
            err2,
            GpuLimitError::PrefixSumElementsExceeded {
                requested: 1025,
                max_supported: 1024,
            }
        );
    }

    #[test]
    fn prefix_sum_checks_workgroup_limit() {
        let limits = wgpu::Limits {
            max_compute_workgroups_per_dimension: 16,
            ..Default::default()
        };
        let v = GpuLimitsValidator::new(limits);
        // 17 * 512 = 8704 elements requires 17 L1 workgroups > 16.
        let err = v
            .validate_prefix_sum(17 * 512, 65536)
            .expect_err("must reject workgroups above device limit");
        assert_eq!(
            err,
            GpuLimitError::WorkgroupsExceeded {
                label: "prefix_sum_l0",
                requested_workgroups: 17,
                limit_workgroups: 16,
            }
        );
    }

    #[test]
    fn texture_export_rejects_zero_oversized_and_buffer_limit() {
        let limits = wgpu::Limits {
            max_texture_dimension_2d: 4096,
            max_buffer_size: 16 * 1024 * 1024,
            ..Default::default()
        };
        let v = GpuLimitsValidator::new(limits);

        assert_eq!(
            v.validate_texture_export(0, 100),
            Err(GpuLimitError::InvalidTextureDimension {
                width: 0,
                height: 100,
            })
        );
        assert_eq!(
            v.validate_texture_export(4097, 100),
            Err(GpuLimitError::TextureDimensionExceeded {
                width: 4097,
                height: 100,
                max_dimension: 4096,
            })
        );
        // 4096 * 4096 * 4 = 64 MiB > 16 MiB max_buffer_size
        let err = v
            .validate_texture_export(4096, 4096)
            .expect_err("staging buffer exceeding max_buffer_size must fail");
        assert!(matches!(
            err,
            GpuLimitError::BufferSizeExceeded {
                label: "png_readback_buffer",
                ..
            }
        ));
    }

    #[test]
    fn clamp_offscreen_dimensions_respects_device_limit() {
        let limits = wgpu::Limits {
            max_texture_dimension_2d: 2048,
            ..Default::default()
        };
        let v = GpuLimitsValidator::new(limits);
        assert_eq!(v.clamp_offscreen_dimensions(0, 5000), (1, 2048));
        assert_eq!(v.clamp_offscreen_dimensions(1920, 1080), (1920, 1080));
    }

    #[test]
    fn sw_neighbor_buffers_validated_against_storage_binding_limit() {
        let limits = wgpu::Limits {
            max_buffer_size: 256 * 1024 * 1024,
            max_storage_buffer_binding_size: 16 * 1024 * 1024,
            ..Default::default()
        };
        let v = GpuLimitsValidator::new(limits);

        // 4096 particles -> sw_bonds = 4096 * 32 * 32 = 4 MiB <= 16 MiB.
        v.validate_sw_buffers(4096, 2)
            .expect("4096-particle SW buffers should fit within 16 MiB");
        v.validate_simulation_workload_with_sw(4096, 2, 1, 1024, true)
            .expect("4096-particle SW workload should fit within 16 MiB");

        // 20_000 particles -> sw_bonds = 20_000 * 1024 = 20.48 MB > 16 MiB storage binding limit,
        // while pairwise-only (sw_enabled = false) still passes (particles_a = 1.28 MB).
        v.validate_simulation_workload_with_sw(20_000, 2, 1, 1024, false)
            .expect("non-SW workload should not allocate or check sw_bonds");
        let err = v
            .validate_simulation_workload_with_sw(20_000, 2, 1, 1024, true)
            .expect_err("oversized sw_bonds must be rejected");
        assert!(matches!(
            err,
            GpuLimitError::StorageBindingSizeExceeded {
                label: "sw_bonds",
                ..
            }
        ));
    }

    #[test]
    fn max_particle_cap_computes_sw_and_pairwise_limits() {
        let default_limits = wgpu::Limits {
            max_buffer_size: 256 * 1024 * 1024,
            max_storage_buffer_binding_size: 128 * 1024 * 1024,
            ..Default::default()
        };
        let v = GpuLimitsValidator::new(default_limits);
        assert_eq!(v.max_particle_cap(true), 131_072);
        assert_eq!(v.max_particle_cap(false), MAX_PARTICLE_COUNT as usize);
        v.validate_sw_buffers(131_072, 1)
            .expect("131_072 SW particles must fit in 128 MiB binding limit");
        assert!(v.validate_sw_buffers(131_073, 1).is_err());

        let small_limits = wgpu::Limits {
            max_buffer_size: 256 * 1024 * 1024,
            max_storage_buffer_binding_size: 16 * 1024 * 1024,
            ..Default::default()
        };
        let v_small = GpuLimitsValidator::new(small_limits);
        assert_eq!(v_small.max_particle_cap(true), 16_384);
        assert_eq!(v_small.max_particle_cap(false), 262_144);
        v_small
            .validate_sw_buffers(16_384, 1)
            .expect("16_384 SW particles must fit in 16 MiB binding limit");
        assert!(v_small.validate_sw_buffers(16_385, 1).is_err());

        let tiny_wg_limits = wgpu::Limits {
            max_compute_workgroups_per_dimension: 128,
            ..Default::default()
        };
        let v_wg = GpuLimitsValidator::new(tiny_wg_limits);
        assert_eq!(v_wg.max_particle_cap(false), 128 * 64);
        assert_eq!(v_wg.max_particle_cap(true), 128 * 64);
    }

    #[test]
    fn sw_triplet_table_validated_against_storage_binding_limit() {
        let limits = wgpu::Limits {
            max_buffer_size: 256 * 1024 * 1024,
            max_storage_buffer_binding_size: 16 * 1024 * 1024,
            ..Default::default()
        };
        let v = GpuLimitsValidator::new(limits);

        // 128 species -> pair_table_buf = 128^2 * 240 = 3.93 MB <= 16 MiB,
        // sw_triplets_buf = 128 * 128 * 129 / 2 * 16 = 16.91 MB > 16 MiB.
        v.validate_simulation_workload_with_sw(64, 128, 1, 1024, false)
            .expect("non-SW workload should not check sw_triplets_buf");
        let err = v
            .validate_simulation_workload_with_sw(64, 128, 1, 1024, true)
            .expect_err("oversized sw_triplets_buf must be rejected");
        assert!(matches!(
            err,
            GpuLimitError::StorageBindingSizeExceeded {
                label: "sw_triplets_buf",
                ..
            }
        ));

        // 64 species -> sw_triplets_buf = 64 * 64 * 65 / 2 * 16 = 2.13 MB <= 16 MiB.
        v.validate_simulation_workload_with_sw(64, 64, 1, 1024, true)
            .expect("64-species SW triplet table should fit within 16 MiB");
    }
}
