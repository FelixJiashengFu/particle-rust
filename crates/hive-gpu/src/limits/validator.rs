use std::mem::size_of;

use hive_core::{ParticleGpu, MAX_GRID_CELLS, MAX_PARTICLE_COUNT};

use crate::limits::buffer_plan::{
    BufferPlanEntry, BufferValidationKind, SimulationBufferPlan, SwBufferPlan,
    REACTION_CLAIMS_HEADER_BYTES, REACTION_CLAIM_BYTES,
};
use crate::limits::{GpuLimitError, MAX_PREFIX_SUM_ELEMENTS, PREFIX_SUM_BLOCK_ELEMS};
use crate::types::{SwBondGpu, SW_MAX_BONDS_PER_PARTICLE};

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

    /// Validates a single [`BufferPlanEntry`] against the limits appropriate for its usage kind.
    pub fn validate_plan_entry(&self, entry: BufferPlanEntry) -> Result<(), GpuLimitError> {
        match entry.validation {
            BufferValidationKind::Buffer => {
                self.validate_buffer_size(entry.label, entry.size_bytes)
            }
            BufferValidationKind::Storage => {
                self.validate_storage_buffer(entry.label, entry.size_bytes)
            }
        }
    }

    /// Computes `count * elem_size` using checked `u64` arithmetic and validates the resulting
    /// storage buffer size (at least 64 bytes) against `max_buffer_size` and
    /// `max_storage_buffer_binding_size`.
    pub fn validate_storage_buffer_bytes(
        &self,
        label: &'static str,
        count: usize,
        elem_size: usize,
    ) -> Result<u64, GpuLimitError> {
        self.validate_storage_bytes_u64(label, count as u64, elem_size as u64)
    }

    fn validate_storage_bytes_u64(
        &self,
        label: &'static str,
        count: u64,
        elem_size: u64,
    ) -> Result<u64, GpuLimitError> {
        let bytes = Self::checked_buffer_bytes(count, elem_size, label)?;
        self.validate_storage_buffer(label, bytes.max(64))?;
        Ok(bytes)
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
        let max_by_particles = max_storage / (size_of::<ParticleGpu>() as u64);
        let max_by_reaction_claims =
            max_storage.saturating_sub(REACTION_CLAIMS_HEADER_BYTES) / REACTION_CLAIM_BYTES;
        let mut cap = (MAX_PARTICLE_COUNT as u64)
            .min(max_by_wg)
            .min(max_by_particles)
            .min(max_by_reaction_claims);
        if sw_enabled {
            let sw_bytes_per_particle =
                (SW_MAX_BONDS_PER_PARTICLE as u64) * (size_of::<SwBondGpu>() as u64);
            cap = cap.min(max_storage / sw_bytes_per_particle);
        }
        usize::try_from(cap).unwrap_or(usize::MAX)
    }

    /// Validates a precomputed [`SwBufferPlan`] against `max_buffer_size` and
    /// `max_storage_buffer_binding_size`.
    pub fn validate_sw_plan(&self, plan: &SwBufferPlan) -> Result<(), GpuLimitError> {
        for entry in plan.all_buffers() {
            self.validate_plan_entry(entry)?;
        }
        Ok(())
    }

    /// Validates the lazily allocated Stillinger-Weber buffers (`sw_bonds`, `sw_counts`, and
    /// `sw_triplets_buf`) for `particle_count` particles and `species_count` species against
    /// `max_buffer_size` and `max_storage_buffer_binding_size`.
    pub fn validate_sw_buffers(
        &self,
        particle_count: usize,
        species_count: usize,
    ) -> Result<(), GpuLimitError> {
        let plan = SwBufferPlan::new(particle_count, species_count)?;
        self.validate_sw_plan(&plan)
    }

    /// Validates a precomputed [`SimulationBufferPlan`] (workgroups, all 28 core buffers, and
    /// prefix-sum levels) against device limits.
    pub fn validate_simulation_plan(
        &self,
        plan: &SimulationBufferPlan,
    ) -> Result<(), GpuLimitError> {
        self.validate_workgroups("particle_compute_64", plan.particle_wg_64)?;
        self.validate_workgroups("particle_reduce_256", plan.particle_wg_256)?;
        self.validate_workgroups("spatial_hash_cells", plan.grid_wg_64)?;
        for entry in plan.all_buffers() {
            self.validate_plan_entry(entry)?;
        }
        self.validate_prefix_sum(plan.cell_cap, MAX_GRID_CELLS)
            .map(|_| ())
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
    pub fn validate_simulation_workload_with_sw(
        &self,
        particle_count: usize,
        species_count: usize,
        reaction_count: usize,
        total_cells: u32,
        sw_enabled: bool,
    ) -> Result<(), GpuLimitError> {
        let plan = SimulationBufferPlan::new(
            particle_count,
            species_count,
            reaction_count,
            total_cells,
            self.limits.min_uniform_buffer_offset_alignment,
        )?;
        self.validate_simulation_plan(&plan)?;
        if sw_enabled {
            self.validate_sw_buffers(particle_count, species_count)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn validate_stats_buffers(&self, num_wg_256: u64) -> Result<(), GpuLimitError> {
        self.validate_storage_bytes_u64("partial_stats", num_wg_256, 16)?;
        self.validate_storage_bytes_u64("partial_minmax", num_wg_256, 8)?;
        let stats_b = size_of::<hive_core::GpuStatsOut>() as u64;
        self.validate_storage_buffer("stats_out", stats_b.max(64))?;
        self.validate_staging_buffer("stats_readback", stats_b)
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
            Self::checked_buffer_bytes(unpadded_bpr.div_ceil(align), align, "png_padded_bpr")?;
        let padded_bpr = u32::try_from(padded_bpr_u64).map_err(|_| GpuLimitError::Overflow {
            context: "png_padded_bpr_u32",
        })?;
        let readback_size =
            Self::checked_buffer_bytes(padded_bpr_u64, height as u64, "png_readback_buffer")?;
        self.validate_staging_buffer("png_readback_buffer", readback_size)?;

        Ok((padded_bpr, readback_size))
    }
}
