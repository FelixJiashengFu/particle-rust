use std::num::NonZeroU64;

use hive_core::{SimUniformsGpu, MAX_GRID_CELLS};

use crate::compute::buffers::{allocate_or_err, create_rw_storage, GpuBuffers, SwTransition};
use crate::compute::stages::integration::{create_verlet_bg, VerletBgBuffers};
use crate::compute::stages::visualization::{create_color_bg, ColorBgBuffers};
use crate::compute::sw_buffers::{allocate_sw_buffers, SwBufferBindings};
use crate::compute::{ComputePipelines, MAX_DENSE_ORIG_ID_LEN};
use crate::limits::{GpuLimitsValidator, SwBufferPlan};
use crate::prefix_sum::PrefixSumDispatch;

impl GpuBuffers {
    /// Validates and prepares any Stillinger-Weber buffer transition without mutating `self`.
    pub(crate) fn prepare_sw_transition(
        &self,
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        sw_enabled: bool,
    ) -> anyhow::Result<SwTransition> {
        if sw_enabled {
            if self.sw.is_none() {
                let sw_plan = SwBufferPlan::new(self.particle_cap, self.species_cap)?;
                GpuLimitsValidator::from_device(device).validate_sw_plan(&sw_plan)?;
                let bindings = SwBufferBindings {
                    uniform_ring: &self.uniform_ring,
                    particles_b: &self.particles_b,
                    cell_offsets: &self.cell_offsets,
                    cell_counts: &self.cell_counts,
                    pair_table: &self.pair_table,
                    particles_a: &self.particles_a,
                };
                allocate_or_err(device, || {
                    Ok(SwTransition::Install(allocate_sw_buffers(
                        device, pipelines, &sw_plan, bindings,
                    )))
                })
            } else {
                Ok(SwTransition::Keep)
            }
        } else if self.sw.is_some() {
            Ok(SwTransition::Clear)
        } else {
            Ok(SwTransition::Keep)
        }
    }

    /// Applies a previously validated [`SwTransition`] infallibly.
    pub(crate) fn apply_sw_transition(&mut self, transition: SwTransition) {
        match transition {
            SwTransition::Keep => {}
            SwTransition::Clear => self.sw = None,
            SwTransition::Install(sw) => self.sw = Some(sw),
        }
    }

    /// Validates and builds a new prefix-sum dispatch when `total_cells` changes, without
    /// writing GPU scan uniforms or mutating `self` or `PrefixSumPipeline::cached_count`.
    pub(crate) fn prepare_prefix_sum_dispatch(
        &self,
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        total_cells: u32,
    ) -> anyhow::Result<Option<(PrefixSumDispatch, u32)>> {
        let clamped = total_cells.clamp(1, MAX_GRID_CELLS);
        if clamped == self.total_cells {
            return Ok(None);
        }
        let dispatch = pipelines.prefix_sum.build_dispatch(
            device,
            &self.cell_counts,
            &self.cell_offsets,
            clamped,
        )?;
        Ok(Some((dispatch, clamped)))
    }

    /// Lazily allocates Stillinger-Weber neighbor buffers when `sw_enabled` becomes true,
    /// and releases them when `sw_enabled` becomes false.
    pub fn sync_sw_buffers(
        &mut self,
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        sw_enabled: bool,
    ) -> anyhow::Result<()> {
        let transition = self.prepare_sw_transition(device, pipelines, sw_enabled)?;
        self.apply_sw_transition(transition);
        Ok(())
    }

    pub fn refresh_prefix_sum_count(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipelines: &mut ComputePipelines,
        total_cells: u32,
    ) -> anyhow::Result<()> {
        let total_cells = total_cells.clamp(1, MAX_GRID_CELLS);
        let dispatch = pipelines.prefix_sum.build_dispatch(
            device,
            &self.cell_counts,
            &self.cell_offsets,
            total_cells,
        )?;
        pipelines.prefix_sum.commit_dispatch(queue, &dispatch);
        self.prefix_sum_dispatch = dispatch;
        self.total_cells = total_cells;
        Ok(())
    }

    fn max_overlay_elements(device: &wgpu::Device) -> usize {
        let limits = device.limits();
        let max_allowed = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        ((max_allowed / 4) as usize).min(MAX_DENSE_ORIG_ID_LEN)
    }

    fn ensure_overlay_capacity(
        device: &wgpu::Device,
        label: &'static str,
        description: &str,
        buffer: &mut wgpu::Buffer,
        cap: &mut usize,
        required_len: usize,
    ) -> (usize, bool) {
        let max_elems = Self::max_overlay_elements(device);
        let clamped_req = required_len.min(max_elems);
        if required_len > max_elems {
            log::warn!(
                "Clamping {description} upload from {required_len} to {max_elems} entries (dense orig_id cap / device limit)"
            );
        }
        let mut reallocated = false;
        if clamped_req > *cap {
            let new_cap = clamped_req
                .max(cap.saturating_mul(2))
                .min(max_elems)
                .max(64);
            match GpuLimitsValidator::from_device(device)
                .validate_storage_buffer_bytes(label, new_cap, 4)
            {
                Ok(bytes) => {
                    *buffer = create_rw_storage(device, label, bytes, false);
                    *cap = new_cap;
                    reallocated = true;
                }
                Err(err) => {
                    log::warn!("Unable to grow {label} buffer: {err}");
                }
            }
        }
        (clamped_req.min(*cap), reallocated)
    }

    /// Grows `cluster_upload` to fit `required_len` (capped at `MAX_DENSE_ORIG_ID_LEN` and device
    /// storage buffer limits) and recreates `bg_verlet` if reallocated.
    /// Returns the number of elements that can safely be uploaded (`<= self.cluster_upload_cap`).
    pub fn ensure_cluster_upload_capacity(
        &mut self,
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        required_len: usize,
    ) -> usize {
        let (usable, reallocated) = Self::ensure_overlay_capacity(
            device,
            "cluster_upload",
            "cluster overlay",
            &mut self.cluster_upload,
            &mut self.cluster_upload_cap,
            required_len,
        );
        if reallocated {
            let sim_u_sz = std::mem::size_of::<SimUniformsGpu>() as u64;
            let dyn_ring = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &self.uniform_ring,
                offset: 0,
                size: NonZeroU64::new(sim_u_sz),
            });
            self.bg_verlet = create_verlet_bg(
                device,
                &pipelines.bgl_verlet,
                &dyn_ring,
                VerletBgBuffers {
                    particles_a: &self.particles_a,
                    aux_a: &self.aux_a,
                    cluster_upload: &self.cluster_upload,
                },
            );
        }
        usable
    }

    /// Grows `order_params` to fit `required_len` (capped at `MAX_DENSE_ORIG_ID_LEN` and device
    /// storage buffer limits) and recreates `bg_color` if reallocated.
    /// Returns the number of elements that can safely be uploaded (`<= self.order_params_cap`).
    pub fn ensure_order_params_capacity(
        &mut self,
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        required_len: usize,
    ) -> usize {
        let (usable, reallocated) = Self::ensure_overlay_capacity(
            device,
            "order_params",
            "order parameter",
            &mut self.order_params,
            &mut self.order_params_cap,
            required_len,
        );
        if reallocated {
            self.bg_color = create_color_bg(
                device,
                &pipelines.bgl_color,
                ColorBgBuffers {
                    uniform_static: &self.uniform_static,
                    visual_uniforms: &self.visual_uniforms,
                    particles_a: &self.particles_a,
                    aux_a: &self.aux_a,
                    species: &self.species,
                    order_params: &self.order_params,
                    thermo_state: &self.thermo_state,
                    particle_colors: &self.particle_colors,
                    partial_minmax: &self.partial_minmax,
                },
            );
        }
        usable
    }
}
