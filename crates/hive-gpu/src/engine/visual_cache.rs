use crate::types::{ColorMode, ScalarFilterMode, VisualOptions, VisualUniformsGpu};

use super::GpuSimulation;

const VISUAL_UNIFORMS_SIZE: usize = std::mem::size_of::<VisualUniformsGpu>();

/// Bitwise-comparable cache key covering every `VisualUniformsGpu` field read by
/// `color_and_bonds.wgsl` (`reduce_metric_minmax`, `finalize_metric_minmax`, `write_colors`).
///
/// Deliberately excludes `lighting` (`ambient`, `fog_strength`, `sphere_scale`, `cam_distance`),
/// `bg_color`, `select_meta`, `show_bonds`, and `bond_radius_scale`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ColorPassKey {
    data_version: u64,
    particle_count: u32,
    color_mode: u32,
    colormap: u32,
    show_hidden_sites: u32,
    color_min_bits: u32,
    color_max_bits: u32,
    use_manual_range_bits: u32,
    filter_meta: [u32; 4],
    filter_bounds_bits: [u32; 4],
    slab_min_bits: [u32; 3],
    slab_max_bits: [u32; 3],
}

impl ColorPassKey {
    pub(super) fn from_packed(
        data_version: u64,
        particle_count: u32,
        vis: &VisualUniformsGpu,
    ) -> Self {
        Self {
            data_version,
            particle_count,
            color_mode: vis.modes[0],
            colormap: vis.modes[1],
            show_hidden_sites: vis.modes[3],
            color_min_bits: vis.range_params[0].to_bits(),
            color_max_bits: vis.range_params[1].to_bits(),
            use_manual_range_bits: vis.range_params[2].to_bits(),
            filter_meta: vis.filter_meta,
            filter_bounds_bits: [
                vis.filter_bounds[0].to_bits(),
                vis.filter_bounds[1].to_bits(),
                vis.filter_bounds[2].to_bits(),
                vis.filter_bounds[3].to_bits(),
            ],
            slab_min_bits: [
                vis.slab_min[0].to_bits(),
                vis.slab_min[1].to_bits(),
                vis.slab_min[2].to_bits(),
            ],
            slab_max_bits: [
                vis.slab_max[0].to_bits(),
                vis.slab_max[1].to_bits(),
                vis.slab_max[2].to_bits(),
            ],
        }
    }
}

/// Bitwise-comparable cache key covering every `VisualUniformsGpu` field that affects
/// `extract_bonds.wgsl` directly or via particle culling alpha (`particle_colors[i].a <= 0.0`).
///
/// Deliberately excludes `color_mode`, `colormap`, manual color range, plot brush,
/// `lighting` (including `cam_distance`), `bg_color`, and `select_meta`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BondPassKey {
    data_version: u64,
    particle_count: u32,
    active: bool,
    show_hidden_sites: u32,
    bond_radius_scale_bits: u32,
    species_mask_lo: u32,
    species_mask_hi: u32,
    culling_filter_flags: u32,
    isolate_cluster_id: u32,
    scalar_hide_min_bits: u32,
    scalar_hide_max_bits: u32,
    slab_min_bits: [u32; 3],
    slab_max_bits: [u32; 3],
}

impl BondPassKey {
    pub(super) fn from_packed(
        data_version: u64,
        particle_count: u32,
        has_bond_rules: bool,
        vis: &VisualUniformsGpu,
    ) -> Self {
        let active = particle_count > 0 && vis.modes[2] != 0 && has_bond_rules;
        if !active {
            return Self {
                data_version,
                particle_count,
                active: false,
                show_hidden_sites: 0,
                bond_radius_scale_bits: 0,
                species_mask_lo: 0,
                species_mask_hi: 0,
                culling_filter_flags: 0,
                isolate_cluster_id: 0,
                scalar_hide_min_bits: 0,
                scalar_hide_max_bits: 0,
                slab_min_bits: [0; 3],
                slab_max_bits: [0; 3],
            };
        }

        let raw_flags = vis.filter_meta[2];
        let scalar_hide = (raw_flags & 0x3) == 1;
        // Preserve hide_cluster_noise (bit 2), has_isolate_cluster (bit 3), and slab_axis_mask (bits 4..7).
        // Include scalar_filter_mode/metric only when Hide mode is active; always exclude plot_brush_mode (bits 8..12).
        let mut culling_filter_flags = raw_flags & 0x007C;
        let (scalar_hide_min_bits, scalar_hide_max_bits) = if scalar_hide {
            culling_filter_flags |= 0x1 | (raw_flags & 0xF000);
            (
                vis.filter_bounds[0].to_bits(),
                vis.filter_bounds[1].to_bits(),
            )
        } else {
            (0, 0)
        };

        Self {
            data_version,
            particle_count,
            active: true,
            show_hidden_sites: vis.modes[3],
            bond_radius_scale_bits: vis.range_params[3].to_bits(),
            species_mask_lo: vis.filter_meta[0],
            species_mask_hi: vis.filter_meta[1],
            culling_filter_flags,
            isolate_cluster_id: vis.filter_meta[3],
            scalar_hide_min_bits,
            scalar_hide_max_bits,
            slab_min_bits: [
                vis.slab_min[0].to_bits(),
                vis.slab_min[1].to_bits(),
                vis.slab_min[2].to_bits(),
            ],
            slab_max_bits: [
                vis.slab_max[0].to_bits(),
                vis.slab_max[1].to_bits(),
                vis.slab_max[2].to_bits(),
            ],
        }
    }
}

/// Cached visual-pass inputs and monotonic simulation-data version on [`GpuSimulation`].
#[derive(Default)]
pub(super) struct VisualCacheState {
    pub(super) data_version: u64,
    pub(super) visual_uniforms_bytes: Option<[u8; VISUAL_UNIFORMS_SIZE]>,
    pub(super) color_key: Option<ColorPassKey>,
    pub(super) bond_key: Option<BondPassKey>,
}

/// Test-only counters tracking uniform uploads and compute dispatches inside
/// [`GpuSimulation::encode_color_and_bonds`].
#[cfg(test)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct VisualPassStats {
    pub uniform_static_uploads: u64,
    pub uniform_ring_uploads: u64,
    pub visual_uniform_uploads: u64,
    pub color_pass_dispatches: u64,
    pub minmax_dispatches: u64,
    pub bond_reset_dispatches: u64,
    pub bond_extract_dispatches: u64,
}

impl GpuSimulation {
    /// Marks cached GPU color and bond compute outputs stale. Pass `clear_visual_uniforms = true`
    /// whenever the `visual_uniforms` buffer was replaced or simulation state was fully reloaded.
    pub(super) fn invalidate_visual_cache(&mut self, clear_visual_uniforms: bool) {
        self.visual_cache.data_version = self.visual_cache.data_version.wrapping_add(1);
        self.visual_cache.color_key = None;
        self.visual_cache.bond_key = None;
        if clear_visual_uniforms {
            self.visual_cache.visual_uniforms_bytes = None;
        }
    }

    #[cfg(test)]
    pub fn visual_pass_stats(&self) -> VisualPassStats {
        self.visual_pass_stats
    }

    #[cfg(test)]
    pub fn reset_visual_pass_stats(&mut self) {
        self.visual_pass_stats = VisualPassStats::default();
    }

    fn encode_color_pass(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        visual: &VisualOptions,
        part_wg: u32,
    ) {
        let use_manual = visual.color_range_min.is_some() && visual.color_range_max.is_some();
        let needs_minmax = matches!(
            visual.color_mode,
            ColorMode::Speed
                | ColorMode::Force
                | ColorMode::PotentialEnergy
                | ColorMode::Neighbors
                | ColorMode::OrderParam
        ) && !use_manual;

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("color_particles"),
            timestamp_writes: None,
        });
        cpass.set_bind_group(0, &self.buffers.bg_color, &[]);
        if needs_minmax {
            let wg_256 = self.particle_count.div_ceil(256).max(1);
            cpass.set_pipeline(&self.pipelines.reduce_metric_minmax);
            cpass.dispatch_workgroups(wg_256, 1, 1);

            cpass.set_pipeline(&self.pipelines.finalize_metric_minmax);
            cpass.dispatch_workgroups(1, 1, 1);
            #[cfg(test)]
            {
                self.visual_pass_stats.minmax_dispatches += 1;
            }
        }
        cpass.set_pipeline(&self.pipelines.write_colors);
        cpass.dispatch_workgroups(part_wg, 1, 1);
        #[cfg(test)]
        {
            self.visual_pass_stats.color_pass_dispatches += 1;
        }
    }

    fn encode_bond_extraction_pass(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        visual: &VisualOptions,
        part_wg: u32,
    ) {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("extract_bonds"),
            timestamp_writes: None,
        });
        cpass.set_bind_group(0, &self.buffers.bg_bonds, &[]);
        cpass.set_pipeline(&self.pipelines.reset_bond_indirect);
        cpass.dispatch_workgroups(1, 1, 1);
        #[cfg(test)]
        {
            self.visual_pass_stats.bond_reset_dispatches += 1;
        }

        if visual.show_bonds && !self.effective_config.bond_rules.is_empty() {
            cpass.set_pipeline(&self.pipelines.extract_bonds);
            cpass.dispatch_workgroups(part_wg, 1, 1);

            cpass.set_pipeline(&self.pipelines.clamp_bond_indirect);
            cpass.dispatch_workgroups(1, 1, 1);
            #[cfg(test)]
            {
                self.visual_pass_stats.bond_extract_dispatches += 1;
            }
        }
    }

    pub(crate) fn encode_color_and_bonds(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        visual: &VisualOptions,
        cam_distance: f32,
    ) {
        let vis_u = VisualUniformsGpu::from_options(visual, cam_distance);
        let mut vis_bytes = [0u8; VISUAL_UNIFORMS_SIZE];
        vis_bytes.copy_from_slice(bytemuck::bytes_of(&vis_u));
        if self.visual_cache.visual_uniforms_bytes.as_ref() != Some(&vis_bytes) {
            self.queue
                .write_buffer(&self.buffers.visual_uniforms, 0, &vis_bytes);
            self.visual_cache.visual_uniforms_bytes = Some(vis_bytes);
            #[cfg(test)]
            {
                self.visual_pass_stats.visual_uniform_uploads += 1;
            }
        }

        let has_bond_rules = !self.effective_config.bond_rules.is_empty();
        let bond_key = BondPassKey::from_packed(
            self.visual_cache.data_version,
            self.particle_count,
            has_bond_rules,
            &vis_u,
        );
        let bonds_dirty = self.visual_cache.bond_key != Some(bond_key);

        if self.particle_count == 0 {
            if bonds_dirty {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("reset_bonds_empty"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.pipelines.reset_bond_indirect);
                cpass.set_bind_group(0, &self.buffers.bg_bonds, &[]);
                cpass.dispatch_workgroups(1, 1, 1);
                #[cfg(test)]
                {
                    self.visual_pass_stats.bond_reset_dispatches += 1;
                }
                self.visual_cache.bond_key = Some(bond_key);
            }
            return;
        }

        let color_key =
            ColorPassKey::from_packed(self.visual_cache.data_version, self.particle_count, &vis_u);
        let colors_dirty = self.visual_cache.color_key != Some(color_key);

        if !colors_dirty && !bonds_dirty {
            return;
        }

        let needs_grid_refresh = self.grid_dirty;
        let needs_local_count = !self.local_count_fresh
            && (visual.color_mode == ColorMode::Neighbors
                || (visual.scalar_filter_mode != ScalarFilterMode::Off
                    && visual.scalar_filter_metric == ColorMode::Neighbors));

        let u = self.build_step_uniforms(self.step_count);
        self.queue
            .write_buffer(&self.buffers.uniform_static, 0, bytemuck::bytes_of(&u));
        #[cfg(test)]
        {
            self.visual_pass_stats.uniform_static_uploads += 1;
        }

        if needs_grid_refresh || needs_local_count {
            self.queue
                .write_buffer(&self.buffers.uniform_ring, 0, bytemuck::bytes_of(&u));
            #[cfg(test)]
            {
                self.visual_pass_stats.uniform_ring_uploads += 1;
            }
        }

        if needs_grid_refresh {
            self.encode_refresh_grid_if_dirty(encoder);
        }
        if needs_local_count {
            self.encode_local_count_pass(encoder);
        }

        let part_wg = self.particle_count.div_ceil(64).max(1);
        if colors_dirty {
            self.encode_color_pass(encoder, visual, part_wg);
            self.visual_cache.color_key = Some(color_key);
        }
        if bonds_dirty {
            self.encode_bond_extraction_pass(encoder, visual, part_wg);
            self.visual_cache.bond_key = Some(bond_key);
        }
    }

    fn clear_cluster_upload_tail(&self, start_idx: usize) {
        const CLEAR_CHUNK: [i32; 4096] = [-1; 4096];
        let mut cursor = start_idx.min(self.buffers.cluster_upload_cap);
        while cursor < self.buffers.cluster_upload_cap {
            let count = (self.buffers.cluster_upload_cap - cursor).min(CLEAR_CHUNK.len());
            self.queue.write_buffer(
                &self.buffers.cluster_upload,
                (cursor * 4) as u64,
                bytemuck::cast_slice(&CLEAR_CHUNK[..count]),
            );
            cursor += count;
        }
    }

    fn clear_order_params_tail(&self, start_idx: usize) {
        let start = start_idx.min(self.buffers.order_params_cap);
        if start >= self.buffers.order_params_cap {
            return;
        }
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.buffers.order_params, (start * 4) as u64, None);
        self.queue.submit(Some(encoder.finish()));
    }

    pub(super) fn clear_overlay_buffers(&self) {
        self.clear_cluster_upload_tail(0);
        self.clear_order_params_tail(0);
    }

    /// Uploads cluster IDs (`-1` = noise/unassigned, `>= 0` = cluster ID) indexed by `orig_id`.
    pub fn upload_clusters(&mut self, cluster_by_orig_id: &[i32]) {
        if self.particle_count == 0 {
            return;
        }
        let upload_len = self.buffers.ensure_cluster_upload_capacity(
            &self.device,
            &self.pipelines,
            cluster_by_orig_id.len(),
        );
        if upload_len > 0 {
            self.queue.write_buffer(
                &self.buffers.cluster_upload,
                0,
                bytemuck::cast_slice(&cluster_by_orig_id[..upload_len]),
            );
        }
        self.clear_cluster_upload_tail(upload_len);

        let u = self.build_step_uniforms(self.step_count);
        self.queue
            .write_buffer(&self.buffers.uniform_ring, 0, bytemuck::bytes_of(&u));

        let part_wg = self.particle_count.div_ceil(64).max(1);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("apply_clusters"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.apply_clusters);
            cpass.set_bind_group(0, &self.buffers.bg_verlet, &[0]);
            cpass.dispatch_workgroups(part_wg, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));
        self.invalidate_visual_cache(false);
    }

    /// Uploads per-particle order parameters (`psi4`/`psi6`/`q4`/`q6`) indexed by `orig_id`.
    pub fn upload_order_params(&mut self, order_by_orig_id: &[f32]) {
        let upload_len = self.buffers.ensure_order_params_capacity(
            &self.device,
            &self.pipelines,
            order_by_orig_id.len(),
        );
        if upload_len > 0 {
            self.queue.write_buffer(
                &self.buffers.order_params,
                0,
                bytemuck::cast_slice(&order_by_orig_id[..upload_len]),
            );
        }
        self.clear_order_params_tail(upload_len);
        self.invalidate_visual_cache(false);
    }
}
