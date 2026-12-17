use anyhow::Context;
use hive_core::{AuxParticleGpu, GpuStatsOut, ParticleGpu, ParticleSnapshot};

use crate::readback::{
    build_particle_snapshot, map_buffer_read_sync, InspectReadbackRequest, InspectedParticle,
    RawSnapshotReadback, SnapshotReadbackRequest, SyncSnapshotReadbackRequest,
};
use crate::types::{
    ColorMode, DrawIndirectArgsGpu, ThermoStateGpu, VisualOptions, VisualUniformsGpu,
};

use super::GpuSimulation;

impl GpuSimulation {
    /// Runs visual preparation and reads back `[min, max]` from `thermo_state.bounds`.
    /// Intended for GPU integration tests only; never call in the render loop.
    #[doc(hidden)]
    pub fn readback_metric_bounds_for_test(
        &mut self,
        visual: &VisualOptions,
    ) -> anyhow::Result<[f32; 2]> {
        let sz = std::mem::size_of::<ThermoStateGpu>() as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("thermo_state_test_readback"),
            size: sz,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.encode_color_and_bonds(&mut encoder, visual, 50.0);
        encoder.copy_buffer_to_buffer(&self.buffers.thermo_state, 0, &staging, 0, sz);
        self.queue.submit(Some(encoder.finish()));

        map_buffer_read_sync(
            &self.device,
            &staging,
            "thermo_state_test_readback",
            |data| {
                let bytes = data.get(..sz as usize).with_context(|| {
                    format!(
                        "GPU thermo_state readback truncated: got {} bytes, expected {sz}",
                        data.len()
                    )
                })?;
                let state = *bytemuck::from_bytes::<ThermoStateGpu>(bytes);
                Ok([state.bounds[0], state.bounds[1]])
            },
        )
    }

    /// Reads back current GPU reduction statistics `[sum_v2, sum_ke, sum_pe, sum_virial]`.
    /// Errors (logged) when the readback cannot be mapped, e.g. after the device was lost.
    pub fn readback_stats(&self) -> anyhow::Result<GpuStatsOut> {
        if self.particle_count == 0 {
            return Ok(GpuStatsOut::default());
        }
        let sz = std::mem::size_of::<GpuStatsOut>() as u64;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(
            &self.buffers.stats_out,
            0,
            &self.buffers.stats_readback,
            0,
            sz,
        );
        self.queue.submit(Some(encoder.finish()));

        map_buffer_read_sync(
            &self.device,
            &self.buffers.stats_readback,
            "stats_readback",
            |data| {
                let bytes = data.get(..sz as usize).with_context(|| {
                    format!(
                        "GPU stats readback truncated: got {} bytes, expected {sz}",
                        data.len()
                    )
                })?;
                Ok(*bytemuck::from_bytes::<GpuStatsOut>(bytes))
            },
        )
        .inspect_err(|err| log::error!("GPU readback `stats_readback` failed: {err:#}"))
    }

    /// Copies the first `bytes` of `source` back to the CPU; errors (logged) when mapping fails.
    fn read_buffer<T: bytemuck::Pod>(
        &self,
        source: &wgpu::Buffer,
        bytes: u64,
        label: &str,
    ) -> anyhow::Result<Vec<T>> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(source, 0, &staging, 0, bytes);
        self.queue.submit(Some(encoder.finish()));

        map_buffer_read_sync(&self.device, &staging, label, |data| {
            let slice = bytemuck::try_cast_slice::<u8, T>(data)
                .map_err(|err| anyhow::anyhow!("GPU readback `{label}` cast failed: {err}"))?;
            Ok(slice.to_vec())
        })
        .inspect_err(|err| log::error!("GPU readback `{label}` failed: {err:#}"))
    }

    pub(super) fn readback_raw_particles(&self) -> anyhow::Result<Vec<ParticleGpu>> {
        let n = self.particle_count as usize;
        if n == 0 {
            return Ok(Vec::new());
        }
        let bytes = (n * std::mem::size_of::<ParticleGpu>()) as u64;
        self.read_buffer(&self.buffers.particles_a, bytes, "particles_readback")
    }

    pub(super) fn readback_raw_aux(&self) -> anyhow::Result<Vec<AuxParticleGpu>> {
        let n = self.particle_count as usize;
        if n == 0 {
            return Ok(Vec::new());
        }
        let bytes = (n * std::mem::size_of::<AuxParticleGpu>()) as u64;
        self.read_buffer(&self.buffers.aux_a, bytes, "aux_readback")
    }

    fn encode_refresh_grid_if_dirty(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if !self.grid_dirty || self.particle_count == 0 {
            return;
        }
        let p_bytes = (self.particle_count as u64) * (std::mem::size_of::<ParticleGpu>() as u64);
        let a_bytes = (self.particle_count as u64) * (std::mem::size_of::<AuxParticleGpu>() as u64);
        self.encode_spatial_hash(encoder, 0);
        encoder.copy_buffer_to_buffer(
            &self.buffers.particles_b,
            0,
            &self.buffers.particles_a,
            0,
            p_bytes,
        );
        encoder.copy_buffer_to_buffer(&self.buffers.aux_b, 0, &self.buffers.aux_a, 0, a_bytes);
        self.grid_dirty = false;
    }

    fn encode_local_count_pass(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let part_wg = self.particle_count.div_ceil(64).max(1);
        let p_bytes = (self.particle_count as u64) * (std::mem::size_of::<ParticleGpu>() as u64);
        let a_bytes = (self.particle_count as u64) * (std::mem::size_of::<AuxParticleGpu>() as u64);
        encoder.copy_buffer_to_buffer(
            &self.buffers.particles_a,
            0,
            &self.buffers.particles_b,
            0,
            p_bytes,
        );
        encoder.copy_buffer_to_buffer(&self.buffers.aux_a, 0, &self.buffers.aux_b, 0, a_bytes);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("neighbors_local_count"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.pipelines.local_count);
        cpass.set_bind_group(0, &self.buffers.bg_local_count, &[0]);
        cpass.dispatch_workgroups(part_wg, 1, 1);
        drop(cpass);
        encoder.copy_buffer_to_buffer(&self.buffers.aux_b, 0, &self.buffers.aux_a, 0, a_bytes);
        self.local_count_fresh = true;
    }

    /// Ensures per-particle smooth neighbour counts (`local_counts`) are up to date on the GPU
    /// before snapshot readback (e.g. when inspecting a particle in a pure pairwise simulation).
    /// Returns immediately if the simulation is empty or `local_count` is already fresh.
    pub fn ensure_local_count(&mut self) {
        if self.particle_count == 0 || self.local_count_fresh {
            return;
        }
        let u = self.build_step_uniforms(self.step_count);
        self.queue
            .write_buffer(&self.buffers.uniform_static, 0, bytemuck::bytes_of(&u));
        self.queue
            .write_buffer(&self.buffers.uniform_ring, 0, bytemuck::bytes_of(&u));

        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.encode_refresh_grid_if_dirty(&mut encoder);
        self.encode_local_count_pass(&mut encoder);
        self.queue.submit(Some(encoder.finish()));
    }

    /// Reads back the complete particle state from GPU into a CPU `ParticleSnapshot`,
    /// ordered canonically by `orig_id` when contiguous.
    pub fn readback_snapshot(&self) -> anyhow::Result<ParticleSnapshot> {
        let raw_p = self.readback_raw_particles()?;
        let raw_a = self.readback_raw_aux()?;
        Ok(build_particle_snapshot(
            raw_p,
            raw_a,
            &self.effective_config,
            self.step_count,
            self.sim_time,
        ))
    }

    /// Synchronously reads back both the complete particle state (`ParticleSnapshot`) and the
    /// 16-byte GPU reduction statistics (`GpuStatsOut`) in a single command submission and a
    /// single blocking device poll, reusing `MAP_READ | COPY_DST` staging buffers across calls.
    pub fn readback_snapshot_with_stats(
        &mut self,
    ) -> anyhow::Result<(ParticleSnapshot, GpuStatsOut)> {
        let (raw_p, raw_a, stats) = self.sync_staging.readback_sync(
            &self.device,
            &self.queue,
            SyncSnapshotReadbackRequest {
                particles_src: &self.buffers.particles_a,
                aux_src: &self.buffers.aux_a,
                stats_src: &self.buffers.stats_out,
                particle_cap: self.buffers.particle_cap,
                particle_count: self.particle_count,
                generation: self.buffer_generation,
            },
        )?;
        let snap = build_particle_snapshot(
            raw_p,
            raw_a,
            &self.effective_config,
            self.step_count,
            self.sim_time,
        );
        Ok((snap, stats))
    }

    /// Returns `(allocated_particle_cap, allocation_count)` for the synchronous batched readback
    /// staging buffers (for diagnostics/tests).
    pub fn sync_readback_staging_metrics(&self) -> (usize, u64) {
        self.sync_staging.metrics()
    }

    pub(super) fn invalidate_readback_rings(&mut self) {
        self.buffer_generation = self.buffer_generation.wrapping_add(1);
        self.snapshot_ring.clear();
        self.sync_staging.clear();
        self.inspect_ring.clear();
    }

    /// Queues a non-blocking snapshot copy (`particles_a`, `aux_a`, `stats_out`) into an idle
    /// slot of the double-buffered staging ring and initiates `map_async`.
    /// Returns `false` if all ring slots are currently in-flight.
    pub fn request_snapshot_readback(&mut self) -> bool {
        self.snapshot_ring.request(
            &self.device,
            &self.queue,
            SnapshotReadbackRequest {
                particles_src: &self.buffers.particles_a,
                aux_src: &self.buffers.aux_a,
                stats_src: &self.buffers.stats_out,
                particle_cap: self.buffers.particle_cap,
                particle_count: self.particle_count,
                generation: self.buffer_generation,
                step: self.step_count,
                sim_time: self.sim_time,
            },
        )
    }

    /// Advances pending snapshot mappings non-blockingly (`PollType::Poll`) and returns the
    /// newest completed raw snapshot matching the current `buffer_generation`.
    pub fn poll_snapshot_readback(&mut self) -> Option<RawSnapshotReadback> {
        self.snapshot_ring
            .poll(&self.device, self.buffer_generation)
    }

    /// Returns true if a non-blocking snapshot readback is currently in-flight.
    pub fn has_inflight_snapshot_readback(&self) -> bool {
        self.snapshot_ring.has_inflight()
    }

    /// Returns the currently allocated snapshot ring capacity and slot count (for diagnostics/tests).
    pub fn snapshot_ring_metrics(&self) -> (usize, usize) {
        (
            self.snapshot_ring.allocated_cap(),
            self.snapshot_ring.slot_count(),
        )
    }

    /// Queues a non-blocking targeted single-particle readback for `orig_id`.
    /// Dispatches a lightweight GPU compute lookup and copies only 96 bytes into a reusable
    /// staging slot. Returns `false` if all slots are busy or there are no particles.
    pub fn request_particle_readback(&mut self, orig_id: u32) -> bool {
        self.inspect_ring.request(
            &self.device,
            &self.queue,
            InspectReadbackRequest {
                reset_pipeline: &self.pipelines.reset_picked,
                find_pipeline: &self.pipelines.find_particle,
                bg_pick: &self.buffers.bg_pick,
                pick_params_buf: &self.buffers.pick_params,
                picked_out_buf: &self.buffers.picked_out,
                orig_id,
                particle_count: self.particle_count,
                generation: self.buffer_generation,
                step: self.step_count,
                sim_time: self.sim_time,
            },
        )
    }

    /// Advances pending single-particle mappings non-blockingly (`PollType::Poll`) and returns
    /// the newest completed particle matching the current `buffer_generation`.
    pub fn poll_particle_readback(&mut self) -> Option<InspectedParticle> {
        self.inspect_ring.poll(&self.device, self.buffer_generation)
    }

    /// Returns true if a targeted single-particle readback is currently in-flight.
    pub fn has_inflight_particle_readback(&self) -> bool {
        self.inspect_ring.has_inflight()
    }

    /// Runs the color and bond extraction compute passes without rendering to a surface,
    /// returning per-particle RGBA colors and the extracted bond instance count.
    pub fn evaluate_visual_readback(
        &mut self,
        visual: &VisualOptions,
    ) -> anyhow::Result<(Vec<[f32; 4]>, u32)> {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.encode_color_and_bonds(&mut encoder, visual, 50.0);
        self.queue.submit(Some(encoder.finish()));

        let colors = if self.particle_count == 0 {
            Vec::new()
        } else {
            let bytes = (self.particle_count as u64) * (std::mem::size_of::<[f32; 4]>() as u64);
            self.read_buffer(
                &self.buffers.particle_colors,
                bytes,
                "particle_colors_readback",
            )?
        };
        let indirect: Vec<DrawIndirectArgsGpu> = self.read_buffer(
            &self.buffers.bond_indirect,
            std::mem::size_of::<DrawIndirectArgsGpu>() as u64,
            "bond_indirect_readback",
        )?;
        let bond_count = indirect.first().map_or(0, |args| args.instance_count);
        Ok((colors, bond_count))
    }

    fn encode_color_pass(
        &self,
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
        }
        cpass.set_pipeline(&self.pipelines.write_colors);
        cpass.dispatch_workgroups(part_wg, 1, 1);
    }

    fn encode_bond_extraction_pass(
        &self,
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

        if visual.show_bonds && !self.effective_config.bond_rules.is_empty() {
            cpass.set_pipeline(&self.pipelines.extract_bonds);
            cpass.dispatch_workgroups(part_wg, 1, 1);

            cpass.set_pipeline(&self.pipelines.clamp_bond_indirect);
            cpass.dispatch_workgroups(1, 1, 1);
        }
    }

    pub(crate) fn encode_color_and_bonds(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        visual: &VisualOptions,
        cam_distance: f32,
    ) {
        let u = self.build_step_uniforms(self.step_count);
        self.queue
            .write_buffer(&self.buffers.uniform_static, 0, bytemuck::bytes_of(&u));
        self.queue
            .write_buffer(&self.buffers.uniform_ring, 0, bytemuck::bytes_of(&u));

        let vis_u = VisualUniformsGpu::from_options(visual, cam_distance);
        self.queue
            .write_buffer(&self.buffers.visual_uniforms, 0, bytemuck::bytes_of(&vis_u));

        if self.particle_count == 0 {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("reset_bonds_empty"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.reset_bond_indirect);
            cpass.set_bind_group(0, &self.buffers.bg_bonds, &[]);
            cpass.dispatch_workgroups(1, 1, 1);
            return;
        }

        let part_wg = self.particle_count.div_ceil(64).max(1);
        self.encode_refresh_grid_if_dirty(encoder);

        let needs_local_count = visual.color_mode == ColorMode::Neighbors
            || (visual.scalar_filter_mode != crate::types::ScalarFilterMode::Off
                && visual.scalar_filter_metric == ColorMode::Neighbors);
        if needs_local_count && !self.local_count_fresh {
            self.encode_local_count_pass(encoder);
        }

        self.encode_color_pass(encoder, visual, part_wg);
        self.encode_bond_extraction_pass(encoder, visual, part_wg);
    }
}
