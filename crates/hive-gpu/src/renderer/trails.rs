use hive_core::BoundaryMode;
use wgpu::util::DeviceExt;

use crate::compute::stages::visualization::TRAIL_UPDATE_STAGE;
use crate::compute::TRAILS_RENDER_STAGE;
use crate::engine::GpuSimulation;
use crate::types::{
    TrailMetaGpu, TrailUniformsGpu, VisualOptions, MAX_TRAIL_PARTICLES, TRAIL_RING_SLOTS,
};

use super::pipelines::RenderPipelineBundle;

/// Cache key identifying a packed replay trail window so static camera orbits skip re-upload.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TrailSeedKey {
    pub history_revision: u64,
    pub cursor: usize,
    pub trail_length: u32,
}

/// Packed CPU-side trail ring-buffer data seeded from a replay history window.
#[derive(Clone, Debug)]
pub struct TrailReplaySeed {
    pub key: TrailSeedKey,
    pub capacity: u32,
    pub meta: Vec<TrailMetaGpu>,
    pub positions: Vec<[f32; 4]>,
}

struct GpuTrailResources {
    capacity: u32,
    meta_buf: wgpu::Buffer,
    positions_buf: wgpu::Buffer,
    style_buf: wgpu::Buffer,
    bg_update: wgpu::BindGroup,
    bg_render: wgpu::BindGroup,
    bound_sim_id: u64,
    bound_sim_gen: u64,
}

/// Owned GPU ring buffers and tracking state for particle motion trails.
pub(super) struct TrailRendererState {
    uniform_buf: wgpu::Buffer,
    gpu: Option<GpuTrailResources>,
    sim_id: u64,
    sim_gen: u64,
    last_step: Option<u64>,
    last_replay_seed_key: Option<TrailSeedKey>,
    last_uniforms: Option<TrailUniformsGpu>,
    active_instances: u32,
    vertex_count: u32,
}

#[derive(Copy, Clone, Debug, Default)]
pub(super) struct TrailPrepareResult {
    pub(super) update_dispatched: bool,
    pub(super) seed_uploaded: bool,
}

pub(super) struct TrailPrepareContext<'a> {
    pub(super) device: &'a wgpu::Device,
    pub(super) queue: &'a wgpu::Queue,
    pub(super) encoder: &'a mut wgpu::CommandEncoder,
    pub(super) sim: &'a GpuSimulation,
    pub(super) visual: &'a VisualOptions,
    pub(super) camera_buf: &'a wgpu::Buffer,
    pub(super) pipelines: &'a RenderPipelineBundle,
    pub(super) replay_trail_seed: Option<&'a TrailReplaySeed>,
}

impl TrailRendererState {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("trail_uniforms"),
            contents: bytemuck::bytes_of(&TrailUniformsGpu::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        Self {
            uniform_buf,
            gpu: None,
            sim_id: 0,
            sim_gen: 0,
            last_step: None,
            last_replay_seed_key: None,
            last_uniforms: None,
            active_instances: 0,
            vertex_count: 0,
        }
    }

    pub(super) fn is_allocated(&self) -> bool {
        self.gpu.is_some()
    }

    /// Updates GPU trail resources, seeds replay history or appends live positions when
    /// `step_count` advances, and syncs per-particle visibility and color every active frame.
    pub(super) fn prepare(&mut self, mut ctx: TrailPrepareContext<'_>) -> TrailPrepareResult {
        let n_particles = ctx.sim.particle_count();
        if !ctx.visual.show_trails || n_particles == 0 || n_particles > MAX_TRAIL_PARTICLES {
            self.reset_inactive();
            return TrailPrepareResult::default();
        }

        let seed_cap = ctx.replay_trail_seed.map_or(0, |s| s.capacity);
        let needed_instances = n_particles
            .max(ctx.sim.next_orig_id())
            .max(seed_cap)
            .clamp(1, MAX_TRAIL_PARTICLES);

        let mut result = TrailPrepareResult::default();
        if let Some(seed) = ctx.replay_trail_seed {
            result.seed_uploaded = self.prepare_replay_seed(&mut ctx, seed, needed_instances);
        } else {
            self.last_replay_seed_key = None;
            self.ensure_capacity_and_bindings(&mut ctx, needed_instances);
        }

        let capacity = self.gpu.as_ref().expect("trail_gpu allocated").capacity;
        let trail_len = ctx.visual.trail_length.clamp(2, TRAIL_RING_SLOTS);
        self.upload_uniforms_if_changed(ctx.queue, ctx.sim, n_particles, capacity, trail_len);

        self.active_instances = needed_instances.min(capacity);
        self.vertex_count = (trail_len - 1) * 2;

        if ctx.replay_trail_seed.is_none() {
            result.update_dispatched = self.dispatch_update_if_needed(
                ctx.encoder,
                ctx.pipelines,
                ctx.sim.step_count(),
                n_particles,
            );
        }
        self.dispatch_style_sync(ctx.encoder, ctx.pipelines, n_particles);
        result
    }

    pub(super) fn draw<'a>(
        &'a self,
        rpass: &mut wgpu::RenderPass<'a>,
        pipelines: &'a RenderPipelineBundle,
        show_trails: bool,
    ) {
        if show_trails && self.vertex_count > 0 && self.active_instances > 0 {
            if let Some(trail_gpu) = &self.gpu {
                rpass.set_pipeline(&pipelines.trail_render_pipeline);
                rpass.set_bind_group(0, &trail_gpu.bg_render, &[]);
                rpass.draw(0..self.vertex_count, 0..self.active_instances);
            }
        }
    }

    fn reset_inactive(&mut self) {
        self.gpu = None;
        self.sim_id = 0;
        self.sim_gen = 0;
        self.last_step = None;
        self.last_replay_seed_key = None;
        self.last_uniforms = None;
        self.active_instances = 0;
        self.vertex_count = 0;
    }

    fn prepare_replay_seed(
        &mut self,
        ctx: &mut TrailPrepareContext<'_>,
        seed: &TrailReplaySeed,
        needed_instances: u32,
    ) -> bool {
        let sim_id = ctx.sim.id();
        let sim_gen = ctx.sim.buffer_generation();
        let current_cap = self.gpu.as_ref().map_or(0, |r| r.capacity);

        if self.last_replay_seed_key == Some(seed.key) && current_cap >= needed_instances {
            self.sim_id = sim_id;
            self.sim_gen = sim_gen;
            self.rebind_update_if_needed(ctx, sim_id, sim_gen);
            return false;
        }

        if current_cap < needed_instances {
            let cap = needed_instances
                .next_power_of_two()
                .min(MAX_TRAIL_PARTICLES);
            self.gpu = Some(self.allocate_resources(ctx, cap));
        } else {
            self.rebind_update_if_needed(ctx, sim_id, sim_gen);
        }

        if let Some(res) = &self.gpu {
            let cap = res.capacity as usize;
            let meta_len = seed.meta.len().min(cap);
            if meta_len > 0 {
                let bytes = bytemuck::cast_slice(&seed.meta[..meta_len]);
                ctx.queue.write_buffer(&res.meta_buf, 0, bytes);
            }
            if meta_len < cap {
                let tail = vec![TrailMetaGpu::default(); cap - meta_len];
                let off = (meta_len as u64) * (std::mem::size_of::<TrailMetaGpu>() as u64);
                ctx.queue
                    .write_buffer(&res.meta_buf, off, bytemuck::cast_slice(&tail));
            }
            let pos_len = seed.positions.len().min(cap * (TRAIL_RING_SLOTS as usize));
            if pos_len > 0 {
                let bytes = bytemuck::cast_slice(&seed.positions[..pos_len]);
                ctx.queue.write_buffer(&res.positions_buf, 0, bytes);
            }
        }

        self.sim_id = sim_id;
        self.sim_gen = sim_gen;
        self.last_step = Some(ctx.sim.step_count());
        self.last_replay_seed_key = Some(seed.key);
        true
    }

    fn rebind_update_if_needed(
        &mut self,
        ctx: &TrailPrepareContext<'_>,
        sim_id: u64,
        sim_gen: u64,
    ) {
        let need_rebind = self
            .gpu
            .as_ref()
            .is_some_and(|r| r.bound_sim_id != sim_id || r.bound_sim_gen != sim_gen);
        if need_rebind {
            let bg = {
                let res = self.gpu.as_ref().expect("trail_gpu present");
                self.create_update_bind_group(
                    ctx.device,
                    &ctx.pipelines.bgl_trail_update,
                    ctx.sim,
                    &res.meta_buf,
                    &res.positions_buf,
                    &res.style_buf,
                )
            };
            if let Some(res) = &mut self.gpu {
                res.bg_update = bg;
                res.bound_sim_id = sim_id;
                res.bound_sim_gen = sim_gen;
            }
        }
    }

    fn ensure_capacity_and_bindings(
        &mut self,
        ctx: &mut TrailPrepareContext<'_>,
        needed_instances: u32,
    ) {
        let sim_id = ctx.sim.id();
        let sim_gen = ctx.sim.buffer_generation();
        let step = ctx.sim.step_count();
        let needs_reset = self.sim_id != sim_id
            || self.sim_gen != sim_gen
            || self.last_step.is_some_and(|prev| step < prev);

        let current_cap = self.gpu.as_ref().map_or(0, |r| r.capacity);
        if current_cap == 0 {
            let cap = needed_instances
                .next_power_of_two()
                .min(MAX_TRAIL_PARTICLES);
            self.gpu = Some(self.allocate_resources(ctx, cap));
            self.mark_reset(sim_id, sim_gen);
        } else if current_cap < needed_instances {
            let new_cap = needed_instances
                .next_power_of_two()
                .min(MAX_TRAIL_PARTICLES);
            let new_res = self.allocate_resources(ctx, new_cap);
            if !needs_reset {
                if let Some(old_res) = &self.gpu {
                    copy_trail_buffers(ctx.encoder, old_res, &new_res);
                }
            } else {
                self.mark_reset(sim_id, sim_gen);
            }
            self.gpu = Some(new_res);
        } else {
            if needs_reset {
                if let Some(res) = &self.gpu {
                    ctx.encoder.clear_buffer(&res.meta_buf, 0, None);
                }
                self.mark_reset(sim_id, sim_gen);
            }
            self.rebind_update_if_needed(ctx, sim_id, sim_gen);
        }
    }

    fn mark_reset(&mut self, sim_id: u64, sim_gen: u64) {
        self.sim_id = sim_id;
        self.sim_gen = sim_gen;
        self.last_step = None;
    }

    fn upload_uniforms_if_changed(
        &mut self,
        queue: &wgpu::Queue,
        sim: &GpuSimulation,
        n_particles: u32,
        capacity: u32,
        trail_len: u32,
    ) {
        let cfg = sim.config();
        let is_3d = cfg.simulation.three_dimensions;
        let box_arr = cfg.simulation.size.as_array(is_3d);
        let (use_jump_thresh, jump_thresh2) = if cfg.simulation.boundary == BoundaryMode::Periodic {
            let min_dim = if is_3d {
                box_arr[0].min(box_arr[1]).min(box_arr[2])
            } else {
                box_arr[0].min(box_arr[1])
            };
            (1u32, (min_dim * 0.4).powi(2))
        } else {
            (0u32, 0.0)
        };

        let trail_u = TrailUniformsGpu {
            counts: [n_particles, capacity, trail_len, use_jump_thresh],
            params: [jump_thresh2, 0.0, 0.0, 0.0],
        };
        if self.last_uniforms != Some(trail_u) {
            queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&trail_u));
            self.last_uniforms = Some(trail_u);
        }
    }

    fn dispatch_update_if_needed(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        pipelines: &RenderPipelineBundle,
        step: u64,
        n_particles: u32,
    ) -> bool {
        if self.last_step == Some(step) {
            return false;
        }
        if let Some(res) = &self.gpu {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("trail_update_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&pipelines.trail_update_pipeline);
            cpass.set_bind_group(0, &res.bg_update, &[]);
            cpass.dispatch_workgroups(n_particles.div_ceil(64), 1, 1);
        }
        self.last_step = Some(step);
        true
    }

    fn dispatch_style_sync(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipelines: &RenderPipelineBundle,
        n_particles: u32,
    ) {
        if let Some(res) = &self.gpu {
            encoder.clear_buffer(&res.style_buf, 0, None);
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("trail_style_sync_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&pipelines.trail_style_pipeline);
            cpass.set_bind_group(0, &res.bg_update, &[]);
            cpass.dispatch_workgroups(n_particles.div_ceil(64), 1, 1);
        }
    }

    fn allocate_resources(
        &self,
        ctx: &TrailPrepareContext<'_>,
        capacity: u32,
    ) -> GpuTrailResources {
        let meta_size = (capacity as u64) * (std::mem::size_of::<TrailMetaGpu>() as u64);
        let pos_size = (capacity as u64)
            * (TRAIL_RING_SLOTS as u64)
            * (std::mem::size_of::<[f32; 4]>() as u64);
        let style_size = (capacity as u64) * (std::mem::size_of::<[f32; 4]>() as u64);
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let meta_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trail_meta_buffer"),
            size: meta_size,
            usage,
            mapped_at_creation: false,
        });
        let positions_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trail_positions_ring_buffer"),
            size: pos_size,
            usage,
            mapped_at_creation: false,
        });
        let style_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trail_style_buffer"),
            size: style_size,
            usage,
            mapped_at_creation: false,
        });
        let bg_update = self.create_update_bind_group(
            ctx.device,
            &ctx.pipelines.bgl_trail_update,
            ctx.sim,
            &meta_buf,
            &positions_buf,
            &style_buf,
        );
        let bg_render = self.create_render_bind_group(
            ctx.device,
            &ctx.pipelines.bgl_trail_render,
            ctx.camera_buf,
            &meta_buf,
            &positions_buf,
            &style_buf,
        );
        GpuTrailResources {
            capacity,
            meta_buf,
            positions_buf,
            style_buf,
            bg_update,
            bg_render,
            bound_sim_id: ctx.sim.id(),
            bound_sim_gen: ctx.sim.buffer_generation(),
        }
    }

    fn create_update_bind_group(
        &self,
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        sim: &GpuSimulation,
        meta_buf: &wgpu::Buffer,
        positions_buf: &wgpu::Buffer,
        style_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        TRAIL_UPDATE_STAGE.create_bind_group(
            device,
            bgl,
            &[
                self.uniform_buf.as_entire_binding(),
                sim.buffers.particles_a.as_entire_binding(),
                meta_buf.as_entire_binding(),
                positions_buf.as_entire_binding(),
                sim.buffers.visual_uniforms.as_entire_binding(),
                sim.buffers.particle_colors.as_entire_binding(),
                style_buf.as_entire_binding(),
            ],
        )
    }

    fn create_render_bind_group(
        &self,
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        camera_buf: &wgpu::Buffer,
        meta_buf: &wgpu::Buffer,
        positions_buf: &wgpu::Buffer,
        style_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        TRAILS_RENDER_STAGE.create_bind_group(
            device,
            bgl,
            &[
                camera_buf.as_entire_binding(),
                self.uniform_buf.as_entire_binding(),
                meta_buf.as_entire_binding(),
                positions_buf.as_entire_binding(),
                style_buf.as_entire_binding(),
            ],
        )
    }
}

fn copy_trail_buffers(
    encoder: &mut wgpu::CommandEncoder,
    old_res: &GpuTrailResources,
    new_res: &GpuTrailResources,
) {
    let old_meta_bytes = (old_res.capacity as u64) * (std::mem::size_of::<TrailMetaGpu>() as u64);
    let old_pos_bytes = (old_res.capacity as u64)
        * (TRAIL_RING_SLOTS as u64)
        * (std::mem::size_of::<[f32; 4]>() as u64);
    encoder.copy_buffer_to_buffer(&old_res.meta_buf, 0, &new_res.meta_buf, 0, old_meta_bytes);
    encoder.copy_buffer_to_buffer(
        &old_res.positions_buf,
        0,
        &new_res.positions_buf,
        0,
        old_pos_bytes,
    );
}
