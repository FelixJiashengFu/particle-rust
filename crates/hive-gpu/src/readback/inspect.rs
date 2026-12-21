use crate::readback::ring::AsyncReadbackRing;
use crate::readback::{InspectedParticle, PickParamsGpu, PickedParticleGpu};

/// Parameters for queuing an asynchronous targeted single-particle readback.
#[derive(Clone, Copy)]
pub(crate) struct InspectReadbackRequest<'a> {
    pub reset_pipeline: &'a wgpu::ComputePipeline,
    pub find_pipeline: &'a wgpu::ComputePipeline,
    pub bg_pick: &'a wgpu::BindGroup,
    pub pick_params_buf: &'a wgpu::Buffer,
    pub picked_out_buf: &'a wgpu::Buffer,
    pub orig_id: u32,
    pub particle_count: u32,
    pub generation: u64,
    pub step: u64,
    pub sim_time: f64,
}

/// Double-buffered 96-byte staging ring for targeted single-particle readbacks.
pub(crate) struct InspectReadbackRing {
    ring: AsyncReadbackRing<1, ()>,
}

impl InspectReadbackRing {
    pub fn new() -> Self {
        Self {
            ring: AsyncReadbackRing::new(),
        }
    }

    pub fn clear(&mut self) {
        self.ring.clear();
    }

    pub fn has_inflight(&self) -> bool {
        self.ring.has_inflight()
    }

    fn ensure_allocated(&mut self, device: &wgpu::Device, generation: u64) {
        let bytes = std::mem::size_of::<PickedParticleGpu>() as u64;
        let usage = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        self.ring.ensure_allocated(generation, false, |idx| {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("inspect_ring_slot_{idx}")),
                size: bytes,
                usage,
                mapped_at_creation: false,
            });
            [buf]
        });
    }

    /// Dispatches `reset_picked` + `find_particle` and copies the 96-byte result into an idle slot.
    pub fn request(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        req: InspectReadbackRequest<'_>,
    ) -> bool {
        if req.particle_count == 0 {
            return false;
        }
        self.ensure_allocated(device, req.generation);

        let bytes = std::mem::size_of::<PickedParticleGpu>() as u64;
        let part_wg = req.particle_count.div_ceil(64).max(1);

        self.ring.submit_into_idle_slot(
            req.generation,
            req.step,
            req.sim_time,
            (),
            [bytes],
            |buffers| {
                let params = PickParamsGpu {
                    target_orig_id: req.orig_id,
                    particle_count: req.particle_count,
                    _pad0: 0,
                    _pad1: 0,
                };
                queue.write_buffer(req.pick_params_buf, 0, bytemuck::bytes_of(&params));

                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("async_inspect_particle"),
                });
                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("pick_particle_pass"),
                        timestamp_writes: None,
                    });
                    cpass.set_bind_group(0, req.bg_pick, &[]);
                    cpass.set_pipeline(req.reset_pipeline);
                    cpass.dispatch_workgroups(1, 1, 1);
                    cpass.set_pipeline(req.find_pipeline);
                    cpass.dispatch_workgroups(part_wg, 1, 1);
                }
                encoder.copy_buffer_to_buffer(req.picked_out_buf, 0, &buffers[0], 0, bytes);
                queue.submit(Some(encoder.finish()));
            },
        )
    }

    /// Polls pending single-particle mappings non-blockingly (`PollType::Poll`).
    pub fn poll(
        &mut self,
        device: &wgpu::Device,
        current_generation: u64,
    ) -> Option<InspectedParticle> {
        let bytes = std::mem::size_of::<PickedParticleGpu>() as u64;
        self.ring.poll(
            device,
            current_generation,
            "single-particle",
            |generation, step, sim_time, (), buffers| {
                let view = buffers[0].slice(0..bytes).get_mapped_range().ok()?;
                let rec = *bytemuck::from_bytes::<PickedParticleGpu>(&view);
                (rec.meta[0] != 0).then_some(InspectedParticle {
                    buffer_generation: generation,
                    step,
                    sim_time,
                    orig_id: rec.meta[1],
                    particle: rec.particle,
                    aux: rec.aux,
                })
            },
        )
    }
}
