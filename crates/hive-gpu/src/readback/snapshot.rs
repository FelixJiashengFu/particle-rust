use hive_core::{AuxParticleGpu, BoxSize, GpuStatsOut, ParticleGpu};

use crate::readback::ring::AsyncReadbackRing;
use crate::readback::{RawSnapshotReadback, StatsAndSteps, StepCounts};

/// Parameters for queuing an asynchronous full-snapshot readback.
#[derive(Clone, Copy)]
pub(crate) struct SnapshotReadbackRequest<'a> {
    pub particles_src: &'a wgpu::Buffer,
    pub aux_src: &'a wgpu::Buffer,
    pub stats_src: &'a wgpu::Buffer,
    pub counter_src: &'a wgpu::Buffer,
    pub steps_submitted: u32,
    pub particle_cap: usize,
    pub particle_count: u32,
    pub generation: u64,
    pub step: u64,
    pub sim_time: f64,
    pub box_size: BoxSize,
}

/// Double-buffered reusable `MAP_READ | COPY_DST` staging ring for full snapshot readbacks.
pub(crate) struct SnapshotReadbackRing {
    particle_cap: usize,
    ring: AsyncReadbackRing<3, (usize, BoxSize, u32)>,
    pending_empty: Option<RawSnapshotReadback>,
}

impl SnapshotReadbackRing {
    pub fn new() -> Self {
        Self {
            particle_cap: 0,
            ring: AsyncReadbackRing::new(),
            pending_empty: None,
        }
    }

    /// Safely drops all staging buffers and discards any pending empty snapshot.
    pub fn clear(&mut self) {
        self.ring.clear();
        self.particle_cap = 0;
        self.pending_empty = None;
    }

    /// Returns true if any slot currently has an in-flight `map_async` or pending empty result.
    pub fn has_inflight(&self) -> bool {
        self.pending_empty.is_some() || self.ring.has_inflight()
    }

    /// Returns the currently allocated staging capacity (for testing).
    pub fn allocated_cap(&self) -> usize {
        self.particle_cap
    }

    /// Returns the number of allocated staging slots (for testing).
    pub fn slot_count(&self) -> usize {
        self.ring.slot_count()
    }

    fn ensure_allocated(&mut self, device: &wgpu::Device, particle_cap: usize, generation: u64) {
        let cap = particle_cap.max(64);
        let p_bytes = (cap * std::mem::size_of::<ParticleGpu>()) as u64;
        let a_bytes = (cap * std::mem::size_of::<AuxParticleGpu>()) as u64;
        let s_bytes = StatsAndSteps::BYTES;
        let usage = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;

        let reallocated = self
            .ring
            .ensure_allocated(generation, self.particle_cap != cap, |idx| {
                let particles_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("snapshot_ring_particles_{idx}")),
                    size: p_bytes,
                    usage,
                    mapped_at_creation: false,
                });
                let aux_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("snapshot_ring_aux_{idx}")),
                    size: a_bytes,
                    usage,
                    mapped_at_creation: false,
                });
                let stats_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("snapshot_ring_stats_{idx}")),
                    size: s_bytes,
                    usage,
                    mapped_at_creation: false,
                });
                [particles_buf, aux_buf, stats_buf]
            });

        if reallocated {
            self.particle_cap = cap;
            self.pending_empty = None;
        }
    }

    /// Queues a non-blocking copy + `map_async` into an idle ring slot.
    /// Returns `false` if all slots are busy.
    pub fn request(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        req: SnapshotReadbackRequest<'_>,
    ) -> bool {
        if req.particle_count == 0 {
            self.pending_empty = Some(RawSnapshotReadback {
                buffer_generation: req.generation,
                step: req.step,
                sim_time: req.sim_time,
                box_size: req.box_size,
                stats: GpuStatsOut::default(),
                particles: Vec::new(),
                aux: Vec::new(),
            });
            return true;
        }

        self.ensure_allocated(device, req.particle_cap, req.generation);

        let count = req.particle_count as usize;
        let p_bytes = (count * std::mem::size_of::<ParticleGpu>()) as u64;
        let a_bytes = (count * std::mem::size_of::<AuxParticleGpu>()) as u64;
        let s_bytes = StatsAndSteps::BYTES;

        self.ring.submit_into_idle_slot(
            req.generation,
            req.step,
            req.sim_time,
            (count, req.box_size, req.steps_submitted),
            [p_bytes, a_bytes, s_bytes],
            |buffers| {
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("async_snapshot_copy"),
                });
                encoder.copy_buffer_to_buffer(req.particles_src, 0, &buffers[0], 0, p_bytes);
                encoder.copy_buffer_to_buffer(req.aux_src, 0, &buffers[1], 0, a_bytes);
                StatsAndSteps::encode_copy(
                    &mut encoder,
                    req.stats_src,
                    req.counter_src,
                    &buffers[2],
                );
                queue.submit(Some(encoder.finish()));
            },
        )
    }

    /// Advances pending mappings non-blockingly (`PollType::Poll`) and returns the latest
    /// completed snapshot matching `current_generation`, if any, with the steps behind it.
    pub fn poll(
        &mut self,
        device: &wgpu::Device,
        current_generation: u64,
    ) -> Option<(RawSnapshotReadback, StepCounts)> {
        if let Some(empty) = self.pending_empty.take() {
            if empty.buffer_generation == current_generation {
                let none = StepCounts {
                    done: 0,
                    submitted: 0,
                };
                return Some((empty, none));
            }
        }

        self.ring.poll(
            device,
            current_generation,
            "snapshot",
            |generation, step, sim_time, &(count, box_size, submitted), buffers| {
                let p_bytes = (count * std::mem::size_of::<ParticleGpu>()) as u64;
                let a_bytes = (count * std::mem::size_of::<AuxParticleGpu>()) as u64;
                let p_view = buffers[0].slice(0..p_bytes).get_mapped_range().ok()?;
                let a_view = buffers[1].slice(0..a_bytes).get_mapped_range().ok()?;
                let s_view = buffers[2]
                    .slice(0..StatsAndSteps::BYTES)
                    .get_mapped_range()
                    .ok()?;
                let particles = bytemuck::cast_slice::<u8, ParticleGpu>(&p_view).to_vec();
                let aux = bytemuck::cast_slice::<u8, AuxParticleGpu>(&a_view).to_vec();
                let StatsAndSteps { stats, steps_done } =
                    StatsAndSteps::from_staging(&s_view, "snapshot").ok()?;
                let snapshot = RawSnapshotReadback {
                    buffer_generation: generation,
                    step,
                    sim_time,
                    box_size,
                    stats,
                    particles,
                    aux,
                };
                let steps = StepCounts {
                    done: steps_done,
                    submitted,
                };
                Some((snapshot, steps))
            },
        )
    }
}
