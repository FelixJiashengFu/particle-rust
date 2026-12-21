use bytemuck::Pod;
use hive_core::{AuxParticleGpu, GpuStatsOut, ParticleGpu};

/// Synchronously maps `buffer` for reading, passes the mapped bytes to `f`, and always unmaps
/// the buffer once mapped before returning. Mapping failures (device lost, a buffer without
/// `MAP_READ`) come back as errors carrying `label` instead of panicking.
pub(crate) fn map_buffer_read_sync<T>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    label: &str,
    f: impl FnOnce(&[u8]) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    map_staging_batch(device, [(buffer, buffer.size(), label)], |[view]| f(&view))
}

/// Parameters for a synchronous batched snapshot (+ optional stats) readback.
#[derive(Clone, Copy)]
pub(crate) struct SyncSnapshotReadbackRequest<'a> {
    pub particles_src: &'a wgpu::Buffer,
    pub aux_src: &'a wgpu::Buffer,
    pub stats_src: &'a wgpu::Buffer,
    pub with_stats: bool,
    pub particle_cap: usize,
    pub particle_count: u32,
    pub generation: u64,
}

/// Maps `N` staging buffers with a single blocking device poll, passes their mapped views to
/// `decode`, and unmaps every buffer that succeeded even when another buffer fails to map.
pub(super) fn map_staging_batch<const N: usize, T>(
    device: &wgpu::Device,
    targets: [(&wgpu::Buffer, u64, &str); N],
    decode: impl FnOnce([wgpu::BufferView; N]) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    use anyhow::Context;

    let pending = targets.map(|(buf, bytes, label)| {
        let slice = buf.slice(0..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        (buf, slice, label, rx)
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());

    let mut mapped = [false; N];
    let mut first_err: Option<anyhow::Error> = None;
    for (idx, (_, _, label, rx)) in pending.iter().enumerate() {
        let res = rx
            .recv()
            .with_context(|| format!("GPU readback `{label}` channel closed"))
            .and_then(|r| {
                r.with_context(|| format!("Failed to map GPU readback buffer `{label}`"))
            });
        match res {
            Ok(()) => mapped[idx] = true,
            Err(err) if first_err.is_none() => first_err = Some(err),
            Err(_) => {}
        }
    }

    let result = match first_err {
        Some(err) => Err(err),
        None => (|| -> anyhow::Result<T> {
            let mut views = Vec::with_capacity(N);
            for (_, slice, label, _) in &pending {
                views.push(
                    slice
                        .get_mapped_range()
                        .with_context(|| format!("Failed to get mapped range for `{label}`"))?,
                );
            }
            let views: [wgpu::BufferView; N] = views
                .try_into()
                .unwrap_or_else(|_| unreachable!("views length matches N"));
            decode(views)
        })(),
    };

    for ((buf, _, _, _), was_mapped) in pending.iter().zip(mapped) {
        if was_mapped {
            buf.unmap();
        }
    }

    result
}

fn decode_pod_vec<T: Pod>(view: &[u8], label: &str) -> anyhow::Result<Vec<T>> {
    bytemuck::try_cast_slice::<u8, T>(view)
        .map(<[T]>::to_vec)
        .map_err(|err| anyhow::anyhow!("GPU readback `{label}` cast failed: {err}"))
}

struct SyncSnapshotStagingBuffers {
    particles_buf: wgpu::Buffer,
    aux_buf: wgpu::Buffer,
    stats_buf: wgpu::Buffer,
}

/// Reusable `MAP_READ | COPY_DST` staging buffers for synchronous batched snapshot + stats
/// readbacks (`particles_a`, `aux_a`, and `stats_out` copied in one command submission and
/// awaited with a single blocking device poll).
pub(crate) struct SyncSnapshotStaging {
    particle_cap: usize,
    generation: u64,
    allocations: u64,
    buffers: Option<SyncSnapshotStagingBuffers>,
}

impl SyncSnapshotStaging {
    pub fn new() -> Self {
        Self {
            particle_cap: 0,
            generation: 0,
            allocations: 0,
            buffers: None,
        }
    }

    /// Drops staging buffers and resets capacity/generation while preserving the allocation
    /// counter for diagnostics and tests.
    pub fn clear(&mut self) {
        self.buffers = None;
        self.particle_cap = 0;
        self.generation = 0;
    }

    /// Returns `(allocated_particle_cap, allocation_count)` for diagnostics/tests.
    pub fn metrics(&self) -> (usize, u64) {
        (self.particle_cap, self.allocations)
    }

    fn ensure_allocated(
        &mut self,
        device: &wgpu::Device,
        particle_cap: usize,
        generation: u64,
    ) -> &SyncSnapshotStagingBuffers {
        let cap = particle_cap.max(64);
        if self.particle_cap != cap || self.generation != generation {
            self.clear();
        }
        let particle_cap_slot = &mut self.particle_cap;
        let generation_slot = &mut self.generation;
        let allocations = &mut self.allocations;
        self.buffers.get_or_insert_with(|| {
            let p_bytes = (cap * std::mem::size_of::<ParticleGpu>()) as u64;
            let a_bytes = (cap * std::mem::size_of::<AuxParticleGpu>()) as u64;
            let s_bytes = std::mem::size_of::<GpuStatsOut>() as u64;
            let usage = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;

            let mk = |label, size| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let particles_buf = mk("sync_snapshot_particles", p_bytes);
            let aux_buf = mk("sync_snapshot_aux", a_bytes);
            let stats_buf = mk("sync_snapshot_stats", s_bytes);

            *particle_cap_slot = cap;
            *generation_slot = generation;
            *allocations = allocations.saturating_add(1);
            SyncSnapshotStagingBuffers {
                particles_buf,
                aux_buf,
                stats_buf,
            }
        })
    }

    /// Copies `particles_src`, `aux_src`, and `stats_src` into reusable staging buffers in one
    /// command submission and waits once via `PollType::wait_indefinitely()`.
    pub fn readback_sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        req: SyncSnapshotReadbackRequest<'_>,
    ) -> anyhow::Result<(Vec<ParticleGpu>, Vec<AuxParticleGpu>, Option<GpuStatsOut>)> {
        use anyhow::Context;

        let count = req.particle_count as usize;
        if count == 0 {
            return Ok((
                Vec::new(),
                Vec::new(),
                req.with_stats.then(GpuStatsOut::default),
            ));
        }

        let staging = self.ensure_allocated(device, req.particle_cap, req.generation);
        let p_bytes = (count * std::mem::size_of::<ParticleGpu>()) as u64;
        let a_bytes = (count * std::mem::size_of::<AuxParticleGpu>()) as u64;
        let s_bytes = std::mem::size_of::<GpuStatsOut>() as u64;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sync_snapshot_with_stats_copy"),
        });
        encoder.copy_buffer_to_buffer(req.particles_src, 0, &staging.particles_buf, 0, p_bytes);
        encoder.copy_buffer_to_buffer(req.aux_src, 0, &staging.aux_buf, 0, a_bytes);
        encoder.copy_buffer_to_buffer(req.stats_src, 0, &staging.stats_buf, 0, s_bytes);
        queue.submit(Some(encoder.finish()));

        map_staging_batch(
            device,
            [
                (&staging.particles_buf, p_bytes, "sync_snapshot_particles"),
                (&staging.aux_buf, a_bytes, "sync_snapshot_aux"),
                (&staging.stats_buf, s_bytes, "sync_snapshot_stats"),
            ],
            |[p_view, a_view, s_view]| {
                let particles = decode_pod_vec::<ParticleGpu>(&p_view, "sync_snapshot_particles")?;
                let aux = decode_pod_vec::<AuxParticleGpu>(&a_view, "sync_snapshot_aux")?;
                let s_slice = s_view.get(..s_bytes as usize).with_context(|| {
                    format!(
                        "GPU stats readback truncated: got {} bytes, expected {s_bytes}",
                        s_view.len()
                    )
                })?;
                Ok((
                    particles,
                    aux,
                    req.with_stats
                        .then(|| *bytemuck::from_bytes::<GpuStatsOut>(s_slice)),
                ))
            },
        )
        .inspect_err(|err| log::error!("GPU batched readback failed: {err:#}"))
    }
}
