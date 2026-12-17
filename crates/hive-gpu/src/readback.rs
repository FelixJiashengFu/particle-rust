//! Non-blocking double-buffered GPU staging rings for snapshot and single-particle readbacks.
pub use crate::frame_readback::{CompletedFrame, FrameReadbackRing};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use hive_core::{AuxParticleGpu, GpuStatsOut, ParticleGpu, ParticleSnapshot, SimulationConfig};

/// Synchronously maps `buffer` for reading, passes the mapped bytes to `f`, and always unmaps
/// the buffer once mapped before returning. Mapping failures (device lost, a buffer without
/// `MAP_READ`) come back as errors carrying `label` instead of panicking.
pub(crate) fn map_buffer_read_sync<T>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    label: &str,
    f: impl FnOnce(&[u8]) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    use anyhow::Context;
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .with_context(|| format!("GPU readback `{label}` channel closed"))?
        .with_context(|| format!("Failed to map GPU readback buffer `{label}`"))?;

    let result = match slice
        .get_mapped_range()
        .with_context(|| format!("Failed to get mapped range for GPU readback `{label}`"))
    {
        Ok(mapped) => f(&mapped),
        Err(err) => Err(err),
    };
    buffer.unmap();
    result
}

/// Number of reusable staging slots in each asynchronous readback ring.
pub const READBACK_RING_SLOTS: usize = 2;

const MAP_PENDING: u8 = 0;
const MAP_READY: u8 = 1;
const MAP_FAILED: u8 = 2;

/// 16-byte uniform parameters for `pick_particle.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct PickParamsGpu {
    pub target_orig_id: u32,
    pub particle_count: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// 96-byte output record written by `pick_particle.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct PickedParticleGpu {
    pub particle: ParticleGpu,
    pub aux: AuxParticleGpu,
    /// `[found (0/1), orig_id, sorted_idx, 0]`
    pub meta: [u32; 4],
}

/// Raw unsorted GPU buffers returned by a non-blocking snapshot readback.
#[derive(Debug, Clone)]
pub struct RawSnapshotReadback {
    pub buffer_generation: u64,
    pub step: u64,
    pub sim_time: f64,
    pub stats: GpuStatsOut,
    pub particles: Vec<ParticleGpu>,
    pub aux: Vec<AuxParticleGpu>,
}

/// Single particle record returned by the targeted GPU inspection readback.
#[derive(Debug, Clone, Copy)]
pub struct InspectedParticle {
    pub buffer_generation: u64,
    pub step: u64,
    pub sim_time: f64,
    pub orig_id: u32,
    pub particle: ParticleGpu,
    pub aux: AuxParticleGpu,
}

/// Converts raw unsorted GPU particle and aux arrays into a canonical `ParticleSnapshot`
/// sorted by `orig_id`, matching `GpuSimulation::readback_snapshot()` identically.
pub fn build_particle_snapshot(
    raw_p: Vec<ParticleGpu>,
    raw_a: Vec<AuxParticleGpu>,
    cfg: &SimulationConfig,
    step: u64,
    sim_time: f64,
) -> ParticleSnapshot {
    let is_3d = cfg.simulation.three_dimensions;
    let box_size = cfg.simulation.size.as_array(is_3d);
    let n = raw_p.len().min(raw_a.len());

    let mut pairs: Vec<(ParticleGpu, AuxParticleGpu)> = raw_p.into_iter().zip(raw_a).collect();
    pairs.sort_by_key(|(p, _)| p.meta[1]);

    let mut positions = Vec::with_capacity(n);
    let mut velocities = Vec::with_capacity(n);
    let mut forces = Vec::with_capacity(n);
    let mut potential_energies = Vec::with_capacity(n);
    let mut unwrapped_positions = Vec::with_capacity(n);
    let mut types = Vec::with_capacity(n);
    let mut orig_ids = Vec::with_capacity(n);
    let mut local_counts = Vec::with_capacity(n);
    let mut cluster_ids = Vec::with_capacity(n);
    let mut any_cluster = false;

    for (p, a) in pairs {
        positions.push([p.pos_radius[0], p.pos_radius[1], p.pos_radius[2]]);
        velocities.push([p.vel_inv_mass[0], p.vel_inv_mass[1], p.vel_inv_mass[2]]);
        forces.push([p.force_pot[0], p.force_pot[1], p.force_pot[2]]);
        potential_energies.push(p.force_pot[3]);
        unwrapped_positions.push([
            a.unwrapped_local[0],
            a.unwrapped_local[1],
            a.unwrapped_local[2],
        ]);
        types.push(p.meta[0]);
        orig_ids.push(p.meta[1]);
        local_counts.push(a.unwrapped_local[3]);
        if p.meta[2] != u32::MAX {
            any_cluster = true;
        }
        cluster_ids.push(p.meta[2]);
    }

    ParticleSnapshot {
        positions,
        velocities,
        forces,
        potential_energies,
        unwrapped_positions,
        types,
        orig_ids,
        local_counts,
        cluster_ids: if any_cluster { Some(cluster_ids) } else { None },
        step,
        sim_time,
        box_size,
        is_3d,
        boundary: cfg.simulation.boundary,
        species_names: cfg.species_names().into(),
        species_masses: cfg.particles.iter().map(|s| s.def.mass).collect(),
        species_radii: cfg.particles.iter().map(|s| s.def.radius).collect(),
    }
}

enum RingSlotState<const N: usize, M> {
    Idle,
    Mapping {
        generation: u64,
        step: u64,
        sim_time: f64,
        meta: M,
        states: [Arc<AtomicU8>; N],
    },
}

struct RingSlot<const N: usize, M> {
    buffers: [wgpu::Buffer; N],
    state: RingSlotState<N, M>,
}

/// Shared non-blocking double-buffered `MAP_READ` staging ring state machine.
struct AsyncReadbackRing<const N: usize, M> {
    generation: u64,
    next_slot: usize,
    slots: Vec<RingSlot<N, M>>,
}

impl<const N: usize, M> AsyncReadbackRing<N, M> {
    fn new() -> Self {
        Self {
            generation: 0,
            next_slot: 0,
            slots: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.slots.clear();
        self.generation = 0;
        self.next_slot = 0;
    }

    fn has_inflight(&self) -> bool {
        self.slots
            .iter()
            .any(|s| matches!(s.state, RingSlotState::Mapping { .. }))
    }

    fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Ensures `READBACK_RING_SLOTS` staging slots are allocated for `generation`.
    /// Returns `true` if the ring was reallocated.
    fn ensure_allocated(
        &mut self,
        generation: u64,
        force_reallocate: bool,
        mut create_buffers: impl FnMut(usize) -> [wgpu::Buffer; N],
    ) -> bool {
        if !force_reallocate
            && self.slots.len() == READBACK_RING_SLOTS
            && self.generation == generation
        {
            return false;
        }
        self.clear();
        for idx in 0..READBACK_RING_SLOTS {
            self.slots.push(RingSlot {
                buffers: create_buffers(idx),
                state: RingSlotState::Idle,
            });
        }
        self.generation = generation;
        self.next_slot = 0;
        true
    }

    /// Selects an idle slot round-robin, runs `encode_and_submit` against its staging buffers,
    /// and initiates `map_async` for each buffer with `map_sizes`. Returns `false` if all slots
    /// are busy.
    fn submit_into_idle_slot(
        &mut self,
        generation: u64,
        step: u64,
        sim_time: f64,
        meta: M,
        map_sizes: [u64; N],
        encode_and_submit: impl FnOnce(&[wgpu::Buffer; N]),
    ) -> bool {
        let slot_idx = (0..self.slots.len())
            .map(|offset| (self.next_slot + offset) % self.slots.len())
            .find(|&idx| matches!(self.slots[idx].state, RingSlotState::Idle));

        let Some(slot_idx) = slot_idx else {
            return false;
        };
        self.next_slot = (slot_idx + 1) % self.slots.len();

        let slot = &mut self.slots[slot_idx];
        encode_and_submit(&slot.buffers);

        let states = std::array::from_fn(|i| {
            let state = Arc::new(AtomicU8::new(MAP_PENDING));
            let flag = Arc::clone(&state);
            slot.buffers[i]
                .slice(0..map_sizes[i])
                .map_async(wgpu::MapMode::Read, move |res| {
                    flag.store(
                        if res.is_ok() { MAP_READY } else { MAP_FAILED },
                        Ordering::Release,
                    );
                });
            state
        });

        slot.state = RingSlotState::Mapping {
            generation,
            step,
            sim_time,
            meta,
            states,
        };
        true
    }

    /// Advances pending mappings non-blockingly (`PollType::Poll`) and returns the newest
    /// completed item matching `current_generation`, if any.
    fn poll<T>(
        &mut self,
        device: &wgpu::Device,
        current_generation: u64,
        label: &str,
        mut decode: impl FnMut(u64, u64, f64, &M, &[wgpu::Buffer; N]) -> Option<T>,
    ) -> Option<T> {
        if !self.has_inflight() {
            return None;
        }
        let _ = device.poll(wgpu::PollType::Poll);

        let mut latest: Option<(u64, T)> = None;

        for slot in &mut self.slots {
            let statuses = match &slot.state {
                RingSlotState::Idle => continue,
                RingSlotState::Mapping { states, .. } => {
                    let statuses: [u8; N] =
                        std::array::from_fn(|i| states[i].load(Ordering::Acquire));
                    if statuses.contains(&MAP_PENDING) {
                        continue;
                    }
                    statuses
                }
            };

            let RingSlotState::Mapping {
                generation,
                step,
                sim_time,
                meta,
                ..
            } = std::mem::replace(&mut slot.state, RingSlotState::Idle)
            else {
                unreachable!("checked Mapping state above");
            };

            if statuses.iter().all(|&st| st == MAP_READY) {
                if generation == current_generation {
                    if let Some(item) = decode(generation, step, sim_time, &meta, &slot.buffers) {
                        let replace = latest
                            .as_ref()
                            .is_none_or(|(prev_step, _)| step >= *prev_step);
                        if replace {
                            latest = Some((step, item));
                        }
                    }
                }
                for buf in &slot.buffers {
                    buf.unmap();
                }
            } else {
                log::warn!(
                    "Async {label} readback mapping failed (statuses={statuses:?}); recycling slot"
                );
                for (buf, &st) in slot.buffers.iter().zip(&statuses) {
                    if st == MAP_READY {
                        buf.unmap();
                    }
                }
            }
        }

        latest.map(|(_, item)| item)
    }
}

/// Parameters for queuing an asynchronous full-snapshot readback.
#[derive(Clone, Copy)]
pub(crate) struct SnapshotReadbackRequest<'a> {
    pub particles_src: &'a wgpu::Buffer,
    pub aux_src: &'a wgpu::Buffer,
    pub stats_src: &'a wgpu::Buffer,
    pub particle_cap: usize,
    pub particle_count: u32,
    pub generation: u64,
    pub step: u64,
    pub sim_time: f64,
}

/// Double-buffered reusable `MAP_READ | COPY_DST` staging ring for full snapshot readbacks.
pub(crate) struct SnapshotReadbackRing {
    particle_cap: usize,
    ring: AsyncReadbackRing<3, usize>,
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
        let s_bytes = std::mem::size_of::<GpuStatsOut>() as u64;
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
        let s_bytes = std::mem::size_of::<GpuStatsOut>() as u64;

        self.ring.submit_into_idle_slot(
            req.generation,
            req.step,
            req.sim_time,
            count,
            [p_bytes, a_bytes, s_bytes],
            |buffers| {
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("async_snapshot_copy"),
                });
                encoder.copy_buffer_to_buffer(req.particles_src, 0, &buffers[0], 0, p_bytes);
                encoder.copy_buffer_to_buffer(req.aux_src, 0, &buffers[1], 0, a_bytes);
                encoder.copy_buffer_to_buffer(req.stats_src, 0, &buffers[2], 0, s_bytes);
                queue.submit(Some(encoder.finish()));
            },
        )
    }

    /// Advances pending mappings non-blockingly (`PollType::Poll`) and returns the latest
    /// completed snapshot matching `current_generation`, if any.
    pub fn poll(
        &mut self,
        device: &wgpu::Device,
        current_generation: u64,
    ) -> Option<RawSnapshotReadback> {
        if let Some(empty) = self.pending_empty.take() {
            if empty.buffer_generation == current_generation {
                return Some(empty);
            }
        }

        let s_bytes = std::mem::size_of::<GpuStatsOut>() as u64;
        self.ring.poll(
            device,
            current_generation,
            "snapshot",
            |generation, step, sim_time, &count, buffers| {
                let p_bytes = (count * std::mem::size_of::<ParticleGpu>()) as u64;
                let a_bytes = (count * std::mem::size_of::<AuxParticleGpu>()) as u64;
                let p_view = buffers[0].slice(0..p_bytes).get_mapped_range().ok()?;
                let a_view = buffers[1].slice(0..a_bytes).get_mapped_range().ok()?;
                let s_view = buffers[2].slice(0..s_bytes).get_mapped_range().ok()?;
                let particles = bytemuck::cast_slice::<u8, ParticleGpu>(&p_view).to_vec();
                let aux = bytemuck::cast_slice::<u8, AuxParticleGpu>(&a_view).to_vec();
                let stats = *bytemuck::from_bytes::<GpuStatsOut>(&s_view);
                Some(RawSnapshotReadback {
                    buffer_generation: generation,
                    step,
                    sim_time,
                    stats,
                    particles,
                    aux,
                })
            },
        )
    }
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

            let particles_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sync_snapshot_particles"),
                size: p_bytes,
                usage,
                mapped_at_creation: false,
            });
            let aux_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sync_snapshot_aux"),
                size: a_bytes,
                usage,
                mapped_at_creation: false,
            });
            let stats_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sync_snapshot_stats"),
                size: s_bytes,
                usage,
                mapped_at_creation: false,
            });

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
    #[allow(clippy::too_many_arguments)]
    #[expect(
        clippy::too_many_lines,
        reason = "legacy function predating workspace too_many_lines gate"
    )]
    pub fn readback_sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        particles_src: &wgpu::Buffer,
        aux_src: &wgpu::Buffer,
        stats_src: &wgpu::Buffer,
        particle_cap: usize,
        particle_count: u32,
        generation: u64,
    ) -> anyhow::Result<(Vec<ParticleGpu>, Vec<AuxParticleGpu>, GpuStatsOut)> {
        use anyhow::Context;

        let count = particle_count as usize;
        if count == 0 {
            return Ok((Vec::new(), Vec::new(), GpuStatsOut::default()));
        }

        let staging = self.ensure_allocated(device, particle_cap, generation);
        let p_bytes = (count * std::mem::size_of::<ParticleGpu>()) as u64;
        let a_bytes = (count * std::mem::size_of::<AuxParticleGpu>()) as u64;
        let s_bytes = std::mem::size_of::<GpuStatsOut>() as u64;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sync_snapshot_with_stats_copy"),
        });
        encoder.copy_buffer_to_buffer(particles_src, 0, &staging.particles_buf, 0, p_bytes);
        encoder.copy_buffer_to_buffer(aux_src, 0, &staging.aux_buf, 0, a_bytes);
        encoder.copy_buffer_to_buffer(stats_src, 0, &staging.stats_buf, 0, s_bytes);
        queue.submit(Some(encoder.finish()));

        let p_slice = staging.particles_buf.slice(0..p_bytes);
        let a_slice = staging.aux_buf.slice(0..a_bytes);
        let s_slice = staging.stats_buf.slice(0..s_bytes);

        let (p_tx, p_rx) = std::sync::mpsc::channel();
        let (a_tx, a_rx) = std::sync::mpsc::channel();
        let (s_tx, s_rx) = std::sync::mpsc::channel();

        p_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = p_tx.send(res);
        });
        a_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = a_tx.send(res);
        });
        s_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = s_tx.send(res);
        });

        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        let p_res = p_rx.recv();
        let a_res = a_rx.recv();
        let s_res = s_rx.recv();

        let p_mapped = matches!(p_res, Ok(Ok(())));
        let a_mapped = matches!(a_res, Ok(Ok(())));
        let s_mapped = matches!(s_res, Ok(Ok(())));

        let result = if p_mapped && a_mapped && s_mapped {
            (|| -> anyhow::Result<(Vec<ParticleGpu>, Vec<AuxParticleGpu>, GpuStatsOut)> {
                let p_view = p_slice
                    .get_mapped_range()
                    .context("Failed to get mapped range for `sync_snapshot_particles`")?;
                let a_view = a_slice
                    .get_mapped_range()
                    .context("Failed to get mapped range for `sync_snapshot_aux`")?;
                let s_view = s_slice
                    .get_mapped_range()
                    .context("Failed to get mapped range for `sync_snapshot_stats`")?;

                let particles = bytemuck::try_cast_slice::<u8, ParticleGpu>(&p_view)
                    .map_err(|err| {
                        anyhow::anyhow!("GPU readback `sync_snapshot_particles` cast failed: {err}")
                    })?
                    .to_vec();
                let aux = bytemuck::try_cast_slice::<u8, AuxParticleGpu>(&a_view)
                    .map_err(|err| {
                        anyhow::anyhow!("GPU readback `sync_snapshot_aux` cast failed: {err}")
                    })?
                    .to_vec();
                let s_bytes_slice = s_view.get(..s_bytes as usize).with_context(|| {
                    format!(
                        "GPU stats readback truncated: got {} bytes, expected {s_bytes}",
                        s_view.len()
                    )
                })?;
                let stats = *bytemuck::from_bytes::<GpuStatsOut>(s_bytes_slice);
                Ok((particles, aux, stats))
            })()
        } else {
            let err = p_res
                .context("GPU readback `sync_snapshot_particles` channel closed")
                .and_then(|r| {
                    r.context("Failed to map GPU readback buffer `sync_snapshot_particles`")
                })
                .and_then(|()| {
                    a_res
                        .context("GPU readback `sync_snapshot_aux` channel closed")
                        .and_then(|r| {
                            r.context("Failed to map GPU readback buffer `sync_snapshot_aux`")
                        })
                })
                .and_then(|()| {
                    s_res
                        .context("GPU readback `sync_snapshot_stats` channel closed")
                        .and_then(|r| {
                            r.context("Failed to map GPU readback buffer `sync_snapshot_stats`")
                        })
                })
                .expect_err("at least one mapping failed");
            Err(err)
        };

        if p_mapped {
            staging.particles_buf.unmap();
        }
        if a_mapped {
            staging.aux_buf.unmap();
        }
        if s_mapped {
            staging.stats_buf.unmap();
        }

        result.inspect_err(|err| log::error!("GPU batched readback failed: {err:#}"))
    }
}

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

#[cfg(test)]
mod tests {
    use super::{
        map_buffer_read_sync, AsyncReadbackRing, SnapshotReadbackRequest, SnapshotReadbackRing,
        READBACK_RING_SLOTS,
    };
    use hive_core::{AuxParticleGpu, GpuStatsOut, ParticleGpu};
    use pollster::block_on;
    use std::time::{Duration, Instant};

    fn headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = crate::engine::request_headless_adapter(&instance).ok()?;
        block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("readback_test_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: Default::default(),
            memory_hints: Default::default(),
            trace: Default::default(),
        }))
        .ok()
    }

    fn create_snapshot_sources(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        particle_count: usize,
    ) -> (wgpu::Buffer, wgpu::Buffer, wgpu::Buffer) {
        let p_bytes = (particle_count.max(1) * std::mem::size_of::<ParticleGpu>()) as u64;
        let a_bytes = (particle_count.max(1) * std::mem::size_of::<AuxParticleGpu>()) as u64;
        let s_bytes = std::mem::size_of::<GpuStatsOut>() as u64;
        let usage = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;

        let particles_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_particles_src"),
            size: p_bytes,
            usage,
            mapped_at_creation: false,
        });
        let aux_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_aux_src"),
            size: a_bytes,
            usage,
            mapped_at_creation: false,
        });
        let stats_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_stats_src"),
            size: s_bytes,
            usage,
            mapped_at_creation: false,
        });

        let particles = vec![ParticleGpu::default(); particle_count.max(1)];
        let aux = vec![AuxParticleGpu::default(); particle_count.max(1)];
        let stats = GpuStatsOut::default();
        queue.write_buffer(&particles_buf, 0, bytemuck::cast_slice(&particles));
        queue.write_buffer(&aux_buf, 0, bytemuck::cast_slice(&aux));
        queue.write_buffer(&stats_buf, 0, bytemuck::bytes_of(&stats));

        (particles_buf, aux_buf, stats_buf)
    }

    #[test]
    fn map_buffer_read_sync_propagates_mapping_and_callback_errors() {
        let Some((device, _queue)) = headless_device() else {
            eprintln!("Skipping readback GPU test: no suitable GPU adapter available");
            return;
        };

        // A callback error propagates and the buffer is still unmapped cleanly.
        let readable = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_readable"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cb_err = map_buffer_read_sync(
            &device,
            &readable,
            "cb_fail",
            |_bytes| -> anyhow::Result<()> { anyhow::bail!("simulated parse error") },
        )
        .expect_err("callback error should propagate");
        assert!(cb_err.to_string().contains("simulated parse error"));

        // Mapping again succeeds, so the failed callback left the buffer unmapped.
        let len = map_buffer_read_sync(&device, &readable, "cb_retry", |bytes| Ok(bytes.len()))
            .expect("buffer should be unmapped and re-mappable");
        assert_eq!(len, 16);

        // Mapping a buffer without MAP_READ returns an error with context instead of panicking.
        let non_mappable = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_non_mappable"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let map_err = map_buffer_read_sync(&device, &non_mappable, "bad_map", |b| Ok(b.len()))
            .expect_err("mapping non-MAP_READ buffer should fail");
        let _ = block_on(scope.pop());
        assert!(
            map_err.to_string().contains("bad_map"),
            "error should include label context: {map_err:#}"
        );
    }

    #[test]
    fn snapshot_ring_empty_request_skips_allocation_and_discards_stale_generation() {
        let Some((device, queue)) = headless_device() else {
            eprintln!("Skipping readback GPU test: no suitable GPU adapter available");
            return;
        };

        let (particles_src, aux_src, stats_src) = create_snapshot_sources(&device, &queue, 1);
        let mut ring = SnapshotReadbackRing::new();

        let req = SnapshotReadbackRequest {
            particles_src: &particles_src,
            aux_src: &aux_src,
            stats_src: &stats_src,
            particle_cap: 64,
            particle_count: 0,
            generation: 7,
            step: 42,
            sim_time: 1.25,
        };
        assert!(ring.request(&device, &queue, req));
        assert!(ring.has_inflight());
        assert_eq!(ring.slot_count(), 0);
        assert_eq!(ring.allocated_cap(), 0);

        // Matching generation returns the empty snapshot and clears inflight state.
        let snap = ring
            .poll(&device, 7)
            .expect("matching generation should yield empty snapshot");
        assert_eq!(snap.buffer_generation, 7);
        assert_eq!(snap.step, 42);
        assert_eq!(snap.sim_time, 1.25);
        assert!(snap.particles.is_empty());
        assert!(snap.aux.is_empty());
        assert!(!ring.has_inflight());

        // Stale generation discards pending_empty cleanly.
        assert!(ring.request(&device, &queue, req));
        assert!(ring.has_inflight());
        assert!(ring.poll(&device, 8).is_none());
        assert!(!ring.has_inflight());
    }

    #[test]
    fn snapshot_ring_saturation_reuse_and_stale_generation_discard() {
        let Some((device, queue)) = headless_device() else {
            eprintln!("Skipping readback GPU test: no suitable GPU adapter available");
            return;
        };

        let (particles_src, aux_src, stats_src) = create_snapshot_sources(&device, &queue, 4);
        let mut ring = SnapshotReadbackRing::new();
        let make_req = |generation: u64, step: u64| SnapshotReadbackRequest {
            particles_src: &particles_src,
            aux_src: &aux_src,
            stats_src: &stats_src,
            particle_cap: 64,
            particle_count: 4,
            generation,
            step,
            sim_time: step as f64 * 0.1,
        };

        // Fill all ring slots; an extra request while saturated must return false.
        for i in 0..READBACK_RING_SLOTS {
            assert!(ring.request(&device, &queue, make_req(1, (i + 1) as u64)));
        }
        assert!(ring.has_inflight());
        assert_eq!(ring.slot_count(), READBACK_RING_SLOTS);
        assert!(
            !ring.request(&device, &queue, make_req(1, 99)),
            "ring should refuse requests once all slots are busy"
        );

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut latest = None;
        while ring.has_inflight() {
            if let Some(snap) = ring.poll(&device, 1) {
                latest = Some(snap);
            }
            assert!(
                Instant::now() < deadline,
                "timed out draining snapshot ring"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        let latest = latest.expect("polling saturated ring should yield a snapshot");
        assert_eq!(latest.step, READBACK_RING_SLOTS as u64);
        assert_eq!(latest.particles.len(), 4);
        assert_eq!(latest.aux.len(), 4);

        // Stale generation readback must be discarded while still unmapping and recycling the slot.
        assert!(ring.request(&device, &queue, make_req(1, 50)));
        assert!(ring.has_inflight());
        while ring.has_inflight() {
            assert!(
                ring.poll(&device, 2).is_none(),
                "stale generation readback must be discarded"
            );
            assert!(Instant::now() < deadline, "timed out draining stale slot");
            std::thread::sleep(Duration::from_millis(1));
        }

        // Slot was unmapped and recycled, so a fresh request succeeds.
        assert!(ring.request(&device, &queue, make_req(1, 51)));
        let mut recovered = None;
        while ring.has_inflight() {
            if let Some(snap) = ring.poll(&device, 1) {
                recovered = Some(snap);
            }
            assert!(Instant::now() < deadline, "timed out polling recycled slot");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(recovered.expect("recycled slot should complete").step, 51);
    }

    #[test]
    fn async_ring_partial_map_failed_unmaps_only_ready_buffers_and_recycles_slot() {
        let Some((device, _queue)) = headless_device() else {
            eprintln!("Skipping readback GPU test: no suitable GPU adapter available");
            return;
        };

        let mut ring: AsyncReadbackRing<3, usize> = AsyncReadbackRing::new();
        ring.ensure_allocated(1, false, |idx| {
            let readable = |name: &str| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("{name}_{idx}")),
                    size: 16,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            };
            let non_mappable = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("bad_buf_{idx}")),
                size: 16,
                usage: wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            [readable("ok_a"), non_mappable, readable("ok_c")]
        });

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let submitted = ring.submit_into_idle_slot(1, 10, 0.5, 1, [16, 16, 16], |_| {});
        assert!(submitted);
        assert!(ring.has_inflight());

        let deadline = Instant::now() + Duration::from_secs(5);
        while ring.has_inflight() {
            let decoded: Option<()> = ring.poll(&device, 1, "test", |_, _, _, _, _| {
                panic!("decode must not be called when any buffer fails to map");
            });
            assert!(decoded.is_none());
            assert!(
                Instant::now() < deadline,
                "timed out waiting for partial MAP_FAILED slot to recycle"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        let _ = block_on(scope.pop());

        // Buffers 0 and 2 reached MAP_READY and must have been unmapped cleanly so they can be
        // mapped again, whereas buffer 1 (MAP_FAILED) was never unmapped.
        let slot0 = &ring.slots[0];
        let len0 = map_buffer_read_sync(&device, &slot0.buffers[0], "retry_0", |b| Ok(b.len()))
            .expect("ready buffer 0 should have been unmapped after partial MAP_FAILED");
        let len2 = map_buffer_read_sync(&device, &slot0.buffers[2], "retry_2", |b| Ok(b.len()))
            .expect("ready buffer 2 should have been unmapped after partial MAP_FAILED");
        assert_eq!(len0, 16);
        assert_eq!(len2, 16);
    }
}
