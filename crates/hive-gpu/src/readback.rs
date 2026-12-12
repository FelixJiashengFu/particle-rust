//! Non-blocking double-buffered GPU staging rings for snapshot and single-particle readbacks.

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
        species_names: cfg.species_names(),
        species_masses: cfg.particles.iter().map(|s| s.def.mass).collect(),
        species_radii: cfg.particles.iter().map(|s| s.def.radius).collect(),
    }
}

enum SnapshotSlotState {
    Idle,
    Mapping {
        generation: u64,
        step: u64,
        sim_time: f64,
        count: usize,
        p_state: Arc<AtomicU8>,
        a_state: Arc<AtomicU8>,
        s_state: Arc<AtomicU8>,
    },
}

struct SnapshotRingSlot {
    particles_buf: wgpu::Buffer,
    aux_buf: wgpu::Buffer,
    stats_buf: wgpu::Buffer,
    state: SnapshotSlotState,
}

/// Double-buffered reusable `MAP_READ | COPY_DST` staging ring for full snapshot readbacks.
pub(crate) struct SnapshotReadbackRing {
    particle_cap: usize,
    generation: u64,
    next_slot: usize,
    slots: Vec<SnapshotRingSlot>,
    pending_empty: Option<RawSnapshotReadback>,
}

impl SnapshotReadbackRing {
    pub fn new() -> Self {
        Self {
            particle_cap: 0,
            generation: 0,
            next_slot: 0,
            slots: Vec::new(),
            pending_empty: None,
        }
    }

    /// Safely drops all staging buffers and discards any pending empty snapshot.
    pub fn clear(&mut self) {
        self.slots.clear();
        self.particle_cap = 0;
        self.generation = 0;
        self.next_slot = 0;
        self.pending_empty = None;
    }

    /// Returns true if any slot currently has an in-flight `map_async` or pending empty result.
    pub fn has_inflight(&self) -> bool {
        self.pending_empty.is_some()
            || self
                .slots
                .iter()
                .any(|s| matches!(s.state, SnapshotSlotState::Mapping { .. }))
    }

    /// Returns the currently allocated staging capacity (for testing).
    pub fn allocated_cap(&self) -> usize {
        self.particle_cap
    }

    /// Returns the number of allocated staging slots (for testing).
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    fn ensure_allocated(&mut self, device: &wgpu::Device, particle_cap: usize, generation: u64) {
        let cap = particle_cap.max(64);
        if self.slots.len() == READBACK_RING_SLOTS
            && self.particle_cap == cap
            && self.generation == generation
        {
            return;
        }
        self.clear();
        let p_bytes = (cap * std::mem::size_of::<ParticleGpu>()) as u64;
        let a_bytes = (cap * std::mem::size_of::<AuxParticleGpu>()) as u64;
        let s_bytes = std::mem::size_of::<GpuStatsOut>() as u64;
        let usage = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;

        for idx in 0..READBACK_RING_SLOTS {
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
            self.slots.push(SnapshotRingSlot {
                particles_buf,
                aux_buf,
                stats_buf,
                state: SnapshotSlotState::Idle,
            });
        }
        self.particle_cap = cap;
        self.generation = generation;
        self.next_slot = 0;
    }

    /// Queues a non-blocking copy + `map_async` into an idle ring slot.
    /// Returns `false` if all slots are busy.
    #[allow(clippy::too_many_arguments)]
    pub fn request(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        particles_src: &wgpu::Buffer,
        aux_src: &wgpu::Buffer,
        stats_src: &wgpu::Buffer,
        particle_cap: usize,
        particle_count: u32,
        generation: u64,
        step: u64,
        sim_time: f64,
    ) -> bool {
        if particle_count == 0 {
            self.pending_empty = Some(RawSnapshotReadback {
                buffer_generation: generation,
                step,
                sim_time,
                stats: GpuStatsOut::default(),
                particles: Vec::new(),
                aux: Vec::new(),
            });
            return true;
        }

        self.ensure_allocated(device, particle_cap, generation);

        let slot_idx = (0..self.slots.len())
            .map(|offset| (self.next_slot + offset) % self.slots.len())
            .find(|&idx| matches!(self.slots[idx].state, SnapshotSlotState::Idle));

        let Some(slot_idx) = slot_idx else {
            return false;
        };
        self.next_slot = (slot_idx + 1) % self.slots.len();

        let count = particle_count as usize;
        let p_bytes = (count * std::mem::size_of::<ParticleGpu>()) as u64;
        let a_bytes = (count * std::mem::size_of::<AuxParticleGpu>()) as u64;
        let s_bytes = std::mem::size_of::<GpuStatsOut>() as u64;

        let slot = &mut self.slots[slot_idx];
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("async_snapshot_copy"),
        });
        encoder.copy_buffer_to_buffer(particles_src, 0, &slot.particles_buf, 0, p_bytes);
        encoder.copy_buffer_to_buffer(aux_src, 0, &slot.aux_buf, 0, a_bytes);
        encoder.copy_buffer_to_buffer(stats_src, 0, &slot.stats_buf, 0, s_bytes);
        queue.submit(Some(encoder.finish()));

        let p_state = Arc::new(AtomicU8::new(MAP_PENDING));
        let a_state = Arc::new(AtomicU8::new(MAP_PENDING));
        let s_state = Arc::new(AtomicU8::new(MAP_PENDING));

        let p_flag = Arc::clone(&p_state);
        slot.particles_buf
            .slice(0..p_bytes)
            .map_async(wgpu::MapMode::Read, move |res| {
                p_flag.store(
                    if res.is_ok() { MAP_READY } else { MAP_FAILED },
                    Ordering::Release,
                );
            });

        let a_flag = Arc::clone(&a_state);
        slot.aux_buf
            .slice(0..a_bytes)
            .map_async(wgpu::MapMode::Read, move |res| {
                a_flag.store(
                    if res.is_ok() { MAP_READY } else { MAP_FAILED },
                    Ordering::Release,
                );
            });

        let s_flag = Arc::clone(&s_state);
        slot.stats_buf
            .slice(0..s_bytes)
            .map_async(wgpu::MapMode::Read, move |res| {
                s_flag.store(
                    if res.is_ok() { MAP_READY } else { MAP_FAILED },
                    Ordering::Release,
                );
            });

        slot.state = SnapshotSlotState::Mapping {
            generation,
            step,
            sim_time,
            count,
            p_state,
            a_state,
            s_state,
        };
        true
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
        if !self.has_inflight() {
            return None;
        }
        let _ = device.poll(wgpu::PollType::Poll);

        let mut latest: Option<RawSnapshotReadback> = None;
        let s_bytes = std::mem::size_of::<GpuStatsOut>() as u64;

        for slot in &mut self.slots {
            let ready_meta = match &slot.state {
                SnapshotSlotState::Idle => None,
                SnapshotSlotState::Mapping {
                    generation,
                    step,
                    sim_time,
                    count,
                    p_state,
                    a_state,
                    s_state,
                } => {
                    let ps = p_state.load(Ordering::Acquire);
                    let as_ = a_state.load(Ordering::Acquire);
                    let ss = s_state.load(Ordering::Acquire);
                    if ps != MAP_PENDING && as_ != MAP_PENDING && ss != MAP_PENDING {
                        Some((*generation, *step, *sim_time, *count, ps, as_, ss))
                    } else {
                        None
                    }
                }
            };

            let Some((generation, step, sim_time, count, ps, as_, ss)) = ready_meta else {
                continue;
            };

            if ps == MAP_READY && as_ == MAP_READY && ss == MAP_READY {
                if generation == current_generation {
                    let p_bytes = (count * std::mem::size_of::<ParticleGpu>()) as u64;
                    let a_bytes = (count * std::mem::size_of::<AuxParticleGpu>()) as u64;
                    let read_ok = (|| -> Option<RawSnapshotReadback> {
                        let p_view = slot
                            .particles_buf
                            .slice(0..p_bytes)
                            .get_mapped_range()
                            .ok()?;
                        let a_view = slot.aux_buf.slice(0..a_bytes).get_mapped_range().ok()?;
                        let s_view = slot.stats_buf.slice(0..s_bytes).get_mapped_range().ok()?;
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
                    })();
                    if let Some(snap) = read_ok {
                        let replace = latest.as_ref().is_none_or(|prev| snap.step >= prev.step);
                        if replace {
                            latest = Some(snap);
                        }
                    }
                }
                slot.particles_buf.unmap();
                slot.aux_buf.unmap();
                slot.stats_buf.unmap();
            } else {
                log::warn!(
                    "Async snapshot readback mapping failed (p={ps}, a={as_}, s={ss}); recycling slot"
                );
                if ps == MAP_READY {
                    slot.particles_buf.unmap();
                }
                if as_ == MAP_READY {
                    slot.aux_buf.unmap();
                }
                if ss == MAP_READY {
                    slot.stats_buf.unmap();
                }
            }
            slot.state = SnapshotSlotState::Idle;
        }

        latest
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

enum InspectSlotState {
    Idle,
    Mapping {
        generation: u64,
        step: u64,
        sim_time: f64,
        ready: Arc<AtomicU8>,
    },
}

struct InspectRingSlot {
    buf: wgpu::Buffer,
    state: InspectSlotState,
}

/// Double-buffered 96-byte staging ring for targeted single-particle readbacks.
pub(crate) struct InspectReadbackRing {
    generation: u64,
    next_slot: usize,
    slots: Vec<InspectRingSlot>,
}

impl InspectReadbackRing {
    pub fn new() -> Self {
        Self {
            generation: 0,
            next_slot: 0,
            slots: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        self.slots.clear();
        self.generation = 0;
        self.next_slot = 0;
    }

    pub fn has_inflight(&self) -> bool {
        self.slots
            .iter()
            .any(|s| matches!(s.state, InspectSlotState::Mapping { .. }))
    }

    fn ensure_allocated(&mut self, device: &wgpu::Device, generation: u64) {
        if self.slots.len() == READBACK_RING_SLOTS && self.generation == generation {
            return;
        }
        self.clear();
        let bytes = std::mem::size_of::<PickedParticleGpu>() as u64;
        let usage = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        for idx in 0..READBACK_RING_SLOTS {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("inspect_ring_slot_{idx}")),
                size: bytes,
                usage,
                mapped_at_creation: false,
            });
            self.slots.push(InspectRingSlot {
                buf,
                state: InspectSlotState::Idle,
            });
        }
        self.generation = generation;
        self.next_slot = 0;
    }

    /// Dispatches `reset_picked` + `find_particle` and copies the 96-byte result into an idle slot.
    #[allow(clippy::too_many_arguments)]
    pub fn request(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        reset_pipeline: &wgpu::ComputePipeline,
        find_pipeline: &wgpu::ComputePipeline,
        bg_pick: &wgpu::BindGroup,
        pick_params_buf: &wgpu::Buffer,
        picked_out_buf: &wgpu::Buffer,
        orig_id: u32,
        particle_count: u32,
        generation: u64,
        step: u64,
        sim_time: f64,
    ) -> bool {
        if particle_count == 0 {
            return false;
        }
        self.ensure_allocated(device, generation);

        let slot_idx = (0..self.slots.len())
            .map(|offset| (self.next_slot + offset) % self.slots.len())
            .find(|&idx| matches!(self.slots[idx].state, InspectSlotState::Idle));

        let Some(slot_idx) = slot_idx else {
            return false;
        };
        self.next_slot = (slot_idx + 1) % self.slots.len();

        let params = PickParamsGpu {
            target_orig_id: orig_id,
            particle_count,
            _pad0: 0,
            _pad1: 0,
        };
        queue.write_buffer(pick_params_buf, 0, bytemuck::bytes_of(&params));

        let bytes = std::mem::size_of::<PickedParticleGpu>() as u64;
        let part_wg = particle_count.div_ceil(64).max(1);
        let slot = &mut self.slots[slot_idx];

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("async_inspect_particle"),
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pick_particle_pass"),
                timestamp_writes: None,
            });
            cpass.set_bind_group(0, bg_pick, &[]);
            cpass.set_pipeline(reset_pipeline);
            cpass.dispatch_workgroups(1, 1, 1);
            cpass.set_pipeline(find_pipeline);
            cpass.dispatch_workgroups(part_wg, 1, 1);
        }
        encoder.copy_buffer_to_buffer(picked_out_buf, 0, &slot.buf, 0, bytes);
        queue.submit(Some(encoder.finish()));

        let ready = Arc::new(AtomicU8::new(MAP_PENDING));
        let flag = Arc::clone(&ready);
        slot.buf
            .slice(0..bytes)
            .map_async(wgpu::MapMode::Read, move |res| {
                flag.store(
                    if res.is_ok() { MAP_READY } else { MAP_FAILED },
                    Ordering::Release,
                );
            });

        slot.state = InspectSlotState::Mapping {
            generation,
            step,
            sim_time,
            ready,
        };
        true
    }

    /// Polls pending single-particle mappings non-blockingly (`PollType::Poll`).
    pub fn poll(
        &mut self,
        device: &wgpu::Device,
        current_generation: u64,
    ) -> Option<InspectedParticle> {
        if !self.has_inflight() {
            return None;
        }
        let _ = device.poll(wgpu::PollType::Poll);

        let mut latest: Option<InspectedParticle> = None;
        let bytes = std::mem::size_of::<PickedParticleGpu>() as u64;

        for slot in &mut self.slots {
            let ready_meta = match &slot.state {
                InspectSlotState::Idle => None,
                InspectSlotState::Mapping {
                    generation,
                    step,
                    sim_time,
                    ready,
                } => {
                    let st = ready.load(Ordering::Acquire);
                    if st != MAP_PENDING {
                        Some((*generation, *step, *sim_time, st))
                    } else {
                        None
                    }
                }
            };

            let Some((generation, step, sim_time, st)) = ready_meta else {
                continue;
            };

            if st == MAP_READY {
                if generation == current_generation {
                    if let Ok(view) = slot.buf.slice(0..bytes).get_mapped_range() {
                        let rec = *bytemuck::from_bytes::<PickedParticleGpu>(&view);
                        if rec.meta[0] != 0 {
                            let item = InspectedParticle {
                                buffer_generation: generation,
                                step,
                                sim_time,
                                orig_id: rec.meta[1],
                                particle: rec.particle,
                                aux: rec.aux,
                            };
                            let replace = latest.as_ref().is_none_or(|prev| item.step >= prev.step);
                            if replace {
                                latest = Some(item);
                            }
                        }
                    }
                }
                slot.buf.unmap();
            } else {
                log::warn!("Async single-particle readback mapping failed; recycling slot");
            }
            slot.state = InspectSlotState::Idle;
        }

        latest
    }
}

#[cfg(test)]
mod tests {
    use super::map_buffer_read_sync;
    use pollster::block_on;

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
}
