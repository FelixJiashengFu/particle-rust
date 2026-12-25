use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

use crate::readback::{poll_device, READBACK_RING_SLOTS};

const MAP_PENDING: u8 = 0;
const MAP_READY: u8 = 1;
const MAP_FAILED: u8 = 2;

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

pub(super) struct RingSlot<const N: usize, M> {
    pub(super) buffers: [wgpu::Buffer; N],
    state: RingSlotState<N, M>,
}

/// Shared non-blocking double-buffered `MAP_READ` staging ring state machine.
pub(super) struct AsyncReadbackRing<const N: usize, M> {
    generation: u64,
    next_slot: usize,
    pub(super) slots: Vec<RingSlot<N, M>>,
}

impl<const N: usize, M> AsyncReadbackRing<N, M> {
    pub(super) fn new() -> Self {
        Self {
            generation: 0,
            next_slot: 0,
            slots: Vec::new(),
        }
    }

    pub(super) fn clear(&mut self) {
        self.slots.clear();
        self.generation = 0;
        self.next_slot = 0;
    }

    pub(super) fn has_inflight(&self) -> bool {
        self.slots
            .iter()
            .any(|s| matches!(s.state, RingSlotState::Mapping { .. }))
    }

    pub(super) fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Ensures `READBACK_RING_SLOTS` staging slots are allocated for `generation`.
    /// Returns `true` if the ring was reallocated.
    pub(super) fn ensure_allocated(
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
    pub(super) fn submit_into_idle_slot(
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
    pub(super) fn poll<T>(
        &mut self,
        device: &wgpu::Device,
        current_generation: u64,
        label: &str,
        mut decode: impl FnMut(u64, u64, f64, &M, &[wgpu::Buffer; N]) -> Option<T>,
    ) -> Option<T> {
        if !self.has_inflight() {
            return None;
        }
        if let Err(err) = poll_device(device, wgpu::PollType::Poll) {
            log::error!("Async {label} readback failed: {err:#}");
            return None;
        }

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
