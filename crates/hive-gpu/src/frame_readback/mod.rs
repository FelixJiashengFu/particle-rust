//! Non-blocking double-buffered GPU staging ring for viewport RGBA8 texture readbacks.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

use anyhow::Context;

use crate::limits::GpuLimitsValidator;
use crate::readback::{poll_device, READBACK_RING_SLOTS};

const MAP_PENDING: u8 = 0;
const MAP_READY: u8 = 1;
const MAP_FAILED: u8 = 2;

/// Tightly packed `Rgba8Unorm` frame produced by [`FrameReadbackRing`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletedFrame {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

enum FrameSlotState {
    Idle,
    PendingMap {
        generation: u64,
        seq: u64,
        width: u32,
        height: u32,
        padded_bpr: u32,
    },
    Mapping {
        generation: u64,
        seq: u64,
        width: u32,
        height: u32,
        padded_bpr: u32,
        status: Arc<AtomicU8>,
    },
}

struct FrameSlot {
    buffer: wgpu::Buffer,
    state: FrameSlotState,
}

/// Double-buffered reusable `MAP_READ | COPY_DST` staging ring for non-blocking viewport
/// texture capture.
///
/// Uses a two-phase slot transition (`Idle` -> `PendingMap` -> `Mapping` -> `Idle`) so
/// `egui_wgpu::CallbackTrait::prepare` can encode `copy_texture_to_buffer` into
/// `egui_encoder` without calling `map_async` before `egui_wgpu` submits the encoder.
pub struct FrameReadbackRing {
    generation: u64,
    next_seq: u64,
    next_slot: usize,
    allocated_size: Option<[u32; 2]>,
    padded_bpr: u32,
    allocation_count: u64,
    slots: Vec<FrameSlot>,
    last_error: Option<String>,
}

impl Default for FrameReadbackRing {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameReadbackRing {
    pub fn new() -> Self {
        Self {
            generation: 0,
            next_seq: 0,
            next_slot: 0,
            allocated_size: None,
            padded_bpr: 0,
            allocation_count: 0,
            slots: Vec::new(),
            last_error: None,
        }
    }

    /// Releases all staging buffers and invalidates any in-flight slots.
    pub fn clear(&mut self) {
        self.slots.clear();
        self.allocated_size = None;
        self.padded_bpr = 0;
        self.next_slot = 0;
        self.generation = self.generation.wrapping_add(1);
        self.last_error = None;
    }

    /// Returns true if any slot is in `PendingMap` or `Mapping`.
    pub fn has_inflight(&self) -> bool {
        self.slots
            .iter()
            .any(|s| !matches!(s.state, FrameSlotState::Idle))
    }

    /// Number of slots currently in `PendingMap` or `Mapping`.
    pub fn inflight_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| !matches!(s.state, FrameSlotState::Idle))
            .count()
    }

    /// Returns true if the ring can accept a new copy (either unallocated or has an `Idle` slot).
    pub fn has_idle_slot(&self) -> bool {
        self.slots.is_empty()
            || self
                .slots
                .iter()
                .any(|s| matches!(s.state, FrameSlotState::Idle))
    }

    /// Number of currently allocated staging slots (`0` when cleared, `READBACK_RING_SLOTS` when active).
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Number of times the staging ring has allocated or reallocated its buffers.
    pub fn allocation_count(&self) -> u64 {
        self.allocation_count
    }

    /// Currently allocated texture dimensions `[width, height]`, if any.
    pub fn allocated_size(&self) -> Option<[u32; 2]> {
        self.allocated_size
    }

    /// Records a capture error (e.g., from `ScenePaintCallback::prepare`) to be surfaced on poll.
    pub fn record_error(&mut self, err: String) {
        if self.last_error.is_none() {
            self.last_error = Some(err);
        }
    }

    /// Takes and clears the last recorded capture error, if any.
    pub fn take_error(&mut self) -> Option<String> {
        self.last_error.take()
    }

    fn ensure_allocated(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> anyhow::Result<u32> {
        if width == 0 || height == 0 {
            anyhow::bail!("Cannot capture frame with zero dimensions ({width}x{height})");
        }
        GpuLimitsValidator::from_device(device).validate_texture_export(width, height)?;

        if self.allocated_size == Some([width, height]) && self.slots.len() == READBACK_RING_SLOTS {
            return Ok(self.padded_bpr);
        }

        let padded_bpr = padded_bytes_per_row(width);
        let buffer_size = (padded_bpr as u64) * (height as u64);
        let usage = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;

        self.slots.clear();
        self.generation = self.generation.wrapping_add(1);
        self.next_slot = 0;

        for idx in 0..READBACK_RING_SLOTS {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("frame_readback_ring_slot_{idx}")),
                size: buffer_size,
                usage,
                mapped_at_creation: false,
            });
            self.slots.push(FrameSlot {
                buffer,
                state: FrameSlotState::Idle,
            });
        }

        self.allocated_size = Some([width, height]);
        self.padded_bpr = padded_bpr;
        self.allocation_count = self.allocation_count.saturating_add(1);
        Ok(padded_bpr)
    }

    /// Encodes a `copy_texture_to_buffer` from `texture` into an `Idle` staging slot and
    /// transitions that slot to `PendingMap` without calling `map_async`.
    ///
    /// Returns `Ok(true)` if the copy was encoded, or `Ok(false)` if all slots are busy.
    pub fn encode_copy(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> anyhow::Result<bool> {
        let padded_bpr = self.ensure_allocated(device, width, height)?;

        let slot_idx = (0..self.slots.len())
            .map(|offset| (self.next_slot + offset) % self.slots.len())
            .find(|&idx| matches!(self.slots[idx].state, FrameSlotState::Idle));

        let Some(slot_idx) = slot_idx else {
            return Ok(false);
        };
        self.next_slot = (slot_idx + 1) % self.slots.len();

        let slot = &mut self.slots[slot_idx];
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &slot.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        slot.state = FrameSlotState::PendingMap {
            generation: self.generation,
            seq,
            width,
            height,
            padded_bpr,
        };
        Ok(true)
    }

    /// Initiates `map_async` for all `PendingMap` slots (transitioning them to `Mapping`).
    /// Must only be called after the command encoder passed to [`Self::encode_copy`] has been submitted.
    fn begin_pending_maps(&mut self) {
        for slot in &mut self.slots {
            if !matches!(slot.state, FrameSlotState::PendingMap { .. }) {
                continue;
            }
            let FrameSlotState::PendingMap {
                generation,
                seq,
                width,
                height,
                padded_bpr,
            } = std::mem::replace(&mut slot.state, FrameSlotState::Idle)
            else {
                unreachable!("checked PendingMap state above");
            };

            let map_size = (padded_bpr as u64) * (height as u64);
            let status = Arc::new(AtomicU8::new(MAP_PENDING));
            let flag = Arc::clone(&status);
            slot.buffer
                .slice(0..map_size)
                .map_async(wgpu::MapMode::Read, move |res| {
                    flag.store(
                        if res.is_ok() { MAP_READY } else { MAP_FAILED },
                        Ordering::Release,
                    );
                });

            slot.state = FrameSlotState::Mapping {
                generation,
                seq,
                width,
                height,
                padded_bpr,
                status,
            };
        }
    }

    /// Collects any `Mapping` slots whose callbacks have completed, strips row padding,
    /// unmaps ready buffers, and recycles slots back to `Idle`.
    fn collect_ready_slots(&mut self, out: &mut Vec<(u64, CompletedFrame)>) {
        let current_generation = self.generation;
        for slot in &mut self.slots {
            let status = match &slot.state {
                FrameSlotState::Mapping { status, .. } => {
                    let st = status.load(Ordering::Acquire);
                    if st == MAP_PENDING {
                        continue;
                    }
                    st
                }
                FrameSlotState::Idle | FrameSlotState::PendingMap { .. } => continue,
            };

            let FrameSlotState::Mapping {
                generation,
                seq,
                width,
                height,
                padded_bpr,
                ..
            } = std::mem::replace(&mut slot.state, FrameSlotState::Idle)
            else {
                unreachable!("checked Mapping state above");
            };

            if status == MAP_READY {
                if generation == current_generation {
                    let map_size = (padded_bpr as u64) * (height as u64);
                    match slot
                        .buffer
                        .slice(0..map_size)
                        .get_mapped_range()
                        .context("Failed to get mapped range for frame readback slot")
                    {
                        Ok(mapped) => {
                            let pixels = strip_row_padding(&mapped, width, height, padded_bpr);
                            out.push((
                                seq,
                                CompletedFrame {
                                    width,
                                    height,
                                    pixels,
                                },
                            ));
                        }
                        Err(err) => {
                            log::warn!("Async frame readback range error: {err:#}");
                        }
                    }
                }
                slot.buffer.unmap();
            } else {
                log::warn!("Async frame readback mapping failed; recycling slot");
            }
        }
    }

    /// Transitions `PendingMap` slots to `Mapping`, polls the GPU non-blockingly via
    /// `wgpu::PollType::Poll`, and returns completed RGBA8 frames in submission order.
    pub fn poll(&mut self, device: &wgpu::Device) -> Vec<CompletedFrame> {
        self.begin_pending_maps();
        if !self.has_inflight() {
            return Vec::new();
        }
        if let Err(err) = poll_device(device, wgpu::PollType::Poll) {
            log::error!("Async frame readback failed: {err:#}");
            return Vec::new();
        }

        let mut completed = Vec::new();
        self.collect_ready_slots(&mut completed);
        completed.sort_by_key(|(seq, _)| *seq);
        completed.into_iter().map(|(_, frame)| frame).collect()
    }

    /// Drains all `PendingMap` and `Mapping` slots to completion, returns completed frames in
    /// submission order, and releases all staging buffers.
    ///
    /// Intended for recording stop, finalization, and application exit — never call during
    /// active interactive frame updates.
    pub fn drain(&mut self, device: &wgpu::Device) -> Vec<CompletedFrame> {
        self.begin_pending_maps();
        let mut completed = Vec::new();
        while self.has_inflight() {
            if let Err(err) = poll_device(device, wgpu::PollType::wait_indefinitely()) {
                log::error!("Pending frames are lost: {err:#}");
                break;
            }
            self.collect_ready_slots(&mut completed);
        }
        completed.sort_by_key(|(seq, _)| *seq);
        self.clear();
        completed.into_iter().map(|(_, frame)| frame).collect()
    }
}

fn padded_bytes_per_row(width: u32) -> u32 {
    let unpadded = width.saturating_mul(4);
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    unpadded.div_ceil(align) * align
}

fn strip_row_padding(mapped: &[u8], width: u32, height: u32, padded_bpr: u32) -> Vec<u8> {
    let unpadded_bpr = (width as usize) * 4;
    let padded_bpr = padded_bpr as usize;
    let mut pixels = Vec::with_capacity(unpadded_bpr * (height as usize));
    for row in 0..height as usize {
        let start = row * padded_bpr;
        pixels.extend_from_slice(&mapped[start..start + unpadded_bpr]);
    }
    pixels
}

#[cfg(test)]
mod tests;
