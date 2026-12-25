//! Samples taken during a batch of steps and read back together after it.

use std::marker::PhantomData;

use bytemuck::Pod;
use hive_core::BoxSize;

use crate::compute::BATCH_UNIFORM_SLOTS;
use crate::readback::{map_buffer_read_after, StepCounts};

use super::GpuSimulation;

/// Records samples along [`GpuSimulation::advance`].
pub(super) trait Recorder {
    /// Samples are taken after steps whose number is a multiple of this.
    fn every(&self) -> u64;

    /// Whether the totals must be reduced before a sample.
    fn needs_stats(&self) -> bool;

    fn is_due(&self, completed_step: u64) -> bool {
        completed_step.is_multiple_of(self.every())
    }

    /// Encodes the sample of `step`, whose uniforms are at `dyn_offset`, once the step is done.
    fn encode(
        &self,
        sim: &GpuSimulation,
        encoder: &mut wgpu::CommandEncoder,
        step: u64,
        dyn_offset: u32,
    );

    /// Encodes what the readback of the batch needs besides the samples.
    fn finish_batch(&self, sim: &GpuSimulation, encoder: &mut wgpu::CommandEncoder);

    /// Moves on to the other staging buffer and returns the index of the one just filled.
    fn swap(&mut self) -> usize;

    /// Appends the samples of a batch.
    fn collect(&mut self, sim: &GpuSimulation, batch: SampledBatch) -> anyhow::Result<()>;
}

/// A submitted batch whose samples have not been read yet.
pub(super) struct SampledBatch {
    /// Steps with a sample, numbered as in their uniforms.
    pub(super) steps: Vec<u64>,
    pub(super) box_size: BoxSize,
    /// Which of the two buffers of a [`SeriesStaging`] holds the samples.
    pub(super) staging: usize,
    pub(super) submission: wgpu::SubmissionIndex,
    /// Steps submitted up to the end of this batch.
    pub(super) steps_submitted: u32,
}

/// Two staging buffers with one `T` for every slot of a batch, followed by the step counter. One
/// is read while the GPU fills the other.
pub(super) struct SeriesStaging<T> {
    buffers: [wgpu::Buffer; 2],
    current: usize,
    label: &'static str,
    values: PhantomData<T>,
}

impl<T: Pod> SeriesStaging<T> {
    const VALUE_BYTES: u64 = std::mem::size_of::<T>() as u64;
    pub(super) const SERIES_BYTES: u64 = BATCH_UNIFORM_SLOTS as u64 * Self::VALUE_BYTES;

    pub(super) fn new(device: &wgpu::Device, label: &'static str) -> Self {
        let buffer = || {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: Self::SERIES_BYTES + 4,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            buffers: [buffer(), buffer()],
            current: 0,
            label,
            values: PhantomData,
        }
    }

    /// The buffer for the batch that is being encoded.
    pub(super) fn buffer(&self) -> &wgpu::Buffer {
        &self.buffers[self.current]
    }

    /// Moves on to the other buffer and returns the index of the one just filled.
    pub(super) fn swap(&mut self) -> usize {
        let filled = self.current;
        self.current = 1 - filled;
        filled
    }

    pub(super) fn encode_counter(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        counter: &wgpu::Buffer,
    ) {
        encoder.copy_buffer_to_buffer(counter, 0, self.buffer(), Self::SERIES_BYTES, 4);
    }
}

/// Slot of a batch that belongs to `step`.
pub(super) fn slot(step: u64) -> usize {
    (step % BATCH_UNIFORM_SLOTS as u64) as usize
}

impl GpuSimulation {
    /// All slots of `batch`. Those of steps without a sample hold older values.
    pub(super) fn read_series<T: Pod>(
        &self,
        staging: &SeriesStaging<T>,
        batch: &SampledBatch,
    ) -> anyhow::Result<Vec<T>> {
        let readback = map_buffer_read_after(
            &self.device,
            Some(batch.submission.clone()),
            &staging.buffers[batch.staging],
            staging.label,
            |data| {
                let (values, counter) = data.split_at(SeriesStaging::<T>::SERIES_BYTES as usize);
                let counts = StepCounts {
                    done: bytemuck::pod_read_unaligned(counter),
                    submitted: batch.steps_submitted,
                };
                Ok((bytemuck::pod_collect_to_vec(values), counts))
            },
        );
        self.health.checked(readback)
    }
}
