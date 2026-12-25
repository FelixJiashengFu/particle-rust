//! Notices when the GPU did not do what was submitted to it.
//!
//! Metal marks a command buffer that it stopped, for a time limit or for lack of memory, as
//! finished, and wgpu passes that on without an error. Every submission of steps or force updates
//! therefore ends with a pass that adds them to a counter on the GPU. Readbacks of totals, frames
//! and recorded series copy the counter and compare it with the number submitted. The count never
//! starts over, so a copy that failed is found as well: its staging buffer still holds an older
//! number.

use std::sync::{Arc, Mutex, MutexGuard};

use crate::compute::stages::progress::PROGRESS_STAGE;
use crate::readback::StepCounts;

struct Fault {
    message: String,
    device_lost: bool,
}

/// The first error, shared with the callbacks of the device.
#[derive(Clone, Default)]
struct FaultLog(Arc<Mutex<Option<Fault>>>);

impl FaultLog {
    fn lock(&self) -> MutexGuard<'_, Option<Fault>> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Later errors follow from the first one, except that a lost device is final.
    fn record(&self, message: String, device_lost: bool) {
        let mut fault = self.lock();
        match fault.as_mut() {
            Some(first) => first.device_lost |= device_lost,
            None => {
                log::error!("{message}");
                *fault = Some(Fault {
                    message,
                    device_lost,
                })
            }
        }
    }
}

pub(super) struct Health {
    faults: FaultLog,
    count_steps: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    counter: wgpu::Buffer,
    submitted: u32,
    lose_next_batch: bool,
}

impl Health {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let (module, layout, pipeline_layout) =
            PROGRESS_STAGE.create_shader_and_layout(device, crate::shaders::PROGRESS);
        let count_steps = PROGRESS_STAGE.make_pipeline(
            device,
            "count_steps",
            &pipeline_layout,
            &module,
            "count_steps",
        );
        let counter = crate::compute::create_rw_storage(device, "progress", 8, true);
        let bind_group =
            PROGRESS_STAGE.create_bind_group(device, &layout, &[counter.as_entire_binding()]);
        Self {
            faults: FaultLog::default(),
            count_steps,
            bind_group,
            counter,
            submitted: 0,
            lose_next_batch: false,
        }
    }

    /// Collects the errors of `device` that would otherwise end the program.
    pub(super) fn watch(&self, device: &wgpu::Device) {
        let faults = self.faults.clone();
        device.on_uncaptured_error(Arc::new(move |err: wgpu::Error| {
            faults.record(format!("GPU error: {err}"), false);
        }));
        let faults = self.faults.clone();
        device.set_device_lost_callback(move |reason, message| {
            faults.record(
                format!("the GPU device was lost ({reason:?}) {message}")
                    .trim_end()
                    .to_string(),
                true,
            );
        });
    }

    /// Counts `steps` once everything before them in `encoder` that wrote `particles` is done.
    pub(super) fn encode_steps(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        particles: &wgpu::Buffer,
        steps: u32,
    ) {
        encoder.copy_buffer_to_buffer(particles, 0, &self.counter, 4, 4);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("progress"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.count_steps);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(steps, 1, 1);
        self.submitted = self.submitted.wrapping_add(steps);
    }

    /// The counter, whose first word is the number of steps done.
    pub(super) fn counter(&self) -> &wgpu::Buffer {
        &self.counter
    }

    pub(super) fn submitted(&self) -> u32 {
        self.submitted
    }

    pub(super) fn fault(&self) -> Option<String> {
        self.faults
            .lock()
            .as_ref()
            .map(|fault| fault.message.clone())
    }

    /// The first error, if there was one.
    pub(super) fn ensure_sound(&self) -> anyhow::Result<()> {
        match self.fault() {
            Some(message) => Err(anyhow::Error::msg(message)),
            None => Ok(()),
        }
    }

    /// Keeps `err` as the reason not to trust this engine, unless there is an earlier one.
    pub(super) fn record(&self, err: &anyhow::Error) {
        self.faults.record(format!("{err:#}"), false);
    }

    /// Passes on what was read back if the GPU had done all steps by then.
    pub(super) fn checked<T>(
        &self,
        readback: anyhow::Result<(T, StepCounts)>,
    ) -> anyhow::Result<T> {
        let result = readback.and_then(|(value, counts)| {
            anyhow::ensure!(
                counts.done == counts.submitted,
                "the GPU left out {} step(s) or force update(s); it stopped early, for example because of a time limit or lack of memory",
                counts.submitted.wrapping_sub(counts.done)
            );
            Ok(value)
        });
        if let Err(err) = &result {
            self.record(err);
        }
        self.ensure_sound()?;
        result
    }

    /// Forgets an error that concerned particles which are about to be replaced. A lost device
    /// stays lost.
    pub(super) fn restart(&mut self, queue: &wgpu::Queue) {
        self.faults.lock().take_if(|fault| !fault.device_lost);
        queue.write_buffer(&self.counter, 0, bytemuck::bytes_of(&self.submitted));
    }

    pub(super) fn lose_next_batch(&mut self) {
        self.lose_next_batch = true;
    }

    /// Submits a batch of steps, or drops it when a test asked for that.
    pub(super) fn submit_batch(
        &mut self,
        queue: &wgpu::Queue,
        batch: wgpu::CommandBuffer,
    ) -> wgpu::SubmissionIndex {
        let lost = std::mem::take(&mut self.lose_next_batch);
        queue.submit((!lost).then_some(batch))
    }
}
