//! The device that a headless engine runs on.

use std::sync::Arc;

use anyhow::Context;
use pollster::block_on;

use crate::limits::with_buffer_limits_of;

/// Requests a headless wgpu adapter, preferring a high-performance hardware GPU
/// and falling back to a software adapter (such as Mesa Lavapipe or Windows WARP)
/// when no hardware adapter is available.
pub fn request_headless_adapter(
    instance: &wgpu::Instance,
) -> Result<wgpu::Adapter, wgpu::RequestAdapterError> {
    block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .or_else(|_| {
        block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
            ..Default::default()
        }))
    })
}

pub(super) fn create_headless_device() -> anyhow::Result<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = request_headless_adapter(&instance).context(
        "No suitable GPU or software fallback adapter found for hive-gpu (try `--backend cpu` for headless CPU execution)",
    )?;

    let info = adapter.get_info();
    if info.device_type == wgpu::DeviceType::Cpu {
        eprintln!(
            "Warning: no hardware GPU adapter found; falling back to software renderer `{}` (use `--backend cpu` for faster headless CPU execution).",
            info.name
        );
    }
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("hive_gpu_headless_device"),
        required_features: wgpu::Features::empty(),
        required_limits: with_buffer_limits_of(&adapter.limits(), wgpu::Limits::default()),
        experimental_features: Default::default(),
        memory_hints: Default::default(),
        trace: Default::default(),
    }))
    .context("Failed to create headless wgpu device")?;

    Ok((Arc::new(device), Arc::new(queue)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_buffer_limits_follow_the_adapter() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = request_headless_adapter(&instance) else {
            eprintln!("Skipping device limit test: no wgpu adapter available");
            return;
        };
        let (device, _) = create_headless_device().expect("device");
        let granted = adapter.limits();
        assert_eq!(
            device.limits(),
            wgpu::Limits {
                max_buffer_size: granted.max_buffer_size,
                max_storage_buffer_binding_size: granted.max_storage_buffer_binding_size,
                ..wgpu::Limits::default()
            }
        );
        let atoms = crate::GpuLimitsValidator::from_device(&device).max_particle_cap(true);
        assert_eq!(
            atoms as u64,
            // Every atom has 32 neighbor records of 32 bytes.
            (granted
                .max_storage_buffer_binding_size
                .min(granted.max_buffer_size)
                / 1024)
                .min(1_000_000)
        );
    }
}
