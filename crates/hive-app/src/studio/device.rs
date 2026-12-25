//! The GPU device that Studio shares with its window.

use std::sync::Arc;

use hive_gpu::with_buffer_limits_of;

/// Asks for the fast GPU and for buffers as large as it allows.
pub(crate) fn configure_device(options: &mut eframe::NativeOptions) {
    let egui_wgpu::WgpuSetup::CreateNew(setup) = &mut options.wgpu_options.wgpu_setup else {
        return;
    };
    setup.power_preference = wgpu::PowerPreference::HighPerformance;
    let describe = Arc::clone(&setup.device_descriptor);
    setup.device_descriptor = Arc::new(move |adapter| {
        let mut descriptor = describe(adapter);
        descriptor.required_limits =
            with_buffer_limits_of(&adapter.limits(), descriptor.required_limits);
        descriptor
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn studio_takes_the_buffer_limits_of_the_adapter_and_keeps_the_others_of_egui() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = hive_gpu::engine::request_headless_adapter(&instance) else {
            eprintln!("Skipping Studio device test: no wgpu adapter available");
            return;
        };
        let limits = |options: &eframe::NativeOptions| match &options.wgpu_options.wgpu_setup {
            egui_wgpu::WgpuSetup::CreateNew(setup) => (setup.device_descriptor)(&adapter),
            _ => panic!("eframe creates the device"),
        }
        .required_limits;

        let mut options = eframe::NativeOptions::default();
        let egui = limits(&options);
        configure_device(&mut options);
        assert_eq!(
            limits(&options),
            wgpu::Limits {
                max_buffer_size: adapter.limits().max_buffer_size,
                max_storage_buffer_binding_size: adapter.limits().max_storage_buffer_binding_size,
                ..egui
            }
        );
    }
}
