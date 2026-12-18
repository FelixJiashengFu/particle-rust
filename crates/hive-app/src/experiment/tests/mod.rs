mod audit_and_reports;
mod bonds_and_pairs;
mod compare_stats;
mod compare_validation;
mod report;
mod sweep_cpu;
mod sweep_gpu_and_parity;
mod sweep_provenance;
mod symlink_containment;
mod unit;
mod validation_and_csv;

pub(super) fn headless_gpu_available() -> bool {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    hive_gpu::engine::request_headless_adapter(&instance).is_ok()
}

pub(super) fn observable_parity_tol(key: &str, expected: f64) -> f64 {
    // Spatial-grid scatter uses atomicAdd across workgroups, so f32 force/energy
    // summation order can vary by a few ULPs between GPU runs. Slope observables
    // (*.drift) divide energy deltas by short simulation times, amplifying that
    // ULP noise by ~1/T.
    if key.ends_with(".drift") {
        1e-3 + 1e-3 * expected.abs()
    } else {
        1e-4 + 1e-4 * expected.abs()
    }
}
