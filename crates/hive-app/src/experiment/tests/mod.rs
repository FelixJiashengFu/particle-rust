mod audit_and_reports;
mod bonds_and_pairs;
mod compare;
mod health;
mod report;
mod sweep_cpu;
mod sweep_gpu_and_parity;
mod sweep_limits;
mod sweep_records;
mod sweep_table;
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
    // ULP noise by ~1/T. In a run of a few steps, *.drift_err measures little but that noise.
    if key.ends_with(".drift") {
        1e-3 + 1e-3 * expected.abs()
    } else if key.ends_with(".drift_err") {
        1e-2 + 1e-2 * expected.abs()
    } else {
        1e-4 + 1e-4 * expected.abs()
    }
}

/// Runs one job and reads back what the aggregation of a sweep would see.
pub(super) fn execute_and_read(
    ctx: &super::sweep::SweepExecContext<'_>,
    job: &super::sweep::SweepJob,
    gpu: Option<&mut hive_gpu::GpuSimulation>,
) -> anyhow::Result<super::sweep::SweepRunOutcome> {
    super::sweep::execute_sweep_job(ctx, job, gpu)?;
    super::sweep::SweepRunOutcome::read(&job.out_path)
}

/// A job that writes its summary to `out_path` and the series next to it.
pub(super) fn plain_job(
    out_path: std::path::PathBuf,
    condition_index: usize,
    seed: u64,
    applied_overrides: std::collections::BTreeMap<String, f32>,
    steps: u64,
) -> super::sweep::SweepJob {
    super::sweep::SweepJob {
        condition_index,
        seed,
        params: applied_overrides.clone(),
        applied_overrides,
        steps,
        thermo_csv_path: out_path.with_extension("csv"),
        out_path,
        bundle_dir: None,
        materials_csv_path: None,
        xyz_path: None,
    }
}
