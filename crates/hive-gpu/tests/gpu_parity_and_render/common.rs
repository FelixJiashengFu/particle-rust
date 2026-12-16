use hive_core::{parse_yaml_config, CpuSimulation, ValidatedConfig};
use hive_gpu::GpuSimulation;

pub(crate) fn compare_gpu_vs_cpu_parity(
    yaml: &str,
    steps: u32,
    seed: u64,
    pos_tol: f32,
    energy_tol: f32,
) {
    let cfg = ValidatedConfig::try_from(parse_yaml_config(yaml).expect("valid yaml"))
        .expect("validated yaml");
    let mut cpu = CpuSimulation::new(&cfg, seed);
    let mut gpu = GpuSimulation::new_headless(&cfg, seed).expect("GPU headless init");

    // Step 0 initial force & energy parity (match by orig_id since CpuSimulation keeps spatial-cell order)
    let cpu_s0 = cpu.snapshot();
    let gpu_s0 = gpu.readback_snapshot().expect("t=0 GPU snapshot");
    assert_eq!(cpu_s0.len(), gpu_s0.len());
    let mut cpu0_by_orig = vec![0usize; cpu_s0.len()];
    for (idx, &oid) in cpu_s0.orig_ids.iter().enumerate() {
        cpu0_by_orig[oid as usize] = idx;
    }
    for g_idx in 0..gpu_s0.len() {
        let oid = gpu_s0.orig_ids[g_idx] as usize;
        let c_idx = cpu0_by_orig[oid];
        for d in 0..3 {
            let df = (cpu_s0.forces[c_idx][d] - gpu_s0.forces[g_idx][d]).abs();
            assert!(
                df < 1e-2 + 1e-3 * cpu_s0.forces[c_idx][d].abs(),
                "t=0 force mismatch at orig_id {oid} axis {d}: cpu={} gpu={}",
                cpu_s0.forces[c_idx][d],
                gpu_s0.forces[g_idx][d]
            );
        }
        let dpe = (cpu_s0.potential_energies[c_idx] - gpu_s0.potential_energies[g_idx]).abs();
        assert!(
            dpe < 1e-2 + 1e-3 * cpu_s0.potential_energies[c_idx].abs(),
            "t=0 PE mismatch at orig_id {oid}: cpu={} gpu={}",
            cpu_s0.potential_energies[c_idx],
            gpu_s0.potential_energies[g_idx]
        );
    }

    cpu.step(steps);
    gpu.step(steps);

    let cpu_snap = cpu.snapshot();
    let gpu_snap = gpu.readback_snapshot().expect("GPU snapshot");
    let cpu_stats = cpu.stats();
    let gpu_stats = gpu.readback_stats().expect("GPU stats");

    let n = cpu_snap.len();
    // Map CPU snapshot by orig_id (CpuSimulation keeps cell-sorted order)
    let mut cpu_by_orig = vec![0usize; n];
    for (idx, &oid) in cpu_snap.orig_ids.iter().enumerate() {
        cpu_by_orig[oid as usize] = idx;
    }

    let mut max_pos_err = 0.0f32;
    let mut max_unwrapped_err = 0.0f32;
    for g_idx in 0..n {
        let oid = gpu_snap.orig_ids[g_idx] as usize;
        let c_idx = cpu_by_orig[oid];
        let delta = cpu_snap.min_image_delta(cpu_snap.positions[c_idx], gpu_snap.positions[g_idx]);
        let err = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        assert!(
            err.is_finite(),
            "Non-finite position delta at orig_id {oid}"
        );
        max_pos_err = max_pos_err.max(err);

        let cu = cpu_snap.unwrapped_positions[c_idx];
        let gu = gpu_snap.unwrapped_positions[g_idx];
        let udx = cu[0] - gu[0];
        let udy = cu[1] - gu[1];
        let udz = cu[2] - gu[2];
        let uerr = (udx * udx + udy * udy + udz * udz).sqrt();
        assert!(
            uerr.is_finite(),
            "Non-finite unwrapped position delta at orig_id {oid}"
        );
        max_unwrapped_err = max_unwrapped_err.max(uerr);
    }
    assert!(
        max_pos_err < pos_tol,
        "Max position error {max_pos_err} exceeded tol {pos_tol} after {steps} steps"
    );
    assert!(
        max_unwrapped_err < pos_tol,
        "Max unwrapped position error {max_unwrapped_err} exceeded tol {pos_tol} after {steps} steps"
    );

    let virial_err = (cpu_stats.sum_virial - gpu_stats.sum_virial).abs();
    assert!(
        virial_err <= 1e-2 + energy_tol * cpu_stats.sum_virial.abs().max(1.0),
        "Virial mismatch: cpu={} gpu={}",
        cpu_stats.sum_virial,
        gpu_stats.sum_virial
    );
    let ke_err = (cpu_stats.sum_ke - gpu_stats.sum_ke).abs();
    let pe_err = (cpu_stats.sum_pe - gpu_stats.sum_pe).abs();
    assert!(
        ke_err <= energy_tol * cpu_stats.sum_ke.abs().max(1.0),
        "KE mismatch: cpu={} gpu={}",
        cpu_stats.sum_ke,
        gpu_stats.sum_ke
    );
    assert!(
        pe_err <= energy_tol * cpu_stats.sum_pe.abs().max(1.0),
        "PE mismatch: cpu={} gpu={}",
        cpu_stats.sum_pe,
        gpu_stats.sum_pe
    );
}

pub(crate) fn assert_snapshots_match(
    actual: &hive_core::ParticleSnapshot,
    expected: &hive_core::ParticleSnapshot,
    label: &str,
) {
    assert_eq!(actual.step, expected.step, "{label}: step mismatch");
    assert_eq!(
        actual.sim_time, expected.sim_time,
        "{label}: sim_time mismatch"
    );
    assert_eq!(actual.len(), expected.len(), "{label}: count mismatch");
    assert_eq!(
        actual.orig_ids, expected.orig_ids,
        "{label}: orig_ids mismatch"
    );
    assert_eq!(actual.types, expected.types, "{label}: types mismatch");
    let check_vec3 = |a: &[[f32; 3]], b: &[[f32; 3]], field: &str| {
        for (i, (u, v)) in a.iter().zip(b.iter()).enumerate() {
            for d in 0..3 {
                let tol = 1e-5 + 1e-5 * v[d].abs();
                assert!(
                    (u[d] - v[d]).abs() <= tol,
                    "{label}: {field}[{i}][{d}] mismatch: actual={} expected={}",
                    u[d],
                    v[d]
                );
            }
        }
    };
    check_vec3(&actual.positions, &expected.positions, "positions");
    check_vec3(&actual.velocities, &expected.velocities, "velocities");
    check_vec3(&actual.forces, &expected.forces, "forces");
    for (i, (&u, &v)) in actual
        .potential_energies
        .iter()
        .zip(expected.potential_energies.iter())
        .enumerate()
    {
        let tol = 1e-5 + 1e-5 * v.abs();
        assert!(
            (u - v).abs() <= tol,
            "{label}: potential_energies[{i}] mismatch: actual={u} expected={v}"
        );
    }
}

pub(crate) fn assert_stats_match(
    actual: hive_gpu::GpuStatsOut,
    expected: hive_gpu::GpuStatsOut,
    label: &str,
) {
    for (name, a, e) in [
        ("sum_v2", actual.sum_v2, expected.sum_v2),
        ("sum_ke", actual.sum_ke, expected.sum_ke),
        ("sum_pe", actual.sum_pe, expected.sum_pe),
        ("sum_virial", actual.sum_virial, expected.sum_virial),
    ] {
        let tol = 1e-4 + 1e-5 * e.abs();
        assert!(
            (a - e).abs() <= tol,
            "{label}: {name} mismatch: actual={a} expected={e}"
        );
    }
}
