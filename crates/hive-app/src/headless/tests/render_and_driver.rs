use std::fs;

use hive_analytics::OrderCutoffCache;
use hive_core::{parse_yaml_config, RuntimeOverrides};

use super::super::{
    cmd_render, cmd_run, drive_headless_simulation, HeadlessDriverOptions, SimBackend,
};
use super::{cpu_run_args, SMALL_TEST_CONFIG_YAML};
use crate::choices::{BackdropChoice, CameraPresetChoice, ColorModeChoice, ColormapChoice};
use crate::cli::{BackendChoice, ConfigSourceArgs, FrameSelector, RenderArgs};

#[test]
fn cmd_render_from_xyz_snapshot_and_frame_error() {
    let dir = tempfile::tempdir().expect("create temp test dir");
    let cfg_path = dir.path().join("small.yml");
    fs::write(&cfg_path, SMALL_TEST_CONFIG_YAML).expect("write config");

    let xyz_path = dir.path().join("traj.xyz");
    let mut run_args = cpu_run_args(cfg_path, 10, dir.path().join("unused.json"));
    run_args.out_json = None;
    run_args.out_xyz = Some(xyz_path.clone());
    run_args.xyz_every = Some(5);
    cmd_run(run_args).expect("generate trajectory for render");

    // Out-of-range --frame must fail before GPU init and print frame count (3)
    let out_err = cmd_render(RenderArgs {
        source: ConfigSourceArgs::default(),
        config_file: None,
        from_xyz: Some(xyz_path.clone()),
        frame: Some(FrameSelector::Index(10)),
        steps: 500,
        out: dir.path().join("never.png"),
        width: 160,
        height: 120,
        color_mode: ColorModeChoice::Cluster,
        colormap: ColormapChoice::Viridis,
        bonds: false,
        seed: 42,
        camera: None,
        backdrop: BackdropChoice::Solid,
        theme: Some("nebula".to_string()),
        set: Vec::new(),
    })
    .unwrap_err()
    .to_string();
    assert!(
        out_err.contains("3"),
        "expected out-of-range frame error to print frame count 3, got: {out_err}"
    );

    // Render frame 1 to PNG (skips cleanly if no GPU/software adapter is present)
    let png_path = dir.path().join("frame1.png");
    let res = cmd_render(RenderArgs {
        source: ConfigSourceArgs::default(),
        config_file: None,
        from_xyz: Some(xyz_path),
        frame: Some(FrameSelector::Index(1)),
        steps: 500,
        out: png_path.clone(),
        width: 160,
        height: 120,
        color_mode: ColorModeChoice::Cluster,
        colormap: ColormapChoice::Viridis,
        bonds: false,
        seed: 42,
        camera: Some(CameraPresetChoice::Xy),
        backdrop: BackdropChoice::Solid,
        theme: Some("nebula".to_string()),
        set: Vec::new(),
    });
    match res {
        Ok(()) => {
            let bytes = fs::read(&png_path).expect("read rendered png");
            assert!(
                bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
                "rendered file should be a valid PNG"
            );
        }
        Err(err) => {
            let msg = format!("{err:#}");
            assert!(
                msg.contains("No suitable GPU") || msg.contains("adapter"),
                "unexpected cmd_render --from-xyz error: {msg}"
            );
        }
    }
}

#[test]
fn drive_headless_simulation_avoids_duplicate_final_readback_and_uses_scalar_fast_path() {
    let single_yaml = r#"
simulation:
  count: 32
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 1.2
  size: { width: 28, height: 28, depth: 28 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.5, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 0.5 }
"#;
    let single_cfg = parse_yaml_config(single_yaml).expect("parse single-species config");
    let overrides = RuntimeOverrides::default();

    // 1. Single-species thermo-only: uses 16-byte stats fast path for intermediate samples
    //    (steps 0, 5, 10, 15) and exactly 1 full readback at final step 20 (no duplicate).
    let mut sim_scalar = SimBackend::try_new(&single_cfg, BackendChoice::Cpu, 77, &overrides)
        .expect("create scalar sim");
    let out_scalar = drive_headless_simulation(
        &mut sim_scalar,
        &single_cfg,
        &HeadlessDriverOptions {
            xyz_clusters: None,
            steps: 20,
            thermo_every: Some(5),
            order_every: None,
            need_thermo: true,
            need_msd: false,
            record_order_history: false,
            max_heavy_particles: 1000,
            out_xyz: None,
            xyz_stride: None,
        },
    )
    .expect("scalar drive_headless_simulation");
    assert_eq!(out_scalar.stats_only_readbacks, 4);
    assert_eq!(out_scalar.full_readbacks, 1);
    assert_eq!(out_scalar.history.len(), 5);
    assert_eq!(out_scalar.final_snap.step, 20);

    // 2. Single-species with MSD enabled: uses full batched readbacks at steps 0, 5, 10, 15, 20
    //    and reuses step 20 after the loop (5 full readbacks total, never 6).
    let mut sim_full = SimBackend::try_new(&single_cfg, BackendChoice::Cpu, 77, &overrides)
        .expect("create full sim");
    let out_full = drive_headless_simulation(
        &mut sim_full,
        &single_cfg,
        &HeadlessDriverOptions {
            xyz_clusters: None,
            steps: 20,
            thermo_every: Some(5),
            order_every: None,
            need_thermo: true,
            need_msd: true,
            record_order_history: false,
            max_heavy_particles: 1000,
            out_xyz: None,
            xyz_stride: None,
        },
    )
    .expect("full drive_headless_simulation");
    assert_eq!(out_full.stats_only_readbacks, 0);
    assert_eq!(out_full.full_readbacks, 5);
    assert_eq!(out_full.history.len(), 5);
    assert_eq!(out_full.msd.history().len(), 5);
    assert_eq!(out_full.final_snap.step, 20);

    // Scalar fast path thermo history must match full snapshot thermo history.
    for (a, b) in out_scalar
        .history
        .points()
        .iter()
        .zip(out_full.history.points().iter())
    {
        assert_eq!(a.step, b.step);
        assert!((a.time - b.time).abs() <= 1e-12);
        assert_eq!(a.per_species_msqv.len(), 1);
        assert_eq!(b.per_species_msqv.len(), 1);
        for (va, vb, label) in [
            (a.kinetic_energy, b.kinetic_energy, "ke"),
            (a.potential_energy, b.potential_energy, "pe"),
            (a.total_energy, b.total_energy, "etot"),
            (a.temperature, b.temperature, "temp"),
            (a.msqv, b.msqv, "msqv"),
            (a.pressure, b.pressure, "pressure"),
            (a.per_species_msqv[0], b.per_species_msqv[0], "sp0_msqv"),
        ] {
            let tol = 1e-5 * va.abs().max(vb.abs()).max(1.0);
            assert!(
                (va - vb).abs() <= tol,
                "step {} {label}: scalar={va} vs full={vb}",
                a.step
            );
        }
    }

    // 3. Multi-species thermo-only falls back to full readbacks (to populate per_species_msqv)
    //    and still performs no duplicate final-step readback.
    let multi_yaml = r#"
simulation:
  count: 32
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 1.2
  size: { width: 28, height: 28, depth: 28 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
  B: { color: "f97316", radius: 1.0, mass: 2.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 0.5 }
    A-B: { sigma: 2.0, epsilon: 0.5 }
    B-B: { sigma: 2.0, epsilon: 0.5 }
"#;
    let multi_cfg = parse_yaml_config(multi_yaml).expect("parse multi-species config");
    let mut sim_multi = SimBackend::try_new(&multi_cfg, BackendChoice::Cpu, 77, &overrides)
        .expect("create multi sim");
    let out_multi = drive_headless_simulation(
        &mut sim_multi,
        &multi_cfg,
        &HeadlessDriverOptions {
            xyz_clusters: None,
            steps: 20,
            thermo_every: Some(5),
            order_every: None,
            need_thermo: true,
            need_msd: false,
            record_order_history: false,
            max_heavy_particles: 1000,
            out_xyz: None,
            xyz_stride: None,
        },
    )
    .expect("multi-species drive_headless_simulation");
    assert_eq!(out_multi.stats_only_readbacks, 0);
    assert_eq!(out_multi.full_readbacks, 5);
    assert!(out_multi
        .history
        .points()
        .iter()
        .all(|pt| pt.per_species_msqv.len() == 2));

    // 4. When the final step was not sampled in-loop (e.g. xyz_stride=10, steps=25),
    //    one final readback runs after the loop.
    let dir = tempfile::tempdir().expect("create temp test dir");
    let xyz_path = dir.path().join("traj.xyz");
    let mut sim_xyz = SimBackend::try_new(&single_cfg, BackendChoice::Cpu, 77, &overrides)
        .expect("create xyz sim");
    let out_xyz = drive_headless_simulation(
        &mut sim_xyz,
        &single_cfg,
        &HeadlessDriverOptions {
            xyz_clusters: None,
            steps: 25,
            thermo_every: None,
            order_every: None,
            need_thermo: false,
            need_msd: false,
            record_order_history: false,
            max_heavy_particles: 1000,
            out_xyz: Some(&xyz_path),
            xyz_stride: Some(10),
        },
    )
    .expect("xyz drive_headless_simulation");
    // Steps 0, 10, 20 in loop + 1 final readback at step 25.
    assert_eq!(out_xyz.full_readbacks, 4);
    assert_eq!(out_xyz.stats_only_readbacks, 0);
    assert_eq!(out_xyz.final_snap.step, 25);
    assert_eq!(out_xyz.last_xyz_step, Some(20));
}

#[test]
fn record_order_sample_uses_cutoff_estimator_and_produces_monotonic_curves() {
    let cfg = parse_yaml_config(SMALL_TEST_CONFIG_YAML).expect("parse test config");
    let mut sim = SimBackend::try_new(&cfg, BackendChoice::Cpu, 13, &RuntimeOverrides::default())
        .expect("create cpu sim");

    let mut direct_history = Vec::new();
    for step in 0..=4 {
        if step > 0 {
            sim.step(5);
        }
        let (snap, _) = sim.snapshot_with_stats().expect("snapshot");
        let expected = hive_analytics::compute_primary_global_order(&snap, None) as f64;
        OrderCutoffCache::new().record_sample(&mut direct_history, &snap, 20_000);
        let recorded = direct_history.last().expect("recorded sample");
        assert!((recorded[0] - snap.sim_time).abs() <= 1e-12);
        assert!(recorded[1].is_finite());
        assert_eq!(
                recorded[1], expected,
                "record_order_sample must use compute_primary_global_order(snap, None) without compute_rdf"
            );
    }
    assert_eq!(direct_history.len(), 5);
    for win in direct_history.windows(2) {
        assert!(
            win[1][0] > win[0][0],
            "timestamps must be strictly increasing: {} <= {}",
            win[1][0],
            win[0][0]
        );
    }

    // Respects max_heavy_particles guard.
    let (snap, _) = sim.snapshot_with_stats().expect("snapshot");
    let mut guarded_history = Vec::new();
    OrderCutoffCache::new().record_sample(
        &mut guarded_history,
        &snap,
        snap.len().saturating_sub(1),
    );
    assert!(guarded_history.is_empty());

    // End-to-end --include-curves and --out-dir produce finite, monotonically timestamped curves.
    let dir = tempfile::tempdir().expect("create temp test dir");
    let cfg_path = dir.path().join("small.yml");
    std::fs::write(&cfg_path, SMALL_TEST_CONFIG_YAML).expect("write test config");

    let curves_path = dir.path().join("curves.json");
    let mut curves_args = cpu_run_args(cfg_path.clone(), 20, curves_path.clone());
    curves_args.include_curves = true;
    cmd_run(curves_args).expect("include-curves cmd_run should succeed");

    let curves_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&curves_path).expect("read curves.json"))
            .expect("parse curves.json");
    let rows = curves_json["curves"]["order_history"]
        .as_array()
        .expect("curves.order_history array");
    assert_eq!(rows.len(), 21);
    let mut prev_t = f64::NEG_INFINITY;
    for row in rows {
        let t = row[0].as_f64().expect("curve time");
        let val = row[1].as_f64().expect("curve value");
        assert!(t.is_finite() && val.is_finite());
        assert!(
            t > prev_t,
            "expected strictly increasing times: {t} <= {prev_t}"
        );
        prev_t = t;
    }
    let latest = curves_json["order_history"]["latest"]["value"]
        .as_f64()
        .expect("latest value");
    let psi6 = curves_json["order_parameters"]["psi6_global"]
        .as_f64()
        .expect("psi6_global");
    assert!((latest - psi6).abs() <= 1e-6);

    let bundle_dir = dir.path().join("bundle");
    let mut dir_args = cpu_run_args(cfg_path, 20, dir.path().join("unused.json"));
    dir_args.out_json = None;
    dir_args.out_dir = Some(bundle_dir.clone());
    cmd_run(dir_args).expect("out-dir cmd_run should succeed");

    let order_csv = std::fs::read_to_string(bundle_dir.join("order_history.csv"))
        .expect("read order_history.csv");
    let mut csv_prev_t = f64::NEG_INFINITY;
    let mut csv_count = 0usize;
    for line in order_csv
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("time,") && !l.is_empty())
    {
        let mut parts = line.split(',');
        let t: f64 = parts.next().expect("csv time").parse().expect("parse time");
        let v: f64 = parts
            .next()
            .expect("csv value")
            .parse()
            .expect("parse value");
        assert!(t.is_finite() && v.is_finite());
        assert!(t > csv_prev_t, "CSV timestamps must be strictly increasing");
        csv_prev_t = t;
        csv_count += 1;
    }
    assert_eq!(csv_count, 21);
}
