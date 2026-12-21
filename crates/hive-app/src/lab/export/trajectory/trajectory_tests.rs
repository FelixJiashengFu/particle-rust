use super::*;
use crate::lab::load::load_trajectory_file;
use hive_analytics::write_extended_xyz_trajectory;
use hive_core::{find_preset, parse_yaml_config, serialize_yaml_config, CpuSimulation};

#[test]
fn write_trajectory_bundle_round_trip_csv_and_json_integrity() {
    let cfg = parse_yaml_config(find_preset("21").unwrap().yaml).unwrap();
    let mut sim = CpuSimulation::new(&cfg, 7);
    let mut snaps = Vec::with_capacity(5);
    for i in 0..5 {
        if i > 0 {
            sim.step(5);
        }
        snaps.push(sim.snapshot());
    }
    let refs: Vec<_> = snaps.iter().collect();
    let dir = tempfile::tempdir().unwrap();
    let xyz_path = dir.path().join("run.xyz");
    write_extended_xyz_trajectory(&xyz_path, &refs, &cfg).unwrap();
    let loaded = load_trajectory_file(&xyz_path).unwrap();

    let active_idx = 2;
    let reference_idx = Some(1);
    let active_obs = Arc::new(
        worker::captured_observation(
            &loaded.frames[active_idx],
            Some(&loaded.frames[1]),
            &loaded.plan,
        )
        .unwrap(),
    );
    let yaml = serialize_yaml_config(&loaded.cfg).unwrap();
    // Leave most cached_readings empty so the export worker completes them.
    let cached_readings = vec![None; loaded.frames.len()];
    let input = TrajectoryExportInput {
        name: loaded.cfg.name.clone(),
        yaml: yaml.clone(),
        cfg: (*loaded.cfg).clone(),
        plan: loaded.plan.clone(),
        frames: loaded.frames.clone(),
        thermo_history: loaded.thermo_history.clone(),
        cached_readings,
        active_idx,
        reference_idx,
        active_obs: Arc::clone(&active_obs),
        source_preset: None,
        source_path: loaded.source_path.clone(),
    };

    let out_dir = dir.path().join("bundle");
    write_trajectory_bundle(&input, &out_dir, &|_, _| true).unwrap();

    for expected in [
        "frames.csv",
        "thermo_trace.csv",
        "sites.csv",
        "modes.csv",
        "trajectory.json",
        "crystal.yml",
    ] {
        assert!(out_dir.join(expected).is_file(), "missing {expected}");
    }

    let meta: TrajectoryMetadata =
        serde_json::from_slice(&fs::read(out_dir.join("trajectory.json")).unwrap()).unwrap();
    assert_eq!(meta.frame_count, 5);
    assert_eq!(meta.complete_frames, 5);
    assert_eq!(meta.incomplete_frames, 0);
    assert_eq!(meta.active_frame_index, active_idx);
    assert_eq!(meta.active_step, loaded.frames[active_idx].step);
    assert_eq!(meta.reference_frame_index, Some(1));
    assert_eq!(meta.reference_step, Some(loaded.frames[1].step));
    assert_eq!(meta.input_config_sha256, sha256_hex(yaml.as_bytes()));

    let frames_csv = fs::read_to_string(out_dir.join("frames.csv")).unwrap();
    let mut lines = frames_csv.lines();
    let header = lines.next().unwrap();
    for m in Metric::ALL {
        assert!(header.contains(m.key()), "frames.csv missing {}", m.key());
    }
    assert_eq!(lines.count(), 5);

    let thermo_csv = fs::read_to_string(out_dir.join("thermo_trace.csv")).unwrap();
    assert_eq!(thermo_csv.lines().count(), 6);

    let sites_csv = fs::read_to_string(out_dir.join("sites.csv")).unwrap();
    assert_eq!(sites_csv.lines().count(), active_obs.map.sites.len() + 1);

    let modes_csv = fs::read_to_string(out_dir.join("modes.csv")).unwrap();
    let expected_modes = active_obs.plane.as_ref().map_or(0, |p| p.points.len());
    assert_eq!(modes_csv.lines().count(), expected_modes + 1);

    let exported_yaml = fs::read_to_string(out_dir.join("crystal.yml")).unwrap();
    assert!(parse_yaml_config(&exported_yaml).is_ok());
}

#[test]
fn write_trajectory_bundle_single_frame_and_atomic_cancellation() {
    let cfg = parse_yaml_config(find_preset("21").unwrap().yaml).unwrap();
    let plan = Plan::new(&cfg);
    let snap = CpuSimulation::new(&cfg, 7).snapshot();
    let obs = Arc::new(Observation::from_snapshot(&snap, None, &plan).unwrap());
    let yaml = serialize_yaml_config(&cfg).unwrap();
    let mut thermo = ThermoHistory::new(1);
    thermo.push(hive_analytics::compute_thermo(&snap, &cfg, 0.0));

    let single_input = TrajectoryExportInput {
        name: cfg.name.clone(),
        yaml: yaml.clone(),
        cfg: cfg.clone(),
        plan: plan.clone(),
        frames: Vec::new(),
        thermo_history: thermo.clone(),
        cached_readings: Vec::new(),
        active_idx: 0,
        reference_idx: None,
        active_obs: Arc::clone(&obs),
        source_preset: Some("21_graphene".into()),
        source_path: None,
    };

    let dir = tempfile::tempdir().unwrap();
    let single_out = dir.path().join("single-bundle");
    write_trajectory_bundle(&single_input, &single_out, &|_, _| true).unwrap();
    let meta: TrajectoryMetadata =
        serde_json::from_slice(&fs::read(single_out.join("trajectory.json")).unwrap()).unwrap();
    assert_eq!(meta.frame_count, 1);
    assert_eq!(meta.complete_frames, 1);
    assert_eq!(meta.source_preset.as_deref(), Some("21_graphene"));

    // Cancellation during multi-frame export must leave no partial output directory.
    let mut multi_input = single_input;
    multi_input.frames = vec![Arc::new(snap.clone()), Arc::new(snap)];
    let cancelled_out = dir.path().join("cancelled-bundle");
    let err = write_trajectory_bundle(&multi_input, &cancelled_out, &|_, _| false);
    assert!(err.is_err());
    assert!(
        !cancelled_out.exists(),
        "failed/cancelled export must not publish a partial directory"
    );
}
