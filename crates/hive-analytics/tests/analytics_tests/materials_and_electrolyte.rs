#[allow(unused_imports)]
use crate::common::*;
#[allow(unused_imports)]
use hive_analytics::*;
#[allow(unused_imports)]
use hive_core::*;

#[test]
fn materials_counts_cross_contacts_once_and_normalizes_the_axis_profiles() {
    use hive_analytics::{materials_morphology, MaterialsOptions};
    let mut snapshot = make_snapshot_from_positions(
        vec![
            [0.25, 1., 0.],
            [5., 1., 0.],
            [9.75, 1., 0.],
            [0.75, 1., 0.],
            [2.25, 1., 0.],
        ],
        false,
        BoundaryMode::Periodic,
        [10.; 3],
    );
    snapshot.types = vec![0, 0, 1, 1, 1];
    snapshot.species_names = vec!["A".into(), "B".into()].into();
    let options = MaterialsOptions {
        axis: 0,
        bins: 2,
        cutoff: 1.,
        ..Default::default()
    };
    let m = materials_morphology(&snapshot, options).unwrap();
    assert_eq!(m.pair_count, 2);
    assert_eq!(
        (m.coordination_a, m.coordination_b),
        (Some(1.), Some(2. / 3.))
    );
    assert_eq!(m.bins_a, [1, 1]);
    assert_eq!(m.bins_b, [2, 1]);
    assert!((m.overlap.unwrap() - 5. / 6.).abs() < 1e-12);
    assert_eq!(m.aggregate_count, None);
    let all = materials_morphology(
        &snapshot,
        MaterialsOptions {
            cutoff: 11.,
            ..options
        },
    )
    .unwrap();
    assert_eq!(all.pair_count, 6);

    snapshot.boundary = BoundaryMode::Reflect;
    let m = materials_morphology(&snapshot, options).unwrap();
    assert_eq!(m.pair_count, 1);
    let stacked = materials_morphology(&snapshot, MaterialsOptions { axis: 1, ..options }).unwrap();
    assert_eq!(stacked.overlap, Some(1.));
    snapshot.positions[0][0] = -1.;
    let outside = materials_morphology(&snapshot, options).unwrap();
    assert_eq!((outside.axis_min, outside.axis_length), (-1., 11.));
    assert_eq!(outside.bins_a.iter().sum::<usize>(), 2);
}

#[test]
fn materials_same_species_components_include_isolates_and_exclude_cutoff_equality() {
    use hive_analytics::{materials_morphology, MaterialsOptions};
    let mut s = make_snapshot_from_positions(
        vec![
            [0., 0., 0.],
            [0.75, 0., 0.],
            [1.5, 0., 0.],
            [5., 5., 0.],
            [6., 5., 0.],
        ],
        false,
        BoundaryMode::Reflect,
        [10.; 3],
    );
    s.species_names = vec!["A".into(), "B".into()].into();
    let options = MaterialsOptions {
        species_b: 0,
        cutoff: 1.,
        ..Default::default()
    };
    let m = materials_morphology(&s, options).unwrap();
    assert_eq!(m.pair_count, 2);
    assert_eq!(m.coordination_a, Some(4. / 5.));
    assert_eq!(m.coordination_b, m.coordination_a);
    assert_eq!((m.aggregate_count, m.largest_aggregate), (Some(3), Some(3)));
    assert_eq!(m.overlap, None);
    let missing = materials_morphology(
        &s,
        MaterialsOptions {
            species_b: 1,
            ..options
        },
    )
    .unwrap();
    assert_eq!(
        (missing.coordination_a, missing.coordination_b),
        (Some(0.), None)
    );
    assert_eq!(missing.overlap, None);
    assert!(materials_morphology(&s, MaterialsOptions { axis: 2, ..options }).is_err());
    assert!(materials_morphology(
        &s,
        MaterialsOptions {
            species_b: 2,
            ..options
        }
    )
    .is_err());
    assert!(materials_morphology(
        &s,
        MaterialsOptions {
            cutoff: f32::NAN,
            ..options
        }
    )
    .is_err());
    s.positions[1][0] = f32::NAN;
    assert!(materials_morphology(&s, options).is_err());
}

#[test]
fn materials_csv_identifies_original_snapshot_and_has_a_rectangular_slab_table() {
    use hive_analytics::export::write_materials_csv;
    use hive_analytics::{materials_morphology, MaterialsOptions};
    let mut s = make_snapshot_from_positions(
        vec![[1., 1., 1.], [1., 1., 4.]],
        true,
        BoundaryMode::Reflect,
        [8.; 3],
    );
    s.step = 125;
    s.types = vec![0, 1];
    s.species_names = vec!["HTL".into(), "ETL".into()].into();
    let m = materials_morphology(
        &s,
        MaterialsOptions {
            axis: 2,
            bins: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!((m.pair_count, m.overlap), (0, Some(0.)));
    let _tmp_dir = tempfile::tempdir().unwrap();
    let dir = _tmp_dir.path().to_path_buf();
    let path = dir.join("materials.csv");
    write_materials_csv(&path, &m).unwrap();
    let csv = std::fs::read_to_string(path).unwrap();
    let rows: Vec<_> = csv
        .lines()
        .map(|line| line.split(',').collect::<Vec<_>>())
        .collect();
    assert_eq!(rows.len(), 3);
    assert!(rows.iter().all(|r| r.len() == rows[0].len()));
    assert_eq!(rows[1][0], "125");
    assert_eq!(rows[1][5], "HTL");
    assert_eq!(rows[1][7], "ETL");
    assert_eq!(&rows[1][17..], &["z", "2", "0", "0", "4", "1", "0"]);
    assert_eq!(&rows[2][17..], &["z", "2", "1", "4", "8", "0", "1"]);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn catalytic_reaction_exports_species_counts_and_conversion_deltas() {
    use hive_analytics::{
        AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline, CachedObservables,
        RunProvenance,
    };
    use hive_core::{builtin_presets, parse_yaml_config, CpuSimulation, RuntimeOverrides};

    let preset = builtin_presets()
        .iter()
        .find(|p| p.id == "09_catalytic_reaction")
        .expect("09_catalytic_reaction preset");
    let cfg = parse_yaml_config(preset.yaml).expect("parse preset");
    let mut sim = CpuSimulation::new(&cfg, 42);

    let mut history = ThermoHistory::new(64);
    let snap0 = sim.snapshot();
    history.push(compute_thermo(&snap0, &cfg, sim.stats().sum_virial));

    for _ in 0..30 {
        sim.step(10);
        let snap = sim.snapshot();
        history.push(compute_thermo(&snap, &cfg, sim.stats().sum_virial));
    }

    let final_snap = sim.snapshot();
    let final_virial = sim.stats().sum_virial;
    let latest = history.latest().expect("latest thermo");
    assert_eq!(latest.per_species_counts.len(), 3);

    // Verify counts match final snapshot directly.
    let mut snap_counts = [0usize; 3];
    for &t in &final_snap.types {
        snap_counts[t as usize] += 1;
    }
    assert_eq!(latest.per_species_counts, snap_counts);
    assert!(
        latest.per_species_counts[1] > 0,
        "expected non-zero B product count after 300 CPU steps with seed 42"
    );

    let export_cfg = AnalyticsExportConfig::for_config(&cfg);
    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: "0.10.0".to_string(),
        seed: 42,
        preset_id: Some("09_catalytic_reaction".to_string()),
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });
    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: Some(&history),
        virial: Some(final_virial),
        msd_history: None,
        msd_origin_time: None,
        order_history: None,
        wall_secs: Some(0.1),
        export_config: export_cfg,
        provenance,
        cached: CachedObservables::default(),
        force_recompute: false,
    });

    let thermo_json = &bundle.summary_json["thermodynamics"];
    assert_eq!(
        thermo_json["species_counts"]["B"].as_u64(),
        Some(snap_counts[1] as u64)
    );
    assert_eq!(
        thermo_json["species_count_deltas"]["B"].as_i64(),
        Some(snap_counts[1] as i64 - history.points()[0].per_species_counts[1] as i64)
    );
    assert!(thermo_json["species_count_deltas"]["B"].as_i64().unwrap() > 0);
    assert!(thermo_json["species_count_deltas"]["A"].as_i64().unwrap() < 0);

    let _tmp_dir = tempfile::tempdir().unwrap();
    let dir = _tmp_dir.path().to_path_buf();
    bundle.write_bundle_dir(&dir).expect("write bundle");
    let csv = std::fs::read_to_string(dir.join("thermodynamics.csv")).expect("thermo csv");
    let header = csv.lines().next().expect("header");
    assert_eq!(
        header,
        "step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure,A_msqv,B_msqv,C_msqv,A_count,B_count,C_count"
    );
    let last_row: Vec<&str> = csv.lines().last().expect("last row").split(',').collect();
    assert_eq!(last_row[11], snap_counts[0].to_string());
    assert_eq!(last_row[12], snap_counts[1].to_string());
    assert_eq!(last_row[13], snap_counts[2].to_string());
}

#[test]
fn electrolyte_exports_species_msd_pair_shells_bonds_and_multi_pair_materials() {
    use hive_analytics::{
        AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline, CachedObservables,
        RunProvenance,
    };
    use hive_core::{builtin_presets, parse_yaml_config, CpuSimulation, RuntimeOverrides};

    let preset = builtin_presets()
        .iter()
        .find(|p| p.id == "15_electrolyte_dilute")
        .expect("15_electrolyte_dilute preset");
    let cfg = parse_yaml_config(preset.yaml).expect("parse preset");
    let mut sim = CpuSimulation::new(&cfg, 42);

    let mut history = ThermoHistory::new(64);
    let mut msd = MsdTracker::new();
    let snap0 = sim.snapshot();
    history.push(compute_thermo(&snap0, &cfg, sim.stats().sum_virial));
    msd.sample(&snap0);

    for _ in 0..12 {
        sim.step(10);
        let snap = sim.snapshot();
        history.push(compute_thermo(&snap, &cfg, sim.stats().sum_virial));
        msd.sample(&snap);
    }

    let final_snap = sim.snapshot();
    let export_cfg = AnalyticsExportConfig::for_config(&cfg);
    assert_eq!(export_cfg.params.materials_pairs.len(), 3);

    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: "0.10.0".to_string(),
        seed: 42,
        preset_id: Some("15_electrolyte_dilute".to_string()),
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });
    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: Some(&history),
        virial: Some(sim.stats().sum_virial),
        msd_history: Some(msd.history()),
        msd_origin_time: Some(msd.origin_time()),
        order_history: None,
        wall_secs: Some(0.1),
        export_config: export_cfg,
        provenance,
        cached: CachedObservables::default(),
        force_recompute: false,
    });

    // 1. Per-species MSD and DiffusionFit for Cation, Anion, Solvent.
    let latest_msd = bundle.msd_history.last().expect("latest msd");
    assert_eq!(latest_msd.per_species_msd.len(), 3);
    assert_eq!(latest_msd.per_species_diffusion.len(), 3);
    for sp in ["Cation", "Anion", "Solvent"] {
        assert!(
            bundle.summary_json["msd"]["per_species_diffusion"][sp]["d"].is_number(),
            "missing msd.per_species_diffusion.{sp}"
        );
        assert!(
            bundle.summary_json["statistics"]["per_species_diffusion"][sp]["d"].is_number(),
            "missing statistics.per_species_diffusion.{sp}"
        );
    }

    // 2. Partial-RDF shells in rdf.pair_shells and statistics.pair_rdf_shells.
    let pair_shells = bundle.summary_json["rdf"]["pair_shells"]
        .as_object()
        .expect("rdf.pair_shells object");
    assert!(!pair_shells.is_empty());
    assert!(pair_shells.contains_key("Solvent-Solvent"));
    assert!(pair_shells["Solvent-Solvent"]["first_peak_r"].is_number());
    assert_eq!(
        bundle.summary_json["rdf"]["pair_shells"],
        bundle.summary_json["statistics"]["pair_rdf_shells"]
    );

    // 3. Bonds present in summary.json and bonds.csv.
    assert!(bundle.bonds.is_some());
    assert!(bundle.summary_json["bonds"]["total_bonds"].is_number());

    // 4. Multi-pair morphology covers Cation-Anion, Cation-Solvent, Anion-Solvent while preserving `materials`.
    assert!(bundle.summary_json["materials"]["species_a_name"].is_string());
    let mp = bundle.summary_json["materials_pairs"]
        .as_array()
        .expect("materials_pairs array");
    assert_eq!(mp.len(), 3);
    let pair_labels: Vec<String> = mp
        .iter()
        .map(|entry| {
            format!(
                "{}-{}",
                entry["species_a_name"].as_str().unwrap(),
                entry["species_b_name"].as_str().unwrap()
            )
        })
        .collect();
    assert_eq!(
        pair_labels,
        vec!["Cation-Anion", "Cation-Solvent", "Anion-Solvent"]
    );

    let _tmp_dir = tempfile::tempdir().unwrap();
    let dir = _tmp_dir.path().to_path_buf();
    let manifest = bundle.write_bundle_dir(&dir).expect("write bundle");
    assert!(manifest
        .files
        .iter()
        .any(|f| f.dataset == "bonds" && f.path == "bonds.csv"));

    let msd_csv = std::fs::read_to_string(dir.join("msd.csv")).expect("msd.csv");
    let msd_header = msd_csv.lines().next().expect("msd header");
    assert_eq!(
        msd_header,
        "time,msd,diffusion_coeff,Cation_msd,Cation_diffusion_coeff,Anion_msd,Anion_diffusion_coeff,Solvent_msd,Solvent_diffusion_coeff"
    );

    let mat_csv = std::fs::read_to_string(dir.join("materials.csv")).expect("materials.csv");
    // All three pairs use simple identifiers. Escaping with embedded delimiters
    // and newlines is covered separately by the formula-neutralization fixture.
    let mut rows = mat_csv.lines();
    let header: Vec<&str> = rows.next().expect("materials header").split(',').collect();
    assert_eq!(
        &header[4..8],
        &["species_a_id", "species_a", "species_b_id", "species_b"]
    );
    assert_eq!(&header[18..20], &["slabs", "slab_index"]);
    assert_eq!(&header[22..], &["slab_count_a", "slab_count_b"]);
    assert_eq!(bundle.materials_pairs.len(), 3);
    for pair in &bundle.materials_pairs {
        assert_eq!(pair.options.bins, 24);
        for i in 0..pair.options.bins {
            let fields: Vec<&str> = rows.next().expect("one row per slab").split(',').collect();
            assert_eq!(fields.len(), header.len());
            assert_eq!(fields[4], pair.options.species_a.to_string());
            assert_eq!(fields[5], pair.species_a_name);
            assert_eq!(fields[6], pair.options.species_b.to_string());
            assert_eq!(fields[7], pair.species_b_name);
            assert_eq!(fields[9], pair.count_a.to_string());
            assert_eq!(fields[10], pair.count_b.to_string());
            assert_eq!(fields[11], pair.pair_count.to_string());
            assert_eq!(fields[18], "24");
            assert_eq!(fields[19], i.to_string());
            assert_eq!(fields[22], pair.bins_a[i].to_string());
            assert_eq!(fields[23], pair.bins_b[i].to_string());
        }
    }
    assert!(rows.next().is_none(), "unexpected extra material rows");
}

#[test]
fn mic_bond_summary_includes_periodic_wrapping_bonds_while_render_detect_bonds_filters_them() {
    use hive_analytics::{detect_bonds_mic, summarize_bonds};
    use hive_core::parse_yaml_config;

    let yaml = r##"
simulation:
  count: 3
  minGridSize: 4.0
  dT: 0.002
  maxVelocity: 10.0
  maxForce: 1000.0
  threeDimensions: false
  boundary: periodic
  size: { width: 20, height: 20, depth: 20 }
particles:
  silicon: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
bond_rules:
  - { pair: "silicon-silicon", cutoff: 2.75, style: solid, color: "#7dd3fc", radius: 0.24 }
"##;
    let cfg = parse_yaml_config(yaml).expect("parse yaml");
    // Particles 0 and 1 are bonded across the periodic x=0/20 boundary (MIC distance = 2.0).
    // Particles 1 and 2 are bonded in the interior (distance = 2.0).
    let mut snap = make_snapshot_from_positions(
        vec![[0.5, 10.0, 0.0], [18.5, 10.0, 0.0], [16.5, 10.0, 0.0]],
        false,
        BoundaryMode::Periodic,
        [20.0, 20.0, 20.0],
    );
    snap.species_names = vec!["silicon".to_string()].into();

    let render_bonds = detect_bonds(&snap, &cfg);
    assert_eq!(
        render_bonds.len(),
        1,
        "render detect_bonds must skip periodic wrap"
    );

    let mic_bonds = detect_bonds_mic(&snap, &cfg);
    assert_eq!(
        mic_bonds.len(),
        2,
        "detect_bonds_mic must include periodic wrap"
    );

    let summary = summarize_bonds(&snap, &cfg);
    assert_eq!(summary.total_bonds, 2);
    assert_eq!(summary.periodic_wrapping_bonds, 1);
    assert!((summary.mean_length.unwrap() - 2.0).abs() < 1e-5);
    assert_eq!(summary.per_pair.len(), 1);
    assert_eq!(summary.per_pair[0].pair, "silicon-silicon");
    assert_eq!(summary.per_pair[0].count, 2);
}

#[test]
fn non_finite_per_species_msd_rejected_by_summary_and_csv() {
    use hive_analytics::{
        AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline, CachedObservables,
        RunProvenance,
    };
    use hive_core::{builtin_presets, parse_yaml_config, CpuSimulation, RuntimeOverrides};

    let preset = &builtin_presets()[0];
    let mut cfg = parse_yaml_config(preset.yaml).expect("parse preset");
    cfg.simulation.count = 16;
    let sim = CpuSimulation::new(&cfg, 7);
    let snap = sim.snapshot();
    let mut history = ThermoHistory::new(8);
    history.push(compute_thermo(&snap, &cfg, 0.0));

    let bad_msd = vec![MsdPoint {
        time: 0.1,
        msd: 1.0,
        diffusion_coeff: 0.1,
        per_species_msd: vec![1.0, f32::NAN],
        per_species_diffusion: vec![0.1, 0.1],
    }];

    let _tmp_dir = tempfile::tempdir().unwrap();
    let dir = _tmp_dir.path().to_path_buf();
    std::fs::create_dir_all(&dir).unwrap();
    assert!(write_msd_csv(&dir.join("msd.csv"), &bad_msd, &cfg.species_names()).is_err());

    let export_cfg = AnalyticsExportConfig::for_config(&cfg);
    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: "0.10.0".to_string(),
        seed: 7,
        preset_id: None,
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });
    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &snap,
        thermo_history: Some(&history),
        virial: Some(0.0),
        msd_history: Some(&bad_msd),
        msd_origin_time: Some(0.0),
        order_history: None,
        wall_secs: None,
        export_config: export_cfg,
        provenance,
        cached: CachedObservables::default(),
        force_recompute: false,
    });
    let err = bundle
        .write_summary_json(&dir.join("summary.json"))
        .expect_err("NaN per_species_msd must fail summary validation");
    assert!(err.to_string().contains("per_species_msd"));
}
