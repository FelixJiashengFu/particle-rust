use hive_analytics::{
    compute_rdf, compute_thermo, compute_velocity_histogram, pair_rdf_shells,
    pair_structure_factors, AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline,
    AnalyticsParams, CachedObservables, RunProvenance, RunProvenanceInit, ThermoHistory,
};
use hive_core::{
    BoundaryMode, BoxSize, ParticleDef, ParticleSnapshot, RuntimeOverrides, SimulationConfig,
    SpeciesSpec,
};
use tempfile::tempdir;

fn make_two_species_config(is_3d: bool, name_a: &str, name_b: &str) -> SimulationConfig {
    let mut cfg = SimulationConfig::default();
    cfg.simulation.three_dimensions = is_3d;
    cfg.simulation.boundary = BoundaryMode::Periodic;
    cfg.simulation.size = BoxSize {
        width: 20.0,
        height: 20.0,
        depth: 20.0,
    };
    cfg.particles = vec![
        SpeciesSpec {
            name: name_a.to_string(),
            def: ParticleDef {
                mass: 1.0,
                radius: 0.5,
                ..Default::default()
            },
        },
        SpeciesSpec {
            name: name_b.to_string(),
            def: ParticleDef {
                mass: 4.0,
                radius: 0.6,
                ..Default::default()
            },
        },
    ];
    cfg
}

fn make_two_species_snapshot(is_3d: bool, name_a: &str, name_b: &str) -> ParticleSnapshot {
    let mut positions = Vec::new();
    let mut unwrapped_positions = Vec::new();
    let mut velocities = Vec::new();
    let mut types = Vec::new();
    let mut orig_ids = Vec::new();

    let mut id = 0u32;
    for ix in 0..8 {
        for iy in 0..8 {
            let sp = (ix + iy) % 2;
            let x = 2.0 + ix as f32 * 2.2;
            let y = 2.0 + iy as f32 * 2.2;
            let z = if is_3d {
                2.0 + ((ix * 3 + iy) % 4) as f32 * 3.5
            } else {
                0.0
            };
            // Light species (m=1) moves ~2x faster than heavy species (m=4) at same T.
            let speed_scale = if sp == 0 { 2.0 } else { 1.0 };
            let vx = speed_scale * (0.5 + 0.25 * (ix % 4) as f32);
            let vy = speed_scale * (0.4 + 0.2 * (iy % 4) as f32);
            let vz = if is_3d {
                speed_scale * (0.3 + 0.15 * ((ix + iy) % 3) as f32)
            } else {
                0.0
            };
            positions.push([x, y, z]);
            unwrapped_positions.push([x, y, z]);
            velocities.push([vx, vy, vz]);
            types.push(sp as u32);
            orig_ids.push(id);
            id += 1;
        }
    }
    let n = id as usize;
    ParticleSnapshot {
        positions,
        velocities,
        forces: vec![[0.0; 3]; n],
        potential_energies: vec![0.0; n],
        unwrapped_positions,
        types,
        orig_ids,
        local_counts: vec![0.0; n],
        cluster_ids: None,
        step: 100,
        sim_time: 1.0,
        box_size: [20.0, 20.0, 20.0],
        is_3d,
        boundary: BoundaryMode::Periodic,
        species_names: vec![name_a.to_string(), name_b.to_string()].into(),
        species_masses: vec![1.0, 4.0].into(),
        species_radii: vec![0.5, 0.6].into(),
    }
}

fn make_single_species_snapshot() -> (SimulationConfig, ParticleSnapshot) {
    let mut cfg = make_two_species_config(false, "Ar", "Kr");
    cfg.particles.truncate(1);
    let mut snap = make_two_species_snapshot(false, "Ar", "Kr");
    snap.types.fill(0);
    snap.species_names = vec!["Ar".to_string()].into();
    snap.species_masses = vec![1.0].into();
    snap.species_radii = vec![0.5].into();
    (cfg, snap)
}

fn test_provenance(cfg: &SimulationConfig, params: &AnalyticsParams) -> RunProvenance {
    RunProvenance::new(RunProvenanceInit {
        app_version: "0.12.1".to_string(),
        seed: 7,
        preset_id: None,
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: params.clone(),
    })
}

#[test]
fn velocity_histogram_per_species_unequal_masses_2d_and_3d() {
    for is_3d in [false, true] {
        let snap = make_two_species_snapshot(is_3d, "Light", "Heavy");
        let vh = compute_velocity_histogram(&snap, 24);
        assert_eq!(vh.per_species.len(), 2);
        let light = &vh.per_species[0];
        let heavy = &vh.per_species[1];
        assert_eq!(light.species_name, "Light");
        assert_eq!(heavy.species_name, "Heavy");
        assert_eq!(light.densities.len(), vh.bin_centers.len());
        assert_eq!(light.maxwell_boltzmann.len(), vh.bin_centers.len());
        assert_eq!(heavy.densities.len(), vh.bin_centers.len());
        assert_eq!(heavy.maxwell_boltzmann.len(), vh.bin_centers.len());
        assert!(
            light.mean_speed > heavy.mean_speed * 1.5,
            "expected light mean speed ({}) > 1.5 * heavy ({}) in {}D",
            light.mean_speed,
            heavy.mean_speed,
            if is_3d { 3 } else { 2 }
        );
        assert!(light.rms_speed > heavy.rms_speed * 1.5);
        assert!((light.mass - 1.0).abs() < 1e-4);
        assert!((heavy.mass - 4.0).abs() < 1e-4);

        let dv = vh.bin_centers[1] - vh.bin_centers[0];
        let area_light: f32 = light.densities.iter().sum::<f32>() * dv;
        let area_heavy: f32 = heavy.densities.iter().sum::<f32>() * dv;
        assert!((area_light - 1.0).abs() < 0.05, "area_light={area_light}");
        assert!((area_heavy - 1.0).abs() < 0.05, "area_heavy={area_heavy}");
    }

    let (_, single_snap) = make_single_species_snapshot();
    let single_vh = compute_velocity_histogram(&single_snap, 24);
    assert!(
        single_vh.per_species.is_empty(),
        "single-species histogram must omit per_species"
    );
}

#[test]
fn pair_rdf_shells_and_pair_structure_factors_handle_hyphenated_names() {
    let cfg = make_two_species_config(false, "Na-ion", "Cl-ion");
    let snap = make_two_species_snapshot(false, "Na-ion", "Cl-ion");
    let rdf = compute_rdf(&snap, &cfg, 8.0, 48);

    let shells = pair_rdf_shells(&rdf, &snap, Some(&cfg));
    let sqs = pair_structure_factors(&rdf, &snap, Some(&cfg), 40);

    assert_eq!(sqs.len(), 3, "expected 3 pair S(q) curves for 2 species");
    assert!(sqs.contains_key("Na-ion-Na-ion"));
    assert!(sqs.contains_key("Na-ion-Cl-ion"));
    assert!(sqs.contains_key("Cl-ion-Cl-ion"));
    for (pair, sq) in &sqs {
        assert_eq!(sq.q.len(), 40, "pair {pair} q length");
        assert_eq!(sq.s.len(), 40, "pair {pair} s length");
        assert!(sq.q.iter().all(|v| v.is_finite()));
        assert!(sq.s.iter().all(|v| v.is_finite()));
    }
    assert!(
        !shells.is_empty(),
        "expected pair_rdf_shells to populate at least one shell"
    );
    for sh in shells.values() {
        assert!(sh.first_peak_r.is_finite());
        assert!(sh.first_peak_g.is_finite());
    }
}

#[test]
fn pipeline_multi_species_vs_single_species_exports_and_order_options() {
    let cfg = make_two_species_config(false, "Na", "Cl");
    let snap = make_two_species_snapshot(false, "Na", "Cl");
    let mut params = AnalyticsParams::for_config(&cfg);
    params.rdf_r_max = 8.0;
    params.rdf_bins = 40;
    params.sq_q_points = 32;
    params.order_species_filter = Some(vec![0]);
    params.order_min_neighbors = Some(2);

    let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
    export_cfg.params = params.clone();
    export_cfg.include_curves = true;

    let mut thermo = ThermoHistory::new(16);
    thermo.push(compute_thermo(&snap, &cfg, 0.0));

    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &snap,
        thermo_history: Some(&thermo),
        virial: Some(0.0),
        msd_history: None,
        msd_origin_time: None,
        order_history: None,
        wall_secs: Some(0.1),
        provenance: test_provenance(&cfg, &params),
        export_config: export_cfg,
        cached: CachedObservables::default(),
        force_recompute: false,
    });

    assert_eq!(bundle.pair_structure_factors.len(), 3);
    assert!(bundle.order.is_some());

    let dir = tempdir().unwrap();
    bundle.write_bundle_dir(dir.path()).unwrap();

    let vel_csv = std::fs::read_to_string(dir.path().join("velocity_histogram.csv")).unwrap();
    assert_eq!(
        vel_csv.lines().next().unwrap(),
        "speed_bin,density,maxwell_boltzmann,Na_density,Na_maxwell_boltzmann,Cl_density,Cl_maxwell_boltzmann"
    );

    let sq_csv = std::fs::read_to_string(dir.path().join("structure_factor.csv")).unwrap();
    let sq_header = sq_csv.lines().next().unwrap();
    assert!(sq_header.starts_with("q,s_q,"), "header={sq_header}");
    assert!(sq_header.contains("Na-Cl_s_q"), "header={sq_header}");

    let summary_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.path().join("summary.json")).unwrap())
            .expect("parse summary JSON");
    assert_eq!(
        summary_json["velocity_histogram"]["per_species"]
            .as_object()
            .unwrap()
            .len(),
        2
    );
    assert!(summary_json["structure_factor"]["pair_peaks"].is_object());
    assert!(summary_json["statistics"]["pair_structure_factor_peaks"].is_object());
    assert!(summary_json["curves"]["pair_structure_factors"].is_object());
    assert_eq!(
        summary_json["provenance"]["analytics_params"]["order_species_filter"],
        serde_json::json!([0])
    );
    assert_eq!(
        summary_json["provenance"]["analytics_params"]["order_min_neighbors"],
        serde_json::json!(2)
    );
}

#[test]
fn pipeline_single_species_omits_per_species_exports() {
    let (single_cfg, single_snap) = make_single_species_snapshot();
    let mut single_export_cfg = AnalyticsExportConfig::for_config(&single_cfg);
    single_export_cfg.params.rdf_r_max = 8.0;
    single_export_cfg.params.rdf_bins = 40;
    single_export_cfg.params.sq_q_points = 32;
    single_export_cfg.include_curves = true;
    let single_prov = test_provenance(&single_cfg, &single_export_cfg.params);

    let mut single_thermo = ThermoHistory::new(16);
    single_thermo.push(compute_thermo(&single_snap, &single_cfg, 0.0));

    let single_bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &single_cfg,
        snapshot: &single_snap,
        thermo_history: Some(&single_thermo),
        virial: Some(0.0),
        msd_history: None,
        msd_origin_time: None,
        order_history: None,
        wall_secs: Some(0.1),
        provenance: single_prov,
        export_config: single_export_cfg,
        cached: CachedObservables::default(),
        force_recompute: false,
    });

    let single_dir = tempdir().unwrap();
    single_bundle.write_bundle_dir(single_dir.path()).unwrap();

    let s_vel_csv =
        std::fs::read_to_string(single_dir.path().join("velocity_histogram.csv")).unwrap();
    assert_eq!(
        s_vel_csv.lines().next().unwrap(),
        "speed_bin,density,maxwell_boltzmann"
    );
    let s_sq_csv = std::fs::read_to_string(single_dir.path().join("structure_factor.csv")).unwrap();
    assert_eq!(s_sq_csv.lines().next().unwrap(), "q,s_q");

    let s_json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(single_dir.path().join("summary.json")).unwrap(),
    )
    .expect("parse single summary JSON");
    assert!(s_json["velocity_histogram"].get("per_species").is_none());
    assert!(s_json["structure_factor"].get("pair_peaks").is_none());
    assert!(s_json["statistics"]
        .get("pair_structure_factor_peaks")
        .is_none());
    assert!(s_json["curves"].get("pair_structure_factors").is_none());
}
