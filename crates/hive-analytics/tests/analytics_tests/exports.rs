#[allow(unused_imports)]
use crate::common::*;
#[allow(unused_imports)]
use hive_analytics::*;
#[allow(unused_imports)]
use hive_core::*;

#[test]
fn test_exports_xyz_csv_json_roundtrip_and_cleanup() {
    let _tmp_dir = tempfile::tempdir().unwrap();
    let dir = _tmp_dir.path().to_path_buf();
    let xyz_path = dir.join("traj.xyz");
    let thermo_path = dir.join("thermo.csv");
    let clusters_path = dir.join("clusters.csv");
    let json_path = dir.join("summary.json");

    let mut snap = make_snapshot_from_positions(
        vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        true,
        BoundaryMode::Periodic,
        [20.0, 20.0, 20.0],
    );
    snap.species_names = vec!["O".into(), "H".into()].into();
    snap.types = vec![0, 1];
    snap.velocities = vec![[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]];
    snap.forces = vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
    snap.step = 5;
    snap.sim_time = 0.25;

    let cfg = default_test_config(true, BoundaryMode::Periodic, [20.0, 20.0, 20.0]);
    write_extended_xyz(&xyz_path, &snap, &cfg, None, None, false).unwrap();
    snap.step = 10;
    snap.sim_time = 0.50;
    write_extended_xyz(&xyz_path, &snap, &cfg, None, None, true).unwrap();

    let xyz_text = std::fs::read_to_string(&xyz_path).unwrap();
    let lines: Vec<&str> = xyz_text.lines().collect();
    assert_eq!(lines.len(), 8); // 2 frames * (1 count + 1 comment + 2 atoms)
    assert_eq!(lines[0], "2");
    assert!(lines[1].contains("Lattice=\"20.000000"));
    assert!(lines[1].contains("Properties=species:S:1:pos:R:3:velo:R:3:force:R:3:id:I:1"));
    assert!(lines[2].starts_with("O 1.000000 2.000000 3.000000"));
    assert_eq!(lines[4], "2");

    let mut hist = ThermoHistory::new(16);
    hist.push(compute_thermo(&snap, &cfg, 1.0));
    write_thermo_csv(&thermo_path, &hist, &snap.species_names).unwrap();
    let thermo_text = std::fs::read_to_string(&thermo_path).unwrap();
    assert!(thermo_text.starts_with(
        "step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure"
    ));
    assert_eq!(thermo_text.lines().count(), 2);

    let cres = dbscan_clusters(
        &snap,
        &ClusterOptions {
            species_filter: None,
            radius: 1.0,
            min_points: 2,
        },
    );
    write_clusters_csv(&clusters_path, &cres).unwrap();
    let cl_text = std::fs::read_to_string(&clusters_path).unwrap();
    assert!(cl_text.starts_with("orig_id,cluster_id,cluster_size"));
    assert_eq!(cl_text.lines().count(), 3);

    let summary = serde_json::json!({
        "particles": snap.len(),
        "step": snap.step,
        "species": &*snap.species_names,
    });
    write_summary_json(&json_path, &summary).unwrap();
    let parsed: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json_path).unwrap()).unwrap();
    assert_eq!(parsed["particles"], 2);
    assert_eq!(parsed["step"], 10);

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn test_curve_csv_writers_headers_rows_and_sanitization() {
    let _tmp_dir = tempfile::tempdir().unwrap();
    let dir = _tmp_dir.path().to_path_buf();

    // 1. Velocity histogram CSV
    let speeds_path = dir.join("speeds.csv");
    let vh = VelocityHistogram {
        bin_centers: vec![0.5, 1.5, 2.5],
        densities: vec![0.2, 0.5, 0.3],
        maxwell_boltzmann: vec![0.18, 0.49, 0.31],
        mean_speed: 1.5,
        rms_speed: 1.7,
        per_species: Vec::new(),
    };
    write_velocity_csv(&speeds_path, &vh).unwrap();
    let speeds_text = std::fs::read_to_string(&speeds_path).unwrap();
    let lines: Vec<&str> = speeds_text.lines().collect();
    assert_eq!(lines[0], "speed_bin,density,maxwell_boltzmann");
    assert_eq!(lines.len(), 4);
    assert_eq!(lines[1], "0.500000,0.200000,0.180000");

    // 2. RDF CSV with pair name sanitization
    let rdf_path = dir.join("rdf.csv");
    let rdf = RdfResult {
        r_bins: vec![0.5, 1.0],
        total_gr: vec![0.1, 2.4],
        pair_gr: vec![
            ("Water O-Water O".into(), vec![0.2, 2.5]),
            ("\"Na+\", 'Cl-'".into(), vec![0.0, 1.8]),
            ("   ".into(), vec![0.3, 0.4]),
        ],
    };
    write_rdf_csv(&rdf_path, &rdf).unwrap();
    let rdf_text = std::fs::read_to_string(&rdf_path).unwrap();
    let lines: Vec<&str> = rdf_text.lines().collect();
    assert_eq!(lines[0], "r,total_gr,Water_O-Water_O,Na+_Cl-,pair_2");
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[2].split(',').count(), 5);

    // 3. MSD CSV
    let msd_path = dir.join("msd.csv");
    let msd_pts = vec![
        MsdPoint {
            time: 0.0,
            msd: 0.0,
            diffusion_coeff: 0.0,
            per_species_msd: vec![],
            per_species_diffusion: vec![],
        },
        MsdPoint {
            time: 1.25,
            msd: 4.5,
            diffusion_coeff: 0.9,
            per_species_msd: vec![],
            per_species_diffusion: vec![],
        },
    ];
    write_msd_csv(&msd_path, &msd_pts, &[]).unwrap();
    let msd_text = std::fs::read_to_string(&msd_path).unwrap();
    let lines: Vec<&str> = msd_text.lines().collect();
    assert_eq!(lines[0], "time,msd,diffusion_coeff");
    assert_eq!(lines.len(), 3);

    // 4. Order history CSV (2D -> psi6, 3D -> q6)
    let ord_2d_path = dir.join("order_2d.csv");
    let ord_3d_path = dir.join("order_3d.csv");
    let ord_hist = vec![[0.0, 0.42], [1.0, 0.78]];
    write_order_history_csv(&ord_2d_path, &ord_hist, false).unwrap();
    write_order_history_csv(&ord_3d_path, &ord_hist, true).unwrap();
    let ord_2d = std::fs::read_to_string(&ord_2d_path).unwrap();
    let ord_3d = std::fs::read_to_string(&ord_3d_path).unwrap();
    assert_eq!(ord_2d.lines().next().unwrap(), "time,psi6");
    assert_eq!(ord_2d.lines().count(), 3);
    assert_eq!(ord_3d.lines().next().unwrap(), "time,q6");
    assert_eq!(ord_3d.lines().count(), 3);

    // 5. Structure factor CSV
    let sq_path = dir.join("sq.csv");
    let sq = StructureFactor {
        q: vec![1.0, 2.0, 3.0],
        s: vec![0.8, 2.7, 1.1],
        peak: Some((2.0, 2.7)),
    };
    write_structure_factor_csv(&sq_path, &sq).unwrap();
    let sq_text = std::fs::read_to_string(&sq_path).unwrap();
    let lines: Vec<&str> = sq_text.lines().collect();
    assert_eq!(lines[0], "q,s_q");
    assert_eq!(lines.len(), 4);

    // 6. Density profile CSV with species sanitization
    let density_path = dir.join("density.csv");
    let prof = DensityProfile {
        axis: 0,
        centers: vec![2.5, 7.5],
        total: vec![0.5, 0.7],
        per_species: vec![
            ("Heavy \"A\", 1".into(), vec![0.2, 0.5]),
            ("".into(), vec![0.3, 0.2]),
        ],
        segregation: 0.25,
    };
    write_density_profile_csv(&density_path, &prof).unwrap();
    let density_text = std::fs::read_to_string(&density_path).unwrap();
    let lines: Vec<&str> = density_text.lines().collect();
    assert_eq!(lines[0], "position,total_density,Heavy_A_1,species_1");
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[1].split(',').count(), 4);

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn test_thermo_csv_species_name_sanitization_and_fallback() {
    let _tmp_dir = tempfile::tempdir().unwrap();
    let dir = _tmp_dir.path().to_path_buf();
    let path = dir.join("thermo_named.csv");

    let mut snap = make_snapshot_from_positions(
        vec![[1.0, 1.0, 0.0], [2.0, 2.0, 0.0], [3.0, 3.0, 0.0]],
        false,
        BoundaryMode::Periodic,
        [10.0, 10.0, 0.0],
    );
    snap.types = vec![0, 1, 2];
    snap.species_names = vec!["Alpha, \"1\"".into(), "   ".into(), "Gamma".into()].into();
    snap.species_masses = vec![1.0, 1.0, 1.0].into();
    let cfg = default_test_config(false, BoundaryMode::Periodic, [10.0, 10.0, 0.0]);
    let mut hist = ThermoHistory::new(8);
    hist.push(compute_thermo(&snap, &cfg, 0.0));

    // Pass only 2 species names (one with comma/quotes, one blank) so index 2 tests missing fallback.
    let names = vec!["Alpha, \"1\"".to_string(), "   ".to_string()];
    write_thermo_csv(&path, &hist, &names).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let header = text.lines().next().unwrap();
    assert_eq!(
        header,
        "step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure,Alpha_1_msqv,species_1_msqv,species_2_msqv,Alpha_1_count,species_1_count,species_2_count"
    );

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn test_extended_xyz_2d_and_3d_with_and_without_optional_properties() {
    let _tmp_dir = tempfile::tempdir().unwrap();
    let dir = _tmp_dir.path().to_path_buf();

    // --- 2D snapshot with order and clusters ---
    let mut snap2d = make_snapshot_from_positions(
        vec![[1.0, 2.0, 0.0], [2.0, 2.0, 0.0], [1.5, 2.866, 0.0]],
        false,
        BoundaryMode::Periodic,
        [20.0, 20.0, 0.0],
    );
    snap2d.species_names = vec!["Atom \"A\", 1".into()].into();
    snap2d.potential_energies = vec![-1.5, -1.2, -1.3];
    snap2d.unwrapped_positions = vec![[21.0, 2.0, 0.0], [22.0, 2.0, 0.0], [21.5, 2.866, 0.0]];
    snap2d.local_counts = vec![2.0, 2.0, 2.0];
    let cfg2d = default_test_config(false, BoundaryMode::Periodic, [20.0, 20.0, 0.0]);
    let ord2d = compute_order_metrics(&snap2d, Some(1.5));
    let cl2d = dbscan_clusters(
        &snap2d,
        &ClusterOptions {
            species_filter: None,
            radius: 1.5,
            min_points: 2,
        },
    );

    let xyz2d_full = dir.join("full_2d.xyz");
    write_extended_xyz(
        &xyz2d_full,
        &snap2d,
        &cfg2d,
        Some(&ord2d),
        Some(&cl2d),
        false,
    )
    .unwrap();
    let text = std::fs::read_to_string(&xyz2d_full).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 5);
    assert!(lines[1].contains(
        "Properties=species:S:1:pos:R:3:velo:R:3:force:R:3:id:I:1:potential_energy:R:1:unwrapped_pos:R:3:local_count:R:1:cluster_id:I:1:psi4:R:1:psi6:R:1"
    ));
    assert!(!lines[1].contains(":q4:"));
    assert!(!lines[1].contains(":q6:"));
    // 1 + 3 + 3 + 3 + 1 + 1 + 3 + 1 + 1 + 1 + 1 = 19 whitespace-separated columns
    let cols: Vec<&str> = lines[2].split_whitespace().collect();
    assert_eq!(cols.len(), 19);
    assert_eq!(cols[0], "Atom_A_1");

    // --- 2D snapshot without order/clusters and without optional snapshot vectors ---
    let mut snap2d_min = snap2d.clone();
    snap2d_min.potential_energies.clear();
    snap2d_min.unwrapped_positions.clear();
    snap2d_min.local_counts.clear();
    snap2d_min.cluster_ids = None;
    let xyz2d_min = dir.join("min_2d.xyz");
    write_extended_xyz(&xyz2d_min, &snap2d_min, &cfg2d, None, None, false).unwrap();
    let text_min = std::fs::read_to_string(&xyz2d_min).unwrap();
    let lines_min: Vec<&str> = text_min.lines().collect();
    assert!(lines_min[1].contains("Properties=species:S:1:pos:R:3:velo:R:3:force:R:3:id:I:1 Step="));
    // 1 + 3 + 3 + 3 + 1 = 11 columns
    assert_eq!(lines_min[2].split_whitespace().count(), 11);

    // --- 3D snapshot with order and snapshot.cluster_ids fallback (including u32::MAX -> -1) ---
    let mut snap3d = make_snapshot_from_positions(
        vec![[1.0, 2.0, 3.0], [2.0, 2.0, 3.0], [1.5, 2.8, 3.5]],
        true,
        BoundaryMode::Periodic,
        [20.0, 20.0, 20.0],
    );
    snap3d.potential_energies = vec![-2.0, -2.1, -1.9];
    snap3d.unwrapped_positions = vec![[1.0, 2.0, 23.0], [2.0, 2.0, 23.0], [1.5, 2.8, 23.5]];
    snap3d.local_counts = vec![3.0, 3.0, 2.0];
    snap3d.cluster_ids = Some(vec![0, 0, u32::MAX]);
    let cfg3d = default_test_config(true, BoundaryMode::Periodic, [20.0, 20.0, 20.0]);
    let ord3d = compute_order_metrics(&snap3d, Some(2.0));

    let xyz3d_full = dir.join("full_3d.xyz");
    write_extended_xyz(&xyz3d_full, &snap3d, &cfg3d, Some(&ord3d), None, false).unwrap();
    let text3d = std::fs::read_to_string(&xyz3d_full).unwrap();
    let lines3d: Vec<&str> = text3d.lines().collect();
    assert!(lines3d[1].contains(
        "Properties=species:S:1:pos:R:3:velo:R:3:force:R:3:id:I:1:potential_energy:R:1:unwrapped_pos:R:3:local_count:R:1:cluster_id:I:1:q4:R:1:q6:R:1"
    ));
    assert!(!lines3d[1].contains(":psi4:"));
    assert!(!lines3d[1].contains(":psi6:"));
    let row0: Vec<&str> = lines3d[2].split_whitespace().collect();
    let row2: Vec<&str> = lines3d[4].split_whitespace().collect();
    assert_eq!(row0.len(), 19);
    assert_eq!(row0[16], "0");
    assert_eq!(row2[16], "-1");

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn test_exports_reject_non_finite_data() {
    let _tmp_dir = tempfile::tempdir().unwrap();
    let dir = _tmp_dir.path().to_path_buf();
    std::fs::create_dir_all(&dir).unwrap();

    let cfg = default_test_config(true, BoundaryMode::Periodic, [20.0, 20.0, 20.0]);
    let mut snap = make_snapshot_from_positions(
        vec![[1.0, 2.0, 3.0]],
        true,
        BoundaryMode::Periodic,
        [20.0, 20.0, 20.0],
    );
    snap.velocities = vec![[f32::NAN, 0.0, 0.0]];

    let bad_xyz = dir.join("bad.xyz");
    assert!(write_extended_xyz(&bad_xyz, &snap, &cfg, None, None, false).is_err());
    assert!(
        !bad_xyz.exists(),
        "invalid XYZ export should fail before creating file"
    );
    let mut hist = ThermoHistory::new(8);
    hist.push(hive_analytics::ThermoPoint {
        step: 1,
        time: 0.1,
        kinetic_energy: 1.0,
        potential_energy: f32::INFINITY,
        total_energy: f32::INFINITY,
        temperature: 1.0,
        msqv: 1.0,
        pressure: 1.0,
        per_species_msqv: vec![1.0],
        per_species_counts: vec![1],
        volume: None,
    });
    let bad_csv = dir.join("bad.csv");
    assert!(write_thermo_csv(&bad_csv, &hist, &[]).is_err());
    assert!(
        !bad_csv.exists(),
        "invalid CSV export should fail before creating file"
    );

    #[derive(serde::Serialize)]
    struct BadThermo {
        temperature: f64,
    }
    #[derive(serde::Serialize)]
    struct BadThermoWrap {
        thermodynamics: BadThermo,
    }
    #[derive(serde::Serialize)]
    struct BadBox {
        box_size: [f32; 3],
    }
    #[derive(serde::Serialize)]
    struct BadShells {
        first_peak_g: f64,
    }
    #[derive(serde::Serialize)]
    struct BadRdf {
        shells: BadShells,
    }
    #[derive(serde::Serialize)]
    struct BadRdfWrap {
        rdf: BadRdf,
    }
    #[derive(serde::Serialize)]
    struct BadPeak {
        q: f64,
    }
    #[derive(serde::Serialize)]
    struct BadSq {
        peak: BadPeak,
    }
    #[derive(serde::Serialize)]
    struct BadSqWrap {
        structure_factor: BadSq,
    }
    #[derive(serde::Serialize)]
    struct BadCurvesSq {
        peak: [f64; 2],
    }
    #[derive(serde::Serialize)]
    struct BadCurves {
        structure_factor: BadCurvesSq,
    }
    #[derive(serde::Serialize)]
    struct BadCurvesWrap {
        curves: BadCurves,
    }
    #[derive(serde::Serialize)]
    struct BadOptional {
        peak: Option<f64>,
    }
    #[derive(serde::Serialize)]
    struct BadOptionalWrap {
        thermodynamics: BadOptional,
    }

    let bad_json = dir.join("bad.json");
    let bad_thermo = BadThermoWrap {
        thermodynamics: BadThermo {
            temperature: f64::NAN,
        },
    };
    assert!(write_summary_json(&bad_json, &bad_thermo).is_err());
    assert!(
        !bad_json.exists(),
        "invalid JSON export should fail before creating file"
    );

    let bad_array_json = BadBox {
        box_size: [10.0, f32::INFINITY, 10.0],
    };
    let err = write_summary_json(&bad_json, &bad_array_json).unwrap_err();
    assert!(err.to_string().contains("box_size[1]"), "{err}");

    // A first shell or peak may be absent. If present its coordinates must be finite.
    let err = write_summary_json(
        &bad_json,
        &BadRdfWrap {
            rdf: BadRdf {
                shells: BadShells {
                    first_peak_g: f64::NAN,
                },
            },
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("rdf.shells.first_peak_g"), "{err}");
    assert!(!bad_json.exists());

    let err = write_summary_json(
        &bad_json,
        &BadSqWrap {
            structure_factor: BadSq {
                peak: BadPeak { q: f64::INFINITY },
            },
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("structure_factor.peak.q"), "{err}");
    assert!(!bad_json.exists());

    let err = write_summary_json(
        &bad_json,
        &BadCurvesWrap {
            curves: BadCurves {
                structure_factor: BadCurvesSq {
                    peak: [1.0, f64::NEG_INFINITY],
                },
            },
        },
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("curves.structure_factor.peak[1]"),
        "{err}"
    );
    assert!(!bad_json.exists());

    let err = write_summary_json(
        &bad_json,
        &BadOptionalWrap {
            thermodynamics: BadOptional {
                peak: Some(f64::NAN),
            },
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("thermodynamics.peak"), "{err}");
    assert!(!bad_json.exists());

    // Optional None fields (e.g. wall_seconds, drift_err) remain valid as JSON null.
    #[derive(serde::Serialize)]
    struct ValidOptionalPayload {
        wall_seconds: Option<f64>,
        temperature: f64,
        drift_err: Option<f64>,
    }
    let valid_json = dir.join("valid.json");
    let valid_payload = ValidOptionalPayload {
        wall_seconds: None,
        temperature: 1.25,
        drift_err: None,
    };
    write_summary_json(&valid_json, &valid_payload).unwrap();
    assert!(valid_json.exists());
    let parsed: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&valid_json).unwrap()).unwrap();
    assert!(parsed["wall_seconds"].is_null());
    assert!(parsed["drift_err"].is_null());
    assert_eq!(parsed["temperature"], 1.25);
}

#[test]
fn csv_writers_neutralize_formula_prefixes_and_delimiters() {
    use hive_analytics::export::{
        write_density_profile_csv, write_materials_csv, write_rdf_csv, write_thermo_csv,
    };
    use hive_analytics::{materials_morphology, MaterialsOptions, RdfResult};

    let _tmp_dir = tempfile::tempdir().unwrap();
    let dir = _tmp_dir.path().to_path_buf();
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Thermo CSV: leading formula chars, quotes, commas, newlines, tabs, CRs in species names.
    let mut snap = make_snapshot_from_positions(
        vec![
            [1.0, 1.0, 0.0],
            [2.0, 2.0, 0.0],
            [3.0, 3.0, 0.0],
            [4.0, 4.0, 0.0],
            [5.0, 5.0, 0.0],
            [6.0, 6.0, 0.0],
        ],
        false,
        BoundaryMode::Periodic,
        [10.0, 10.0, 0.0],
    );
    snap.types = vec![0, 1, 2, 3, 4, 5];
    snap.species_names = vec![
        "=1+1".into(),
        "+2+2".into(),
        "-3+3".into(),
        "@SUM(A1)".into(),
        "\t=cmd".into(),
        "\r=evil,\n\"q\"".into(),
    ]
    .into();
    snap.species_masses = vec![1.0; 6].into();
    let cfg = default_test_config(false, BoundaryMode::Periodic, [10.0, 10.0, 0.0]);
    let mut hist = ThermoHistory::new(8);
    let mut pt = compute_thermo(&snap, &cfg, 0.0);
    pt.potential_energy = -1.25;
    hist.push(pt);

    let thermo_path = dir.join("thermo.csv");
    write_thermo_csv(&thermo_path, &hist, &snap.species_names).unwrap();
    let thermo_text = std::fs::read_to_string(&thermo_path).unwrap();
    let thermo_lines: Vec<&str> = thermo_text.lines().collect();
    assert_eq!(thermo_lines.len(), 2);
    assert!(!thermo_lines[0].contains(",=1+1_msqv"));
    assert_eq!(
        thermo_lines[0],
        "step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure,col_=1+1_msqv,col_+2+2_msqv,col_-3+3_msqv,col_@SUM(A1)_msqv,col_=cmd_msqv,col_=evil_q_msqv,col_=1+1_count,col_+2+2_count,col_-3+3_count,col_@SUM(A1)_count,col_=cmd_count,col_=evil_q_count"
    );
    // Negative numeric cells must NOT be prefixed with single quote.
    let data_cols: Vec<&str> = thermo_lines[1].split(',').collect();
    assert_eq!(data_cols[3], "-1.250000");
    assert_eq!(data_cols.len(), thermo_lines[0].split(',').count());
    assert_eq!(&data_cols[14..], &["1"; 6]);

    // 2. RDF CSV: formula-prefixed pair headers are neutralized.
    let rdf = RdfResult {
        r_bins: vec![0.5],
        total_gr: vec![1.0],
        pair_gr: vec![
            ("=1+1-=1+1".into(), vec![0.5]),
            ("+A-B".into(), vec![0.6]),
            ("-C-D".into(), vec![0.7]),
            ("@E-F".into(), vec![0.8]),
        ],
    };
    let rdf_path = dir.join("rdf.csv");
    write_rdf_csv(&rdf_path, &rdf).unwrap();
    let rdf_text = std::fs::read_to_string(&rdf_path).unwrap();
    let rdf_header = rdf_text.lines().next().unwrap();
    assert!(!rdf_header.contains(",=1+1-"));
    assert_eq!(
        rdf_header,
        "r,total_gr,col_=1+1-=1+1,col_+A-B,col_-C-D,col_@E-F"
    );

    // 3. Density profile CSV: formula-prefixed species headers are neutralized.
    let prof = DensityProfile {
        axis: 0,
        centers: vec![2.5],
        total: vec![0.5],
        per_species: vec![
            ("=1+1".into(), vec![0.2]),
            ("+ion".into(), vec![0.1]),
            ("-ion".into(), vec![0.1]),
            ("@site".into(), vec![0.1]),
        ],
        segregation: 0.0,
    };
    let density_path = dir.join("density.csv");
    write_density_profile_csv(&density_path, &prof).unwrap();
    let density_text = std::fs::read_to_string(&density_path).unwrap();
    let density_header = density_text.lines().next().unwrap();
    assert!(!density_header.contains(",=1+1"));
    assert_eq!(
        density_header,
        "position,total_density,col_=1+1,col_+ion,col_-ion,col_@site"
    );

    // 4. Materials CSV: species names with formula prefixes, commas, quotes, and newlines.
    let mut ms = make_snapshot_from_positions(
        vec![[1., 1., 1.], [1., 1., 4.]],
        true,
        BoundaryMode::Reflect,
        [8.; 3],
    );
    ms.types = vec![0, 1];
    ms.species_names = vec!["=1+1".into(), "+a,\"b\"\nc".into()].into();
    let m = materials_morphology(
        &ms,
        MaterialsOptions {
            axis: 2,
            bins: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let mat_path = dir.join("materials.csv");
    write_materials_csv(&mat_path, &m).unwrap();
    let mat_text = std::fs::read_to_string(&mat_path).unwrap();
    assert!(mat_text.contains(",'=1+1,1,\"'+a,\"\"b\"\"\nc\","));

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn all_nine_csv_writers_with_header_stream_comment_lines() {
    use hive_analytics::{
        write_clusters_csv_with_header, write_density_profile_csv_with_header,
        write_materials_csv_with_header, write_msd_csv_with_header,
        write_order_history_csv_with_header, write_rdf_csv_with_header,
        write_structure_factor_csv_with_header, write_thermo_csv_with_header,
        write_velocity_histogram_csv_with_header, AnalyticsExportConfig, AnalyticsExportInput,
        AnalyticsExportPipeline, CachedObservables, RunProvenance,
    };
    use hive_core::{builtin_presets, parse_yaml_config, CpuSimulation, RuntimeOverrides};

    let preset = &builtin_presets()[0];
    let mut cfg = parse_yaml_config(preset.yaml).expect("parse preset");
    cfg.simulation.count = 24;
    let mut sim = CpuSimulation::new(&cfg, 9);
    let mut history = ThermoHistory::new(32);
    let mut msd = MsdTracker::new();
    for i in 0..5 {
        if i > 0 {
            sim.step(3);
        }
        let s = sim.snapshot();
        history.push(compute_thermo(&s, &cfg, sim.stats().sum_virial));
        msd.sample(&s);
    }
    let snap = sim.snapshot();
    let export_cfg = AnalyticsExportConfig::for_config(&cfg);
    let prov = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: "0.6.0".to_string(),
        seed: 9,
        preset_id: Some(preset.id.to_string()),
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
        virial: Some(sim.stats().sum_virial),
        msd_history: Some(msd.history()),
        msd_origin_time: None,
        order_history: None,
        wall_secs: None,
        export_config: export_cfg,
        provenance: prov,
        cached: CachedObservables::default(),
        force_recompute: false,
    });

    let _tmp_dir = tempfile::tempdir().unwrap();
    let dir = _tmp_dir.path().to_path_buf();
    let header = "provenance line 1\n# already prefixed";

    write_thermo_csv_with_header(
        &dir.join("thermo.csv"),
        &bundle.thermo_history,
        &bundle.species_names,
        Some(header),
    )
    .unwrap();
    write_velocity_histogram_csv_with_header(
        &dir.join("vel.csv"),
        &bundle.velocity_hist,
        Some(header),
    )
    .unwrap();
    write_rdf_csv_with_header(
        &dir.join("rdf.csv"),
        bundle.rdf.as_ref().unwrap(),
        Some(header),
    )
    .unwrap();
    write_structure_factor_csv_with_header(
        &dir.join("sq.csv"),
        bundle.structure_factor.as_ref().unwrap(),
        &bundle.pair_structure_factors,
        Some(header),
    )
    .unwrap();
    write_msd_csv_with_header(
        &dir.join("msd.csv"),
        &bundle.msd_history,
        &bundle.species_names,
        Some(header),
    )
    .unwrap();
    write_order_history_csv_with_header(
        &dir.join("order.csv"),
        &bundle.order_history,
        bundle.is_3d,
        Some(header),
    )
    .unwrap();
    write_density_profile_csv_with_header(
        &dir.join("density.csv"),
        bundle.density_profile.as_ref().unwrap(),
        Some(header),
    )
    .unwrap();
    write_clusters_csv_with_header(
        &dir.join("clusters.csv"),
        bundle.clusters.as_ref().unwrap(),
        Some(header),
    )
    .unwrap();
    write_materials_csv_with_header(
        &dir.join("materials.csv"),
        bundle.materials.as_ref().unwrap(),
        Some(header),
    )
    .unwrap();

    for fname in [
        "thermo.csv",
        "vel.csv",
        "rdf.csv",
        "sq.csv",
        "msd.csv",
        "order.csv",
        "density.csv",
        "clusters.csv",
        "materials.csv",
    ] {
        let text = std::fs::read_to_string(dir.join(fname)).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "# provenance line 1", "{fname} line 0");
        assert_eq!(lines[1], "# already prefixed", "{fname} line 1");
        assert!(
            !lines[2].starts_with('#'),
            "{fname} line 2 should be CSV header"
        );
    }
}

#[test]
fn test_extended_xyz_rejects_non_finite_order_scalars_before_open() {
    let tmp_dir = tempfile::tempdir().unwrap();
    let cfg = default_test_config(false, BoundaryMode::Periodic, [20.0, 20.0, 0.0]);
    let snap = make_snapshot_from_positions(
        vec![[1.0, 2.0, 0.0], [2.0, 2.0, 0.0]],
        false,
        BoundaryMode::Periodic,
        [20.0, 20.0, 0.0],
    );
    let base_order = compute_order_metrics(&snap, Some(1.5));

    type OrderSetter = fn(&mut OrderMetrics, f32);
    let setters: [(&str, OrderSetter); 11] = [
        ("Psi4Global", |o, v| o.psi4_global = v),
        ("Psi6Global", |o, v| o.psi6_global = v),
        ("Q4Global", |o, v| o.q4_global = v),
        ("Q6Global", |o, v| o.q6_global = v),
        ("Psi4LocalMean", |o, v| o.psi4_local_mean = v),
        ("Psi6LocalMean", |o, v| o.psi6_local_mean = v),
        ("Q4LocalMean", |o, v| o.q4_local_mean = v),
        ("Q6LocalMean", |o, v| o.q6_local_mean = v),
        ("OrderCutoff", |o, v| o.cutoff_used = v),
        ("OrderQualifiedFraction", |o, v| o.qualified_fraction = v),
        ("OrderMeanNeighbors", |o, v| o.mean_neighbors = v),
    ];

    for (idx, (key, set_field)) in setters.iter().enumerate() {
        let bad_val = match idx % 3 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            _ => f32::NEG_INFINITY,
        };
        let mut bad_order = base_order.clone();
        set_field(&mut bad_order, bad_val);
        for ext in ["xyz", "xyz.gz"] {
            let path = tmp_dir.path().join(format!("order_{key}.{ext}"));
            let err =
                write_extended_xyz(&path, &snap, &cfg, Some(&bad_order), None, false).unwrap_err();
            assert!(
                err.to_string().contains(key),
                "expected error mentioning {key}, got: {err}"
            );
            assert!(
                !path.exists(),
                "file {} should not be created when {key} is non-finite",
                path.display()
            );
        }
    }

    // Empty snapshot with non-finite OrderMetrics scalar must still fail before opening.
    let empty = make_empty_snapshot(false, BoundaryMode::Periodic, [20.0, 20.0, 0.0]);
    let bad_empty_order = OrderMetrics {
        psi6_global: f32::NAN,
        ..Default::default()
    };
    let empty_path = tmp_dir.path().join("empty_bad_order.xyz");
    let err = write_extended_xyz(
        &empty_path,
        &empty,
        &cfg,
        Some(&bad_empty_order),
        None,
        false,
    )
    .unwrap_err();
    assert!(err.to_string().contains("Psi6Global"), "{err}");
    assert!(!empty_path.exists());
}

#[test]
fn test_extended_xyz_rejects_non_finite_optional_columns_before_open() {
    let tmp_dir = tempfile::tempdir().unwrap();
    let cfg2d = default_test_config(false, BoundaryMode::Periodic, [20.0, 20.0, 0.0]);
    let mut snap2d = make_snapshot_from_positions(
        vec![[1.0, 2.0, 0.0], [2.0, 2.0, 0.0]],
        false,
        BoundaryMode::Periodic,
        [20.0, 20.0, 0.0],
    );
    snap2d.orig_ids = vec![10, 42];
    let ord2d = compute_order_metrics(&snap2d, Some(1.5));

    type FrameMutator = fn(&mut ParticleSnapshot, &mut OrderMetrics);
    let cases_2d: [(&str, FrameMutator); 6] = [
        ("potential_energy", |s, _| {
            s.potential_energies[1] = f32::NAN
        }),
        ("unwrapped_pos.x", |s, _| {
            s.unwrapped_positions[1][0] = f32::INFINITY
        }),
        ("unwrapped_pos.y", |s, _| {
            s.unwrapped_positions[1][1] = f32::NEG_INFINITY
        }),
        ("local_count", |s, _| s.local_counts[1] = f32::NAN),
        ("psi4", |_, o| o.per_particle_psi4[1] = f32::INFINITY),
        ("psi6", |_, o| o.per_particle_psi6[1] = f32::NAN),
    ];

    for (field, mutate) in cases_2d {
        let mut s = snap2d.clone();
        let mut o = ord2d.clone();
        mutate(&mut s, &mut o);
        for ext in ["xyz", "xyz.gz"] {
            let path = tmp_dir.path().join(format!("bad_2d_{field}.{ext}"));
            let err = write_extended_xyz(&path, &s, &cfg2d, Some(&o), None, false).unwrap_err();
            let msg = err.to_string();
            assert!(msg.contains(field), "expected {field} in: {msg}");
            assert!(msg.contains("orig_id=42"), "expected orig_id=42 in: {msg}");
            assert!(!path.exists(), "should not create {}", path.display());
        }
    }

    let cfg3d = default_test_config(true, BoundaryMode::Periodic, [20.0, 20.0, 20.0]);
    let mut snap3d = make_snapshot_from_positions(
        vec![[1.0, 2.0, 3.0], [2.0, 2.0, 3.0]],
        true,
        BoundaryMode::Periodic,
        [20.0, 20.0, 20.0],
    );
    snap3d.orig_ids = vec![10, 99];
    let ord3d = compute_order_metrics(&snap3d, Some(2.0));

    let cases_3d: [(&str, FrameMutator); 3] = [
        ("unwrapped_pos.z", |s, _| {
            s.unwrapped_positions[1][2] = f32::NAN
        }),
        ("q4", |_, o| o.per_particle_q4[1] = f32::INFINITY),
        ("q6", |_, o| o.per_particle_q6[1] = f32::NEG_INFINITY),
    ];

    for (field, mutate) in cases_3d {
        let mut s = snap3d.clone();
        let mut o = ord3d.clone();
        mutate(&mut s, &mut o);
        let path = tmp_dir.path().join(format!("bad_3d_{field}.xyz"));
        let err = write_extended_xyz(&path, &s, &cfg3d, Some(&o), None, false).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains(field), "expected {field} in: {msg}");
        assert!(msg.contains("orig_id=99"), "expected orig_id=99 in: {msg}");
        assert!(!path.exists(), "should not create {}", path.display());
    }
}

#[test]
fn test_extended_xyz_ignores_unused_and_mismatched_optional_columns() {
    let tmp_dir = tempfile::tempdir().unwrap();

    // 2D snapshot: unused 3D order arrays, unused z component of unwrapped_pos, and mismatched lengths.
    let cfg2d = default_test_config(false, BoundaryMode::Periodic, [20.0, 20.0, 0.0]);
    let mut snap2d = make_snapshot_from_positions(
        vec![[1.0, 2.0, 0.0], [2.0, 2.0, 0.0]],
        false,
        BoundaryMode::Periodic,
        [20.0, 20.0, 0.0],
    );
    snap2d.unwrapped_positions[0][2] = f32::NAN;
    snap2d.potential_energies = vec![f32::NAN]; // mismatched len != 2
    snap2d.local_counts = vec![f32::INFINITY]; // mismatched len != 2
    let mut ord2d = compute_order_metrics(&snap2d, Some(1.5));
    ord2d.per_particle_q4 = vec![f32::NAN, f32::INFINITY];
    ord2d.per_particle_q6 = vec![f32::NEG_INFINITY, f32::NAN];

    let path2d = tmp_dir.path().join("valid_2d.xyz");
    write_extended_xyz(&path2d, &snap2d, &cfg2d, Some(&ord2d), None, false).unwrap();
    let loaded2d = read_extended_xyz_frames(&path2d).unwrap();
    assert_eq!(loaded2d.len(), 1);
    assert_eq!(loaded2d[0].snapshot.len(), 2);

    // 3D snapshot: unused 2D order arrays and mismatched unwrapped_positions length.
    let cfg3d = default_test_config(true, BoundaryMode::Periodic, [20.0, 20.0, 20.0]);
    let mut snap3d = make_snapshot_from_positions(
        vec![[1.0, 2.0, 3.0], [2.0, 2.0, 3.0]],
        true,
        BoundaryMode::Periodic,
        [20.0, 20.0, 20.0],
    );
    snap3d.unwrapped_positions = vec![[f32::NAN; 3]]; // mismatched len != 2
    let mut ord3d = compute_order_metrics(&snap3d, Some(2.0));
    ord3d.per_particle_psi4 = vec![f32::NAN, f32::INFINITY];
    ord3d.per_particle_psi6 = vec![f32::NEG_INFINITY, f32::NAN];

    let path3d = tmp_dir.path().join("valid_3d.xyz");
    write_extended_xyz(&path3d, &snap3d, &cfg3d, Some(&ord3d), None, false).unwrap();
    let loaded3d = read_extended_xyz_frames(&path3d).unwrap();
    assert_eq!(loaded3d.len(), 1);
    assert_eq!(loaded3d[0].snapshot.len(), 2);
}

#[test]
fn test_extended_xyz_append_preserves_plain_and_gzip_on_rejected_frame() {
    let tmp_dir = tempfile::tempdir().unwrap();
    let cfg = default_test_config(true, BoundaryMode::Periodic, [20.0, 20.0, 20.0]);

    let mut frame0 = make_snapshot_from_positions(
        vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        true,
        BoundaryMode::Periodic,
        [20.0, 20.0, 20.0],
    );
    frame0.step = 0;
    frame0.sim_time = 0.0;
    let ord0 = compute_order_metrics(&frame0, Some(6.0));

    let mut frame1 = frame0.clone();
    frame1.step = 10;
    frame1.sim_time = 1.0;
    frame1.positions = vec![[1.5, 2.5, 3.5], [4.5, 5.5, 6.5]];
    frame1.unwrapped_positions = frame1.positions.clone();
    let ord1 = compute_order_metrics(&frame1, Some(6.0));

    let mut bad_order = ord1.clone();
    bad_order.q6_global = f32::NAN;

    let mut bad_snap = frame1.clone();
    bad_snap.unwrapped_positions[1][0] = f32::INFINITY;

    for filename in ["stream.xyz", "stream.xyz.gz"] {
        let path = tmp_dir.path().join(filename);
        write_extended_xyz(&path, &frame0, &cfg, Some(&ord0), None, false).unwrap();
        let before_bytes = std::fs::read(&path).unwrap();

        let err =
            write_extended_xyz(&path, &frame1, &cfg, Some(&bad_order), None, true).unwrap_err();
        assert!(err.to_string().contains("Q6Global"), "{err}");
        assert_eq!(
            std::fs::read(&path).unwrap(),
            before_bytes,
            "{filename} was modified by rejected OrderMetrics append"
        );

        let err = write_extended_xyz(&path, &bad_snap, &cfg, Some(&ord1), None, true).unwrap_err();
        assert!(err.to_string().contains("unwrapped_pos.x"), "{err}");
        assert_eq!(
            std::fs::read(&path).unwrap(),
            before_bytes,
            "{filename} was modified by rejected optional-column append"
        );

        // Appending a valid frame afterwards must yield a cleanly reloadable trajectory.
        write_extended_xyz(&path, &frame1, &cfg, Some(&ord1), None, true).unwrap();

        let frames = read_extended_xyz_frames(&path).unwrap();
        assert_eq!(frames.len(), 2, "{filename} frame count");
        assert_eq!(frames[0].snapshot.step, 0);
        assert_eq!(frames[1].snapshot.step, 10);

        let traj =
            trajectory::Trajectory::read(&path, trajectory::Fields::UnwrappedAndVelocity, 0, None)
                .unwrap();
        assert_eq!(traj.frames.len(), 2, "{filename} trajectory frame count");
        assert_eq!(traj.frames[0].step, 0);
        assert_eq!(traj.frames[1].step, 10);
    }
}

#[test]
fn test_extended_xyz_trajectory_rejects_later_invalid_frame_before_open() {
    let tmp_dir = tempfile::tempdir().unwrap();
    let cfg = default_test_config(true, BoundaryMode::Periodic, [20.0, 20.0, 20.0]);

    let mut f0 = make_snapshot_from_positions(
        vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        true,
        BoundaryMode::Periodic,
        [20.0, 20.0, 20.0],
    );
    f0.orig_ids = vec![7, 42];
    f0.step = 0;
    f0.sim_time = 0.0;

    let mut f1 = f0.clone();
    f1.step = 5;
    f1.sim_time = 0.5;

    let mut f2_bad = f0.clone();
    f2_bad.step = 10;
    f2_bad.sim_time = 1.0;
    f2_bad.potential_energies[1] = f32::NAN;

    for filename in ["traj_bad.xyz", "traj_bad.xyz.gz"] {
        let new_path = tmp_dir.path().join(filename);
        let err = write_extended_xyz_trajectory(&new_path, &[&f0, &f1, &f2_bad], &cfg).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("frame 2"), "expected frame 2 in: {msg}");
        assert!(
            msg.contains("potential_energy"),
            "expected potential_energy in: {msg}"
        );
        assert!(msg.contains("orig_id=42"), "expected orig_id=42 in: {msg}");
        assert!(
            !new_path.exists(),
            "{filename} should not be created when frame 2 fails validation"
        );

        // Pre-existing file must not be overwritten or truncated on failure.
        let existing_path = tmp_dir.path().join(format!("existing_{filename}"));
        let sentinel = b"existing-trajectory-sentinel";
        std::fs::write(&existing_path, sentinel).unwrap();
        assert!(write_extended_xyz_trajectory(&existing_path, &[&f0, &f1, &f2_bad], &cfg).is_err());
        assert_eq!(
            std::fs::read(&existing_path).unwrap(),
            sentinel,
            "existing {filename} should remain untouched on validation failure"
        );
    }

    // Non-finite header field (sim_time) in frame 1 also reports frame index and field name.
    let mut f1_bad_time = f1.clone();
    f1_bad_time.sim_time = f64::INFINITY;
    let time_path = tmp_dir.path().join("bad_time.xyz");
    let err = write_extended_xyz_trajectory(&time_path, &[&f0, &f1_bad_time], &cfg).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("frame 1"), "expected frame 1 in: {msg}");
    assert!(msg.contains("sim_time"), "expected sim_time in: {msg}");
    assert!(!time_path.exists());
}
