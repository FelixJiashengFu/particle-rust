use std::fs;
use std::path::{Path, PathBuf};

use hive_analytics::{write_extended_xyz, OrderMetrics};
use hive_core::{
    builtin_presets, find_preset, parse_yaml_config, serialize_yaml_config, BoundaryMode,
    CpuSimulation, IntegratorMode, ThermostatMode,
};

use super::super::{run, Analysis, BundleArgs};
use crate::cli::{
    AnalyticsCliArgs, AnalyzeArgs, CompareArgs, FrameSelector, MaterialsCliArgs, WindowFractionArgs,
};
use crate::experiment::cmd_compare;

pub(super) fn write_fixture_trajectory(
    path: &Path,
    cfg: &hive_core::SimulationConfig,
    n_frames: usize,
) {
    let mut sim = CpuSimulation::new(cfg, 7);
    for i in 0..n_frames {
        if i > 0 {
            sim.step(5);
        }
        let snap = sim.snapshot();
        let ord = OrderMetrics {
            psi4_global: 0.35 + 0.01 * i as f32,
            psi6_global: 0.45 + 0.02 * i as f32,
            q4_global: 0.25 + 0.01 * i as f32,
            q6_global: 0.55 + 0.02 * i as f32,
            per_particle_psi4: vec![0.35 + 0.01 * i as f32; snap.len()],
            per_particle_psi6: vec![0.45 + 0.02 * i as f32; snap.len()],
            per_particle_q4: vec![0.25 + 0.01 * i as f32; snap.len()],
            per_particle_q6: vec![0.55 + 0.02 * i as f32; snap.len()],
            ..Default::default()
        };
        write_extended_xyz(path, &snap, cfg, Some(&ord), None, i > 0).expect("write fixture frame");
    }
}

pub(super) fn default_bundle_args(trajectory: PathBuf) -> BundleArgs {
    BundleArgs {
        analyze: AnalyzeArgs {
            trajectory,
            config: None,
            preset: None,
            frame: FrameSelector::Last,
            start_step: None,
            stop_step: None,
            out_csv: None,
            out_json: None,
            out_speeds: None,
            out_rdf: None,
            out_msd: None,
            out_clusters: None,
            out_sq: None,
            out_density: None,
            out_materials: None,
            out_mixing: None,
            out_dir: None,
            include_curves: false,
            analysis: WindowFractionArgs::default(),
            analytics: AnalyticsCliArgs::default(),
            materials: MaterialsCliArgs::default(),
        },
    }
}

#[test]
fn bundle_writes_full_bundle_for_periodic_and_non_periodic_gzipped_trajectories() {
    let _tmp_dir = tempfile::tempdir().expect("create temp dir");
    let dir = _tmp_dir.path().to_path_buf();
    let preset = &builtin_presets()[0];
    let base_cfg = parse_yaml_config(preset.yaml).expect("parse preset");

    for (label, boundary) in [
        ("periodic", BoundaryMode::Periodic),
        ("nonperiodic", BoundaryMode::SoftWall),
    ] {
        let mut cfg = base_cfg.clone();
        cfg.simulation.count = 24;
        cfg.simulation.boundary = boundary;

        let traj_path = dir.join(format!("{label}.xyz.gz"));
        write_fixture_trajectory(&traj_path, &cfg, 6);

        let out_dir = dir.join(format!("bundle_{label}"));
        let mut args = default_bundle_args(traj_path);
        args.out_dir = Some(out_dir.clone());
        run(Analysis::Bundle(Box::new(args))).expect("run trajectory bundle");

        assert!(out_dir.join("manifest.json").is_file());
        assert!(out_dir.join("summary.json").is_file());
        for csv in [
            "thermodynamics.csv",
            "velocity_histogram.csv",
            "rdf.csv",
            "structure_factor.csv",
            "msd.csv",
            "density_profile.csv",
            "clusters.csv",
            "order_history.csv",
            "materials.csv",
        ] {
            assert!(
                out_dir.join(csv).is_file(),
                "missing {csv} in {label} bundle"
            );
        }

        let summary: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(out_dir.join("summary.json")).expect("read summary"),
        )
        .expect("parse summary");
        assert_eq!(summary["backend"], "trajectory");
        assert_eq!(summary["provenance"]["backend"], "trajectory");
        assert_eq!(
            summary["provenance"]["kinetic_only_pressure_through_step"],
            25
        );
    }
}

#[test]
fn bundle_respects_window_materials_config_and_loads_in_compare() {
    let _tmp_dir = tempfile::tempdir().expect("create temp dir");
    let dir = _tmp_dir.path().to_path_buf();
    let preset = find_preset("18_oled_host_guest").expect("oled preset");
    let mut cfg = parse_yaml_config(preset.yaml).expect("parse oled preset");
    cfg.simulation.count = 32;
    cfg.simulation.boundary = BoundaryMode::SoftWall;
    cfg.simulation.integrator = IntegratorMode::Langevin;
    cfg.simulation.thermostat = ThermostatMode::Langevin;

    let cfg_path = dir.join("run.yml");
    fs::write(&cfg_path, serialize_yaml_config(&cfg).expect("yaml")).expect("write run.yml");

    let traj_path = dir.join("droplet.xyz.gz");
    write_fixture_trajectory(&traj_path, &cfg, 10);

    let bundle_a = dir.join("bundle_a");
    let mut args_a = default_bundle_args(traj_path.clone());
    args_a.config = Some(cfg_path.clone());
    args_a.analysis.equilibration_discard = 0.1;
    args_a.analysis.msd_fit_skip = 0.1;
    args_a.materials = MaterialsCliArgs {
        materials_species_a: Some(cfg.particles[0].name.clone()),
        materials_species_b: Some(cfg.particles[1].name.clone()),
        materials_cutoff: Some(2.4),
        materials_axis: Some("z".to_string()),
        materials_slabs: Some(16),
    };
    args_a.include_curves = true;
    args_a.out_dir = Some(bundle_a.clone());
    args_a.out_json = Some(dir.join("summary_a.json"));
    args_a.out_csv = Some(dir.join("thermo_a.csv"));
    args_a.out_msd = Some(dir.join("msd_a.csv"));
    args_a.out_speeds = Some(dir.join("speeds_a.csv"));
    args_a.out_rdf = Some(dir.join("rdf_a.csv"));
    args_a.out_sq = Some(dir.join("sq_a.csv"));
    args_a.out_density = Some(dir.join("density_a.csv"));
    args_a.out_clusters = Some(dir.join("clusters_a.csv"));
    args_a.out_materials = Some(dir.join("materials_a.csv"));
    run(Analysis::Bundle(Box::new(args_a))).expect("run bundle A");

    for file in [
        "summary_a.json",
        "thermo_a.csv",
        "msd_a.csv",
        "speeds_a.csv",
        "rdf_a.csv",
        "sq_a.csv",
        "density_a.csv",
        "clusters_a.csv",
        "materials_a.csv",
    ] {
        assert!(dir.join(file).is_file(), "expected {file}");
    }

    let bundle_b = dir.join("bundle_b");
    let mut args_b = default_bundle_args(traj_path);
    args_b.config = Some(cfg_path);
    args_b.analysis.equilibration_discard = 0.4;
    args_b.analysis.msd_fit_skip = 0.4;
    args_b.materials.materials_cutoff = Some(3.2);
    args_b.out_dir = Some(bundle_b.clone());
    run(Analysis::Bundle(Box::new(args_b))).expect("run bundle B");

    let sum_a: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(bundle_a.join("summary.json")).expect("read sum A"),
    )
    .expect("parse sum A");
    let sum_b: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(bundle_b.join("summary.json")).expect("read sum B"),
    )
    .expect("parse sum B");

    // Config provenance & ensemble preserved
    assert_eq!(sum_a["integrator"], "Langevin");
    assert_eq!(sum_a["thermostat"], "Langevin");
    assert_eq!(sum_a["statistics"]["ensemble"], "nvt");
    assert_eq!(sum_a["statistics"]["canonical_fluctuations"], true);
    assert_eq!(
        sum_a["provenance"]["analytics_params"]["stats_discard"],
        0.1
    );
    assert_eq!(
        sum_b["provenance"]["analytics_params"]["stats_discard"],
        0.4
    );
    assert_eq!(sum_a["provenance"]["analytics_params"]["msd_fit_skip"], 0.1);
    assert_eq!(sum_b["provenance"]["analytics_params"]["msd_fit_skip"], 0.4);
    assert!(
        (sum_a["provenance"]["analytics_params"]["materials"]["cutoff"]
            .as_f64()
            .unwrap()
            - 2.4)
            .abs()
            < 1e-5
    );
    assert!(
        (sum_b["provenance"]["analytics_params"]["materials"]["cutoff"]
            .as_f64()
            .unwrap()
            - 3.2)
            .abs()
            < 1e-5
    );
    assert_ne!(
        sum_a["statistics"]["thermo"]["temperature"]["n"],
        sum_b["statistics"]["thermo"]["temperature"]["n"]
    );
    assert!(sum_a["curves"].is_object());

    // Downstream `compare` accepts generated bundles cleanly
    let compare_json = dir.join("compare.json");
    cmd_compare(CompareArgs {
        all_conditions: false,
        filter: vec![],
        out_md: None,
        top: None,
        sort_by: Default::default(),
        strict: false,
        baseline: vec![bundle_a.join("summary.json")],
        against: vec![bundle_b.join("summary.json")],
        baseline_condition: None,
        against_condition: None,
        pool_conditions: false,
        out_json: Some(compare_json.clone()),
        out_csv: None,
    })
    .expect("compare trajectory bundles");
    assert!(compare_json.is_file());
}
