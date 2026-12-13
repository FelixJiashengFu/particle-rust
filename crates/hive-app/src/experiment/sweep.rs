use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use hive_analytics::{
    ensemble_stats, extract_numeric_observables, AnalyticsExportConfig, AnalyticsExportInput,
    AnalyticsExportPipeline, CachedObservables, EnsembleStats, MaterialsOptions, RunProvenance,
};
use hive_core::{ensure_valid_config, RuntimeOverrides, SimulationConfig};
use rayon::prelude::*;

use crate::cli::{AnalysisWindowArgs, BackendChoice, SweepArgs};
use crate::config_io::{load_config_source, parse_and_validate_set_overrides};
use crate::export_helpers::{
    resolve_and_save_materials_csv, resolve_materials_options, save_summary_json, APP_VERSION,
};
use crate::headless::{drive_headless_simulation, HeadlessDriverOptions, SimBackend};

use super::ensure_parent_dir;
use super::grid::{
    checked_grid_len, checked_total_jobs, expand_cartesian_grid, format_overrides_for_error,
    parse_sweep_axes, resolve_seeds, validate_condition_overrides, SweepAxis,
};
use super::manifest::build_sweep_summary_json;

struct SweepJob {
    condition_index: usize,
    seed: u64,
    applied_overrides: BTreeMap<String, f32>,
    out_path: PathBuf,
    materials_csv_path: Option<PathBuf>,
}

pub(super) struct SweepRunOutcome {
    pub(super) condition_index: usize,
    pub(super) seed: u64,
    pub(super) file_name: String,
    pub(super) wall_secs: f64,
    pub(super) observables: BTreeMap<String, f64>,
}

pub(super) struct SweepExecContext<'a> {
    pub(super) base_cfg: &'a SimulationConfig,
    pub(super) preset_id: Option<&'a str>,
    pub(super) config_path: Option<&'a str>,
    pub(super) backend: BackendChoice,
    pub(super) steps: u64,
    pub(super) materials_opts: Option<MaterialsOptions>,
    pub(super) analysis: &'a AnalysisWindowArgs,
}

pub(super) struct ConditionAggregates {
    pub(super) stats: Vec<BTreeMap<String, EnsembleStats>>,
    pub(super) files: Vec<Vec<String>>,
    pub(super) seed_counts: Vec<usize>,
    pub(super) total_wall_secs: f64,
}

fn execute_sweep_job(ctx: &SweepExecContext<'_>, job: &SweepJob) -> Result<SweepRunOutcome> {
    let overrides = RuntimeOverrides {
        params: job.applied_overrides.clone(),
        ..Default::default()
    };
    let cfg = ctx.base_cfg.apply_overrides(&overrides);
    ensure_valid_config(&cfg).with_context(|| {
        let overrides_desc = format_overrides_for_error(&job.applied_overrides);
        format!(
            "Invalid configuration for sweep condition {} ({overrides_desc})",
            job.condition_index
        )
    })?;

    let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
    export_cfg.params.stats_discard = ctx.analysis.equilibration_discard;
    export_cfg.params.msd_fit_skip = ctx.analysis.msd_fit_skip;
    export_cfg.params.materials = ctx.materials_opts;
    export_cfg.params = export_cfg.params.sanitized();
    export_cfg.include_curves = false;

    let mut sim = SimBackend::try_new(&cfg, ctx.backend, job.seed, &overrides)?;
    let backend_label = sim.backend_label();
    let run = drive_headless_simulation(
        &mut sim,
        &cfg,
        &HeadlessDriverOptions {
            steps: ctx.steps,
            thermo_every: ctx.analysis.thermo_every,
            need_thermo: true,
            record_order_history: true,
            max_heavy_particles: export_cfg.params.max_heavy_particles,
            out_xyz: None,
            xyz_stride: None,
        },
    )?;

    let provenance = RunProvenance::new(
        APP_VERSION,
        job.seed,
        ctx.preset_id.map(str::to_string),
        ctx.config_path.map(str::to_string),
        cfg.simulation.dt,
        backend_label,
        !cfg.annealing.is_empty(),
        overrides,
        export_cfg.params.clone(),
    );
    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &run.final_snap,
        thermo_history: &run.history,
        virial: run.final_virial,
        msd_history: Some(run.msd.history()),
        msd_origin_time: Some(run.msd.origin_time()),
        order_history: Some(&run.order_history),
        wall_secs: Some(run.wall_secs),
        export_config: export_cfg,
        provenance,
        cached: CachedObservables::default(),
        force_recompute: false,
    });

    // Stream per-run JSON directly to disk so full snapshots are never retained in RAM.
    bundle.write_summary_json(&job.out_path)?;
    if let Some(mat_path) = &job.materials_csv_path {
        resolve_and_save_materials_csv(
            mat_path,
            bundle.materials.as_ref(),
            &run.final_snap,
            ctx.materials_opts,
        )
        .with_context(|| {
            format!(
                "Failed to export materials CSV for sweep condition {} (seed {}) to {}",
                job.condition_index,
                job.seed,
                mat_path.display()
            )
        })?;
    }
    let observables = extract_numeric_observables(&bundle.summary_json);
    let file_name = job
        .out_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("run.json")
        .to_string();

    Ok(SweepRunOutcome {
        condition_index: job.condition_index,
        seed: job.seed,
        file_name,
        wall_secs: run.wall_secs,
        observables,
    })
}

fn write_sweep_table_csv(
    path: &Path,
    axes: &[SweepAxis],
    condition_params: &[BTreeMap<String, f32>],
    aggregates: &ConditionAggregates,
) -> Result<()> {
    ensure_parent_dir(path)?;
    let file =
        File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(file);

    let obs_keys: Vec<String> = aggregates
        .stats
        .iter()
        .flat_map(|m| m.keys())
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    write!(w, "condition_index")?;
    for axis in axes {
        write!(w, ",{}", axis.path)?;
    }
    write!(w, ",n_seeds")?;
    for key in &obs_keys {
        write!(w, ",{key}_mean,{key}_std,{key}_sem")?;
    }
    writeln!(w)?;

    for (idx, params) in condition_params.iter().enumerate() {
        write!(w, "{idx}")?;
        for axis in axes {
            let v = params.get(&axis.path).copied().unwrap_or(f32::NAN);
            write!(w, ",{v}")?;
        }
        write!(w, ",{}", aggregates.seed_counts[idx])?;
        let stats_map = &aggregates.stats[idx];
        for key in &obs_keys {
            if let Some(st) = stats_map.get(key) {
                write!(w, ",{:.8},{:.8},{:.8}", st.mean, st.std, st.sem)?;
            } else {
                write!(w, ",,,")?;
            }
        }
        writeln!(w)?;
    }
    w.flush()?;
    Ok(())
}

fn build_sweep_jobs(
    out_dir: &Path,
    out_materials: bool,
    condition_overrides: Vec<BTreeMap<String, f32>>,
    seeds: &[u64],
) -> Vec<SweepJob> {
    let mut jobs = Vec::with_capacity(condition_overrides.len() * seeds.len());
    for (cond_idx, applied) in condition_overrides.into_iter().enumerate() {
        for &seed in seeds {
            let out_path = out_dir.join(format!("run_c{cond_idx:03}_s{seed}.json"));
            let materials_csv_path = out_materials
                .then(|| out_dir.join(format!("run_c{cond_idx:03}_s{seed}_materials.csv")));
            jobs.push(SweepJob {
                condition_index: cond_idx,
                seed,
                applied_overrides: applied.clone(),
                out_path,
                materials_csv_path,
            });
        }
    }
    jobs
}

fn aggregate_condition_outcomes(
    condition_count: usize,
    outcomes: &[SweepRunOutcome],
    total_wall_secs: f64,
) -> ConditionAggregates {
    let mut stats = Vec::with_capacity(condition_count);
    let mut files = vec![Vec::new(); condition_count];
    let mut seed_counts = vec![0; condition_count];

    for cond_idx in 0..condition_count {
        let mut per_obs: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for o in outcomes.iter().filter(|o| o.condition_index == cond_idx) {
            files[cond_idx].push(o.file_name.clone());
            seed_counts[cond_idx] += 1;
            for (k, &v) in &o.observables {
                per_obs.entry(k.clone()).or_default().push(v);
            }
        }
        let agg = per_obs
            .into_iter()
            .filter_map(|(k, vals)| ensemble_stats(&vals).map(|st| (k, st)))
            .collect();
        stats.push(agg);
    }

    ConditionAggregates {
        stats,
        files,
        seed_counts,
        total_wall_secs,
    }
}

/// Executes the `sweep` subcommand.
pub fn cmd_sweep(args: SweepArgs) -> Result<()> {
    if args.config.is_none() && args.preset.is_none() {
        bail!("`sweep` requires either <CONFIG_YML> or --preset <id>.");
    }
    let loaded = load_config_source(
        args.config.as_deref(),
        args.preset.as_deref(),
        "01_morse_liquids",
    )?;
    let base_cfg = loaded.config;

    // Validate all --set, --param, --linspace, and seed arguments before launching any simulation.
    let fixed_overrides = parse_and_validate_set_overrides(&args.set, &base_cfg)?;
    let axes = parse_sweep_axes(&args.params, &args.linspace, &base_cfg)?;
    let seeds = resolve_seeds(args.seeds.as_deref(), args.seed_count, args.seed_start)?;
    let materials_opts = resolve_materials_options(&base_cfg, &args.materials)?;

    checked_total_jobs(checked_grid_len(&axes)?, seeds.len())?;
    let conditions = expand_cartesian_grid(&axes)?;

    // Validate every condition's overridden configuration upfront before creating --out-dir or launching jobs.
    let condition_overrides =
        validate_condition_overrides(&base_cfg, &fixed_overrides, &conditions)?;

    fs::create_dir_all(&args.out_dir)
        .with_context(|| format!("failed to create output dir {}", args.out_dir.display()))?;

    let jobs = build_sweep_jobs(
        &args.out_dir,
        args.out_materials,
        condition_overrides,
        &seeds,
    );

    println!(
        "Running sweep `{}`: {} condition(s) x {} seed(s) = {} runs ({:?}, steps={})",
        loaded.preset_id.as_deref().unwrap_or(&base_cfg.name),
        conditions.len(),
        seeds.len(),
        jobs.len(),
        args.backend,
        args.steps
    );

    let exec_ctx = SweepExecContext {
        base_cfg: &base_cfg,
        preset_id: loaded.preset_id.as_deref(),
        config_path: loaded.file_path.as_deref().and_then(|p| p.to_str()),
        backend: args.backend,
        steps: args.steps,
        materials_opts,
        analysis: &args.analysis,
    };
    let t_all = Instant::now();
    let outcomes: Vec<SweepRunOutcome> = match args.backend {
        BackendChoice::Cpu => jobs
            .par_iter()
            .map(|job| execute_sweep_job(&exec_ctx, job))
            .collect::<Result<Vec<_>>>()?,
        BackendChoice::Gpu => jobs
            .iter()
            .map(|job| execute_sweep_job(&exec_ctx, job))
            .collect::<Result<Vec<_>>>()?,
    };

    let total_wall_secs = t_all.elapsed().as_secs_f64();
    let aggregates = aggregate_condition_outcomes(conditions.len(), &outcomes, total_wall_secs);
    let sweep_summary = build_sweep_summary_json(
        &exec_ctx,
        &seeds,
        &fixed_overrides.params,
        &axes,
        &conditions,
        &aggregates,
        &outcomes,
    );

    let summary_path = args.out_dir.join("sweep_summary.json");
    save_summary_json(&summary_path, &sweep_summary)?;

    let table_path = args.out_dir.join("sweep_table.csv");
    write_sweep_table_csv(&table_path, &axes, &conditions, &aggregates)?;

    println!(
        "Sweep complete: {} runs in {:.2}s -> {}, {}",
        outcomes.len(),
        total_wall_secs,
        summary_path.display(),
        table_path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use hive_core::{find_preset, parse_yaml_config};
    use serde_json::Value;

    use crate::cli::{CompareArgs, RunArgs};
    use crate::experiment::cmd_compare;
    use crate::experiment::grid::MAX_SWEEP_JOBS;
    use crate::headless::cmd_run;

    use super::*;

    #[test]
    fn sweep_oled_populates_materials_columns_and_per_run_csv() {
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_sweep_oled_materials_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        let sweep_dir = tmp_root.join("sweep");

        cmd_sweep(SweepArgs {
            config: None,
            preset: Some("18_oled_host_guest".to_string()),
            params: vec![],
            linspace: vec![],
            set: vec!["simulation.count=64".to_string()],
            seeds: Some(vec![1, 2]),
            seed_count: None,
            seed_start: 1,
            steps: 20,
            backend: BackendChoice::Cpu,
            out_dir: sweep_dir.clone(),
            out_materials: true,
            materials: Default::default(),
            analysis: AnalysisWindowArgs::default(),
        })
        .expect("oled sweep");

        assert!(sweep_dir.join("run_c000_s1_materials.csv").is_file());
        assert!(sweep_dir.join("run_c000_s2_materials.csv").is_file());

        let csv_text = fs::read_to_string(sweep_dir.join("sweep_table.csv")).unwrap();
        let header = csv_text.lines().next().unwrap();
        assert!(
            header.contains("materials.pair_count_mean"),
            "expected materials.pair_count_mean in sweep_table.csv header: {header}"
        );
        assert!(
            header.contains("materials.coordination_a_mean"),
            "expected materials.coordination_a_mean in sweep_table.csv header: {header}"
        );
        assert!(
            header.contains("materials.overlap_mean"),
            "expected materials.overlap_mean in sweep_table.csv header: {header}"
        );

        let summary_val: Value = serde_json::from_str(
            &fs::read_to_string(sweep_dir.join("sweep_summary.json")).unwrap(),
        )
        .unwrap();
        let obs = &summary_val["conditions"][0]["observables"];
        assert!(obs["materials.pair_count"]["mean"].is_number());
        assert!(obs["materials.coordination_a"]["mean"].is_number());
        assert!(obs["materials.overlap"]["mean"].is_number());

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn sweep_out_materials_computes_on_demand_above_heavy_particle_guard() {
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_sweep_large_materials_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        let sweep_dir = tmp_root.join("sweep");

        cmd_sweep(SweepArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
            params: vec![],
            linspace: vec![],
            set: vec!["simulation.count=20001".to_string()],
            seeds: Some(vec![1]),
            seed_count: None,
            seed_start: 1,
            steps: 0,
            backend: BackendChoice::Cpu,
            out_dir: sweep_dir.clone(),
            out_materials: true,
            materials: Default::default(),
            analysis: AnalysisWindowArgs::default(),
        })
        .expect("large-system sweep with --out-materials should succeed");

        let mat_csv = sweep_dir.join("run_c000_s1_materials.csv");
        assert!(
            mat_csv.is_file(),
            "expected on-demand materials CSV at {}",
            mat_csv.display()
        );
        let csv_text = fs::read_to_string(&mat_csv).expect("read materials CSV");
        assert!(
            csv_text.lines().count() > 1,
            "expected non-empty materials CSV, got: {csv_text}"
        );

        let run_summary: Value = serde_json::from_str(
            &fs::read_to_string(sweep_dir.join("run_c000_s1.json")).expect("read run summary"),
        )
        .expect("parse run summary");
        assert!(
            run_summary["materials"].is_null(),
            "summary.json materials should remain omitted above DEFAULT_MAX_HEAVY_PARTICLES"
        );

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn sweep_out_materials_propagates_morphology_error_with_context() {
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_sweep_materials_err_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        let sweep_dir = tmp_root.join("sweep");

        let err = cmd_sweep(SweepArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
            params: vec![],
            linspace: vec![],
            set: vec!["simulation.count=15000".to_string()],
            seeds: Some(vec![7]),
            seed_count: None,
            seed_start: 1,
            steps: 0,
            backend: BackendChoice::Cpu,
            out_dir: sweep_dir.clone(),
            out_materials: true,
            materials: crate::cli::MaterialsCliArgs {
                materials_cutoff: Some(100.0),
                ..Default::default()
            },
            analysis: AnalysisWindowArgs::default(),
        })
        .expect_err("sweep should fail when materials_morphology exceeds MAX_CANDIDATES");

        let full_msg = format!("{err:#}");
        assert!(
            full_msg.contains("condition 0"),
            "expected condition index in error: {full_msg}"
        );
        assert!(
            full_msg.contains("seed 7"),
            "expected seed in error: {full_msg}"
        );
        assert!(
            full_msg.contains("run_c000_s7_materials.csv"),
            "expected target CSV path in error: {full_msg}"
        );
        assert!(
            full_msg.contains("25 million"),
            "expected materials_morphology cause in error: {full_msg}"
        );
        assert!(!sweep_dir.join("run_c000_s7_materials.csv").exists());

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn run_and_sweep_produce_identical_v2_summaries_on_oled_host_guest() {
        use hive_analytics::ANALYTICS_SCHEMA_VERSION;

        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_run_vs_sweep_parity_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        let run_dir = tmp_root.join("run_bundle");
        let sweep_dir = tmp_root.join("sweep_out");
        let cmp_json = tmp_root.join("cmp.json");

        let analysis = AnalysisWindowArgs {
            thermo_every: Some(2),
            equilibration_discard: 0.25,
            msd_fit_skip: 0.35,
        };

        cmd_run(RunArgs {
            config: None,
            preset: Some("18_oled_host_guest".to_string()),
            steps: 40,
            backend: BackendChoice::Cpu,
            seed: 42,
            out_xyz: None,
            out_csv: None,
            out_json: None,
            out_speeds: None,
            out_rdf: None,
            out_msd: None,
            out_clusters: None,
            out_sq: None,
            out_density: None,
            out_materials: None,
            out_dir: Some(run_dir.clone()),
            include_curves: false,
            render_png: None,
            width: 320,
            height: 240,
            xyz_every: None,
            set: vec!["simulation.count=48".to_string()],
            analysis: analysis.clone(),
            materials: Default::default(),
        })
        .expect("cmd_run");

        cmd_sweep(SweepArgs {
            config: None,
            preset: Some("18_oled_host_guest".to_string()),
            params: vec![],
            linspace: vec![],
            set: vec!["simulation.count=48".to_string()],
            seeds: Some(vec![42]),
            seed_count: None,
            seed_start: 1,
            steps: 40,
            backend: BackendChoice::Cpu,
            out_dir: sweep_dir.clone(),
            out_materials: false,
            materials: Default::default(),
            analysis,
        })
        .expect("cmd_sweep");

        let mut run_val: Value =
            serde_json::from_str(&fs::read_to_string(run_dir.join("summary.json")).unwrap())
                .unwrap();
        let mut sweep_val: Value =
            serde_json::from_str(&fs::read_to_string(sweep_dir.join("run_c000_s42.json")).unwrap())
                .unwrap();

        assert_eq!(run_val["schema_version"], ANALYTICS_SCHEMA_VERSION);
        assert_eq!(sweep_val["schema_version"], ANALYTICS_SCHEMA_VERSION);
        assert_eq!(
            sweep_val["provenance"]["analytics_params"]["stats_discard"],
            0.25
        );
        assert_eq!(
            sweep_val["provenance"]["analytics_params"]["msd_fit_skip"],
            0.35
        );
        assert_eq!(
            run_val["statistics"]["diffusion"],
            sweep_val["statistics"]["diffusion"]
        );
        assert_eq!(
            run_val["density_profile"]["segregation"],
            sweep_val["density_profile"]["segregation"]
        );
        assert_eq!(
            run_val["statistics"]["thermo"]["temperature"]["sem"],
            sweep_val["statistics"]["thermo"]["temperature"]["sem"]
        );
        assert_eq!(run_val["order_parameters"], sweep_val["order_parameters"]);
        assert_eq!(sweep_val["order_parameters"].as_object().unwrap().len(), 11);

        // Aside from wall_seconds timing, the entire v2.0.0 summary JSON matches identically.
        run_val["wall_seconds"] = Value::Null;
        sweep_val["wall_seconds"] = Value::Null;
        assert_eq!(run_val, sweep_val);

        fs::write(run_dir.join("metadata.json"), "{}").unwrap();
        // Comparing a `run --out-dir` bundle directory (which contains manifest.json) against
        // a `sweep` directory (which contains sweep_summary.json) must count 1 run each.
        cmd_compare(CompareArgs {
            baseline: vec![run_dir],
            against: vec![sweep_dir],
            baseline_condition: None,
            against_condition: None,
            pool_conditions: false,
            out_json: Some(cmp_json.clone()),
            out_csv: None,
        })
        .expect("cmd_compare bundle vs sweep");
        let cmp_val: Value = serde_json::from_str(&fs::read_to_string(&cmp_json).unwrap()).unwrap();
        assert_eq!(cmp_val["baseline_count"], 1);
        assert_eq!(cmp_val["baseline_files"].as_array().unwrap().len(), 1);
        assert_eq!(cmp_val["candidate_count"], 1);

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn sweep_rejects_invalid_set_and_param_overrides_without_panicking() {
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_sweep_invalid_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);

        // 1. --set simulation.count above MAX_PARTICLE_COUNT
        let count_dir = tmp_root.join("invalid_count");
        let err = cmd_sweep(SweepArgs {
            materials: Default::default(),
            out_materials: false,
            config: None,
            preset: Some("01_morse_liquids".to_string()),
            params: vec![],
            linspace: vec![],
            set: vec!["simulation.count=1000001".to_string()],
            seeds: Some(vec![1]),
            seed_count: None,
            seed_start: 1,
            steps: 1,
            backend: BackendChoice::Cpu,
            out_dir: count_dir.clone(),
            analysis: AnalysisWindowArgs::default(),
        })
        .unwrap_err();
        let err_chain = format!("{err:#}");
        assert!(
            err_chain.contains("condition 0") && err_chain.contains("simulation.count=1000001"),
            "unexpected error for invalid count: {err_chain}"
        );
        assert!(
            !count_dir.exists(),
            "output directory should not be created when upfront validation fails"
        );

        // 2. --set simulation.dT=-1
        let dt_dir = tmp_root.join("invalid_dt");
        let err = cmd_sweep(SweepArgs {
            materials: Default::default(),
            out_materials: false,
            config: None,
            preset: Some("01_morse_liquids".to_string()),
            params: vec![],
            linspace: vec![],
            set: vec!["simulation.dT=-1".to_string()],
            seeds: Some(vec![1]),
            seed_count: None,
            seed_start: 1,
            steps: 1,
            backend: BackendChoice::Cpu,
            out_dir: dt_dir.clone(),
            analysis: AnalysisWindowArgs::default(),
        })
        .unwrap_err();
        let err_chain = format!("{err:#}");
        assert!(
            err_chain.contains("condition 0") && err_chain.contains("simulation.dT=-1"),
            "unexpected error for invalid dT: {err_chain}"
        );
        assert!(
            !dt_dir.exists(),
            "output directory should not be created when upfront validation fails"
        );

        // 3. --param simulation.dT=0.01,-1 (valid first value, invalid second value)
        let param_dir = tmp_root.join("invalid_param_dt");
        let err = cmd_sweep(SweepArgs {
            materials: Default::default(),
            out_materials: false,
            config: None,
            preset: Some("01_morse_liquids".to_string()),
            params: vec!["simulation.dT=0.01,-1".to_string()],
            linspace: vec![],
            set: vec!["simulation.count=32".to_string()],
            seeds: Some(vec![1, 2]),
            seed_count: None,
            seed_start: 1,
            steps: 1,
            backend: BackendChoice::Cpu,
            out_dir: param_dir.clone(),
            analysis: AnalysisWindowArgs::default(),
        })
        .unwrap_err();
        let err_chain = format!("{err:#}");
        assert!(
            err_chain.contains("condition 1") && err_chain.contains("simulation.dT=-1"),
            "unexpected error for invalid param sweep: {err_chain}"
        );
        assert!(
            !param_dir.exists(),
            "output directory should not be created or partially populated when a later condition fails"
        );

        // 4. Defense in depth: execute_sweep_job directly rejects invalid config without panicking
        let base_cfg = parse_yaml_config(find_preset("01_morse_liquids").unwrap().yaml).unwrap();
        let mut bad_overrides = BTreeMap::new();
        bad_overrides.insert("simulation.count".to_string(), 1_000_001.0);
        let job = SweepJob {
            materials_csv_path: None,
            condition_index: 0,
            seed: 1,
            applied_overrides: bad_overrides,
            out_path: tmp_root.join("direct_job.json"),
        };
        let job_err = execute_sweep_job(
            &SweepExecContext {
                base_cfg: &base_cfg,
                preset_id: Some("01_morse_liquids"),
                config_path: None,
                backend: BackendChoice::Cpu,
                steps: 1,
                materials_opts: None,
                analysis: &AnalysisWindowArgs::default(),
            },
            &job,
        )
        .err()
        .expect("execute_sweep_job should reject invalid config");
        let job_err_chain = format!("{job_err:#}");
        assert!(
            job_err_chain.contains("condition 0")
                && job_err_chain.contains("simulation.count=1000001"),
            "unexpected execute_sweep_job error: {job_err_chain}"
        );

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn cmd_sweep_rejects_oversized_jobs_without_creating_out_dir() {
        let out_dir = std::env::temp_dir().join(format!(
            "hive_app_oversized_sweep_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&out_dir);

        // 1_000 conditions x 101 seeds = 101_000 > MAX_SWEEP_JOBS (100_000)
        let err = cmd_sweep(SweepArgs {
            materials: Default::default(),
            out_materials: false,
            config: None,
            preset: Some("01_morse_liquids".to_string()),
            params: vec![],
            linspace: vec!["simulation.targetVelocity=1:2:1000".to_string()],
            set: vec![],
            seeds: None,
            seed_count: Some(101),
            seed_start: 1,
            steps: 1,
            backend: BackendChoice::Cpu,
            out_dir: out_dir.clone(),
            analysis: AnalysisWindowArgs::default(),
        })
        .unwrap_err();

        assert!(err.to_string().contains(&MAX_SWEEP_JOBS.to_string()));
        assert!(
            !out_dir.exists(),
            "rejected sweep must not create output directory"
        );
    }

    #[test]
    fn sweep_overrides_persist_over_annealing_schedule() {
        let tmp_root =
            std::env::temp_dir().join(format!("hive_app_sweep_anneal_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_root);
        fs::create_dir_all(&tmp_root).unwrap();
        let cfg_path = tmp_root.join("anneal.yml");
        let sweep_dir = tmp_root.join("sweep");
        let yaml = r#"
simulation:
  count: 48
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 25.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: berendsen
  targetVelocity: 0.5
  targetVelocityStrength: 0.0
  initTemperature: 0.5
  size: { width: 32, height: 32 }
particles:
  A: { color: "38bdf8", radius: 1.0, distribution: 1 }
annealing:
  - name: quench
    durationSteps: 200
    startTargetV2: 0.1
    endTargetV2: 0.05
    strength: 10.0
    enabled: true
"#;
        fs::write(&cfg_path, yaml).unwrap();

        cmd_sweep(SweepArgs {
            config: Some(cfg_path),
            preset: None,
            params: vec!["simulation.target_velocity=0.2,6.0".to_string()],
            linspace: vec![],
            set: vec!["simulation.count=24".to_string()],
            seeds: Some(vec![1]),
            seed_count: None,
            seed_start: 1,
            analysis: AnalysisWindowArgs::default(),
            steps: 80,
            backend: BackendChoice::Cpu,
            out_dir: sweep_dir.clone(),
            out_materials: false,
            materials: Default::default(),
        })
        .expect("cmd_sweep with annealing overrides");

        let cold: Value =
            serde_json::from_str(&fs::read_to_string(sweep_dir.join("run_c000_s1.json")).unwrap())
                .unwrap();
        let hot: Value =
            serde_json::from_str(&fs::read_to_string(sweep_dir.join("run_c001_s1.json")).unwrap())
                .unwrap();
        assert_eq!(cold["particle_count"], 24);
        assert_eq!(hot["particle_count"], 24);
        let t_cold = cold["thermodynamics"]["temperature"].as_f64().unwrap();
        let t_hot = hot["thermodynamics"]["temperature"].as_f64().unwrap();
        assert!(
            t_hot > t_cold + 1.5,
            "expected sweep target_velocity override to persist over annealing: t_cold={t_cold}, t_hot={t_hot}"
        );

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn execute_sweep_job_skips_dbscan_above_20k_particles() {
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_sweep_20k_guard_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        fs::create_dir_all(&tmp_root).unwrap();

        let yaml = r#"
simulation:
  count: 20001
  minGridSize: 10.0
  dT: 0.001
  maxVelocity: 25.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  targetVelocity: 0.5
  targetVelocityStrength: 0.0
  initTemperature: 0.5
  size: { width: 200, height: 200 }
particles:
  A: { color: "38bdf8", radius: 0.5, distribution: 1 }
"#;
        let cfg = parse_yaml_config(yaml).expect("valid 20001-particle config");
        let out_path = tmp_root.join("run_c000_s1.json");
        let job = SweepJob {
            condition_index: 0,
            seed: 1,
            applied_overrides: BTreeMap::new(),
            out_path: out_path.clone(),
            materials_csv_path: None,
        };

        let outcome = execute_sweep_job(
            &SweepExecContext {
                base_cfg: &cfg,
                preset_id: None,
                config_path: None,
                backend: BackendChoice::Cpu,
                steps: 0,
                materials_opts: None,
                analysis: &AnalysisWindowArgs::default(),
            },
            &job,
        )
        .expect("execute_sweep_job should succeed above 20,000 particles");

        let summary: Value =
            serde_json::from_str(&fs::read_to_string(&out_path).unwrap()).expect("valid JSON");
        assert_eq!(summary["particle_count"], 20_001);
        assert!(
            summary["clusters"].is_null(),
            "clusters must be omitted/null above 20,000 particles, got: {}",
            summary["clusters"]
        );
        let omitted = summary["caveats"]["omitted_observables"]
            .as_array()
            .expect("omitted_observables array");
        assert!(
            omitted.iter().any(|v| v.as_str() == Some("clusters")),
            "expected 'clusters' in caveats.omitted_observables, got: {omitted:?}"
        );
        assert!(
            !outcome
                .observables
                .keys()
                .any(|k| k.starts_with("clusters.")),
            "no clusters.* observables should be extracted when DBSCAN is skipped"
        );

        let _ = fs::remove_dir_all(&tmp_root);
    }
}
