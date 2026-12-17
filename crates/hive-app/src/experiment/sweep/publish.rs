use super::super::*;
use super::exec::SweepRunOutcome;
use super::plan::SweepPlan;

pub(in crate::experiment) fn format_optional_fixed(value: Option<f64>, decimals: usize) -> String {
    value.map(|v| format!("{v:.decimals$}")).unwrap_or_default()
}

pub(in crate::experiment) fn write_sweep_table_csv(
    path: &Path,
    axes: &[SweepAxis],
    condition_params: &[BTreeMap<String, f32>],
    condition_stats: &[BTreeMap<String, EnsembleStats>],
    condition_caveats: &[CaveatsSummary],
    seed_counts: &[usize],
) -> Result<()> {
    ensure_parent_dir(path)?;
    let file =
        File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(file);

    let mut obs_keys = BTreeSet::new();
    for map in condition_stats {
        for k in map.keys() {
            obs_keys.insert(k.clone());
        }
    }
    let obs_keys: Vec<String> = obs_keys.into_iter().collect();

    write!(w, "condition_index")?;
    for axis in axes {
        write!(w, ",{}", format_csv_field(&axis.path))?;
    }
    write!(w, ",n_seeds")?;
    for key in &obs_keys {
        write!(
            w,
            ",{},{},{}",
            format_csv_field(&format!("{key}_mean")),
            format_csv_field(&format!("{key}_std")),
            format_csv_field(&format!("{key}_sem"))
        )?;
    }
    writeln!(w, ",canonical_fluctuations,any_drift_significant")?;

    for (idx, params) in condition_params.iter().enumerate() {
        write!(w, "{idx}")?;
        for axis in axes {
            let v = params.get(&axis.path).copied().unwrap_or(f32::NAN);
            write!(w, ",{v}")?;
        }
        write!(w, ",{}", seed_counts[idx])?;
        let stats_map = &condition_stats[idx];
        for key in &obs_keys {
            if let Some(st) = stats_map.get(key) {
                write!(
                    w,
                    ",{:.8},{},{}",
                    st.mean,
                    format_optional_fixed(st.std, 8),
                    format_optional_fixed(st.sem, 8)
                )?;
            } else {
                write!(w, ",,,")?;
            }
        }
        let cav = &condition_caveats[idx];
        writeln!(
            w,
            ",{},{}",
            cav.canonical_fluctuations, cav.any_drift_significant
        )?;
    }
    w.flush()?;
    Ok(())
}

struct AggregatedSweep {
    condition_stats: Vec<BTreeMap<String, EnsembleStats>>,
    condition_caveats: Vec<CaveatsSummary>,
    condition_files: Vec<Vec<String>>,
    condition_thermo_files: Vec<Vec<String>>,
    seed_counts: Vec<usize>,
}

fn aggregate_sweep_outcomes(
    condition_count: usize,
    outcomes: &[SweepRunOutcome],
) -> AggregatedSweep {
    let mut condition_stats = Vec::with_capacity(condition_count);
    let mut condition_caveats = Vec::with_capacity(condition_count);
    let mut condition_files = vec![Vec::new(); condition_count];
    let mut condition_thermo_files = vec![Vec::new(); condition_count];
    let mut seed_counts = vec![0; condition_count];

    for cond_idx in 0..condition_count {
        let mut per_obs: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        let mut cond_run_caveats = Vec::new();
        for o in outcomes.iter().filter(|o| o.condition_index == cond_idx) {
            condition_files[cond_idx].push(o.file_name.clone());
            condition_thermo_files[cond_idx].push(o.thermo_file_name.clone());
            seed_counts[cond_idx] += 1;
            cond_run_caveats.push(Some(&o.caveats));
            for (k, &v) in &o.observables {
                per_obs.entry(k.clone()).or_default().push(v);
            }
        }
        let mut agg = BTreeMap::new();
        for (k, vals) in per_obs {
            if let Some(st) = ensemble_stats(&vals) {
                agg.insert(k, st);
            }
        }
        condition_stats.push(agg);
        condition_caveats.push(summarize_caveats(cond_run_caveats));
    }

    AggregatedSweep {
        condition_stats,
        condition_caveats,
        condition_files,
        condition_thermo_files,
        seed_counts,
    }
}

fn params_to_sweep_params(params: &BTreeMap<String, f32>) -> Result<SweepParams> {
    params
        .iter()
        .map(|(k, v)| Ok((k.clone(), to_finite_json_value(v)?)))
        .collect()
}

fn build_provenance_summary(
    plan: &SweepPlan,
    backend_str: &str,
    outcomes: &[SweepRunOutcome],
) -> Result<Value> {
    let overall_caveats = summarize_caveats(outcomes.iter().map(|o| Some(&o.caveats)));
    let first_prov = outcomes.first().map(|o| &o.provenance);
    let mut unique_dts: Vec<f32> = Vec::new();
    for o in outcomes {
        if !unique_dts
            .iter()
            .any(|&v| (v - o.provenance.dt).abs() <= 1e-9)
        {
            unique_dts.push(o.provenance.dt);
        }
    }
    let summary_dt = first_prov
        .map(|p| p.dt)
        .unwrap_or(plan.base_cfg.simulation.dt);
    let preset_id = plan.preset_id.as_deref();
    let config_path = plan.file_path.as_deref().and_then(|p| p.to_str());
    Ok(json!({
        "schema_version": first_prov.map(|p| p.schema_version.as_str()).unwrap_or(ANALYTICS_SCHEMA_VERSION),
        "app_version": first_prov.map(|p| p.app_version.as_str()).unwrap_or(APP_VERSION),
        "preset_id": preset_id,
        "config_path": config_path,
        "dt": to_finite_json_value(&summary_dt)?,
        "dt_varies": unique_dts.len() > 1,
        "backend": first_prov.map(|p| p.backend.as_str()).unwrap_or(backend_str),
        "annealing": !plan.base_cfg.annealing.is_empty(),
        "canonical_fluctuations": overall_caveats.canonical_fluctuations,
        "non_canonical_runs": overall_caveats.non_canonical_runs,
        "non_canonical_reason": overall_caveats.non_canonical_reason,
        "runs_with_drift": overall_caveats.runs_with_drift,
        "omitted_observables": overall_caveats.omitted_observables,
    }))
}

fn build_sweep_manifest(
    plan: &SweepPlan,
    args: &SweepArgs,
    backend_str: &str,
    outcomes: &[SweepRunOutcome],
    agg: &AggregatedSweep,
    total_wall_secs: f64,
) -> Result<SweepManifest> {
    let provenance_summary = build_provenance_summary(plan, backend_str, outcomes)?;
    let first_prov = outcomes.first().map(|o| &o.provenance);
    let preset_id = plan.preset_id.as_deref();
    let config_path = plan.file_path.as_deref().and_then(|p| p.to_str());

    let sweep_conditions: Vec<ManifestCondition> = plan
        .conditions
        .iter()
        .enumerate()
        .map(|(idx, params)| {
            Ok(ManifestCondition {
                condition_index: idx,
                params: params_to_sweep_params(params)?,
                n_seeds: agg.seed_counts[idx],
                run_files: agg.condition_files[idx].clone(),
                caveats: Some(agg.condition_caveats[idx].clone()),
                observables: agg.condition_stats[idx].clone(),
            })
        })
        .collect::<Result<Vec<_>>>()?;

    Ok(SweepManifest {
        name: plan.base_cfg.name.clone(),
        preset: preset_id.map(str::to_string),
        config: config_path.map(str::to_string),
        backend: backend_str.to_string(),
        steps: args.steps,
        seeds: plan.seeds.clone(),
        fixed_overrides: params_to_sweep_params(&plan.fixed_overrides.params)?,
        axes: plan.axes.iter().map(ManifestSweepAxis::from).collect(),
        total_runs: outcomes.len(),
        wall_seconds: total_wall_secs,
        provenance_summary: Some(provenance_summary),
        analytics_params: first_prov.map(|p| p.analytics_params.clone()),
        conditions: sweep_conditions,
        runs: outcomes
            .iter()
            .map(|o| SweepRun {
                condition_index: o.condition_index,
                seed: o.seed,
                file: o.file_name.clone(),
                thermo_file: Some(o.thermo_file_name.clone()),
                bundle_dir: o.bundle_dir.clone(),
                wall_seconds: o.wall_secs,
            })
            .collect(),
    })
}

fn build_study_manifest(
    plan: &SweepPlan,
    args: &SweepArgs,
    backend_str: &str,
    agg: &AggregatedSweep,
) -> Result<StudyManifestV2> {
    let config_sha256 = plan.file_path.as_deref().map(sha256_file).transpose()?;
    Ok(StudyManifestV2 {
        schema: STUDY_SCHEMA_V2.to_string(),
        study_kind: StudyKind::Sweep,
        name: plan.base_cfg.name.clone(),
        preset: plan.preset_id.clone(),
        backend: backend_str.to_string(),
        seeds: plan.seeds.clone(),
        steps: args.steps,
        units: "reduced".to_string(),
        binary_version: APP_VERSION.to_string(),
        config_sha256,
        parameter_axes: plan
            .axes
            .iter()
            .map(|a| ParameterAxisRef {
                path: a.path.clone(),
                values: a.values.iter().map(|&v| v as f64).collect(),
            })
            .collect(),
        conditions: plan
            .conditions
            .iter()
            .enumerate()
            .map(|(idx, params)| ConditionRef {
                condition_index: idx,
                params: params.iter().map(|(k, &v)| (k.clone(), v as f64)).collect(),
                run_files: Some(agg.condition_files[idx].clone()),
                thermo_files: Some(agg.condition_thermo_files[idx].clone()),
                config_file: None,
            })
            .collect(),
        artifacts: StudyArtifacts {
            sweep_summary: Some("sweep_summary.json".to_string()),
            sweep_table: Some("sweep_table.csv".to_string()),
            diagnostics: None,
            ro_crate: "ro-crate-metadata.json".to_string(),
            ..Default::default()
        },
        diagnostics: DiagnosticsStatus::unavailable(),
        openmm_passed: None,
    })
}

pub(super) fn aggregate_and_publish_sweep(
    plan: &SweepPlan,
    args: &SweepArgs,
    outcomes: &[SweepRunOutcome],
    total_wall_secs: f64,
) -> Result<()> {
    let agg = aggregate_sweep_outcomes(plan.conditions.len(), outcomes);
    let backend_str = match args.backend {
        BackendChoice::Cpu => "cpu",
        BackendChoice::Gpu => "gpu",
    };
    let stage_dir = plan.staging.path();

    let sweep_manifest =
        build_sweep_manifest(plan, args, backend_str, outcomes, &agg, total_wall_secs)?;
    write_finite_json_pretty(&stage_dir.join(SWEEP_SUMMARY_FILENAME), &sweep_manifest)?;

    write_sweep_table_csv(
        &stage_dir.join("sweep_table.csv"),
        &plan.axes,
        &plan.conditions,
        &agg.condition_stats,
        &agg.condition_caveats,
        &agg.seed_counts,
    )?;

    let manifest = build_study_manifest(plan, args, backend_str, &agg)?;
    write_manifest_json(stage_dir, &manifest)?;
    seal_bundle(
        stage_dir,
        &plan.base_cfg.name,
        "Particle/Dance parameter sweep with per-run summaries, thermodynamic series, and ensemble statistics.",
    )?;
    publish_staged_dir(stage_dir, &plan.abs_out_dir, true)?;

    println!(
        "Sweep complete: {} runs in {:.2}s -> {}, {}",
        outcomes.len(),
        total_wall_secs,
        args.out_dir.join(SWEEP_SUMMARY_FILENAME).display(),
        args.out_dir.join("sweep_table.csv").display()
    );
    Ok(())
}
