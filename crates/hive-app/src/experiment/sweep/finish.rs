//! Turns the finished runs of a sweep into one study.
//!
//! Everything is computed from the files of the runs, one condition at a time. An uninterrupted
//! sweep, a resumed one and one put together from several parts therefore give the same study.

use hive_analytics::sweep::{write_study_json_file, ExecutionRecord, FailedRun};

use super::plan::{backend_name, SweepPlan};
use super::progress::{RunRecord, Workspace, CONFIG_FILENAME};
use super::run::{sweep_run_thermo_filename, SweepRunOutcome};
use super::*;
use crate::config_io::LoadedConfig;
use crate::study_bundle::{sha256_hex, unconverged_observables, DiagnosticsDocumentV2};

/// The parts of a study that grow with every condition.
struct Study {
    conditions: Vec<ManifestCondition>,
    runs: Vec<SweepRun>,
    caveats: Vec<ExportCaveats>,
    first: Option<RunProvenance>,
    time_steps: BTreeSet<u32>,
    /// Length of the longest runs.
    steps: u64,
    diagnostics: DiagnosticsDocumentV2,
}

/// Aggregates the finished conditions, writes all study files into the working directory and
/// moves it to `out_dir`. Conditions with a failed run are left out and reported.
pub(super) fn publish(
    workspace: Workspace,
    plan: &SweepPlan,
    args: &SweepArgs,
    loaded: &LoadedConfig,
    fixed: &RuntimeOverrides,
    conditions: &[Condition],
    out_dir: &Path,
) -> Result<SweepManifest> {
    let failed_runs: Vec<FailedRun> = workspace.failures().map(failed_run).collect();
    let incomplete: BTreeSet<usize> = failed_runs.iter().map(|run| run.condition_index).collect();
    let mut study = Study {
        conditions: Vec::new(),
        runs: Vec::new(),
        caveats: Vec::new(),
        first: None,
        time_steps: BTreeSet::new(),
        steps: 0,
        diagnostics: build_native_diagnostics(StudyKind::Sweep, DIAGNOSED_COLUMN, &[]),
    };
    for condition in conditions {
        if !incomplete.contains(&condition.index) {
            study.add_condition(&workspace, args, condition, &plan.seeds)?;
        }
    }
    let mut summary = study.summary(plan, args, loaded, fixed, failed_runs)?;
    summary.execution = Some(execution_record(&workspace));
    let (dir, _lock) = workspace.close()?;
    write_study_files(&dir, &summary, &study.diagnostics, plan, loaded)?;
    publish_staged_dir(&dir, out_dir, true)?;
    Ok(summary)
}

fn failed_run(record: &RunRecord) -> FailedRun {
    FailedRun {
        condition_index: record.condition_index,
        seed: record.seed,
        error: record.error.clone().unwrap_or_default(),
    }
}

/// Column of the thermodynamic series that the diagnostics are about in the first place.
const DIAGNOSED_COLUMN: &str = "potential_energy";
const DIAGNOSED_COLUMNS: [&str; 4] = [
    DIAGNOSED_COLUMN,
    "temperature",
    "pressure",
    "kinetic_energy",
];

impl Study {
    fn add_condition(
        &mut self,
        workspace: &Workspace,
        args: &SweepArgs,
        condition: &Condition,
        seeds: &[u64],
    ) -> Result<()> {
        let (index, params) = (condition.index, &condition.params);
        self.steps = self.steps.max(condition.steps);
        let mut values: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        let mut series: BTreeMap<String, Vec<DiagnosticSeriesInput>> = BTreeMap::new();
        let mut run_files = Vec::with_capacity(seeds.len());
        let first_run = self.caveats.len();
        let mut constant_energy = false;
        for &seed in seeds {
            ensure!(
                workspace.finished(index, seed).is_some(),
                "the run of condition {index} with seed {seed} is missing"
            );
            let file = sweep_run_filename(index, seed);
            let thermo_file = sweep_run_thermo_filename(index, seed);
            let run = SweepRunOutcome::read(&workspace.dir().join(&file))?;
            for (name, value) in run.observables {
                values.entry(name).or_default().push(value);
            }
            constant_energy = run.constant_energy;
            let discard = run.provenance.analytics_params.stats_discard;
            read_series(
                &workspace.dir().join(&thermo_file),
                seed,
                discard,
                &mut series,
            )?;
            self.time_steps.insert(run.provenance.dt.to_bits());
            self.first.get_or_insert(run.provenance);
            self.caveats.push(run.caveats);
            self.runs.push(SweepRun {
                condition_index: index,
                seed,
                file: file.clone(),
                thermo_file: Some(thermo_file),
                xyz_file: args.out_xyz.then(|| sweep_run_xyz_filename(index, seed)),
                bundle_dir: args.out_bundles.then(|| progress::run_stem(index, seed)),
                wall_seconds: run.wall_secs,
            });
            run_files.push(file);
        }
        let diagnostics = build_native_diagnostics(
            StudyKind::Sweep,
            DIAGNOSED_COLUMN,
            &[ConditionDiagnosticInput {
                condition_index: index,
                params: params.iter().map(|(k, &v)| (k.clone(), v as f64)).collect(),
                series: series.get(DIAGNOSED_COLUMN).cloned().unwrap_or_default(),
                observables: series,
            }],
        );
        let mut caveats = summarize_caveats(self.caveats[first_run..].iter().map(Some));
        caveats.unconverged_observables = diagnostics
            .conditions
            .iter()
            .flat_map(|found| unconverged_observables(found, constant_energy))
            .collect();
        self.diagnostics.conditions.extend(diagnostics.conditions);
        self.conditions.push(ManifestCondition {
            condition_index: index,
            steps: Some(condition.steps),
            params: finite_params(params)?,
            n_seeds: seeds.len(),
            run_files,
            xyz_files: args.out_xyz.then(|| {
                seeds
                    .iter()
                    .map(|&s| sweep_run_xyz_filename(index, s))
                    .collect()
            }),
            caveats: Some(caveats),
            observables: values
                .into_iter()
                .filter_map(|(name, values)| Some((name, ensemble_stats(&values)?)))
                .collect(),
        });
        Ok(())
    }

    fn summary(
        &mut self,
        plan: &SweepPlan,
        args: &SweepArgs,
        loaded: &LoadedConfig,
        fixed: &RuntimeOverrides,
        failed_runs: Vec<FailedRun>,
    ) -> Result<SweepManifest> {
        for condition in &mut self.conditions {
            condition.steps = condition.steps.filter(|&steps| steps != self.steps);
        }
        let first = self.first.as_ref();
        let caveats = summarize_caveats(self.caveats.iter().map(Some));
        let preset = loaded.preset_id.clone();
        let config = loaded
            .file_path
            .as_deref()
            .and_then(Path::to_str)
            .map(str::to_string);
        let dt = first.map_or(loaded.config.simulation.dt, |p| p.dt);
        let provenance_summary = json!({
            "schema_version": first.map_or(ANALYTICS_SCHEMA_VERSION, |p| p.schema_version.as_str()),
            "app_version": APP_VERSION,
            "preset_id": preset,
            "config_path": config,
            "dt": to_finite_json_value(&dt)?,
            "dt_varies": self.time_steps.len() > 1,
            "backend": backend_name(args.backend),
            "annealing": !loaded.config.annealing.is_empty(),
            "canonical_fluctuations": caveats.canonical_fluctuations,
            "non_canonical_runs": caveats.non_canonical_runs,
            "non_canonical_reason": caveats.non_canonical_reason,
            "runs_with_drift": caveats.runs_with_drift,
            "omitted_observables": caveats.omitted_observables,
        });
        Ok(SweepManifest {
            name: study_name(loaded),
            preset,
            config,
            backend: backend_name(args.backend).to_string(),
            steps: self.steps,
            seeds: plan.seeds.clone(),
            fixed_overrides: finite_params(&fixed.params)?,
            axes: plan.axes.iter().map(ManifestSweepAxis::from).collect(),
            total_runs: self.runs.len(),
            wall_seconds: self.runs.iter().map(|run| run.wall_seconds).sum(),
            provenance_summary: Some(provenance_summary),
            analytics_params: first.map(|p| p.analytics_params.clone()),
            conditions: std::mem::take(&mut self.conditions),
            runs: std::mem::take(&mut self.runs),
            failed_runs,
            execution: None,
        })
    }
}

fn write_study_files(
    dir: &Path,
    summary: &SweepManifest,
    diagnostics: &DiagnosticsDocumentV2,
    plan: &SweepPlan,
    loaded: &LoadedConfig,
) -> Result<()> {
    write_study_json_file(&dir.join(SWEEP_SUMMARY_FILENAME), summary)?;
    write_sweep_table_csv_from_manifest(&dir.join("sweep_table.csv"), summary)?;
    report::write_sweep_report_html(&dir.join(report::SWEEP_REPORT_FILENAME), summary)?;
    write_diagnostics_json(dir, diagnostics)?;
    write_manifest_json(dir, &study_manifest(summary, plan, loaded))?;
    seal_bundle(
        dir,
        &summary.name,
        "Particle/Dance parameter sweep with per-run summaries, thermodynamic series, and ensemble statistics.",
    )
}

fn study_manifest(
    summary: &SweepManifest,
    plan: &SweepPlan,
    loaded: &LoadedConfig,
) -> StudyManifestV2 {
    let condition = |cond: &ManifestCondition| ConditionRef {
        condition_index: cond.condition_index,
        steps: cond.steps,
        params: cond
            .params
            .iter()
            .filter_map(|(path, value)| Some((path.clone(), value.as_f64()?)))
            .collect(),
        run_files: Some(cond.run_files.clone()),
        thermo_files: Some(
            plan.seeds
                .iter()
                .map(|&seed| sweep_run_thermo_filename(cond.condition_index, seed))
                .collect(),
        ),
        xyz_files: cond.xyz_files.clone(),
        config_file: Some(CONFIG_FILENAME.to_string()),
    };
    StudyManifestV2 {
        schema: STUDY_SCHEMA_V2.to_string(),
        study_kind: StudyKind::Sweep,
        name: summary.name.clone(),
        preset: summary.preset.clone(),
        backend: summary.backend.clone(),
        seeds: plan.seeds.clone(),
        steps: summary.steps,
        units: "reduced".to_string(),
        length_unit: None,
        energy_unit: None,
        binary_version: APP_VERSION.to_string(),
        config_sha256: Some(sha256_hex(loaded.yaml_text.as_bytes())),
        parameter_axes: plan
            .axes
            .iter()
            .map(|axis| ParameterAxisRef {
                path: axis.path.clone(),
                values: axis.values.iter().map(|&v| f64::from(v)).collect(),
            })
            .collect(),
        conditions: summary.conditions.iter().map(condition).collect(),
        artifacts: StudyArtifacts {
            sweep_summary: Some(SWEEP_SUMMARY_FILENAME.to_string()),
            sweep_table: Some("sweep_table.csv".to_string()),
            report_html: Some(report::SWEEP_REPORT_FILENAME.to_string()),
            diagnostics: Some(DIAGNOSTICS_FILENAME.to_string()),
            ro_crate: "ro-crate-metadata.json".to_string(),
            ..Default::default()
        },
        diagnostics: DiagnosticsStatus::available(DIAGNOSED_COLUMN),
        openmm_passed: None,
        failed_runs: summary.failed_runs.clone(),
        execution: summary.execution.clone(),
    }
}

fn execution_record(workspace: &Workspace) -> ExecutionRecord {
    ExecutionRecord {
        target_platform: format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
        timestamp_utc: crate::lab::provenance::utc_now_iso8601(),
        gpu_adapter: name_gpus(&workspace.gpus().collect()),
    }
}

/// The parts of a sweep can come from several machines. The readers accept 256 characters.
fn name_gpus(gpus: &BTreeSet<&str>) -> Option<String> {
    const SHOWN: usize = 3;
    let mut names = Vec::from_iter(gpus.iter().take(SHOWN).copied()).join(", ");
    if gpus.len() > SHOWN {
        names.push_str(&format!(" and {} more", gpus.len() - SHOWN));
    }
    (!names.is_empty()).then_some(names)
}

/// A configuration can do without a name. The readers accept 256 characters.
fn study_name(loaded: &LoadedConfig) -> String {
    let own = Some(loaded.config.name.clone()).filter(|name| !name.trim().is_empty());
    let file = loaded.file_path.as_deref().and_then(Path::file_stem);
    let name = own
        .or_else(|| loaded.preset_id.clone())
        .or_else(|| file.map(|stem| stem.to_string_lossy().into_owned()))
        .unwrap_or_else(|| "sweep".to_string());
    name.chars().take(256).collect()
}

fn finite_params(params: &BTreeMap<String, f32>) -> Result<SweepParams> {
    params
        .iter()
        .map(|(path, value)| Ok((path.clone(), to_finite_json_value(value)?)))
        .collect()
}

/// Adds the diagnosed columns of a thermodynamic series to `series`.
fn read_series(
    path: &Path,
    seed: u64,
    discard: f64,
    series: &mut BTreeMap<String, Vec<DiagnosticSeriesInput>>,
) -> Result<()> {
    let context = || format!("invalid thermodynamic series {}", path.display());
    let mut reader = csv::Reader::from_path(path).with_context(context)?;
    let headers = reader.headers().with_context(context)?.clone();
    let column = |name: &str| {
        headers
            .iter()
            .position(|header| header == name)
            .with_context(|| format!("{} has no column {name}", path.display()))
    };
    let (step, time) = (column("step")?, column("time")?);
    let columns = DIAGNOSED_COLUMNS.map(column);
    let (mut steps, mut times) = (Vec::new(), Vec::new());
    let mut values: [Vec<f64>; DIAGNOSED_COLUMNS.len()] = Default::default();
    let mut row = csv::StringRecord::new();
    while reader.read_record(&mut row).with_context(context)? {
        steps.push(row[step].parse().with_context(context)?);
        times.push(row[time].parse().with_context(context)?);
        for (values, column) in values.iter_mut().zip(&columns) {
            let column = *column.as_ref().map_err(|err| anyhow::anyhow!("{err}"))?;
            values.push(row[column].parse().with_context(context)?);
        }
    }
    let file = path.file_name().unwrap_or_default().to_string_lossy();
    for (name, values) in DIAGNOSED_COLUMNS.into_iter().zip(values) {
        series
            .entry(name.to_string())
            .or_default()
            .push(DiagnosticSeriesInput {
                seed,
                file: file.to_string(),
                steps: steps.clone(),
                times: times.clone(),
                values,
                discard,
            });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn many_gpus_fit_into_the_record() {
        let names: Vec<String> = (0..9).map(|i| format!("{i}{}", "x".repeat(70))).collect();
        let named = |count: usize| name_gpus(&names[..count].iter().map(String::as_str).collect());
        assert_eq!(named(0), None);
        assert_eq!(named(2), Some(names[..2].join(", ")));
        let many = named(9).unwrap();
        assert!(many.ends_with(" and 6 more") && many.len() <= 256, "{many}");
    }
}
