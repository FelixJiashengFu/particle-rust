//! The `sweep` command: every condition of a parameter grid with every seed.

mod finish;
mod plan;
mod pool;
mod progress;
mod run;
mod target;

use std::sync::Mutex;

use super::*;
use crate::config_io::LoadedConfig;
use plan::SweepPlan;
use pool::{default_workers, run_jobs, Progress};
pub(crate) use progress::{changed_files, renew_journal, JOURNAL_FILENAME};
use progress::{RunRecord, Workspace};
use target::extend_seeds;

pub use plan::Shard;
#[cfg(test)]
pub(super) use run::execute_sweep_job;
pub(super) use run::{SweepExecContext, SweepJob, SweepRunOutcome};
pub use target::PrecisionTarget;

/// A checked request.
struct Sweep<'a> {
    args: &'a SweepArgs,
    loaded: LoadedConfig,
    fixed: RuntimeOverrides,
    plan: SweepPlan,
    conditions: Vec<Condition>,
    /// Number of seeds asked for. The plan can have more after them to reach the target.
    asked: usize,
    out_dir: PathBuf,
}

/// Executes the `sweep` subcommand.
pub fn cmd_sweep(args: SweepArgs) -> Result<()> {
    let mut sweep = Sweep::check(&args)?;
    let mut workspace = Workspace::open(
        &sweep.out_dir,
        &sweep.plan,
        &sweep.conditions,
        &sweep.loaded.yaml_text,
        &args,
    )?;
    if !args.allow_failures {
        workspace.retry_failures();
    }
    println!(
        "Running sweep `{}`: {} condition(s) x {} seed(s) = {} runs ({:?}, {})",
        sweep
            .loaded
            .preset_id
            .as_deref()
            .unwrap_or(&sweep.loaded.config.name),
        sweep.conditions.len(),
        sweep.plan.seeds.len(),
        sweep.conditions.len() * sweep.plan.seeds.len(),
        args.backend,
        RunLength::of(&args)
    );
    if workspace.finished_runs() > 0 {
        println!(
            "Continuing with {} finished run(s)",
            workspace.finished_runs()
        );
    }
    let unmet = sweep.compute(&mut workspace)?;

    if let Some(shard) = sweep.plan.shard {
        return sweep.keep_part(workspace, shard);
    }
    let partial = workspace.dir().to_path_buf();
    let summary = finish::publish(
        workspace,
        &sweep.plan,
        &args,
        &sweep.loaded,
        &sweep.fixed,
        &sweep.conditions,
        &sweep.out_dir,
    )
    .with_context(|| {
        format!(
            "all runs are finished and kept in `{}`, but the study could not be completed. Remove the cause and add --resume",
            partial.display()
        )
    })?;
    sweep.report(&summary, &unmet);
    Ok(())
}

impl<'a> Sweep<'a> {
    /// Validates every argument and condition before anything is computed or written.
    fn check(args: &'a SweepArgs) -> Result<Self> {
        if args.source.is_empty() {
            bail!("`sweep` requires either <CONFIG_YML> or --preset <id>.");
        }
        let loaded = args.source.load("01_morse_liquids")?;
        let base_cfg = &loaded.config;
        let fixed = parse_and_validate_set_overrides(&args.set, base_cfg)?;
        let axes = parse_axes(args, base_cfg)?;
        let seeds = resolve_seeds(args.seeds.as_deref(), args.seed_count, args.seed_start)?;
        let condition_count = checked_grid_len(&axes)?;
        checked_total_jobs(
            condition_count,
            args.max_seeds.unwrap_or(0).max(seeds.len()),
        )?;
        for note in hidden_changes(&axes, args) {
            eprintln!("Warning: {note}.");
        }
        let grid = expand_cartesian_grid(&axes)?;
        let asked = seeds.len();
        let mut plan = SweepPlan::new(args, &loaded, &fixed, axes, seeds)?;
        let conditions = checked_conditions(base_cfg, &fixed, grid, args)?;
        // Shows wrong options before anything is computed.
        let materials = resolve_materials_options(base_cfg, &args.materials)?;
        resolve_analytics_params(base_cfg, &args.analysis, &args.analytics, materials)?;
        let out_dir = checked_out_dir(&args.out_dir)?;
        let partial = Workspace::path_for(&out_dir);
        if args.resume && args.target.is_some() && partial.join(plan::PLAN_FILENAME).is_file() {
            // Seeds that were added to reach the target stay.
            let earlier = SweepPlan::read(&partial)?.seeds;
            if earlier.starts_with(&plan.seeds) {
                plan.seeds = earlier;
            }
        }
        if let Some(max) = args.max_seeds {
            // Restored seeds contribute to both the budget and the confidence interval.
            validate_unique_seeds(&plan.seeds, max, "sweep seeds").context(
                "requested and resumed seeds must be distinct and fit within --max-seeds",
            )?;
        }
        Ok(Self {
            args,
            loaded,
            fixed,
            plan,
            conditions,
            asked,
            out_dir,
        })
    }

    /// Runs whatever is missing. Returns the conditions that miss the precision target.
    fn compute(&mut self, workspace: &mut Workspace) -> Result<Vec<usize>> {
        loop {
            let jobs = self.jobs(workspace.dir());
            for source in &self.args.reuse {
                let count = workspace.adopt(source, &self.plan, &jobs)?;
                println!("Reused {count} more run(s) of `{}`", source.display());
            }
            self.run_missing(workspace, jobs)?;
            let Some(target) = &self.args.target else {
                return Ok(Vec::new());
            };
            let have = self.plan.seeds.len();
            let results = self.results_for(workspace, &target.metric)?;
            let (unmet, needed) = target.judge(&results, have);
            let most = self.args.max_seeds.unwrap_or(0);
            if needed <= have || have >= most {
                return Ok(unmet);
            }
            extend_seeds(&mut self.plan.seeds, needed.min(most))?;
            self.plan.write(workspace.dir())?;
            println!(
                "{} condition(s) miss the target for {}. Continuing with {} seeds",
                unmet.len(),
                target.metric,
                self.plan.seeds.len()
            );
        }
    }

    fn jobs(&self, dir: &Path) -> Vec<SweepJob> {
        let seeds = &self.plan.seeds;
        let mut jobs = Vec::new();
        for condition in &self.conditions {
            for (position, &seed) in seeds.iter().enumerate() {
                if self.plan.includes(condition.index * seeds.len() + position) {
                    jobs.push(SweepJob::new(self.args, dir, condition, seed));
                }
            }
        }
        jobs
    }

    fn run_missing(&self, workspace: &mut Workspace, mut jobs: Vec<SweepJob>) -> Result<()> {
        // A condition with a failed run is left out, so it needs no further seeds. The seeds that
        // were asked for are all tried, so that the list of failures is the same after a resume.
        let asked = &self.plan.seeds[..self.asked];
        let given_up: BTreeSet<usize> = (workspace.failures())
            .filter(|run| asked.contains(&run.seed))
            .map(|run| run.condition_index)
            .collect();
        jobs.retain(|job| {
            let (index, seed) = (job.condition_index, job.seed);
            workspace.finished(index, seed).is_none()
                && !workspace.has_failed(index, seed)
                && (!given_up.contains(&index) || asked.contains(&seed))
        });
        let ctx = SweepExecContext {
            base_cfg: &self.loaded.config,
            preset_id: self.loaded.preset_id.as_deref(),
            config_path: self.loaded.file_path.as_deref().and_then(Path::to_str),
            backend: self.args.backend,
            include_curves: self.args.include_curves,
            xyz_every: self.args.xyz_every,
            xyz_include_analytics: self.args.xyz_include_analytics,
            materials_opts: resolve_materials_options(&self.loaded.config, &self.args.materials)?,
            analytics: &self.args.analytics,
            analysis: &self.args.analysis,
        };
        let workers = self
            .args
            .jobs
            .unwrap_or_else(|| default_workers(self.args.backend));
        let dir = workspace.dir().to_path_buf();
        let shared = Mutex::new((&mut *workspace, Progress::new(jobs.len())));
        run_jobs(
            &ctx,
            &jobs,
            workers,
            most_particles(&self.conditions),
            |job, outcome| {
                let record = outcome.and_then(|gpu| Workspace::describe_run(&dir, job, gpu));
                let record = record.unwrap_or_else(|err| {
                    eprintln!(
                        "The run of condition {} with seed {} failed: {err:#}",
                        job.condition_index, job.seed
                    );
                    RunRecord {
                        condition_index: job.condition_index,
                        params: job.params.clone(),
                        seed: job.seed,
                        files: BTreeMap::new(),
                        gpu: None,
                        error: Some(format!("{err:#}")),
                    }
                });
                let mut shared = shared.lock().expect("no panic while locked");
                if shared.0.finished_runs() == 0 && record.error.is_none() {
                    self.look_for_target(&job.out_path)?;
                }
                let failed = record.error.is_some();
                shared.0.record(record)?;
                if failed {
                    job.remove_partial_outputs()?;
                }
                shared.1.advance();
                Ok(())
            },
        )?;
        self.judge_failures(workspace)
    }

    /// Warns early about a misspelled observable. It is no error yet, because some are left out of
    /// short runs.
    fn look_for_target(&self, first_run: &Path) -> Result<()> {
        if let Some(target) = &self.args.target {
            let observables = SweepRunOutcome::read(first_run)?.observables;
            if !observables.contains_key(&target.metric) {
                eprintln!(
                    "Warning: the first run has no observable `{}` for --target. Its observables are in {}.",
                    target.metric,
                    first_run.display()
                );
            }
        }
        Ok(())
    }

    fn judge_failures(&self, workspace: &Workspace) -> Result<()> {
        let Some(first) = workspace.failures().next() else {
            return Ok(());
        };
        let conditions: BTreeSet<_> = workspace
            .failures()
            .map(|run| run.condition_index)
            .collect();
        if self.args.allow_failures && conditions.len() < self.conditions.len() {
            return Ok(());
        }
        let failed = workspace
            .failures()
            .map(|run| format!("condition {} with seed {}", run.condition_index, run.seed));
        bail!(
            "{} run(s) failed, {} finished and are kept in `{}`. Add --resume to try the failed runs again, or --resume --allow-failures to leave their conditions out. Failed: {}. The first error was: {}",
            workspace.failures().count(),
            workspace.finished_runs(),
            workspace.dir().display(),
            list_some(failed),
            first.error.as_deref().unwrap_or_default()
        )
    }

    /// Values of one observable for the conditions without a failed run. Runs that do not have it
    /// are skipped, for example a heat capacity that could not be computed.
    fn results_for(&self, workspace: &Workspace, metric: &str) -> Result<Vec<(usize, Vec<f64>)>> {
        let failed: BTreeSet<_> = workspace
            .failures()
            .map(|run| run.condition_index)
            .collect();
        let mut known = BTreeSet::new();
        let mut results = Vec::new();
        for index in (0..self.conditions.len()).filter(|index| !failed.contains(index)) {
            let mut values = Vec::new();
            for &seed in &self.plan.seeds {
                let path = workspace.dir().join(sweep_run_filename(index, seed));
                let observables = SweepRunOutcome::read(&path)?.observables;
                values.extend(observables.get(metric));
                known.extend(observables.into_keys());
            }
            results.push((index, values));
        }
        ensure!(
            results.is_empty() || known.contains(metric),
            "no run has an observable `{metric}`. There are {}",
            Vec::from_iter(known).join(", ")
        );
        Ok(results)
    }

    /// Finishes one part of a sweep. It becomes a study when all parts are put together.
    fn keep_part(&self, workspace: Workspace, shard: Shard) -> Result<()> {
        let runs = workspace.finished_runs();
        let (dir, _lock) = workspace.close()?;
        publish_staged_dir(&dir, &self.out_dir, true)?;
        println!(
            "Part {shard} is complete: {runs} runs in {}. When all parts are done, repeat the command without --shard, with another --out-dir and with --reuse followed by the directories of all parts.",
            self.args.out_dir.display()
        );
        Ok(())
    }

    fn report(&self, summary: &SweepManifest, unmet: &[usize]) {
        let failed = &summary.failed_runs;
        if !failed.is_empty() {
            let left_out: BTreeSet<_> = failed.iter().map(|run| run.condition_index).collect();
            eprintln!(
                "Warning: {} run(s) failed. The study leaves out condition(s) {left_out:?}.",
                failed.len()
            );
        }
        if let Some(target) = &self.args.target {
            if unmet.is_empty() {
                println!(
                    "The target for {} is met with {} seeds",
                    target.metric,
                    self.plan.seeds.len()
                );
            } else {
                eprintln!(
                    "Warning: {} condition(s) still miss the target for {} with {} seeds: {unmet:?}",
                    unmet.len(),
                    target.metric,
                    self.plan.seeds.len()
                );
            }
        }
        let too_large = |run: &&SweepRun| {
            let meta = fs::metadata(self.out_dir.join(&run.file));
            meta.is_ok_and(|meta| meta.len() > MAX_JSON_BYTES as u64)
        };
        let too_large = summary.runs.iter().filter(too_large).count();
        if too_large > 0 {
            eprintln!(
                "Warning: {too_large} run summaries exceed {} MiB, so `compare` and `paired-sweep` refuse them. Leave out --include-curves or give a larger --thermo-every.",
                MAX_JSON_BYTES / 1024 / 1024
            );
        }
        for warning in condition_warnings(&summary.conditions) {
            eprintln!("Warning: {warning}");
        }
        let out = &self.args.out_dir;
        println!(
            "Sweep complete: {} runs, {:.2} s of computing -> {}, {}, {}",
            summary.total_runs,
            summary.wall_seconds,
            out.join(SWEEP_SUMMARY_FILENAME).display(),
            out.join("sweep_table.csv").display(),
            out.join(report::SWEEP_REPORT_FILENAME).display()
        );
    }
}

/// Says which conditions cannot be trusted as they stand. A large sweep names the first ones.
pub(super) fn condition_warnings(conditions: &[ManifestCondition]) -> Vec<String> {
    const SHOWN: usize = 20;
    let warnings = |cond: &ManifestCondition| {
        let params = format_condition_params(&cond.params);
        let label = match params.as_str() {
            "" => format!("condition {}", cond.condition_index),
            _ => format!("condition {} ({params})", cond.condition_index),
        };
        let caveats = cond.caveats.as_ref();
        caveats.map_or_else(Vec::new, |c| format_reliability_warnings(&label, c))
    };
    let mut affected = conditions.iter().map(warnings).filter(|w| !w.is_empty());
    let mut shown: Vec<String> = affected.by_ref().take(SHOWN).flatten().collect();
    let more = affected.count();
    if more > 0 {
        shown.push(format!(
            "{more} more condition(s) have such problems, see {}",
            report::SWEEP_REPORT_FILENAME
        ));
    }
    shown
}

fn parse_axes(args: &SweepArgs, base_cfg: &SimulationConfig) -> Result<Vec<SweepAxis>> {
    let explicit = args
        .params
        .iter()
        .map(|spec| parse_param_axis(spec, base_cfg));
    let sizes = (!args.sizes.is_empty()).then(|| sizes_axis(&args.sizes, base_cfg));
    let spaced = args
        .linspace
        .iter()
        .map(|spec| parse_linspace_axis(spec, base_cfg));
    let axes = explicit
        .chain(spaced)
        .chain(sizes)
        .collect::<Result<Vec<_>>>()?;
    let mut seen = BTreeSet::new();
    for axis in &axes {
        if !seen.insert(&axis.path) {
            bail!("Duplicate sweep axis for parameter `{}`.", axis.path);
        }
        let mut values = axis.values.clone();
        values.sort_by(f32::total_cmp);
        if let Some(pair) = values.windows(2).find(|pair| pair[0] == pair[1]) {
            bail!(
                "The sweep axis `{}` has the value {} more than once.",
                axis.path,
                pair[0]
            );
        }
    }
    Ok(axes)
}

/// The absolute output directory. It must be new or empty and must not contain the current one.
fn checked_out_dir(out_dir: &Path) -> Result<PathBuf> {
    let absolute = std::path::absolute(out_dir)
        .with_context(|| format!("failed to resolve output dir {}", out_dir.display()))?;
    if let Ok(cwd) = std::env::current_dir() {
        let cwd = fs::canonicalize(&cwd).unwrap_or(cwd);
        let resolved = fs::canonicalize(&absolute).unwrap_or_else(|_| absolute.clone());
        if cwd.starts_with(&resolved) {
            bail!(
                "Output directory `{}` cannot be the current working directory or an ancestor of it; choose a new subdirectory instead.",
                out_dir.display()
            );
        }
    }
    ensure!(
        absolute.parent().is_some() && absolute.file_name().is_some(),
        "Output directory `{}` must have a parent directory.",
        out_dir.display()
    );
    validate_output_dir(&absolute, true)?;
    Ok(absolute)
}
