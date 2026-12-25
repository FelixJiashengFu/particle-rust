//! What a sweep computes, written down before the first run.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use serde_json::Map;

use super::*;
use crate::config_io::LoadedConfig;
use crate::study_bundle::sha256_hex;

pub(super) const PLAN_FILENAME: &str = "sweep_plan.json";
const PLAN_SCHEMA: &str = "hive-sweep-plan/1";

/// Part `index` (from 1) of `count` parts of a sweep.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Shard {
    index: usize,
    count: usize,
}

impl Shard {
    fn contains(self, job: usize) -> bool {
        job % self.count == self.index - 1
    }
}

impl FromStr for Shard {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let parts = text.split_once('/').and_then(|(index, count)| {
            Some((index.trim().parse().ok()?, count.trim().parse().ok()?))
        });
        match parts {
            Some((index, count)) if (1..=count).contains(&index) => Ok(Self { index, count }),
            _ => Err(format!("`{text}` is not a part such as 1/3, 2/3 or 3/3")),
        }
    }
}

impl fmt::Display for Shard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.index, self.count)
    }
}

/// A sweep as asked for. It is stored next to the runs, so that an interrupted sweep can continue
/// and runs of several sweeps can be combined.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct SweepPlan {
    schema: String,
    /// Everything that decides the outcome of a run apart from its condition and seed.
    recipe: Map<String, Value>,
    pub(super) axes: Vec<SweepAxis>,
    pub(super) seeds: Vec<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) shard: Option<Shard>,
}

impl SweepPlan {
    pub(super) fn new(
        args: &SweepArgs,
        loaded: &LoadedConfig,
        fixed: &RuntimeOverrides,
        axes: Vec<SweepAxis>,
        seeds: Vec<u64>,
    ) -> Result<Self> {
        let materials = resolve_materials_options(&loaded.config, &args.materials)?;
        let analytics =
            resolve_analytics_params(&loaded.config, &args.analysis, &args.analytics, materials)?;
        let recipe = json!({
            "binary_version": APP_VERSION,
            "config_sha256": sha256_hex(loaded.yaml_text.as_bytes()),
            "preset": loaded.preset_id,
            "backend": backend_name(args.backend),
            "steps": args.time.is_none().then_some(args.steps),
            "time": args.time,
            "fixed_overrides": fixed.params,
            "thermo_every": args.analysis.thermo_every,
            "order_every": args.analysis.order_every,
            "analytics": analytics,
            "include_curves": args.include_curves,
            "out_materials": args.out_materials,
            "out_bundles": args.out_bundles,
            "out_xyz": args.out_xyz,
            "xyz_every": args.xyz_every,
            "xyz_include_analytics": args.xyz_include_analytics,
        });
        let plan = Self {
            schema: PLAN_SCHEMA.to_string(),
            recipe: recipe.as_object().cloned().unwrap_or_default(),
            axes,
            seeds,
            shard: args.shard,
        };
        // Numbers take the form that they have after reading the file, so that plans compare equal.
        serde_json::from_str(&serde_json::to_string(&plan)?).context("plan of the sweep")
    }

    pub(super) fn read(dir: &Path) -> Result<Self> {
        let path = dir.join(PLAN_FILENAME);
        ensure!(
            path.is_file(),
            "`{}` contains no {PLAN_FILENAME}. Only sweeps of version 0.18.1 or later can be continued or reused",
            dir.display()
        );
        let text = read_json_file_bounded_no_follow(&path, "sweep plan")?;
        let plan: Self = serde_json::from_str(&text)
            .with_context(|| format!("invalid sweep plan `{}`", path.display()))?;
        ensure!(
            plan.schema == PLAN_SCHEMA,
            "`{}` has the unknown format `{}`",
            path.display(),
            plan.schema
        );
        Ok(plan)
    }

    /// Replaces the plan in `dir` in one step.
    pub(super) fn write(&self, dir: &Path) -> Result<()> {
        let mut file = tempfile::NamedTempFile::new_in(dir)?;
        serde_json::to_writer_pretty(&mut file, self)?;
        writeln!(file)?;
        file.persist(dir.join(PLAN_FILENAME))
            .with_context(|| format!("failed to write {PLAN_FILENAME} in {}", dir.display()))?;
        Ok(())
    }

    /// Refuses to combine runs that were computed differently.
    pub(super) fn ensure_same_recipe(&self, other: &Self, dir: &Path) -> Result<()> {
        let keys: BTreeSet<&String> = self.recipe.keys().chain(other.recipe.keys()).collect();
        let differing: Vec<String> = keys
            .into_iter()
            .filter(|key| self.recipe.get(*key) != other.recipe.get(*key))
            .map(|key| {
                let show = |plan: &Self| plan.recipe.get(key).unwrap_or(&Value::Null).to_string();
                format!("{key} (there {}, here {})", show(other), show(self))
            })
            .collect();
        ensure!(
            differing.is_empty(),
            "the runs in `{}` were computed differently: {}",
            dir.display(),
            differing.join(", ")
        );
        Ok(())
    }

    /// Whether this process computes the run with this position in the whole sweep.
    pub(super) fn includes(&self, job: usize) -> bool {
        self.shard.is_none_or(|shard| shard.contains(job))
    }
}

pub(super) fn backend_name(backend: BackendChoice) -> &'static str {
    match backend {
        BackendChoice::Cpu => "cpu",
        BackendChoice::Gpu => "gpu",
    }
}
