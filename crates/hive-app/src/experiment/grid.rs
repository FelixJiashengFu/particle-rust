use super::*;
/// Maximum number of discrete values allowed on a single sweep axis (`--param` or `--linspace`).
pub const MAX_SWEEP_AXIS_VALUES: usize = 10_000;

/// Maximum number of seeds allowed in a single sweep (`--seeds` or `--seed-count`).
pub const MAX_SWEEP_SEEDS: usize = 10_000;

/// Maximum total number of sweep jobs (Cartesian grid conditions × seeds) allowed in one sweep.
pub const MAX_SWEEP_JOBS: usize = 100_000;

/// Maximum number of grid conditions allowed in one sweep. With many species fewer are allowed,
/// see [`max_conditions`].
pub const MAX_SWEEP_CONDITIONS: usize = 10_000;

/// One validated parameter sweep axis with its canonical path and ordered values.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SweepAxis {
    pub path: String,
    pub values: Vec<f32>,
}

impl From<&SweepAxis> for hive_analytics::sweep::SweepAxis {
    fn from(axis: &SweepAxis) -> Self {
        Self {
            path: axis.path.clone(),
            values: axis.values.iter().map(|&v| serde_json::json!(v)).collect(),
        }
    }
}

/// Parses and validates `--param PATH=V1,V2,...`.
pub fn parse_param_axis(spec: &str, base_cfg: &SimulationConfig) -> Result<SweepAxis> {
    let Some((raw_path, raw_vals)) = spec.split_once('=') else {
        bail!("Invalid `--param` argument `{spec}`: expected `PATH=V1,V2,...`.");
    };
    let flag_desc = format!("--param {spec}");
    let count = raw_vals
        .split(',')
        .filter(|item| !item.trim().is_empty())
        .count();
    if count == 0 {
        bail!("No numeric values provided in `{flag_desc}`.");
    }
    if count > MAX_SWEEP_AXIS_VALUES {
        bail!(
            "`--param` value count ({count}) exceeds maximum allowed per axis ({MAX_SWEEP_AXIS_VALUES}) in `{flag_desc}`."
        );
    }
    let mut values = Vec::with_capacity(count);
    for item in raw_vals.split(',') {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            continue;
        }
        values.push(parse_finite_f32(trimmed, &flag_desc)?);
    }
    let path = validate_and_canonicalize_path(raw_path, values[0], base_cfg, &flag_desc)?;
    Ok(SweepAxis { path, values })
}

/// Parses and validates `--linspace PATH=START:END:N`.
pub fn parse_linspace_axis(spec: &str, base_cfg: &SimulationConfig) -> Result<SweepAxis> {
    let Some((raw_path, raw_range)) = spec.split_once('=') else {
        bail!("Invalid `--linspace` argument `{spec}`: expected `PATH=START:END:N`.");
    };
    let flag_desc = format!("--linspace {spec}");
    let parts: Vec<&str> = raw_range.split(':').collect();
    if parts.len() != 3 {
        bail!("Invalid `--linspace` range `{raw_range}` in `{flag_desc}`: expected `START:END:N`.");
    }
    let start = parse_finite_f32(parts[0], &flag_desc)?;
    let end = parse_finite_f32(parts[1], &flag_desc)?;
    let count: usize = parts[2]
        .trim()
        .parse()
        .with_context(|| format!("Invalid count `{}` in `{flag_desc}`", parts[2]))?;
    if count == 0 {
        bail!("`--linspace` count N must be >= 1 in `{flag_desc}`.");
    }
    if count > MAX_SWEEP_AXIS_VALUES {
        bail!(
            "`--linspace` count ({count}) exceeds maximum allowed per axis ({MAX_SWEEP_AXIS_VALUES}) in `{flag_desc}`."
        );
    }
    let path = validate_and_canonicalize_path(raw_path, start, base_cfg, &flag_desc)?;
    let values = if count == 1 {
        vec![start]
    } else {
        let denom = (count - 1) as f64;
        (0..count)
            .map(|i| (start as f64 + (end as f64 - start as f64) * (i as f64 / denom)) as f32)
            .collect()
    };
    Ok(SweepAxis { path, values })
}

/// Resolves deterministic PRNG seeds from `--seeds` or `--seed-count` / `--seed-start`.
pub fn resolve_seeds(
    seeds: Option<&[u64]>,
    seed_count: Option<usize>,
    seed_start: u64,
) -> Result<Vec<u64>> {
    if let Some(list) = seeds {
        validate_unique_seeds(list, MAX_SWEEP_SEEDS, "--seeds")?;
        return Ok(list.to_vec());
    }
    if let Some(n) = seed_count {
        if n == 0 {
            bail!("`--seed-count` must be >= 1.");
        }
        if n > MAX_SWEEP_SEEDS {
            bail!("`--seed-count` ({n}) exceeds maximum allowed seeds ({MAX_SWEEP_SEEDS}).");
        }
        let last_offset =
            u64::try_from(n - 1).context("`--seed-count` exceeds the supported seed range")?;
        seed_start
            .checked_add(last_offset)
            .context("`--seed-start` + `--seed-count` exceeds the u64 seed range")?;
        return Ok((0..n).map(|i| seed_start + i as u64).collect());
    }
    Ok(vec![42])
}

/// Computes the Cartesian grid cardinality using checked arithmetic and enforces `MAX_SWEEP_JOBS`.
pub(super) fn checked_grid_len(axes: &[SweepAxis]) -> Result<usize> {
    let mut total: usize = 1;
    for axis in axes {
        if axis.values.len() > MAX_SWEEP_AXIS_VALUES {
            bail!(
                "Sweep axis `{}` has {} values, exceeding maximum allowed per axis ({MAX_SWEEP_AXIS_VALUES}).",
                axis.path,
                axis.values.len()
            );
        }
        let Some(next) = total.checked_mul(axis.values.len()) else {
            bail!(
                "Sweep grid size overflows usize while expanding axis `{}` ({} * {}); maximum allowed jobs is {MAX_SWEEP_JOBS}.",
                axis.path,
                total,
                axis.values.len()
            );
        };
        if next > MAX_SWEEP_JOBS {
            bail!(
                "Sweep grid has {next} conditions (at axis `{}`), exceeding maximum allowed jobs ({MAX_SWEEP_JOBS}).",
                axis.path
            );
        }
        total = next;
    }
    Ok(total)
}

/// Computes total sweep jobs (`conditions * seeds`) using checked arithmetic and enforces `MAX_SWEEP_JOBS`.
pub(super) fn checked_total_jobs(condition_count: usize, seed_count: usize) -> Result<usize> {
    let Some(total) = condition_count.checked_mul(seed_count) else {
        bail!(
            "Total sweep jobs ({condition_count} conditions x {seed_count} seeds) overflows usize; maximum allowed jobs is {MAX_SWEEP_JOBS}."
        );
    };
    if total > MAX_SWEEP_JOBS {
        bail!(
            "Total sweep jobs ({condition_count} conditions x {seed_count} seeds = {total}) exceeds maximum allowed jobs ({MAX_SWEEP_JOBS})."
        );
    }
    Ok(total)
}

/// Bytes that the statistics of one condition take in `sweep_summary.json`, from above.
///
/// Measured without indentation: 23 kB for 1 species, 40 kB for 3, 93 kB for 8 and 257 kB for 16.
/// The statistics of species pairs make it grow with the square.
pub(super) fn condition_bytes(species: usize) -> usize {
    18_500 + 5_800 * species + 720 * species * species
}

/// Number of conditions whose `sweep_summary.json` stays below the `MAX_STUDY_JSON_BYTES` that
/// `compare`, `paired-sweep`, Studio and the Python tools read.
pub(super) fn max_conditions(species: usize) -> usize {
    // The list of runs takes about 300 bytes per run.
    let for_statistics = MAX_STUDY_JSON_BYTES - 400 * MAX_SWEEP_JOBS;
    (for_statistics / condition_bytes(species)).min(MAX_SWEEP_CONDITIONS)
}

/// Expands the deterministic Cartesian product of sweep axes.
pub fn expand_cartesian_grid(axes: &[SweepAxis]) -> Result<Vec<BTreeMap<String, f32>>> {
    checked_grid_len(axes)?;
    let mut grid: Vec<BTreeMap<String, f32>> = vec![BTreeMap::new()];
    for axis in axes {
        let next_len = grid
            .len()
            .checked_mul(axis.values.len())
            .filter(|&n| n <= MAX_SWEEP_JOBS)
            .with_context(|| {
                format!(
                    "Sweep grid size at axis `{}` exceeds maximum allowed jobs ({MAX_SWEEP_JOBS}).",
                    axis.path
                )
            })?;
        let mut next = Vec::with_capacity(next_len);
        for existing in &grid {
            for &val in &axis.values {
                let mut point = existing.clone();
                point.insert(axis.path.clone(), val);
                next.push(point);
            }
        }
        grid = next;
    }
    Ok(grid)
}

/// One point of the parameter grid.
pub(super) struct Condition {
    pub(super) index: usize,
    /// Values of the sweep axes, and the box edges that follow from `--sizes`.
    pub(super) params: BTreeMap<String, f32>,
    /// The same together with the fixed overrides.
    pub(super) overrides: BTreeMap<String, f32>,
    pub(super) steps: u64,
    particles: usize,
}

/// How long every run is.
#[derive(Debug, Clone, Copy)]
pub(super) enum RunLength {
    Steps(u64),
    /// Simulated time, so that conditions with different time steps can be compared.
    Time(f64),
}

impl std::fmt::Display for RunLength {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Steps(steps) => write!(f, "steps={steps}"),
            Self::Time(time) => write!(f, "time={time}"),
        }
    }
}

impl RunLength {
    pub(super) fn of(args: &SweepArgs) -> Self {
        args.time.map_or(Self::Steps(args.steps), Self::Time)
    }

    fn steps(self, dt: f32) -> Result<u64> {
        match self {
            Self::Steps(steps) => Ok(steps),
            Self::Time(time) => {
                let steps = (time / f64::from(dt)).round();
                ensure!(
                    (1.0..1e15).contains(&steps),
                    "--time {time} is not between 1 and 1e15 steps of {dt}"
                );
                Ok(steps as u64)
            }
        }
    }
}

const COUNT_PATH: &str = "simulation.count";
const EDGE_PATHS: [&str; 3] = [
    "simulation.size.width",
    "simulation.size.height",
    "simulation.size.depth",
];

/// The axis of `--sizes`: particle counts at constant density.
pub(super) fn sizes_axis(sizes: &[u32], base_cfg: &SimulationConfig) -> Result<SweepAxis> {
    ensure!(
        base_cfg.simulation.initial_cell.is_none(),
        "--sizes cannot enlarge a configuration with an initialCell, because the cell fixes the particles and the box"
    );
    Ok(SweepAxis {
        path: COUNT_PATH.to_string(),
        values: sizes.iter().map(|&n| n as f32).collect(),
    })
}

/// Scales the box of `cfg` to `count` particles.
fn edges_at_constant_density(cfg: &SimulationConfig, count: f32) -> Vec<(String, f32)> {
    let s = &cfg.simulation;
    let dimensions = if s.three_dimensions { 3 } else { 2 };
    let factor = (f64::from(count) / f64::from(s.count)).powf(1.0 / dimensions as f64);
    let edges = s.size.as_array(s.three_dimensions);
    let scaled = edges.map(|edge| (f64::from(edge) * factor) as f32);
    let paths = EDGE_PATHS.iter().map(|path| path.to_string());
    paths.zip(scaled).take(dimensions).collect()
}

/// Tells about axes that change more than their name says.
pub(super) fn hidden_changes(axes: &[SweepAxis], args: &SweepArgs) -> Vec<String> {
    let varies = |path: &str| {
        axes.iter()
            .any(|axis| axis.path == path && axis.values.len() > 1)
    };
    let mut notes = Vec::new();
    if varies("simulation.dT") && args.time.is_none() {
        notes.push("conditions with different time steps run for the same number of steps and therefore cover different times. Use --time to give them the same length".to_string());
    }
    if varies(COUNT_PATH) && args.sizes.is_empty() {
        notes.push("the box does not grow with simulation.count, so that the density changes. Use --sizes to change the size of the system at constant density".to_string());
    }
    notes
}

/// Checks every condition before any output is created and prints what the validator doubts.
pub(super) fn checked_conditions(
    base_cfg: &SimulationConfig,
    fixed: &RuntimeOverrides,
    grid: Vec<BTreeMap<String, f32>>,
    args: &SweepArgs,
) -> Result<Vec<Condition>> {
    let species = base_cfg.particles.len();
    let allowed = max_conditions(species);
    ensure!(
        grid.len() <= allowed,
        "Sweep grid has {} conditions. At most {allowed} are possible with {species} species, because a larger summary could not be read back. Split the grid into several sweeps.",
        grid.len()
    );
    let mut doubts = Vec::new();
    let mut conditions = Vec::with_capacity(grid.len());
    let with = |params: &BTreeMap<String, f32>| {
        let mut overrides = RuntimeOverrides {
            params: fixed.params.clone(),
            ..Default::default()
        };
        overrides
            .params
            .extend(params.iter().map(|(k, &v)| (k.clone(), v)));
        overrides
    };
    for (index, mut params) in grid.into_iter().enumerate() {
        if !args.sizes.is_empty() {
            let count = params.remove(COUNT_PATH).unwrap_or_default();
            let reference = base_cfg.apply_overrides(&with(&params));
            params.extend(edges_at_constant_density(&reference, count));
            params.insert(COUNT_PATH.to_string(), count);
        }
        let overrides = with(&params);
        let cfg = base_cfg.apply_overrides(&overrides);
        ensure_valid_config(&cfg).with_context(|| {
            let description = format_overrides_for_error(&overrides.params);
            format!("Invalid configuration for sweep condition {index} ({description})")
        })?;
        // The manifest and reuse keys must describe what was simulated. Some setters
        // round integer settings or clamp out-of-range values even in a valid config.
        for (path, &value) in &overrides.params {
            ensure!(
                cfg.get_param_by_path(path) == Some(value),
                "Sweep condition {index}: `{path}={value}` cannot be applied exactly. Choose a value that does not need rounding or clamping."
            );
        }
        doubts.extend(config_warnings(&cfg));
        conditions.push(Condition {
            index,
            params,
            overrides: overrides.params,
            steps: RunLength::of(args).steps(cfg.simulation.dt)?,
            particles: cfg.simulation.count as usize,
        });
    }
    print_warnings(doubts);
    Ok(conditions)
}

pub(super) fn most_particles(conditions: &[Condition]) -> usize {
    conditions.iter().map(|c| c.particles).max().unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hive_core::{find_preset, parse_yaml_config};

    fn conditions(args: &SweepArgs, axes: &[SweepAxis]) -> Result<Vec<Condition>> {
        let preset = find_preset("31_constant_pressure_fluid").expect("preset");
        let cfg = parse_yaml_config(preset.yaml).expect("valid preset");
        let grid = expand_cartesian_grid(axes)?;
        checked_conditions(&cfg, &RuntimeOverrides::default(), grid, args)
    }

    #[test]
    fn sizes_keep_the_density_and_the_shape_of_the_box() {
        let preset = find_preset("31_constant_pressure_fluid").expect("preset");
        let mut cfg = parse_yaml_config(preset.yaml).expect("valid preset");
        cfg.simulation.size.width *= 2.0;
        let density = |count: f32, edges: &[(String, f32)]| {
            count / edges.iter().map(|(_, edge)| edge).product::<f32>()
        };
        let own = edges_at_constant_density(&cfg, cfg.simulation.count as f32);
        for count in [343.0, 8000.0] {
            let edges = edges_at_constant_density(&cfg, count);
            let ratio = density(count, &edges) / density(cfg.simulation.count as f32, &own);
            assert!((ratio - 1.0).abs() < 1e-5, "{ratio}");
            assert!((edges[0].1 / edges[1].1 - 2.0).abs() < 1e-5);
        }
    }

    #[test]
    fn time_gives_every_time_step_the_same_length() {
        let args = SweepArgs {
            time: Some(8.0),
            ..Default::default()
        };
        let axis = SweepAxis {
            path: "simulation.dT".to_string(),
            values: vec![0.001, 0.002, 0.004],
        };
        let steps: Vec<u64> = conditions(&args, &[axis])
            .unwrap()
            .iter()
            .map(|c| c.steps)
            .collect();
        assert_eq!(steps, [8000, 4000, 2000]);
        assert!(RunLength::Time(1e-9).steps(0.004).is_err());
    }
}
