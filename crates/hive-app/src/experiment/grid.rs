use super::*;
/// Maximum number of discrete values allowed on a single sweep axis (`--param` or `--linspace`).
pub const MAX_SWEEP_AXIS_VALUES: usize = 10_000;

/// Maximum number of seeds allowed in a single sweep (`--seeds` or `--seed-count`).
pub const MAX_SWEEP_SEEDS: usize = 10_000;

/// Maximum total number of sweep jobs (Cartesian grid conditions × seeds) allowed in one sweep.
pub const MAX_SWEEP_JOBS: usize = 100_000;

/// One validated parameter sweep axis with its canonical path and ordered values.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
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

/// Checks every condition before any output is created, prints what the validator doubts, and
/// returns the overrides of each condition with the largest particle count.
pub(super) fn validated_conditions(
    base_cfg: &SimulationConfig,
    fixed: &RuntimeOverrides,
    conditions: &[BTreeMap<String, f32>],
) -> Result<(Vec<BTreeMap<String, f32>>, usize)> {
    let mut doubts = Vec::new();
    let mut most_particles = 0usize;
    let mut applied_overrides = Vec::with_capacity(conditions.len());
    for (index, condition) in conditions.iter().enumerate() {
        let mut overrides = RuntimeOverrides {
            params: fixed.params.clone(),
            ..Default::default()
        };
        overrides
            .params
            .extend(condition.iter().map(|(k, &v)| (k.clone(), v)));
        let cfg = base_cfg.apply_overrides(&overrides);
        ensure_valid_config(&cfg).with_context(|| {
            let description = format_overrides_for_error(&overrides.params);
            format!("Invalid configuration for sweep condition {index} ({description})")
        })?;
        doubts.extend(config_warnings(&cfg));
        most_particles = most_particles.max(cfg.simulation.count as usize);
        applied_overrides.push(overrides.params);
    }
    print_warnings(doubts);
    Ok((applied_overrides, most_particles))
}
