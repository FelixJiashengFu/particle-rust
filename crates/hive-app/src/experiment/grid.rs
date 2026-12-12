use std::collections::{BTreeMap, BTreeSet};

use anyhow::{bail, Context, Result};
use hive_core::{ensure_valid_config, RuntimeOverrides, SimulationConfig};

use crate::config_io::{parse_finite_f32, validate_and_canonicalize_path};

/// Maximum number of discrete values allowed on a single sweep axis (`--param` or `--linspace`).
pub const MAX_SWEEP_AXIS_VALUES: usize = 10_000;

/// Maximum number of seeds allowed in a single sweep (`--seeds` or `--seed-count`).
pub const MAX_SWEEP_SEEDS: usize = 10_000;

/// Maximum total number of sweep jobs (Cartesian grid conditions × seeds) allowed in one sweep.
pub const MAX_SWEEP_JOBS: usize = 100_000;

/// One validated parameter sweep axis with its canonical path and ordered values.
#[derive(Debug, Clone, PartialEq)]
pub struct SweepAxis {
    pub path: String,
    pub values: Vec<f32>,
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
        if list.is_empty() {
            bail!("`--seeds` must contain at least one seed.");
        }
        if list.len() > MAX_SWEEP_SEEDS {
            bail!(
                "`--seeds` count ({}) exceeds maximum allowed seeds ({MAX_SWEEP_SEEDS}).",
                list.len()
            );
        }
        let unique: BTreeSet<_> = list.iter().copied().collect();
        if unique.len() != list.len() {
            bail!(
                "`--seeds` must not contain duplicate seeds (each run needs a unique output file)."
            );
        }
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

/// Parses `--param` and `--linspace` axes and rejects duplicate parameter paths.
pub(super) fn parse_sweep_axes(
    params: &[String],
    linspace: &[String],
    base_cfg: &SimulationConfig,
) -> Result<Vec<SweepAxis>> {
    let mut axes = Vec::new();
    let mut seen_axes = BTreeSet::new();
    for spec in params {
        let axis = parse_param_axis(spec, base_cfg)?;
        if !seen_axes.insert(axis.path.clone()) {
            bail!("Duplicate sweep axis for parameter `{}`.", axis.path);
        }
        axes.push(axis);
    }
    for spec in linspace {
        let axis = parse_linspace_axis(spec, base_cfg)?;
        if !seen_axes.insert(axis.path.clone()) {
            bail!("Duplicate sweep axis for parameter `{}`.", axis.path);
        }
        axes.push(axis);
    }
    Ok(axes)
}

pub(super) fn format_overrides_for_error(overrides: &BTreeMap<String, f32>) -> String {
    if overrides.is_empty() {
        return "no overrides".to_string();
    }
    overrides
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Merges fixed `--set` overrides with each grid point and validates every resulting config upfront.
pub(super) fn validate_condition_overrides(
    base_cfg: &SimulationConfig,
    fixed_overrides: &RuntimeOverrides,
    conditions: &[BTreeMap<String, f32>],
) -> Result<Vec<BTreeMap<String, f32>>> {
    let mut condition_overrides = Vec::with_capacity(conditions.len());
    for (cond_idx, cond_params) in conditions.iter().enumerate() {
        let mut applied = fixed_overrides.params.clone();
        for (k, &v) in cond_params {
            applied.insert(k.clone(), v);
        }
        let overrides = RuntimeOverrides {
            params: applied.clone(),
            ..Default::default()
        };
        let cfg = base_cfg.apply_overrides(&overrides);
        ensure_valid_config(&cfg).with_context(|| {
            let overrides_desc = format_overrides_for_error(&applied);
            format!("Invalid configuration for sweep condition {cond_idx} ({overrides_desc})")
        })?;
        condition_overrides.push(applied);
    }
    Ok(condition_overrides)
}

#[cfg(test)]
mod tests {
    use hive_core::{find_preset, parse_yaml_config};

    use super::*;

    #[test]
    fn seed_sequences_are_unique_and_do_not_overflow() {
        assert!(resolve_seeds(Some(&[7, 7]), None, 1).is_err());
        assert!(resolve_seeds(None, Some(2), u64::MAX).is_err());
        assert_eq!(
            resolve_seeds(None, Some(1), u64::MAX).unwrap(),
            vec![u64::MAX]
        );
        assert_eq!(
            resolve_seeds(None, Some(2), u64::MAX - 1).unwrap(),
            vec![u64::MAX - 1, u64::MAX]
        );
        assert_eq!(resolve_seeds(Some(&[9, 2]), None, 1).unwrap(), vec![9, 2]);
    }

    #[test]
    fn linspace_and_cartesian_product_are_deterministic() {
        let cfg = parse_yaml_config(find_preset("06_stillinger_weber_3d").unwrap().yaml).unwrap();
        let a1 = parse_linspace_axis(
            "interactions.stillinger_weber.Si-Si-Si.lambda=10:30:3",
            &cfg,
        )
        .expect("linspace");
        assert_eq!(a1.values, vec![10.0, 20.0, 30.0]);
        let a2 = parse_param_axis("simulation.targetVelocity=0.5,1.5", &cfg).expect("param");
        let grid = expand_cartesian_grid(&[a1, a2]).expect("cartesian grid");
        assert_eq!(grid.len(), 6);
        assert_eq!(
            grid[0].get("interactions.stillinger_weber.Si-Si-Si.lambda"),
            Some(&10.0)
        );
        assert_eq!(grid[0].get("simulation.targetVelocity"), Some(&0.5));
        assert_eq!(
            grid[5].get("interactions.stillinger_weber.Si-Si-Si.lambda"),
            Some(&30.0)
        );
        assert_eq!(grid[5].get("simulation.targetVelocity"), Some(&1.5));
    }

    #[test]
    fn oversized_axis_and_seed_counts_are_rejected_before_allocation() {
        let cfg = parse_yaml_config(find_preset("01_morse_liquids").unwrap().yaml).unwrap();

        let over_axis = MAX_SWEEP_AXIS_VALUES + 1;
        let linspace_err =
            parse_linspace_axis(&format!("simulation.targetVelocity=1:2:{over_axis}"), &cfg)
                .unwrap_err();
        assert!(linspace_err.to_string().contains(&over_axis.to_string()));
        assert!(linspace_err
            .to_string()
            .contains(&MAX_SWEEP_AXIS_VALUES.to_string()));

        let max_usize_err = parse_linspace_axis(
            &format!("simulation.targetVelocity=1:2:{}", usize::MAX),
            &cfg,
        )
        .unwrap_err();
        assert!(max_usize_err
            .to_string()
            .contains(&MAX_SWEEP_AXIS_VALUES.to_string()));

        let oversized_param_vals = std::iter::repeat_n("1.0", over_axis)
            .collect::<Vec<_>>()
            .join(",");
        let param_err = parse_param_axis(
            &format!("simulation.targetVelocity={oversized_param_vals}"),
            &cfg,
        )
        .unwrap_err();
        assert!(param_err.to_string().contains(&over_axis.to_string()));
        assert!(param_err
            .to_string()
            .contains(&MAX_SWEEP_AXIS_VALUES.to_string()));

        let over_seeds = MAX_SWEEP_SEEDS + 1;
        let seed_count_err = resolve_seeds(None, Some(over_seeds), 1).unwrap_err();
        assert!(seed_count_err.to_string().contains(&over_seeds.to_string()));
        assert!(seed_count_err
            .to_string()
            .contains(&MAX_SWEEP_SEEDS.to_string()));

        let seed_max_err = resolve_seeds(None, Some(usize::MAX), 1).unwrap_err();
        assert!(seed_max_err
            .to_string()
            .contains(&MAX_SWEEP_SEEDS.to_string()));

        let oversized_seed_list: Vec<u64> = (0..over_seeds as u64).collect();
        let seeds_list_err = resolve_seeds(Some(&oversized_seed_list), None, 1).unwrap_err();
        assert!(seeds_list_err.to_string().contains(&over_seeds.to_string()));
        assert!(seeds_list_err
            .to_string()
            .contains(&MAX_SWEEP_SEEDS.to_string()));
    }

    #[test]
    fn cartesian_grid_and_total_jobs_enforce_checked_limits() {
        let a1 = SweepAxis {
            path: "simulation.targetVelocity".to_string(),
            values: vec![1.0; 1_000],
        };
        let a2 = SweepAxis {
            path: "simulation.dT".to_string(),
            values: vec![0.001; 1_000],
        };
        let a3 = SweepAxis {
            path: "simulation.size.x".to_string(),
            values: vec![10.0; 1_000],
        };
        let grid_err = expand_cartesian_grid(&[a1, a2, a3]).unwrap_err();
        assert!(grid_err.to_string().contains(&MAX_SWEEP_JOBS.to_string()));

        let overflow_err = checked_total_jobs(usize::MAX, 2).unwrap_err();
        assert!(overflow_err.to_string().contains("overflows usize"));

        let over_jobs_err = checked_total_jobs(1_000, 101).unwrap_err();
        assert!(over_jobs_err.to_string().contains("101000"));
        assert!(over_jobs_err
            .to_string()
            .contains(&MAX_SWEEP_JOBS.to_string()));
    }
}
