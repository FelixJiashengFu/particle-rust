use std::collections::BTreeSet;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use hive_core::{
    builtin_presets, canonicalize_param_path, find_preset, parse_yaml_config, validate_config,
    RuntimeOverrides, SimulationConfig, ValidationLevel, MAX_YAML_BYTES,
};

/// Reads a YAML file from disk while enforcing `MAX_YAML_BYTES`, safely handling non-regular files.
pub fn read_yaml_file_bounded(path: &Path) -> Result<String> {
    let file = std::fs::File::open(path)
        .with_context(|| format!("Failed to open YAML config `{}`", path.display()))?;
    let mut buf = Vec::new();
    let limit = (MAX_YAML_BYTES as u64).saturating_add(1);
    file.take(limit)
        .read_to_end(&mut buf)
        .with_context(|| format!("Failed to read YAML config `{}`", path.display()))?;
    if buf.len() > MAX_YAML_BYTES {
        bail!(
            "YAML config `{}` exceeds maximum allowed size of {} bytes",
            path.display(),
            MAX_YAML_BYTES
        );
    }
    String::from_utf8(buf)
        .with_context(|| format!("YAML config `{}` is not valid UTF-8", path.display()))
}

/// Loaded simulation configuration along with its source metadata and raw YAML text.
pub struct LoadedConfig {
    pub config: SimulationConfig,
    pub yaml_text: String,
    pub preset_id: Option<String>,
    pub file_path: Option<PathBuf>,
}

fn ensure_valid_config(cfg: &SimulationConfig, source_label: &str) -> Result<()> {
    let errors: Vec<String> = validate_config(cfg)
        .into_iter()
        .filter(|m| m.level == ValidationLevel::Error)
        .map(|m| m.message)
        .collect();
    if !errors.is_empty() {
        bail!(
            "Invalid simulation config `{source_label}` ({} error(s)):\n  - {}",
            errors.len(),
            errors.join("\n  - ")
        );
    }
    Ok(())
}

/// What the validator doubts about a configuration that it accepts.
pub fn config_warnings(cfg: &SimulationConfig) -> impl Iterator<Item = String> {
    validate_config(cfg)
        .into_iter()
        .filter(|m| m.level == ValidationLevel::Warning)
        .map(|m| m.message)
}

/// Prints every doubt once.
pub fn print_warnings(doubts: impl IntoIterator<Item = String>) {
    for doubt in doubts.into_iter().collect::<BTreeSet<_>>() {
        eprintln!("Warning: {doubt}");
    }
}

/// Resolves a YAML configuration from an explicit file path, a preset query, or a default preset ID.
pub fn load_config_source(
    file: Option<&Path>,
    preset: Option<&str>,
    default_preset: &str,
) -> Result<LoadedConfig> {
    if let Some(path) = file {
        let yaml_text = read_yaml_file_bounded(path)?;
        let config = parse_yaml_config(&yaml_text)
            .with_context(|| format!("Failed to parse YAML config `{}`", path.display()))?;
        ensure_valid_config(&config, &path.display().to_string())?;
        return Ok(LoadedConfig {
            config,
            yaml_text,
            preset_id: None,
            file_path: Some(path.to_path_buf()),
        });
    }

    if let Some(query) = preset {
        let Some(p) = find_preset(query) else {
            let ids: Vec<&str> = builtin_presets().iter().map(|b| b.id).collect();
            bail!(
                "Unknown preset `{query}`. Available presets: {}",
                ids.join(", ")
            );
        };
        let config = parse_yaml_config(p.yaml)
            .with_context(|| format!("Failed to parse built-in preset `{}`", p.id))?;
        ensure_valid_config(&config, p.id)?;
        return Ok(LoadedConfig {
            config,
            yaml_text: p.yaml.to_string(),
            preset_id: Some(p.id.to_string()),
            file_path: None,
        });
    }

    let fallback = find_preset(default_preset).unwrap_or(&builtin_presets()[0]);
    let config = parse_yaml_config(fallback.yaml)
        .with_context(|| format!("Failed to parse built-in preset `{}`", fallback.id))?;
    ensure_valid_config(&config, fallback.id)?;
    Ok(LoadedConfig {
        config,
        yaml_text: fallback.yaml.to_string(),
        preset_id: Some(fallback.id.to_string()),
        file_path: None,
    })
}

/// Validates that `val` is finite.
pub fn ensure_finite_f32(val: f32, context_desc: &str) -> Result<f32> {
    if !val.is_finite() {
        bail!("Non-finite numeric value `{val}` in `{context_desc}`.");
    }
    Ok(val)
}

/// Validates that all values in `values` are finite, and optionally distinct.
pub fn validate_finite_values(
    values: &[f32],
    require_distinct: bool,
    context_desc: &str,
) -> Result<()> {
    for (i, &val) in values.iter().enumerate() {
        ensure_finite_f32(val, context_desc)?;
        if require_distinct && values[..i].contains(&val) {
            bail!("Duplicate value `{val}` in `{context_desc}`.");
        }
    }
    Ok(())
}

/// Validates that `seeds` is non-empty, within `max_seeds`, and contains no duplicates.
pub fn validate_unique_seeds(seeds: &[u64], max_seeds: usize, label: &str) -> Result<()> {
    if seeds.is_empty() {
        bail!("`{label}` must contain at least one seed.");
    }
    if seeds.len() > max_seeds {
        bail!(
            "`{label}` count ({}) exceeds maximum allowed seeds ({max_seeds}).",
            seeds.len()
        );
    }
    let unique: BTreeSet<_> = seeds.iter().copied().collect();
    if unique.len() != seeds.len() {
        bail!("`{label}` must not contain duplicate seeds.");
    }
    Ok(())
}

/// Applies a finite parameter mutation to `cfg`, verifying it succeeds and optionally
/// round-trips exactly via `get_param_by_path`.
pub fn apply_param_mutation(
    cfg: &mut SimulationConfig,
    path: &str,
    value: f32,
    require_exact: bool,
    context_desc: &str,
) -> Result<()> {
    ensure_finite_f32(value, context_desc)?;
    if !cfg.set_param_by_path(path, value) {
        bail!(
            "Unknown or unsupported parameter path `{path}` in `{context_desc}`. \
             Expected `simulation.<field>`, `simulation.size.<x|y|z>`, \
             `particles.<species>.<field>`, or `interactions.<force>.<scope>.<param>`."
        );
    }
    if require_exact && cfg.get_param_by_path(path) != Some(value) {
        bail!("Parameter `{path}={value}` cannot be applied exactly. Choose a value that does not need rounding or clamping.");
    }
    Ok(())
}

pub(crate) fn validate_and_canonicalize_path(
    raw_path: &str,
    sample_value: f32,
    base_cfg: &SimulationConfig,
    flag_desc: &str,
) -> Result<String> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        bail!("Empty parameter path in `{flag_desc}`.");
    }
    let canon = canonicalize_param_path(trimmed, base_cfg).unwrap_or_else(|| trimmed.to_string());
    let mut probe = base_cfg.clone();
    apply_param_mutation(&mut probe, &canon, sample_value, true, flag_desc)?;
    Ok(canon)
}

pub(crate) fn parse_finite_f32(raw: &str, context_desc: &str) -> Result<f32> {
    let val: f32 = raw
        .trim()
        .parse()
        .with_context(|| format!("Invalid numeric value `{raw}` in `{context_desc}`"))?;
    ensure_finite_f32(val, context_desc)
}

/// Parses and validates repeatable `--set PATH=VALUE` arguments against `base_cfg`.
pub fn parse_and_validate_set_overrides(
    specs: &[String],
    base_cfg: &SimulationConfig,
) -> Result<RuntimeOverrides> {
    let mut overrides = RuntimeOverrides::default();
    for spec in specs {
        let Some((raw_path, raw_val)) = spec.split_once('=') else {
            bail!("Invalid `--set` argument `{spec}`: expected `PATH=VALUE`.");
        };
        let flag_desc = format!("--set {spec}");
        let val = parse_finite_f32(raw_val, &flag_desc)?;
        let path = validate_and_canonicalize_path(raw_path, val, base_cfg, &flag_desc)?;
        overrides.params.insert(path, val);
    }
    Ok(overrides)
}

/// Scales box dimensions proportionally with particle count to keep density constant during benchmarks.
pub fn scale_benchmark_config(base: &SimulationConfig, count: u32) -> SimulationConfig {
    let mut cfg = base.clone();
    if count == base.simulation.count {
        return cfg;
    }
    let base_count = base.simulation.count.max(1) as f64;
    let target_count = count.max(1) as f64;
    // Keep scaled boxes strictly above 2 * min_grid_size so periodic shifted-force LJ cutoffs
    // (validated against `rc < 0.5 * shortest` with `rc <= min_grid_size`) remain valid.
    let min_dim = base.simulation.min_grid_size.max(1.0) * 2.001;

    if base.simulation.three_dimensions {
        let scale = (target_count / base_count).cbrt() as f32;
        cfg.simulation.size.width = (base.simulation.size.width * scale).max(min_dim);
        cfg.simulation.size.height = (base.simulation.size.height * scale).max(min_dim);
        cfg.simulation.size.depth = (base.simulation.size.depth * scale).max(min_dim);
    } else {
        let scale = (target_count / base_count).sqrt() as f32;
        cfg.simulation.size.width = (base.simulation.size.width * scale).max(min_dim);
        cfg.simulation.size.height = (base.simulation.size.height * scale).max(min_dim);
    }
    cfg.simulation.count = count;
    cfg.simulation.initial_cell = None;
    cfg.simulation.initial_lattice = false;
    cfg
}

/// Prints all built-in presets cleanly to stdout.
pub fn cmd_presets() -> Result<()> {
    println!(
        "{:<26} {:<4} {:>8} {:<11} SUMMARY",
        "ID", "DIM", "COUNT", "BOUNDARY"
    );
    println!("{}", "-".repeat(96));
    for p in builtin_presets() {
        let cfg = parse_yaml_config(p.yaml)?;
        let dim = if cfg.simulation.three_dimensions {
            "3D"
        } else {
            "2D"
        };
        println!(
            "{:<26} {:<4} {:>8} {:<11} {}",
            p.id,
            dim,
            cfg.simulation.count,
            cfg.simulation.boundary.label(),
            p.summary
        );
    }
    Ok(())
}

/// Lists the built-in themes: id, group, light or dark, and their names.
pub fn cmd_themes() -> Result<()> {
    use crate::ui::themes::THEMES;
    println!(
        "{:<18} {:<10} {:<6} {:<18} NAME",
        "ID", "GROUP", "TONE", "PATTERN"
    );
    println!("{}", "-".repeat(72));
    for t in THEMES {
        println!(
            "{:<18} {:<10} {:<6} {:<18} {} / {}",
            t.id,
            t.group.label(crate::ui::i18n::UiLang::En),
            if t.dark { "dark" } else { "light" },
            format!("{:?}", t.pattern),
            t.name(crate::ui::i18n::UiLang::En),
            t.name(crate::ui::i18n::UiLang::Zh)
        );
    }
    Ok(())
}

/// Parses and validates one or more YAML simulation files, returning an error if any has `Error` diagnostics.
pub fn cmd_validate(configs: &[PathBuf]) -> Result<()> {
    let mut total_errors = 0usize;

    for path in configs {
        let yaml = match read_yaml_file_bounded(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[ERROR] {}: failed to read file: {e:#}", path.display());
                total_errors += 1;
                continue;
            }
        };

        let cfg = match parse_yaml_config(&yaml) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("[ERROR] {}: YAML parse error: {e:#}", path.display());
                total_errors += 1;
                continue;
            }
        };

        let msgs = validate_config(&cfg);
        let errs = msgs
            .iter()
            .filter(|m| m.level == ValidationLevel::Error)
            .count();
        let warns = msgs
            .iter()
            .filter(|m| m.level == ValidationLevel::Warning)
            .count();
        total_errors += errs;

        let eff_grid = cfg.effective_grid_size();
        let cells = cfg.effective_grid_cells();
        let dim = if cfg.simulation.three_dimensions {
            "3D"
        } else {
            "2D"
        };
        let status = if errs > 0 { "INVALID" } else { "OK" };
        println!(
            "[{status}] {} ({dim}, N={}, species={}, pair={}, 3body={}, indiv={}, anneal={}, rxn={}, bonds={}, !params={}, grid={:.2} [{},{},{}])",
            path.display(),
            cfg.simulation.count,
            cfg.species_count(),
            cfg.pairwise.len(),
            cfg.three_body.len(),
            cfg.individual.len(),
            cfg.annealing.len(),
            cfg.reactions.len(),
            cfg.bond_rules.len(),
            cfg.live_params.len(),
            eff_grid,
            cells[0],
            cells[1],
            cells[2],
        );
        for msg in &msgs {
            let tag = match msg.level {
                ValidationLevel::Info => "INFO",
                ValidationLevel::Warning => "WARN",
                ValidationLevel::Error => "ERROR",
            };
            println!("  [{tag}] {}", msg.message);
        }
        if errs == 0 && warns == 0 && msgs.is_empty() {
            println!("  [INFO] No issues detected.");
        }
    }

    if total_errors > 0 {
        bail!("Validation failed with {total_errors} error(s).");
    }
    Ok(())
}

#[cfg(test)]
mod tests;
