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
        bail!("Parameter cannot be applied exactly: {path}");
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
    apply_param_mutation(&mut probe, &canon, sample_value, false, flag_desc)?;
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
mod tests {
    use super::*;

    #[test]
    fn load_default_and_named_presets() {
        let def = load_config_source(None, None, "01_morse_liquids").expect("default preset");
        assert_eq!(def.preset_id.as_deref(), Some("01_morse_liquids"));
        assert_eq!(def.config.simulation.count, 2048);

        let oled = load_config_source(None, Some("oled_host_guest"), "01_morse_liquids")
            .expect("OLED host–guest preset");
        assert_eq!(oled.preset_id.as_deref(), Some("18_oled_host_guest"));
        assert!(oled.config.simulation.three_dimensions);
    }

    #[test]
    fn every_embedded_preset_loads_by_id_without_external_yaml() {
        for preset in builtin_presets() {
            let loaded = load_config_source(None, Some(preset.id), "01_morse_liquids").unwrap();
            assert_eq!(loaded.preset_id.as_deref(), Some(preset.id));
            assert_eq!(loaded.yaml_text, preset.yaml);
            assert!(loaded.file_path.is_none());
            assert_eq!(
                loaded.config.name,
                parse_yaml_config(preset.yaml).unwrap().name
            );
        }
    }

    #[test]
    fn unknown_preset_returns_helpful_error() {
        let err = load_config_source(None, Some("nonexistent_preset_xyz"), "01_morse_liquids")
            .err()
            .expect("should error");
        assert!(err.to_string().contains("Available presets"));
    }

    #[test]
    fn benchmark_scaling_preserves_density() {
        let base = load_config_source(None, Some("10_benchmark_100k"), "10_benchmark_100k")
            .expect("bench preset")
            .config;
        let scaled = scale_benchmark_config(&base, 1000);
        assert_eq!(scaled.simulation.count, 1000);
        assert!((scaled.simulation.size.width - 100.0).abs() < 1e-3);
        assert!((scaled.simulation.size.height - 100.0).abs() < 1e-3);
    }

    #[test]
    fn validate_all_presets_and_temp_invalid_file() {
        // Test cmd_validate against a temporary valid and invalid YAML file
        let tmp = std::env::temp_dir().join("hive_app_validate_test.yml");
        std::fs::write(&tmp, builtin_presets()[0].yaml).expect("write temp yaml");
        cmd_validate(std::slice::from_ref(&tmp)).expect("valid yaml should pass");

        std::fs::write(
            &tmp,
            "simulation:\n  count: 10\n  dT: -1.0\nparticles: {}\n",
        )
        .expect("write invalid yaml");
        assert!(cmd_validate(std::slice::from_ref(&tmp)).is_err());
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn load_config_source_and_validate_enforce_particle_and_species_limits() {
        use hive_core::{MAX_PARTICLE_COUNT, MAX_SPECIES_COUNT};

        let dir = std::env::temp_dir().join(format!("hive_app_limits_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");

        // Particle count at limit -> accepted
        let at_particles = dir.join("at_particles.yml");
        std::fs::write(
            &at_particles,
            format!(
                "simulation:\n  count: {MAX_PARTICLE_COUNT}\nparticles:\n  A:\n    mass: 1.0\n"
            ),
        )
        .unwrap();
        assert!(load_config_source(Some(&at_particles), None, "01_morse_liquids").is_ok());
        assert!(cmd_validate(std::slice::from_ref(&at_particles)).is_ok());

        // Particle count above limit -> rejected
        let over_particles = dir.join("over_particles.yml");
        std::fs::write(
            &over_particles,
            format!(
                "simulation:\n  count: {}\nparticles:\n  A:\n    mass: 1.0\n",
                MAX_PARTICLE_COUNT + 1
            ),
        )
        .unwrap();
        let err = load_config_source(Some(&over_particles), None, "01_morse_liquids")
            .err()
            .expect("oversized particle count must fail");
        assert!(format!("{err:#}").contains(&MAX_PARTICLE_COUNT.to_string()));
        assert!(cmd_validate(std::slice::from_ref(&over_particles)).is_err());

        // Species count at limit -> accepted
        let mut at_species_yaml = String::from("simulation:\n  count: 10\nparticles:\n");
        for i in 0..MAX_SPECIES_COUNT {
            at_species_yaml.push_str(&format!("  S{i}:\n    mass: 1.0\n"));
        }
        let at_species = dir.join("at_species.yml");
        std::fs::write(&at_species, &at_species_yaml).unwrap();
        assert!(load_config_source(Some(&at_species), None, "01_morse_liquids").is_ok());
        assert!(cmd_validate(std::slice::from_ref(&at_species)).is_ok());

        // Species count above limit -> rejected
        let mut over_species_yaml = at_species_yaml;
        over_species_yaml.push_str("  Overflow:\n    mass: 1.0\n");
        let over_species = dir.join("over_species.yml");
        std::fs::write(&over_species, &over_species_yaml).unwrap();
        let err = load_config_source(Some(&over_species), None, "01_morse_liquids")
            .err()
            .expect("oversized species count must fail");
        assert!(format!("{err:#}").contains(&MAX_SPECIES_COUNT.to_string()));
        assert!(cmd_validate(std::slice::from_ref(&over_species)).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_config_source_rejects_non_finite_yaml_values() {
        let cases = [
            (
                "inf",
                "simulation:\n  count: 1\n  size:\n    width: .inf\n    height: 100.0\nparticles:\n  A:\n    mass: 1.0\n",
                "simulation.size.width",
            ),
            (
                "neg_inf",
                "simulation:\n  count: 1\n  dT: -.inf\n  size:\n    width: 100.0\n    height: 100.0\nparticles:\n  A:\n    mass: 1.0\n",
                "simulation.dT",
            ),
            (
                "nan",
                "simulation:\n  count: 1\n  dT: .nan\n  size:\n    width: .nan\n    height: 100.0\nparticles:\n  A:\n    mass: .nan\n",
                "particles.A.mass",
            ),
        ];

        for (tag, yaml, expected_field) in cases {
            let tmp = std::env::temp_dir().join(format!("hive_app_nonfinite_{tag}.yml"));
            std::fs::write(&tmp, yaml).expect("write nonfinite yaml");

            let err = load_config_source(Some(&tmp), None, "01_morse_liquids")
                .err()
                .unwrap_or_else(|| panic!("expected load_config_source error for `{tag}`"));
            let msg = err.to_string();
            assert!(
                msg.contains(expected_field),
                "expected error for `{tag}` to mention `{expected_field}`, got: {msg}"
            );
            assert!(
                cmd_validate(std::slice::from_ref(&tmp)).is_err(),
                "expected cmd_validate to fail cleanly for `{tag}`"
            );

            let _ = std::fs::remove_file(&tmp);
        }
    }

    #[test]
    fn bounded_yaml_reader_rejects_oversized_file() {
        let tmp = std::env::temp_dir().join("hive_app_oversized_test.yml");
        let oversized = vec![b' '; MAX_YAML_BYTES + 1];
        std::fs::write(&tmp, &oversized).expect("write oversized temp yaml");

        let read_err = read_yaml_file_bounded(&tmp).expect_err("oversized file should be rejected");
        assert!(read_err
            .to_string()
            .contains("exceeds maximum allowed size"));

        let load_err = load_config_source(Some(&tmp), None, "01_morse_liquids")
            .err()
            .expect("load_config_source should reject oversized file");
        assert!(load_err
            .to_string()
            .contains("exceeds maximum allowed size"));

        assert!(cmd_validate(std::slice::from_ref(&tmp)).is_err());
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn validate_set_overrides_accepts_valid_and_rejects_unknown() {
        let cfg = parse_yaml_config(find_preset("06_stillinger_weber_3d").unwrap().yaml).unwrap();
        let overrides = parse_and_validate_set_overrides(
            &[
                "interactions.stillinger_weber.Si-Si-Si.lambda=30".to_string(),
                "simulation.targetVelocity=2.5".to_string(),
                "simulation.count=64".to_string(),
            ],
            &cfg,
        )
        .expect("valid overrides");
        let applied = cfg.apply_overrides(&overrides);
        assert_eq!(applied.simulation.count, 64);
        assert!((applied.simulation.target_velocity - 2.5).abs() < 1e-5);
        assert!(
            (applied
                .get_param_by_path("interactions.stillinger_weber.Si-Si-Si.lambda")
                .unwrap()
                - 30.0)
                .abs()
                < 1e-5
        );

        let err =
            parse_and_validate_set_overrides(&["interactions.unknown.path=1.0".to_string()], &cfg)
                .unwrap_err();
        assert!(err
            .to_string()
            .contains("Unknown or unsupported parameter path"));
    }

    #[test]
    fn scale_benchmark_config_clears_initial_cell_for_all_crystal_presets_on_count_change() {
        const CRYSTAL_PRESETS: [&str; 10] = [
            "21_graphene",
            "22_mos2",
            "23_cspbbr3",
            "24_cantor_alloy",
            "25_cof_pores",
            "26_kagome",
            "27_hbn_sheet",
            "28_diamond",
            "29_fluorite",
            "30_nial_b2",
        ];

        for preset_id in CRYSTAL_PRESETS {
            let base = load_config_source(None, Some(preset_id), "01_morse_liquids")
                .unwrap_or_else(|e| panic!("failed to load preset `{preset_id}`: {e:#}"))
                .config;
            assert!(
                base.simulation.initial_cell.is_some(),
                "expected `{preset_id}` to define initialCell"
            );

            // Native count preserves initial_cell intact.
            let native = scale_benchmark_config(&base, base.simulation.count);
            assert!(
                native.simulation.initial_cell.is_some(),
                "native count should preserve initialCell for `{preset_id}`"
            );
            hive_core::ensure_valid_config(&native)
                .unwrap_or_else(|e| panic!("native `{preset_id}` should be valid: {e:#}"));

            // Mismatched counts clear initial_cell and initial_lattice and pass validation.
            for count in [100u32, 1000, 10_000] {
                let scaled = scale_benchmark_config(&base, count);
                assert_eq!(scaled.simulation.count, count);
                if count != base.simulation.count {
                    assert!(
                        scaled.simulation.initial_cell.is_none(),
                        "`{preset_id}` at count={count} should clear initial_cell"
                    );
                    assert!(
                        !scaled.simulation.initial_lattice,
                        "`{preset_id}` at count={count} should clear initial_lattice"
                    );
                }
                hive_core::ensure_valid_config(&scaled).unwrap_or_else(|e| {
                    panic!("scaled `{preset_id}` at count={count} failed validation: {e:#}")
                });
            }

            // Verify fallback initialization via shuffled_types succeeds cleanly (including multi-species presets like 30_nial_b2).
            let scaled_100 = scale_benchmark_config(&base, 100);
            let init = hive_core::try_init_particles(&scaled_100, 42).unwrap_or_else(|e| {
                panic!("scaled `{preset_id}` at count=100 failed try_init_particles: {e:#}")
            });
            assert_eq!(init.particles.len(), 100);
        }
    }

    #[test]
    fn scale_benchmark_config_clears_or_preserves_initial_lattice_based_on_count() {
        let lattice_2d_yaml = r#"
name: "2D Lattice Test"
simulation:
  count: 64
  threeDimensions: false
  initialLattice: true
  minGridSize: 5.0
  size: { width: 40.0, height: 40.0 }
particles:
  A: { mass: 1.0, radius: 0.5 }
"#;
        let lattice_3d_yaml = r#"
name: "3D Lattice Test"
simulation:
  count: 64
  threeDimensions: true
  initialLattice: true
  minGridSize: 5.0
  size: { width: 40.0, height: 40.0, depth: 40.0 }
particles:
  A: { mass: 1.0, radius: 0.5 }
"#;

        for (label, yaml) in [("2D", lattice_2d_yaml), ("3D", lattice_3d_yaml)] {
            let base = parse_yaml_config(yaml).expect("parse lattice yaml");
            hive_core::ensure_valid_config(&base).expect("base lattice config should be valid");
            assert!(base.simulation.initial_lattice);

            // Native count preserves initial_lattice.
            let native = scale_benchmark_config(&base, base.simulation.count);
            assert!(
                native.simulation.initial_lattice,
                "{label} native count should preserve initial_lattice"
            );
            hive_core::ensure_valid_config(&native).expect("native lattice config should be valid");

            // Mismatched counts clear initial_lattice and pass validation.
            for count in [100u32, 1000, 10_000] {
                let scaled = scale_benchmark_config(&base, count);
                assert_eq!(scaled.simulation.count, count);
                assert!(
                    !scaled.simulation.initial_lattice,
                    "{label} scaled count={count} should clear initial_lattice"
                );
                assert!(scaled.simulation.initial_cell.is_none());
                hive_core::ensure_valid_config(&scaled).unwrap_or_else(|e| {
                    panic!("{label} scaled count={count} failed validation: {e:#}")
                });
            }
        }
    }
}
