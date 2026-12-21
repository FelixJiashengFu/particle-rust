//! Background file loaders and validators for custom YAML configs, `.xyz`/`.xyz.gz`
//! trajectories, and exported `study.json` archives in Materials Lab.
use std::fs;
use std::path::Path;
use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use hive_analytics::{
    hydrate_trajectory,
    local::{LocalMap, MAX_LAB_PARTICLES},
    read_extended_xyz_frames_with_budget,
    scattering::ReciprocalPlane,
    ThermoHistory, TrajectoryHydrationOptions, MAX_TRAJECTORY_BYTES,
};
use hive_core::{
    ensure_valid_config, parse_yaml_config, ParticleSnapshot, SimulationConfig, MAX_YAML_BYTES,
};

use super::{
    provenance::LAB_SCHEMA_VERSION,
    study::{Observation, Plan, Study},
    worker::{self, Output},
};
use crate::history::DEFAULT_HISTORY_MAX_BYTES;

/// Upper bound on an imported `study.json` file (64 MiB).
pub const MAX_STUDY_JSON_BYTES: u64 = 64 * 1024 * 1024;

pub struct LoadedYaml {
    pub cfg: Box<SimulationConfig>,
    pub plan: Plan,
    pub obs: Box<Observation>,
}

pub struct LoadedTrajectory {
    pub cfg: Box<SimulationConfig>,
    pub plan: Plan,
    pub frames: Vec<Arc<ParticleSnapshot>>,
    pub thermo_history: ThermoHistory,
    pub source_path: Option<String>,
    pub obs: Box<Observation>,
}

pub struct LoadedStudy {
    pub cfg: Box<SimulationConfig>,
    pub study: Arc<Study>,
}

pub fn load_yaml_file(
    path: &Path,
    seed: u64,
    progress: &dyn Fn(u64, u64) -> bool,
) -> Result<LoadedYaml> {
    let meta = fs::metadata(path).with_context(|| format!("Cannot read {}", path.display()))?;
    ensure!(meta.is_file(), "{} is not a regular file", path.display());
    ensure!(
        meta.len() <= MAX_YAML_BYTES as u64,
        "YAML file exceeds the {MAX_YAML_BYTES}-byte limit"
    );
    let text =
        fs::read_to_string(path).with_context(|| format!("Failed to read {}", path.display()))?;
    ensure!(
        text.len() <= MAX_YAML_BYTES,
        "YAML file exceeds the {MAX_YAML_BYTES}-byte limit"
    );
    let cfg = parse_yaml_config(&text)?;
    ensure_valid_config(&cfg)?;
    let n = cfg.simulation.count as usize;
    ensure!(
        (1..=MAX_LAB_PARTICLES).contains(&n),
        "The laboratory supports 1–{MAX_LAB_PARTICLES} particles (got {n})"
    );
    let plan = Plan::new(&cfg);
    let Output::Frame(obs) = worker::preview(&cfg, &plan, seed, 0, progress)? else {
        anyhow::bail!("Unexpected worker output while previewing YAML");
    };
    Ok(LoadedYaml {
        cfg: Box::new(cfg),
        plan,
        obs,
    })
}

pub fn load_trajectory_file(path: &Path) -> Result<LoadedTrajectory> {
    let meta = fs::metadata(path).with_context(|| format!("Cannot read {}", path.display()))?;
    ensure!(meta.is_file(), "{} is not a regular file", path.display());
    ensure!(
        meta.len() <= MAX_TRAJECTORY_BYTES,
        "Trajectory file exceeds the {MAX_TRAJECTORY_BYTES}-byte limit"
    );
    let parsed = read_extended_xyz_frames_with_budget(path, DEFAULT_HISTORY_MAX_BYTES)?;
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("trajectory.xyz");
    let hydrated = hydrate_trajectory(
        parsed,
        &TrajectoryHydrationOptions {
            name: Some(name),
            ..Default::default()
        },
    )?;
    ensure!(!hydrated.frames.is_empty(), "Trajectory contains no frames");
    for (idx, snap) in hydrated.frames.iter().enumerate() {
        let n = snap.len();
        ensure!(
            (1..=MAX_LAB_PARTICLES).contains(&n),
            "Frame {idx}: the laboratory supports 1–{MAX_LAB_PARTICLES} particles (got {n})"
        );
        ensure!(
            snap.positions.iter().flatten().all(|x| x.is_finite()),
            "Frame {idx}: trajectory contains non-finite coordinates"
        );
    }
    let reference = (hydrated.frames.len() >= 2).then(|| Arc::clone(&hydrated.frames[0]));
    let frame = Arc::clone(
        hydrated
            .frames
            .last()
            .context("Trajectory contains no frames")?,
    );
    let plan = Plan::new(&hydrated.config);
    let obs = worker::captured_observation(&frame, reference.as_deref(), &plan)?;
    Ok(LoadedTrajectory {
        cfg: Box::new(hydrated.config),
        plan,
        frames: hydrated.frames,
        thermo_history: hydrated.thermo_history,
        source_path: Some(path.display().to_string()),
        obs: Box::new(obs),
    })
}

pub fn load_study_path(path: &Path) -> Result<LoadedStudy> {
    let json_path = if path.is_dir() {
        path.join("study.json")
    } else {
        path.to_path_buf()
    };
    let meta =
        fs::metadata(&json_path).with_context(|| format!("Cannot find {}", json_path.display()))?;
    ensure!(
        meta.is_file(),
        "{} is not a regular file",
        json_path.display()
    );
    ensure!(
        meta.len() <= MAX_STUDY_JSON_BYTES,
        "study.json exceeds the {MAX_STUDY_JSON_BYTES}-byte limit"
    );
    let bytes =
        fs::read(&json_path).with_context(|| format!("Failed to read {}", json_path.display()))?;
    let study: Study = serde_json::from_slice(&bytes)
        .with_context(|| format!("Failed to parse {}", json_path.display()))?;
    let cfg = validate_study(&study)?;
    Ok(LoadedStudy {
        cfg: Box::new(cfg),
        study: Arc::new(study),
    })
}

pub fn validate_study(study: &Study) -> Result<SimulationConfig> {
    ensure!(
        !study.version.trim().is_empty(),
        "Study version string is empty"
    );
    ensure!(
        study.provenance.schema_version.as_ref() == LAB_SCHEMA_VERSION,
        "Unsupported study schema version `{}` (expected `{LAB_SCHEMA_VERSION}`)",
        study.provenance.schema_version
    );
    ensure!(!study.conditions.is_empty(), "Study contains no conditions");
    ensure!(
        study.plan.baseline < study.conditions.len(),
        "Study baseline condition index {} is out of range",
        study.plan.baseline
    );
    let mut first_cfg = None;
    for (idx, cond) in study.conditions.iter().enumerate() {
        ensure!(
            cond.yaml.len() <= MAX_YAML_BYTES,
            "Condition {idx} YAML exceeds {MAX_YAML_BYTES} bytes"
        );
        let cfg = parse_yaml_config(&cond.yaml)
            .with_context(|| format!("Condition {idx} contains invalid YAML"))?;
        ensure_valid_config(&cfg)
            .with_context(|| format!("Condition {idx} failed config validation"))?;
        let n = cfg.simulation.count as usize;
        ensure!(
            (1..=MAX_LAB_PARTICLES).contains(&n),
            "Condition {idx} exceeds {MAX_LAB_PARTICLES} particles (got {n})"
        );
        ensure!(!cond.trials.is_empty(), "Condition {idx} has no trials");
        validate_local_map(&cond.example.map)
            .with_context(|| format!("Condition {idx} has an invalid local map"))?;
        if let Some(plane) = &cond.example.plane {
            validate_plane(plane)
                .with_context(|| format!("Condition {idx} has an invalid reciprocal plane"))?;
        }
        if first_cfg.is_none() {
            first_cfg = Some(cfg);
        }
    }
    first_cfg.context("Study contains no conditions")
}

fn validate_local_map(map: &LocalMap) -> Result<()> {
    let n = map.sites.len();
    ensure!(
        (1..=MAX_LAB_PARTICLES).contains(&n),
        "Local map must contain 1–{MAX_LAB_PARTICLES} sites (got {n})"
    );
    ensure!(
        map.lengths.iter().all(|v| v.is_finite() && *v >= 0.0),
        "Local map contains non-finite box lengths"
    );
    ensure!(
        map.probe.cutoff.is_finite() && map.probe.cutoff > 0.0,
        "Local map contains invalid probe cutoff"
    );
    for site in &map.sites {
        ensure!(
            site.position.iter().all(|x| x.is_finite()),
            "Local map contains non-finite site coordinates"
        );
        ensure!(
            (site.kind as usize) < map.species.len(),
            "Local map site references unknown species {}",
            site.kind
        );
        for opt in [site.mean_distance, site.shift, site.d2_min, site.dilation] {
            ensure!(
                opt.is_none_or(f64::is_finite),
                "Local map contains non-finite site metric"
            );
        }
        if let Some(neighbors) = &site.neighbors {
            ensure!(
                neighbors.iter().all(|&j| j < n),
                "Local map contains out-of-range neighbor index"
            );
        }
    }
    Ok(())
}

fn validate_plane(plane: &ReciprocalPlane) -> Result<()> {
    ensure!(
        plane.spacing.iter().all(|v| v.is_finite() && *v > 0.0),
        "Reciprocal plane contains invalid spacing"
    );
    ensure!(
        plane.points.iter().all(|p| p.intensity.is_finite()),
        "Reciprocal plane contains non-finite intensity"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lab::{export, provenance::ProvenanceInput, study};
    use hive_analytics::write_extended_xyz_trajectory;
    use hive_core::{find_preset, CpuSimulation};

    #[test]
    fn study_json_round_trip_and_export_reload() {
        let cfg = parse_yaml_config(find_preset("21").unwrap().yaml).unwrap();
        let mut plan = Plan::new(&cfg);
        plan.parameter = Some(cfg.live_params[0].path.clone());
        plan.values = vec![4.0, 20.0];
        plan.seeds = vec![17, 42];
        plan.steps = 6;
        plan.discard = 2;
        plan.samples = 2;
        plan.order = 6;

        let original =
            study::run_with_provenance(&cfg, plan, ProvenanceInput::default(), &|_, _| true)
                .unwrap();

        let dir = tempfile::tempdir().unwrap();
        let out_dir = dir.path().join("exported-study");
        export::write_study(&original, &out_dir).unwrap();

        let loaded = load_study_path(&out_dir).unwrap();
        assert_eq!(loaded.study.version, original.version);
        assert_eq!(loaded.study.name, original.name);
        assert_eq!(loaded.study.conditions.len(), original.conditions.len());
        assert_eq!(loaded.study.plan.steps, original.plan.steps);
        assert_eq!(
            loaded.study.conditions[0].example.map.sites.len(),
            original.conditions[0].example.map.sites.len()
        );
        assert_eq!(
            loaded.study.conditions[0].trials.len(),
            original.conditions[0].trials.len()
        );

        // Reject unsupported schema version.
        let bad_path = dir.path().join("bad-study.json");
        let mut val: serde_json::Value =
            serde_json::from_slice(&fs::read(out_dir.join("study.json")).unwrap()).unwrap();
        val["provenance"]["schema_version"] = serde_json::Value::String("99.0.0".into());
        fs::write(&bad_path, serde_json::to_vec(&val).unwrap()).unwrap();
        assert!(load_study_path(&bad_path).is_err());
    }

    #[test]
    fn yaml_loader_validates_and_previews_custom_config() {
        let dir = tempfile::tempdir().unwrap();
        let yaml_path = dir.path().join("custom.yml");
        fs::write(&yaml_path, find_preset("21").unwrap().yaml).unwrap();

        let loaded = load_yaml_file(&yaml_path, 42, &|_, _| true).unwrap();
        assert_eq!(loaded.obs.map.step, 0);
        assert!(!loaded.obs.map.sites.is_empty());

        let oversized_path = dir.path().join("huge.yml");
        fs::write(&oversized_path, vec![b' '; MAX_YAML_BYTES + 16]).unwrap();
        assert!(load_yaml_file(&oversized_path, 42, &|_, _| true).is_err());
    }

    #[test]
    fn trajectory_loader_retains_all_frames_and_uses_frame_zero_as_reference() {
        let cfg = parse_yaml_config(find_preset("21").unwrap().yaml).unwrap();
        let mut sim = CpuSimulation::new(&cfg, 7);
        let f0 = sim.snapshot();
        sim.step(5);
        let f1 = sim.snapshot();
        sim.step(5);
        let f2 = sim.snapshot();

        let dir = tempfile::tempdir().unwrap();
        for name in ["run.xyz", "run.xyz.gz"] {
            let xyz_path = dir.path().join(name);
            write_extended_xyz_trajectory(&xyz_path, &[&f0, &f1, &f2], &cfg).unwrap();

            let loaded = load_trajectory_file(&xyz_path).unwrap();
            assert_eq!(loaded.frames.len(), 3);
            assert_eq!(loaded.frames[0].step, 0);
            assert_eq!(loaded.frames[1].step, 5);
            assert_eq!(loaded.frames[2].step, 10);
            assert_eq!(loaded.obs.map.step, 10);
            assert_eq!(loaded.obs.map.reference_step, Some(0));
            assert!(loaded.obs.map.sites.iter().any(|s| s.d2_min.is_some()));
        }

        // Single-frame trajectory retains 1 frame with no deformation reference.
        let single_path = dir.path().join("single.xyz");
        write_extended_xyz_trajectory(&single_path, &[&f0], &cfg).unwrap();
        let single = load_trajectory_file(&single_path).unwrap();
        assert_eq!(single.frames.len(), 1);
        assert_eq!(single.frames[0].step, 0);
        assert!(single.obs.map.reference_step.is_none());
    }

    #[test]
    fn trajectory_loader_retains_full_thermo_history_beyond_sixteen_frames() {
        let cfg = parse_yaml_config(find_preset("21").unwrap().yaml).unwrap();
        let mut sim = CpuSimulation::new(&cfg, 11);
        let mut snaps = Vec::with_capacity(20);
        for i in 0..20 {
            if i > 0 {
                sim.step(2);
            }
            snaps.push(sim.snapshot());
        }
        let refs: Vec<_> = snaps.iter().collect();
        let dir = tempfile::tempdir().unwrap();
        for name in ["long.xyz", "long.xyz.gz"] {
            let xyz_path = dir.path().join(name);
            write_extended_xyz_trajectory(&xyz_path, &refs, &cfg).unwrap();
            let loaded = load_trajectory_file(&xyz_path).unwrap();
            assert_eq!(loaded.frames.len(), 20);
            assert_eq!(loaded.thermo_history.points().len(), 20);
            assert_eq!(loaded.thermo_history.points()[0].step, 0);
            assert_eq!(loaded.thermo_history.points()[19].step, 38);
            assert!(loaded.source_path.is_some());
        }
    }

    #[test]
    fn trajectory_loader_rejects_invalid_intermediate_frames() {
        let cfg = parse_yaml_config(find_preset("21").unwrap().yaml).unwrap();
        let mut sim = CpuSimulation::new(&cfg, 7);
        let f0 = sim.snapshot();
        sim.step(5);
        let f1 = sim.snapshot();
        sim.step(5);
        let f2 = sim.snapshot();

        let dir = tempfile::tempdir().unwrap();
        let bad_nan_path = dir.path().join("bad_nan.xyz");
        write_extended_xyz_trajectory(&bad_nan_path, &[&f0, &f1, &f2], &cfg).unwrap();
        let text = fs::read_to_string(&bad_nan_path).unwrap();
        let lines_per_frame = f0.len() + 2;
        let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
        let mid_first_atom = lines_per_frame + 2;
        let mut cols: Vec<&str> = lines[mid_first_atom].split_whitespace().collect();
        cols[1] = "NaN";
        lines[mid_first_atom] = cols.join(" ");
        fs::write(&bad_nan_path, lines.join("\n") + "\n").unwrap();
        assert!(load_trajectory_file(&bad_nan_path).is_err());
    }
}
