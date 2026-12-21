//! Atomic observable bundle exporter for Materials Lab trajectories and single-frame views.
use super::field;
use crate::export_helpers::APP_VERSION;
use crate::lab::{
    provenance::{sha256_hex, utc_now_iso8601, LAB_SCHEMA_VERSION},
    reading::{Metric, Reading},
    study::{Observation, Plan},
    worker,
};
use crate::study_bundle::{publish_staged_dir, validate_output_dir};
use anyhow::{bail, Result};
use hive_analytics::{local::Probe, ThermoHistory};
use hive_core::{ParticleSnapshot, SimulationConfig};
use serde::{Deserialize, Serialize};
use std::fmt::Write;
use std::fs;
use std::path::Path;
use std::sync::Arc;

/// Snapshot of Materials Lab structure/trajectory state handed to the export worker thread.
pub struct TrajectoryExportInput {
    pub name: String,
    pub yaml: String,
    pub cfg: SimulationConfig,
    pub plan: Plan,
    pub frames: Vec<Arc<ParticleSnapshot>>,
    pub thermo_history: ThermoHistory,
    pub cached_readings: Vec<Option<Reading>>,
    pub active_idx: usize,
    pub reference_idx: Option<usize>,
    pub active_obs: Arc<Observation>,
    pub source_preset: Option<String>,
    pub source_path: Option<String>,
}

/// Provenance and summary metadata written to `trajectory.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryMetadata {
    pub schema_version: String,
    pub binary_version: String,
    pub timestamp_utc: String,
    pub target_platform: String,
    pub name: String,
    pub source_preset: Option<String>,
    pub source_path: Option<String>,
    pub input_config_sha256: String,
    pub frame_count: usize,
    pub active_frame_index: usize,
    pub active_step: u64,
    pub reference_frame_index: Option<usize>,
    pub reference_step: Option<u64>,
    pub complete_frames: usize,
    pub incomplete_frames: usize,
    pub probe: Probe,
    pub axes: [usize; 2],
    pub order: i32,
    pub scatter_species: Option<usize>,
    pub files: Vec<String>,
}

/// Writes `frames.csv`, `thermo_trace.csv`, `sites.csv`, `modes.csv`, `trajectory.json`,
/// and `crystal.yml` into a staged directory and publishes atomically via `publish_staged_dir`.
pub fn write_trajectory_bundle(
    input: &TrajectoryExportInput,
    out: &Path,
    progress: &dyn Fn(u64, u64) -> bool,
) -> Result<()> {
    validate_output_dir(out, false)?;
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp = tempfile::tempdir_in(parent)?;
    let dir = tmp.path();

    let readings = resolve_all_readings(input, progress)?;
    let complete_frames = readings.iter().filter(|r| r.is_some()).count();
    let frame_count = readings.len();
    let incomplete_frames = frame_count.saturating_sub(complete_frames);

    let frames_csv = format_frames_csv(&readings)?;
    let thermo_csv = format_trajectory_thermo_csv(input, &readings)?;
    let sites_csv = format_active_sites_csv(&input.active_obs)?;
    let modes_csv = format_active_modes_csv(&input.active_obs)?;

    let reference_step = input
        .reference_idx
        .and_then(|idx| input.frames.get(idx))
        .map(|s| s.step)
        .or(input.active_obs.map.reference_step);

    let files = vec![
        "frames.csv".to_owned(),
        "thermo_trace.csv".to_owned(),
        "sites.csv".to_owned(),
        "modes.csv".to_owned(),
        "trajectory.json".to_owned(),
        "crystal.yml".to_owned(),
    ];
    let metadata = TrajectoryMetadata {
        schema_version: LAB_SCHEMA_VERSION.to_owned(),
        binary_version: APP_VERSION.to_owned(),
        timestamp_utc: utc_now_iso8601(),
        target_platform: format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
        name: input.name.clone(),
        source_preset: input.source_preset.clone(),
        source_path: input.source_path.clone(),
        input_config_sha256: sha256_hex(input.yaml.as_bytes()),
        frame_count,
        active_frame_index: input.active_idx,
        active_step: input.active_obs.map.step,
        reference_frame_index: input.reference_idx,
        reference_step,
        complete_frames,
        incomplete_frames,
        probe: input.plan.probe,
        axes: input.plan.axes,
        order: input.plan.order,
        scatter_species: input.plan.scatter_species,
        files,
    };
    let metadata_json = serde_json::to_vec_pretty(&metadata)?;

    for (name, content) in [
        ("frames.csv", frames_csv.as_bytes()),
        ("thermo_trace.csv", thermo_csv.as_bytes()),
        ("sites.csv", sites_csv.as_bytes()),
        ("modes.csv", modes_csv.as_bytes()),
        ("trajectory.json", metadata_json.as_slice()),
        ("crystal.yml", input.yaml.as_bytes()),
    ] {
        fs::write(dir.join(name), content)?;
    }

    publish_staged_dir(dir, out, false)?;
    Ok(())
}

fn resolve_all_readings(
    input: &TrajectoryExportInput,
    progress: &dyn Fn(u64, u64) -> bool,
) -> Result<Vec<Option<Reading>>> {
    if input.frames.is_empty() {
        let single = Reading {
            step: input.active_obs.map.step,
            time: input
                .thermo_history
                .points()
                .first()
                .map_or(0.0, |p| p.time),
            temperature: input
                .thermo_history
                .points()
                .first()
                .map_or(f64::NAN, |p| p.temperature as f64),
            potential_per_site: input.thermo_history.points().first().map_or(f64::NAN, |p| {
                p.potential_energy as f64 / input.active_obs.map.sites.len().max(1) as f64
            }),
            shell: input.active_obs.map.stats.clone(),
        };
        return Ok(vec![Some(single)]);
    }
    let total = input.frames.len();
    let ref_snap = input
        .reference_idx
        .and_then(|idx| input.frames.get(idx))
        .map(Arc::as_ref);
    let points = input.thermo_history.points();
    let mut out = Vec::with_capacity(total);
    for (idx, frame) in input.frames.iter().enumerate() {
        if !progress(idx as u64, total as u64) {
            bail!("Cancelled");
        }
        if let Some(existing) = input.cached_readings.get(idx).and_then(Option::as_ref) {
            out.push(Some(existing.clone()));
            continue;
        }
        let thermo = points
            .get(idx)
            .filter(|p| p.step == frame.step)
            .or_else(|| points.iter().find(|p| p.step == frame.step));
        let reading = worker::frame_reading(frame, ref_snap, input.plan.probe, thermo, &input.cfg)?;
        out.push(Some(reading));
    }
    let _ = progress(total as u64, total as u64);
    Ok(out)
}

fn format_frames_csv(readings: &[Option<Reading>]) -> Result<String> {
    let mut out = "frame_index,step,time,centers,fitted".to_owned();
    for m in Metric::ALL {
        write!(out, ",{}", m.key())?;
    }
    out.push('\n');
    for (idx, reading) in readings.iter().enumerate() {
        let Some(r) = reading else {
            continue;
        };
        write!(
            out,
            "{idx},{},{},{},{}",
            r.step, r.time, r.shell.centers, r.shell.fitted
        )?;
        for m in Metric::ALL {
            let val = m.value(r).filter(|v| v.is_finite());
            write!(out, ",{}", field(val))?;
        }
        out.push('\n');
    }
    Ok(out)
}

fn format_trajectory_thermo_csv(
    input: &TrajectoryExportInput,
    readings: &[Option<Reading>],
) -> Result<String> {
    let mut out = "frame_index,step,time,temperature,potential_per_site\n".to_owned();
    let points = input.thermo_history.points();
    if !points.is_empty() {
        let default_n = input.active_obs.map.sites.len().max(1) as f64;
        for (idx, pt) in points.iter().enumerate() {
            let n = input
                .frames
                .get(idx)
                .map_or(default_n, |f| f.len().max(1) as f64);
            writeln!(
                out,
                "{idx},{},{},{},{}",
                pt.step,
                pt.time,
                pt.temperature as f64,
                pt.potential_energy as f64 / n
            )?;
        }
    } else {
        for (idx, reading) in readings.iter().enumerate() {
            if let Some(r) = reading {
                writeln!(
                    out,
                    "{idx},{},{},{},{}",
                    r.step,
                    r.time,
                    field(r.temperature.is_finite().then_some(r.temperature)),
                    field(
                        r.potential_per_site
                            .is_finite()
                            .then_some(r.potential_per_site)
                    )
                )?;
            }
        }
    }
    Ok(out)
}

fn format_active_sites_csv(obs: &Observation) -> Result<String> {
    let mut out =
        "step,id,type,x,y,z,coordination,mean_distance,shift,d2_min,dilation,lost\n".to_owned();
    let step = obs.map.step;
    for p in &obs.map.sites {
        let [x, y, z] = p.position;
        writeln!(
            out,
            "{step},{},{},{x},{y},{z},{},{},{},{},{},{}",
            p.id,
            p.kind,
            field(p.neighbors.as_ref().map(|v| v.len() as f64)),
            field(p.mean_distance),
            field(p.shift),
            field(p.d2_min),
            field(p.dilation),
            field(p.lost.map(|v| v as f64))
        )?;
    }
    Ok(out)
}

fn format_active_modes_csv(obs: &Observation) -> Result<String> {
    let mut out = "step,h,k,l,kx,ky,kz,s_k\n".to_owned();
    let step = obs.map.step;
    if let Some(plane) = &obs.plane {
        for p in &plane.points {
            let mut idx = [0; 3];
            let mut k = [0.; 3];
            for (i, &a) in plane.axes.iter().enumerate() {
                idx[a] = p.index[i];
                k[a] = idx[a] as f64 * plane.spacing[i];
            }
            writeln!(
                out,
                "{step},{},{},{},{},{},{},{}",
                idx[0], idx[1], idx[2], k[0], k[1], k[2], p.intensity
            )?;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod trajectory_tests;
