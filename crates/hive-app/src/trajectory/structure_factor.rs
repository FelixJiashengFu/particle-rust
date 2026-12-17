//! CLI adapter for `trajectory structure-factor`.
use std::collections::BTreeMap;
use std::io::Write;

use anyhow::{ensure, Result};
use hive_analytics::replicates::validate_replicates;
use hive_analytics::scattering::{direct_structure_factor, primary_peak_shell};
use hive_analytics::trajectory::{Fields, Trajectory};
use serde_json::json;

use super::enrich::{enrich_sweep_dir, SweepEnrichSpec};
use super::{
    open_writer, write_csv_provenance, write_json_summary, JsonSummaryMeta, OutputFormat,
    ReplicateOutput, Window,
};

#[expect(
    clippy::too_many_lines,
    reason = "legacy function predating workspace too_many_lines gate"
)]
pub(super) fn run(
    window: Window,
    target_species: Option<String>,
    k_max: Option<f64>,
    bins: u32,
    per_mode: bool,
) -> Result<()> {
    if let Some(ref sweep_dir) = window.sweep_dir {
        ensure!(
            window.out.is_none(),
            "--out cannot be combined with --sweep-dir"
        );
        let start_step = window.start_step;
        let stop_step = window.stop_step;
        let spec = SweepEnrichSpec {
            analysis_key: "structure_factor",
            params: json!({
                "start_step": start_step,
                "stop_step": stop_step,
                "species": target_species,
                "k_max": k_max,
                "bins": (!per_mode).then_some(bins),
                "per_mode": per_mode,
            }),
        };
        return enrich_sweep_dir(sweep_dir, spec, |xyz_path| {
            let data = Trajectory::read(xyz_path, Fields::Positions, start_step, stop_step)?;
            let spectrum = direct_structure_factor(&data, target_species.as_deref(), k_max)?;
            let peak = if per_mode {
                spectrum.primary_peak_mode()
            } else {
                let shells = spectrum.radial_average(bins as usize)?;
                primary_peak_shell(&shells)
            };
            let mut scalars = BTreeMap::new();
            scalars.insert("k_peak".into(), peak.map(|(k, _)| k));
            scalars.insert("s_k_peak".into(), peak.map(|(_, s)| s));
            Ok(scalars)
        });
    }
    let mut out = open_writer(window.out.as_ref())?;
    match window.format {
        OutputFormat::Csv => {
            let data = window.read_single(Fields::Positions)?;
            let params = format!(
                "species={} k_max={} bins={bins} per_mode={per_mode}",
                target_species.as_deref().unwrap_or("all"),
                k_max.map_or_else(|| "auto".into(), |v| v.to_string())
            );
            write_csv_provenance(&mut out, "structure-factor", &window, &params)?;
            let spectrum = direct_structure_factor(&data, target_species.as_deref(), k_max)?;
            let frames = data.frames.len();
            let particles = spectrum.particles;
            let dimensions = data.dimensions;
            if per_mode {
                writeln!(
                    out,
                    "h,k,l,kx,ky,kz,k_magnitude,frames,particles,dimensions,s_k"
                )?;
                for mode in spectrum.modes {
                    let [h, k, l] = mode.indices;
                    let [x, y, z] = mode.wavevector.to_array();
                    writeln!(
                        out,
                        "{h},{k},{l},{x},{y},{z},{},{frames},{particles},{dimensions},{}",
                        mode.magnitude, mode.s_k
                    )?;
                }
            } else {
                writeln!(
                    out,
                    "k_min,k_max,k_mean,modes,frames,particles,dimensions,s_k"
                )?;
                for shell in spectrum.radial_average(bins as usize)? {
                    writeln!(
                        out,
                        "{},{},{},{},{frames},{particles},{dimensions},{}",
                        shell.k_min, shell.k_max, shell.k_mean, shell.modes, shell.s_k
                    )?;
                }
            }
        }
        OutputFormat::Json => {
            let loaded = window.read_all(Fields::Positions)?;
            let validated = validate_replicates(&loaded, false, None)?;
            let mut replicates = Vec::with_capacity(loaded.len());
            for (path, data) in &loaded {
                let spectrum = direct_structure_factor(data, target_species.as_deref(), k_max)?;
                let frames = data.frames.len();
                let particles = spectrum.particles;
                let dimensions = data.dimensions;
                let (peak, curve) = if per_mode {
                    let peak = spectrum.primary_peak_mode();
                    let curve = (!window.omit_curves).then(|| {
                        spectrum
                            .modes
                            .iter()
                            .map(|m| {
                                let [h, k, l] = m.indices;
                                let [kx, ky, kz] = m.wavevector.to_array();
                                json!({
                                    "h": h, "k": k, "l": l,
                                    "kx": kx, "ky": ky, "kz": kz,
                                    "k_magnitude": m.magnitude,
                                    "frames": frames,
                                    "particles": particles,
                                    "dimensions": dimensions,
                                    "s_k": m.s_k,
                                })
                            })
                            .collect()
                    });
                    (peak, curve)
                } else {
                    let shells = spectrum.radial_average(bins as usize)?;
                    let peak = primary_peak_shell(&shells);
                    let curve = (!window.omit_curves).then(|| {
                        shells
                            .iter()
                            .map(|s| {
                                json!({
                                    "k_min": s.k_min,
                                    "k_max": s.k_max,
                                    "k_mean": s.k_mean,
                                    "modes": s.modes,
                                    "frames": frames,
                                    "particles": particles,
                                    "dimensions": dimensions,
                                    "s_k": s.s_k,
                                })
                            })
                            .collect()
                    });
                    (peak, curve)
                };
                let mut scalars = BTreeMap::new();
                scalars.insert("peak_k".into(), peak.map(|(k, _)| k));
                scalars.insert("peak_s_k".into(), peak.map(|(_, s)| s));
                replicates.push(ReplicateOutput {
                    path: path.display().to_string(),
                    frames,
                    scalars,
                    curve,
                });
            }
            write_json_summary(
                &mut out,
                JsonSummaryMeta {
                    analysis: "structure-factor",
                    window: &window,
                    validated,
                    params: json!({
                        "species": target_species,
                        "k_max": k_max,
                        "bins": (!per_mode).then_some(bins),
                        "per_mode": per_mode,
                    }),
                    plateau_window: None,
                    scalar_keys: &["peak_k", "peak_s_k"],
                },
                replicates,
            )?;
        }
    }
    out.flush()?;
    Ok(())
}
