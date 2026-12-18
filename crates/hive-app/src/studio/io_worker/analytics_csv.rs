use std::path::PathBuf;

use hive_analytics::{
    compute_rdf, compute_thermo, compute_velocity_histogram, density_profile,
    export::{
        write_msd_csv_with_header, write_order_history_csv_with_header,
        write_thermo_csv_with_header,
    },
    materials_morphology, number_density, pair_structure_factors, structure_factor, DensityProfile,
    StructureFactor, ThermoHistory, DEFAULT_MAX_HEAVY_PARTICLES,
};

use crate::export_helpers::{
    export_config_from_ui, provenance_from_studio, save_clusters_csv, save_density_profile_csv,
    save_materials_csv, save_msd_csv, save_order_history_csv, save_rdf_csv,
    save_structure_factor_csv_with_pairs, save_thermo_csv, save_velocity_csv, selection,
    selection_provenance_from_studio,
};
use crate::studio::session::StudioSession;
use crate::studio::sim_backend::{readback_or_report, SimulationBackend};
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::toasts::ToastKind;

use super::DialogKind;

const HISTORY_ALL_PARTICLES_HEADER: &str = "scope=all_particles (time-series history reflects all particles; active_selection applies to snapshot exports only)";

fn failed_label(kind: DialogKind, lang: UiLang) -> &'static str {
    match kind {
        DialogKind::ExportCsv => lang.tr(Msg::CsvExportFailed),
        DialogKind::ExportClustersCsv => lang.tr(Msg::ClustersCsvFailed),
        DialogKind::ExportSpeedsCsv => lang.tr(Msg::SpeedsCsvFailed),
        DialogKind::ExportRdfCsv => lang.tr(Msg::RdfCsvFailed),
        DialogKind::ExportMsdCsv => lang.tr(Msg::MsdCsvFailed),
        DialogKind::ExportOrderHistoryCsv => lang.tr(Msg::OrderHistoryCsvFailed),
        DialogKind::ExportStructureFactorCsv => lang.tr(Msg::SQCsvFailed),
        DialogKind::ExportMaterialsCsv => lang.tr(Msg::MaterialsCsvFailed),
        DialogKind::ExportMixingCsv => lang.tr(Msg::MixingCsvFailed),
        _ => lang.tr(Msg::DensityCsvFailed),
    }
}

fn is_heavy_snapshot_csv(kind: DialogKind) -> bool {
    matches!(
        kind,
        DialogKind::ExportRdfCsv
            | DialogKind::ExportStructureFactorCsv
            | DialogKind::ExportClustersCsv
            | DialogKind::ExportMaterialsCsv
    )
}

pub(super) fn apply_history_csv_export<B: SimulationBackend>(
    kind: DialogKind,
    path: PathBuf,
    session: &mut StudioSession<B>,
    lang: UiLang,
) {
    let selection_active = session.state.export_uses_active_selection();
    let cfg = session.state.sim.effective_config();
    let is_3d = cfg.simulation.three_dimensions;
    let species_names = cfg.species_names();
    let cache = &session.analytics.cache;
    let header = selection_active.then_some(HISTORY_ALL_PARTICLES_HEADER);

    let result = match kind {
        DialogKind::ExportMsdCsv => {
            if let Some(h) = header {
                write_msd_csv_with_header(
                    &path,
                    cache.msd_tracker.history(),
                    &species_names,
                    Some(h),
                )
            } else {
                save_msd_csv(&path, cache.msd_tracker.history(), &species_names)
            }
        }
        _ => {
            if let Some(h) = header {
                write_order_history_csv_with_header(&path, &cache.order_history, is_3d, Some(h))
            } else {
                save_order_history_csv(&path, &cache.order_history, is_3d)
            }
        }
    };

    match result {
        Ok(()) => {
            let msg = if selection_active {
                format!(
                    "{}: {} ({})",
                    lang.tr(Msg::Exported),
                    path.display(),
                    lang.tr(Msg::ExportHistoryAllParticlesNote)
                )
            } else {
                format!("{}: {}", lang.tr(Msg::Exported), path.display())
            };
            session.state.notify(msg, ToastKind::Success);
        }
        Err(e) => session
            .state
            .set_status(format!("{}: {e}", failed_label(kind, lang)), true),
    }
}

fn write_active_selection_snapshot_csv(
    kind: DialogKind,
    path: &std::path::Path,
    state: &crate::app_state::StudioState,
    snap: &hive_core::ParticleSnapshot,
    filtered: &hive_core::ParticleSnapshot,
) -> anyhow::Result<()> {
    let cfg = state.sim.effective_config();
    let export_config = export_config_from_ui(&state.analytics, &state.analytics_sim, false);
    let params = &export_config.params;

    match kind {
        DialogKind::ExportCsv => {
            let mut history = ThermoHistory::new(1);
            history.push(compute_thermo(filtered, cfg, 0.0));
            let mut provenance =
                provenance_from_studio(&state.sim, &export_config, "gpu", Some(snap.step));
            provenance.selection = Some(selection_provenance_from_studio(
                state,
                filtered.len(),
                snap.len(),
            ));
            let comment = format!(
                "{} scope=active_selection (snapshot-only subset; kinetic-only pressure; full-system history omitted)",
                provenance.compact_summary()
            );
            write_thermo_csv_with_header(path, &history, &cfg.species_names(), Some(&comment))
        }
        DialogKind::ExportClustersCsv => {
            let cl = selection::clusters(state, filtered);
            save_clusters_csv(path, &cl)
        }
        DialogKind::ExportSpeedsCsv => {
            let vh = compute_velocity_histogram(filtered, params.velocity_bins);
            save_velocity_csv(path, &vh)
        }
        DialogKind::ExportRdfCsv => {
            let rdf = compute_rdf(filtered, cfg, params.rdf_r_max, params.rdf_bins);
            save_rdf_csv(path, &rdf)
        }
        DialogKind::ExportStructureFactorCsv => {
            let rdf = compute_rdf(filtered, cfg, params.rdf_r_max, params.rdf_bins);
            let rho = number_density(filtered);
            let sq = structure_factor(
                &rdf.r_bins,
                &rdf.total_gr,
                rho,
                filtered.is_3d,
                params.sq_q_points,
            )
            .unwrap_or(StructureFactor {
                q: Vec::new(),
                s: Vec::new(),
                peak: None,
            });
            let pair_sq = pair_structure_factors(&rdf, filtered, Some(cfg), params.sq_q_points);
            save_structure_factor_csv_with_pairs(path, &sq, &pair_sq)
        }
        DialogKind::ExportMaterialsCsv => {
            materials_morphology(filtered, state.analytics_sim.materials)
                .and_then(|m| save_materials_csv(path, &m))
        }
        _ => {
            let profile = density_profile(filtered, params.density_axis, params.density_bins)
                .unwrap_or(DensityProfile {
                    axis: params.density_axis,
                    centers: Vec::new(),
                    total: Vec::new(),
                    per_species: Vec::new(),
                    segregation: 0.0,
                });
            save_density_profile_csv(path, &profile)
        }
    }
}

pub(super) fn apply_active_selection_snapshot_csv<B: SimulationBackend>(
    kind: DialogKind,
    path: PathBuf,
    session: &mut StudioSession<B>,
    lang: UiLang,
) {
    if kind == DialogKind::ExportMaterialsCsv {
        session.io.materials_to_export = None;
    }
    let Some(snap) = readback_or_report(
        &mut session.state,
        &session.sim,
        session.sim.readback_snapshot(),
    ) else {
        return;
    };
    if !selection::can_export(&mut session.state, snap.len()) {
        return;
    }
    let filtered = selection::filtered_snapshot(&session.state, &snap);
    if filtered.is_empty() {
        session.state.notify(
            lang.tr(Msg::ExportEmptySelectionWarning).to_string(),
            ToastKind::Info,
        );
    }
    if is_heavy_snapshot_csv(kind) && filtered.len() > DEFAULT_MAX_HEAVY_PARTICLES {
        session.state.set_status(
            lang.tr(Msg::ExportHeavySubsetLimit)
                .replace("{limit}", &DEFAULT_MAX_HEAVY_PARTICLES.to_string()),
            true,
        );
        return;
    }

    match write_active_selection_snapshot_csv(kind, &path, &session.state, &snap, &filtered) {
        Ok(()) => session.state.notify(
            format!("{}: {}", lang.tr(Msg::Exported), path.display()),
            ToastKind::Success,
        ),
        Err(e) => session
            .state
            .set_status(format!("{}: {e}", failed_label(kind, lang)), true),
    }
}

pub(super) fn apply_full_system_csv_export<B: SimulationBackend>(
    kind: DialogKind,
    path: PathBuf,
    session: &mut StudioSession<B>,
    lang: UiLang,
) {
    let cache = &session.analytics.cache;
    let failed = failed_label(kind, lang);
    let result = match kind {
        DialogKind::ExportCsv => {
            let species_names = session.state.sim.effective_config().species_names();
            Some(save_thermo_csv(
                &path,
                &cache.thermo_history,
                &species_names,
            ))
        }
        DialogKind::ExportClustersCsv => cache
            .clusters
            .as_ref()
            .map(|cl| save_clusters_csv(&path, cl)),
        DialogKind::ExportSpeedsCsv => cache
            .velocity_hist
            .as_ref()
            .map(|vh| save_velocity_csv(&path, vh)),
        DialogKind::ExportRdfCsv => cache.rdf.as_ref().map(|rdf| save_rdf_csv(&path, rdf)),
        DialogKind::ExportStructureFactorCsv => cache
            .structure
            .as_ref()
            .map(|sq| save_structure_factor_csv_with_pairs(&path, sq, &cache.pair_structure)),
        DialogKind::ExportMaterialsCsv => session
            .io
            .materials_to_export
            .take()
            .map(|m| save_materials_csv(&path, &m)),
        DialogKind::ExportMixingCsv => session
            .io
            .mixing_to_export
            .take()
            .map(|m| m.write_csv(&path)),
        _ => cache
            .density
            .as_ref()
            .map(|profile| save_density_profile_csv(&path, profile)),
    };
    match result {
        Some(Ok(())) => session.state.notify(
            format!("{}: {}", lang.tr(Msg::Exported), path.display()),
            ToastKind::Success,
        ),
        Some(Err(e)) => session.state.set_status(format!("{failed}: {e}"), true),
        None => session.state.notify(
            format!("{failed}: {}", lang.tr(Msg::NoData)),
            ToastKind::Info,
        ),
    }
}

/// Mixing snapshots and active-selection CSVs keep the selection-aware synchronous path.
/// Returns the path back when the export should go to the background worker instead.
pub(super) fn route_synchronous_csv_export<B: SimulationBackend>(
    kind: DialogKind,
    path: PathBuf,
    session: &mut StudioSession<B>,
    lang: UiLang,
) -> Option<PathBuf> {
    if kind == DialogKind::ExportMixingCsv {
        apply_full_system_csv_export(kind, path, session, lang);
    } else if session.state.export_uses_active_selection() {
        if matches!(
            kind,
            DialogKind::ExportMsdCsv | DialogKind::ExportOrderHistoryCsv
        ) {
            apply_history_csv_export(kind, path, session, lang);
        } else {
            apply_active_selection_snapshot_csv(kind, path, session, lang);
        }
    } else {
        return Some(path);
    }
    None
}
