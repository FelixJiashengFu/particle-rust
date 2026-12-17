use crate::ui::file_dialog::FileDialogSpec;
use crate::ui::i18n::{Msg, UiLang};

use super::DialogKind;

pub(super) fn dialog_spec(kind: DialogKind, lang: UiLang) -> FileDialogSpec {
    match kind {
        DialogKind::OpenYaml => FileDialogSpec::pick_file()
            .with_filter(
                lang.tr(Msg::YamlConfigExtendedXyz),
                &["yml", "yaml", "xyz", "extxyz", "gz"],
            )
            .with_filter(lang.tr(Msg::YamlConfig), &["yml", "yaml"])
            .with_filter(
                lang.tr(Msg::ExtendedXyzTrajectory),
                &["xyz", "extxyz", "gz"],
            ),
        DialogKind::OpenTrajectory => FileDialogSpec::pick_file().with_filter(
            lang.tr(Msg::ExtendedXyzTrajectory),
            &["xyz", "extxyz", "gz"],
        ),
        DialogKind::SaveYaml => FileDialogSpec::save_file("simulation.yml")
            .with_filter(lang.tr(Msg::YamlConfig), &["yml", "yaml"]),
        DialogKind::SavePng => {
            FileDialogSpec::save_file("render.png").with_filter(lang.tr(Msg::PngImage), &["png"])
        }
        DialogKind::SaveStudioScreenshot => {
            FileDialogSpec::save_file("studio.png").with_filter(lang.tr(Msg::PngImage), &["png"])
        }
        DialogKind::ExportXyz => FileDialogSpec::save_file("particles.xyz")
            .with_filter(lang.tr(Msg::ExtendedXyz), &["xyz"]),
        DialogKind::ExportTrajectoryXyz => FileDialogSpec::save_file("trajectory.xyz")
            .with_filter(lang.tr(Msg::ExtendedXyzTrajectory), &["xyz", "extxyz"]),
        DialogKind::ExportCsv => {
            FileDialogSpec::save_file("thermodynamics.csv").with_filter("CSV", &["csv"])
        }
        DialogKind::ExportJson => {
            FileDialogSpec::save_file("summary.json").with_filter("JSON", &["json"])
        }
        DialogKind::ExportClustersCsv => {
            FileDialogSpec::save_file("clusters.csv").with_filter("CSV", &["csv"])
        }
        DialogKind::ExportSpeedsCsv
        | DialogKind::ExportRdfCsv
        | DialogKind::ExportMsdCsv
        | DialogKind::ExportOrderHistoryCsv
        | DialogKind::ExportStructureFactorCsv
        | DialogKind::ExportDensityProfileCsv
        | DialogKind::ExportMaterialsCsv
        | DialogKind::ExportMixingCsv => {
            let file_name = match kind {
                DialogKind::ExportSpeedsCsv => "speeds.csv",
                DialogKind::ExportRdfCsv => "rdf.csv",
                DialogKind::ExportMsdCsv => "msd.csv",
                DialogKind::ExportOrderHistoryCsv => "order_history.csv",
                DialogKind::ExportStructureFactorCsv => "structure_factor.csv",
                DialogKind::ExportMaterialsCsv => "material_morphology.csv",
                DialogKind::ExportMixingCsv => "mixing.csv",
                _ => "density_profile.csv",
            };
            FileDialogSpec::save_file(file_name).with_filter("CSV", &["csv"])
        }
        DialogKind::ExportBundle | DialogKind::PickRecordingDir => FileDialogSpec::pick_folder(),
    }
}
