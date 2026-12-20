use std::path::Path;

use anyhow::{Context, Result};

use crate::ui::file_dialog::FileDialogSpec;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::theme::BG_OBSIDIAN;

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
        DialogKind::OpenBundle | DialogKind::ExportBundle | DialogKind::PickRecordingDir => {
            FileDialogSpec::pick_folder()
        }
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
    }
}

pub fn save_color_image_png(path: &Path, img: &egui::ColorImage) -> Result<()> {
    let w = img.width() as u32;
    let h = img.height() as u32;
    if w == 0 || h == 0 {
        anyhow::bail!("Screenshot image has zero dimensions ({w}x{h})");
    }
    let bg = [
        BG_OBSIDIAN.r() as u16,
        BG_OBSIDIAN.g() as u16,
        BG_OBSIDIAN.b() as u16,
    ];
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for px in img.pixels() {
        let a = px.a() as u16;
        let inv_a = 255u16.saturating_sub(a);
        let r = (px.r() as u16 + (bg[0] * inv_a + 127) / 255).min(255) as u8;
        let g = (px.g() as u16 + (bg[1] * inv_a + 127) / 255).min(255) as u8;
        let b = (px.b() as u16 + (bg[2] * inv_a + 127) / 255).min(255) as u8;
        rgba.extend_from_slice(&[r, g, b, 255]);
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let out = image::RgbaImage::from_raw(w, h, rgba)
        .context("Failed to create RgbaImage from egui screenshot")?;
    out.save(path)
        .with_context(|| format!("Failed to save screenshot PNG `{}`", path.display()))?;
    Ok(())
}
