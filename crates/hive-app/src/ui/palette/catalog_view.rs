use crate::actions::{CameraAction, StudioAction};
use crate::app_state::SingleKeyShortcutMode;
use crate::choices::ColorModeChoice;
use crate::ui::i18n::Msg;
use crate::ui::i18n::{color_mode_label, UiLang};
use crate::ui::panels::{DockSide, LayoutPreset, PanelId};
use crate::ui::themes::THEMES;

use super::catalog::CatalogCtx;
use super::search::{entry, PaletteEntry};

pub(super) fn push_camera_entries(cx: &CatalogCtx, out: &mut Vec<PaletteEntry>) {
    let group_view = cx.lang.tr(Msg::View);
    let m = cx.shortcut_mode;
    let views: [(CameraAction, Msg, String); 6] = [
        (CameraAction::Fit, Msg::CameraFit, m.format_hint("F")),
        (
            CameraAction::ToggleOrthographic,
            Msg::CameraToggleOrthographic,
            m.format_hint("O"),
        ),
        (CameraAction::Iso, Msg::CameraIsometric, String::new()),
        (CameraAction::Xy, Msg::CameraXyTop, String::new()),
        (CameraAction::Xz, Msg::CameraXzFront, String::new()),
        (CameraAction::Yz, Msg::CameraYzSide, String::new()),
    ];
    for (cam, msg, keys) in views {
        let e = cx.both(msg);
        out.push(entry(StudioAction::Camera(cam), e.0, group_view, keys, e.1));
    }
    push_camera_step_entries(cx, out);
    push_camera_extra_entries(cx, out);
}

fn push_camera_step_entries(cx: &CatalogCtx, out: &mut Vec<PaletteEntry>) {
    let group_view = cx.lang.tr(Msg::View);
    let m = cx.shortcut_mode;
    let steps: [(CameraAction, Msg, String); 13] = [
        (
            CameraAction::OrbitStep(-1, 0),
            Msg::CameraOrbitLeft,
            "←".into(),
        ),
        (
            CameraAction::OrbitStep(1, 0),
            Msg::CameraOrbitRight,
            "→".into(),
        ),
        (
            CameraAction::OrbitStep(0, 1),
            Msg::CameraOrbitUp,
            "↑".into(),
        ),
        (
            CameraAction::OrbitStep(0, -1),
            Msg::CameraOrbitDown,
            "↓".into(),
        ),
        (
            CameraAction::PanStep(-1, 0),
            Msg::CameraPanLeft,
            "⇧ ←".into(),
        ),
        (
            CameraAction::PanStep(1, 0),
            Msg::CameraPanRight,
            "⇧ →".into(),
        ),
        (CameraAction::PanStep(0, 1), Msg::CameraPanUp, "⇧ ↑".into()),
        (
            CameraAction::PanStep(0, -1),
            Msg::CameraPanDown,
            "⇧ ↓".into(),
        ),
        (
            CameraAction::RollStep(-1),
            Msg::CameraRollCcw,
            "⇧ Alt ←".into(),
        ),
        (
            CameraAction::RollStep(1),
            Msg::CameraRollCw,
            "⇧ Alt →".into(),
        ),
        (CameraAction::ResetRoll, Msg::CameraResetRoll, String::new()),
        (
            CameraAction::ZoomStep(1),
            Msg::CameraZoomIn,
            m.format_hint("+"),
        ),
        (
            CameraAction::ZoomStep(-1),
            Msg::CameraZoomOut,
            m.format_hint("-"),
        ),
    ];
    for (cam, msg, keys) in steps {
        let e = cx.both(msg);
        out.push(entry(StudioAction::Camera(cam), e.0, group_view, keys, e.1));
    }
}

pub(super) fn push_brush_entries(cx: &CatalogCtx, out: &mut Vec<PaletteEntry>) {
    let group_tool = cx.lang.tr(Msg::Tool);
    let items: [(StudioAction, Msg, &str, &str); 7] = [
        (
            StudioAction::MoveBrushReticle(-1, 0),
            Msg::PaletteBrushReticleLeft,
            "←",
            " reticle cursor aim 准星",
        ),
        (
            StudioAction::MoveBrushReticle(1, 0),
            Msg::PaletteBrushReticleRight,
            "→",
            " reticle cursor aim 准星",
        ),
        (
            StudioAction::MoveBrushReticle(0, 1),
            Msg::PaletteBrushReticleUp,
            "↑",
            " reticle cursor aim 准星",
        ),
        (
            StudioAction::MoveBrushReticle(0, -1),
            Msg::PaletteBrushReticleDown,
            "↓",
            " reticle cursor aim 准星",
        ),
        (
            StudioAction::CenterBrushReticle,
            Msg::PaletteBrushReticleCenter,
            "",
            " reticle cursor reset 准星 居中",
        ),
        (
            StudioAction::ApplyBrushOnce,
            Msg::PaletteBrushApplyOnce,
            "Enter",
            " reticle spawn pulse trigger 准星 生成 应用",
        ),
        (
            StudioAction::ToggleBrushLatch,
            Msg::PaletteBrushToggleHold,
            "⇧ Enter",
            " reticle latch hold continuous 准星 保持",
        ),
    ];
    for (act, msg, keys, suffix) in items {
        let e = cx.both(msg);
        out.push(entry(act, e.0, group_tool, keys, e.1 + suffix));
    }
}

fn push_camera_extra_entries(cx: &CatalogCtx, out: &mut Vec<PaletteEntry>) {
    let group_view = cx.lang.tr(Msg::View);
    let m = cx.shortcut_mode;
    let extras: [(StudioAction, Msg, String, &str); 6] = [
        (
            StudioAction::CycleParticle(1),
            Msg::SelectNextParticle,
            m.format_hint("N"),
            " inspect cycle",
        ),
        (
            StudioAction::CycleParticle(-1),
            Msg::SelectPreviousParticle,
            m.format_hint("⇧ N"),
            " inspect cycle",
        ),
        (
            StudioAction::ToggleAutoRotate,
            Msg::ToggleAutoRotate,
            m.format_hint("A"),
            " turntable",
        ),
        (
            StudioAction::ToggleFollow,
            Msg::FollowSelectedParticle,
            m.format_hint("G"),
            " track",
        ),
        (
            StudioAction::ToggleLeft,
            Msg::ToggleWorkbenchPanel,
            m.format_hint("["),
            " sidebar left panel 左侧",
        ),
        (
            StudioAction::ToggleRight,
            Msg::ToggleInspectorPanel,
            m.format_hint("]"),
            " sidebar right panel 右侧",
        ),
    ];
    for (act, msg, keys, suffix) in extras {
        let e = cx.both(msg);
        out.push(entry(act, e.0, group_view, keys, e.1 + suffix));
    }
}

pub(super) fn push_view_and_layout_entries(cx: &CatalogCtx, out: &mut Vec<PaletteEntry>) {
    let group_layout = cx.lang.tr(Msg::Layout);
    for preset in LayoutPreset::ALL {
        out.push(entry(
            StudioAction::ApplyLayout(preset),
            format!("{}: {}", cx.lang.tr(Msg::Layout), preset.label(cx.lang)),
            group_layout,
            "",
            format!("{} dock panels 停靠 面板", preset.label(cx.other)),
        ));
    }
    for id in PanelId::ALL {
        for side in [
            DockSide::Left,
            DockSide::Right,
            DockSide::Top,
            DockSide::Bottom,
            DockSide::Float,
        ] {
            out.push(entry(
                StudioAction::DockPanel(id, side),
                format!("{}: {}", id.label(cx.lang), side.label(cx.lang)),
                group_layout,
                "",
                format!("{} {} dock 停靠", id.label(cx.other), side.label(cx.other)),
            ));
        }
        for (act, msg, keys) in [
            (StudioAction::ResizePanel(id, 1, 0), Msg::Widen, "Alt →"),
            (StudioAction::ResizePanel(id, -1, 0), Msg::Narrow, "Alt ←"),
            (StudioAction::ResizePanel(id, 0, 1), Msg::Taller, "Alt ↑"),
            (StudioAction::ResizePanel(id, 0, -1), Msg::Shorter, "Alt ↓"),
            (StudioAction::ResetPanelSize(id), Msg::ResetSize, ""),
        ] {
            let title = format!("{}: {}", id.label(cx.lang), cx.lang.tr(msg));
            let alias = format!(
                "{} {} resize panel 调整 尺寸",
                id.label(cx.other),
                cx.other.tr(msg)
            );
            out.push(entry(act, title, group_layout, keys, alias));
        }
    }
    for (act, msg, keys) in [
        (
            StudioAction::AdjustSplit(-1),
            Msg::SplitDecreaseWorkbenchShare,
            "Alt ,",
        ),
        (
            StudioAction::AdjustSplit(1),
            Msg::SplitIncreaseWorkbenchShare,
            "Alt .",
        ),
        (StudioAction::ResetSplit, Msg::SplitReset5050, ""),
    ] {
        let e = cx.both(msg);
        out.push(entry(
            act,
            e.0,
            group_layout,
            keys,
            e.1 + " divider resize 分隔",
        ));
    }
}

pub(super) fn push_theme_and_a11y_entries(cx: &CatalogCtx, out: &mut Vec<PaletteEntry>) {
    let group_theme = cx.lang.tr(Msg::Theme);
    let group_view = cx.lang.tr(Msg::View);
    let e = cx.both(Msg::AppearanceThemesBackdrop);
    out.push(entry(
        StudioAction::OpenAppearance,
        e.0,
        group_theme,
        "",
        e.1 + " theme background colour color 颜色 背景",
    ));
    let e = cx.both(Msg::ToggleLightDarkPanels);
    out.push(entry(
        StudioAction::ToggleTone,
        e.0,
        group_theme,
        cx.shortcut_mode.format_hint("T"),
        e.1 + " dark mode light mode 夜间 日间",
    ));
    for t in THEMES {
        out.push(entry(
            StudioAction::SetTheme(t),
            format!("{}: {}", cx.lang.tr(Msg::Theme), t.name(cx.lang)),
            group_theme,
            "",
            format!(
                "{} {} {} {}",
                t.name(cx.other),
                t.id,
                t.desc(cx.lang),
                t.group.label(cx.other)
            ),
        ));
    }
    let e = cx.both(Msg::ReduceTransparencyAccessibility);
    out.push(entry(
        StudioAction::ToggleTransparency,
        e.0,
        group_view,
        "",
        e.1 + " glass opaque",
    ));
    let e = cx.both(Msg::SwitchLanguage);
    out.push(entry(
        StudioAction::ToggleLanguage,
        e.0,
        group_view,
        "",
        e.1 + " 中文 English Українська",
    ));
    let e = cx.both(Msg::KeyboardShortcuts);
    out.push(entry(
        StudioAction::ToggleHelp,
        e.0,
        group_view,
        "F1",
        e.1 + " help",
    ));
    let e = cx.both(Msg::CycleSingleKeyShortcutMode);
    out.push(entry(
        StudioAction::CycleSingleKeyShortcutMode,
        e.0,
        group_view,
        "",
        e.1 + " accessibility keyboard shortcuts wcag alt disable 无障碍 单键 快捷键",
    ));
    for mode in SingleKeyShortcutMode::ALL {
        let zh = format!("单键快捷键：{}", mode.label(UiLang::Zh));
        let en = format!("Single-key shortcuts: {}", mode.label(UiLang::En));
        let uk = format!(
            "{}: {}",
            UiLang::Uk.tr(Msg::SingleKeyShortcuts),
            mode.label(UiLang::Uk)
        );
        let title = format!(
            "{}: {}",
            cx.lang.tr(Msg::SingleKeyShortcuts),
            mode.label(cx.lang)
        );
        out.push(entry(
            StudioAction::SetSingleKeyShortcutMode(mode),
            title,
            group_view,
            "",
            format!("{en} {zh} {uk} accessibility keyboard shortcuts wcag alt 无障碍 快捷键"),
        ));
    }
}

pub(super) fn push_color_and_file_entries(cx: &CatalogCtx, out: &mut Vec<PaletteEntry>) {
    let group_color = cx.lang.tr(Msg::Coloring);
    let group_file = cx.lang.tr(Msg::File);
    for mode in ColorModeChoice::ALL {
        out.push(entry(
            StudioAction::SetColorMode(mode),
            format!(
                "{}: {}",
                cx.lang.tr(Msg::ColorBy),
                color_mode_label(cx.lang, mode)
            ),
            group_color,
            "",
            format!("{} {}", color_mode_label(cx.other, mode), mode.label()),
        ));
    }
    let (key_open, key_save, key_shot) = if cfg!(target_os = "macos") {
        ("⌘ O", "⌘ S", "⌘ ⇧ S")
    } else {
        ("Ctrl O", "Ctrl S", "Ctrl Shift S")
    };
    for (action, msg, keys) in [
        (
            StudioAction::OpenYaml,
            Msg::OpenYamlConfigurationOrTrajectory,
            key_open,
        ),
        (
            StudioAction::OpenTrajectory,
            Msg::OpenExtendedXyzTrajectory,
            "",
        ),
        (StudioAction::SaveYaml, Msg::SaveYamlConfiguration, key_save),
        (StudioAction::SavePng, Msg::SaveScenePng, ""),
        (
            StudioAction::SaveStudioScreenshot,
            Msg::SaveStudioScreenshot,
            key_shot,
        ),
        (
            StudioAction::ExportXyz,
            Msg::ExportExtendedXyzCurrentFrame,
            "",
        ),
        (
            StudioAction::ExportTrajectoryXyz,
            Msg::ExportTrajectoryExtendedXyz,
            "",
        ),
        (StudioAction::ExportCsv, Msg::ExportThermodynamicsCsv, ""),
        (StudioAction::ExportJson, Msg::ExportSummaryJson, ""),
        (
            StudioAction::ExportBundle,
            Msg::ExportAnalyticsBundleFolder,
            "",
        ),
    ] {
        let e = cx.both(msg);
        out.push(entry(action, e.0, group_file, keys, e.1));
    }
}
