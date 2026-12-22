use crate::ui::i18n::Msg;
use hive_core::builtin_presets;

use crate::actions::StudioAction;
use crate::app_state::{InteractiveTool, SingleKeyShortcutMode, StudioState};
use crate::ui::i18n::{preset_text, tool_label, UiLang};
use crate::ui::presets_tab::preset_search_text;

use super::catalog_view::{
    push_brush_entries, push_camera_entries, push_color_and_file_entries,
    push_theme_and_a11y_entries, push_view_and_layout_entries,
};
use super::search::{entry, PaletteEntry};

pub(super) struct CatalogCtx {
    pub(super) lang: UiLang,
    pub(super) other: UiLang,
    pub(super) shortcut_mode: SingleKeyShortcutMode,
}

impl CatalogCtx {
    pub(super) fn both(&self, msg: Msg) -> (String, String) {
        let mut alts = Vec::with_capacity(UiLang::ALL.len() - 1);
        for alt in UiLang::ALL {
            if alt != self.lang {
                alts.push(alt.tr(msg));
            }
        }
        (self.lang.tr(msg).to_string(), alts.join(" "))
    }
}

/// Everything the palette offers, in the order shown for an empty query.
pub fn entries(state: &StudioState) -> Vec<PaletteEntry> {
    let lang = state.chrome.lang;
    let other = if lang == UiLang::En {
        UiLang::Zh
    } else {
        UiLang::En
    };
    let cx = CatalogCtx {
        lang,
        other,
        shortcut_mode: state.chrome.single_key_shortcuts,
    };
    let mut out = Vec::new();
    push_playback_entries(&cx, state, &mut out);
    let lab_key = if cfg!(target_os = "macos") {
        "⌘ L"
    } else {
        "Ctrl L"
    };
    out.push(entry(StudioAction::OpenLab,lang.tr(Msg::LabName),lang.tr(Msg::Action),lab_key,
        "materials lab crystal strain vacancies diffraction experiment 材料实验室 晶胞 缺陷 空位 倒空间 参数扫描 Лабораторія матеріалів"));
    let zao_key = if cfg!(target_os = "macos") {
        "⇧⌘ Z"
    } else {
        "Ctrl+Shift+Z"
    };
    out.push(entry(
        StudioAction::OpenZao,
        lang.tr(Msg::ZaoOpen),
        lang.tr(Msg::Action),
        zao_key,
        "zao workbench molecules conformers smiles embedding 3d sdf xyz rmsd boltzmann 分子工作台 构象 嵌入 Молекули конформери",
    ));
    out.push(entry(
        StudioAction::OpenEnergy,
        lang.tr(Msg::EnergyLab),
        lang.tr(Msg::Action),
        crate::energy::SHORTCUT,
        "energy lab hydrogen electrolysis adsorption HER battery life cycles transport csv 制氢 电解 吸附 电池寿命 离子输运",
    ));
    out.push(entry(
        StudioAction::OpenDeepmd,
        lang.tr(Msg::DeepmdLab),
        lang.tr(Msg::Action),
        crate::deepmd::SHORTCUT,
        "deepmd cyclohexane neural potential molecular dynamics NVE 环己烷 机器学习势 分子动力学",
    ));
    let (title, translations) = cx.both(Msg::UmbrellaLab);
    out.push(entry(
        StudioAction::OpenUmbrella,
        title,
        lang.tr(Msg::Action),
        crate::umbrella::SHORTCUT,
        format!(
            "WHAM umbrella sampling PMF MBAR PLUMED COLVAR OpenMM 伞形采样 平均力势 {translations}"
        ),
    ));
    push_preset_and_tool_entries(&cx, &mut out);
    push_brush_entries(&cx, &mut out);
    push_camera_entries(&cx, &mut out);
    push_view_and_layout_entries(&cx, &mut out);
    push_theme_and_a11y_entries(&cx, &mut out);
    push_color_and_file_entries(&cx, &mut out);
    out
}

fn push_playback_entries(cx: &CatalogCtx, state: &StudioState, out: &mut Vec<PaletteEntry>) {
    let group_action = cx.lang.tr(Msg::Action);
    let play = if state.sim.paused {
        cx.both(Msg::PlaySimulation)
    } else {
        cx.both(Msg::PauseSimulation)
    };
    out.push(entry(
        StudioAction::TogglePlay,
        play.0,
        group_action,
        cx.shortcut_mode.format_hint(cx.lang.tr(Msg::KeySpace)),
        play.1,
    ));
    let e = cx.both(Msg::StepForward);
    out.push(entry(
        StudioAction::StepOnce,
        e.0,
        group_action,
        // Alt+`.` stays "adjust split" in RequireAlt mode, so single-step has no key there.
        if cx.shortcut_mode == SingleKeyShortcutMode::Enabled {
            ".".to_string()
        } else {
            String::new()
        },
        e.1,
    ));
    let e = cx.both(Msg::StepBackOneFrame);
    out.push(entry(
        StudioAction::StepBack,
        e.0,
        group_action,
        // Alt+`,` stays "adjust split" in RequireAlt mode, so step-back has no key there.
        if cx.shortcut_mode == SingleKeyShortcutMode::Enabled {
            ",".to_string()
        } else {
            String::new()
        },
        e.1 + " rewind timeline",
    ));
    let e = cx.both(Msg::ResumeLiveSimulationFromHere);
    out.push(entry(
        StudioAction::ReturnToLive,
        e.0,
        group_action,
        String::new(),
        e.1 + " branch live replay",
    ));
    let e = cx.both(Msg::ResetSimulation);
    out.push(entry(
        StudioAction::ResetSim,
        e.0,
        group_action,
        cx.shortcut_mode.format_hint("R"),
        e.1,
    ));
    let e = if state.runtime.is_recording() {
        cx.both(Msg::StopRecordingFrames)
    } else {
        cx.both(Msg::RecordPngFrameSequence)
    };
    out.push(entry(
        StudioAction::ToggleRecording,
        e.0,
        group_action,
        "",
        e.1 + " video",
    ));
}

fn push_preset_and_tool_entries(cx: &CatalogCtx, out: &mut Vec<PaletteEntry>) {
    let group_preset = cx.lang.tr(Msg::Preset);
    let group_tool = cx.lang.tr(Msg::Tool);
    for p in builtin_presets() {
        let (title, _) = preset_text(cx.lang, p.id, p.name, p.summary);
        out.push(entry(
            StudioAction::SelectPreset(p),
            title,
            group_preset,
            "",
            preset_search_text(p),
        ));
    }
    for tool in InteractiveTool::ALL {
        out.push(entry(
            StudioAction::SetTool(tool),
            tool_label(cx.lang, tool),
            group_tool,
            cx.shortcut_mode.format_hint(tool.shortcut()),
            format!("{} {}", tool_label(cx.other, tool), tool.label()),
        ));
    }
}
