use hive_core::{BarostatMode, BondStyle, BoundaryMode, IntegratorMode, ThermostatMode};

use crate::app_state::InteractiveTool;
use crate::choices::{ColorModeChoice, ColormapChoice};

include!(concat!(env!("OUT_DIR"), "/i18n_generated.rs"));

/// Active Studio UI display language.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum UiLang {
    #[default]
    En,
    Zh,
    Uk,
    Fr,
    De,
}

impl UiLang {
    pub const ALL: [Self; 5] = [Self::En, Self::Zh, Self::Uk, Self::Fr, Self::De];

    /// Always readable from another language, including on the lab and ZAO screens.
    pub const SWITCH_HINT: &'static str =
        "Switch language (English / 中文 / Українська / Français / Deutsch)";

    /// Selects the compile-time verified translation of a Studio message in O(1) time.
    #[inline]
    pub const fn tr(self, msg: Msg) -> &'static str {
        let idx = msg as usize;
        match self {
            Self::En => EN[idx],
            Self::Zh => ZH[idx],
            Self::Uk => UK[idx],
            Self::Fr => FR[idx],
            Self::De => DE[idx],
        }
    }

    pub fn toggle(self) -> Self {
        Self::ALL[(self as usize + 1) % Self::ALL.len()]
    }

    /// Label shown on the top-bar language toggle button.
    pub fn toggle_label(self) -> &'static str {
        match self {
            Self::En => "EN",
            Self::Zh => "中文",
            Self::Uk => "УКР",
            Self::Fr => "FR",
            Self::De => "DE",
        }
    }
}

pub fn studio_window_title(lang: UiLang) -> &'static str {
    lang.tr(Msg::ParticleHiveRsGpuMolecularDynamicsStudio)
}

pub fn boundary_label(lang: UiLang, mode: BoundaryMode) -> &'static str {
    match mode {
        BoundaryMode::Periodic => lang.tr(Msg::PeriodicPbc),
        BoundaryMode::SoftWall => lang.tr(Msg::SoftWall),
        BoundaryMode::Reflect => lang.tr(Msg::Reflect),
    }
}

pub fn integrator_label(lang: UiLang, mode: IntegratorMode) -> &'static str {
    match mode {
        IntegratorMode::VelocityVerlet => lang.tr(Msg::VelocityVerlet),
        IntegratorMode::Langevin => lang.tr(Msg::LangevinBaoab),
        IntegratorMode::Minimize => lang.tr(Msg::EnergyMinimize),
    }
}

pub fn thermostat_label(lang: UiLang, mode: ThermostatMode) -> &'static str {
    match mode {
        ThermostatMode::None => lang.tr(Msg::NoneNve),
        ThermostatMode::Berendsen => lang.tr(Msg::Berendsen),
        ThermostatMode::Langevin => lang.tr(Msg::Langevin),
        ThermostatMode::NoseHoover => lang.tr(Msg::NoseHoover),
    }
}

pub fn barostat_label(lang: UiLang, mode: BarostatMode) -> &'static str {
    match mode {
        BarostatMode::None => lang.tr(Msg::BarostatNone),
        BarostatMode::CellRescale => lang.tr(Msg::BarostatCellRescaling),
    }
}

pub fn color_mode_label(lang: UiLang, mode: ColorModeChoice) -> &'static str {
    match mode {
        ColorModeChoice::Type => lang.tr(Msg::ColorModeSpeciesType),
        ColorModeChoice::Speed => lang.tr(Msg::ColorModeSpeed),
        ColorModeChoice::Force => lang.tr(Msg::ColorModeForce),
        ColorModeChoice::Energy => lang.tr(Msg::ColorModePotentialEnergy),
        ColorModeChoice::Neighbors => lang.tr(Msg::ColorModeLocalNeighbors),
        ColorModeChoice::Cluster => lang.tr(Msg::ColorModeClusterId),
        ColorModeChoice::Order => lang.tr(Msg::ColorModeOrderParameter),
    }
}

pub fn colormap_label(lang: UiLang, map: ColormapChoice) -> &'static str {
    match map {
        ColormapChoice::Inferno => lang.tr(Msg::ColormapInferno),
        ColormapChoice::Viridis => lang.tr(Msg::ColormapViridis),
        ColormapChoice::Plasma => lang.tr(Msg::ColormapPlasma),
        ColormapChoice::Magma => lang.tr(Msg::ColormapMagma),
        ColormapChoice::Turbo => lang.tr(Msg::ColormapTurbo),
        ColormapChoice::Coolwarm => lang.tr(Msg::ColormapCoolwarm),
    }
}

pub fn tool_label(lang: UiLang, tool: InteractiveTool) -> &'static str {
    match tool {
        InteractiveTool::Orbit => lang.tr(Msg::ToolOrbit),
        InteractiveTool::Inspect => lang.tr(Msg::ToolInspect),
        InteractiveTool::Attract => lang.tr(Msg::ToolAttract),
        InteractiveTool::Repel => lang.tr(Msg::ToolRepel),
        InteractiveTool::Vortex => lang.tr(Msg::ToolVortex),
        InteractiveTool::Heat => lang.tr(Msg::ToolHeat),
        InteractiveTool::Freeze => lang.tr(Msg::ToolFreeze),
        InteractiveTool::Spawn => lang.tr(Msg::ToolSpawn),
    }
}

pub fn bond_style_label(lang: UiLang, style: BondStyle) -> &'static str {
    match style {
        BondStyle::Solid => lang.tr(Msg::BondStyleSolid),
        BondStyle::Dashed => lang.tr(Msg::Dashed),
        BondStyle::Glow => lang.tr(Msg::BondStyleGlow),
    }
}

/// Returns `(name, summary)` localized for each built-in preset.
pub fn preset_text<'a>(
    lang: UiLang,
    id: &str,
    en_name: &'a str,
    en_summary: &'a str,
) -> (&'a str, &'a str) {
    let pair = match id {
        "01_morse_liquids" => (
            Msg::Preset01MorseLiquidsName,
            Msg::Preset01MorseLiquidsSummary,
        ),
        "05_tersoff_covalent" => (
            Msg::Preset05TersoffCovalentName,
            Msg::Preset05TersoffCovalentSummary,
        ),
        "06_stillinger_weber_3d" => (
            Msg::Preset06StillingerWeber3dName,
            Msg::Preset06StillingerWeber3dSummary,
        ),
        "07_ionic_nacl_crystal" => (
            Msg::Preset07IonicNaclCrystalName,
            Msg::Preset07IonicNaclCrystalSummary,
        ),
        "08_gravity_sedimentation" => (
            Msg::Preset08GravitySedimentationName,
            Msg::Preset08GravitySedimentationSummary,
        ),
        "09_catalytic_reaction" => (
            Msg::Preset09CatalyticReactionName,
            Msg::Preset09CatalyticReactionSummary,
        ),
        "10_benchmark_100k" => (
            Msg::Preset10Benchmark100kName,
            Msg::Preset10Benchmark100kSummary,
        ),
        "11_ionic_film" => (Msg::Preset11IonicFilmName, Msg::Preset11IonicFilmSummary),
        "12_silicon_cycle" => (
            Msg::Preset12SiliconCycleName,
            Msg::Preset12SiliconCycleSummary,
        ),
        "13_colloid_demixing" => (
            Msg::Preset13ColloidDemixingName,
            Msg::Preset13ColloidDemixingSummary,
        ),
        "14_argon_film" => (Msg::Preset14ArgonFilmName, Msg::Preset14ArgonFilmSummary),
        "15_electrolyte_dilute" => (
            Msg::Preset15ElectrolyteDiluteName,
            Msg::Preset15ElectrolyteDiluteSummary,
        ),
        "16_electrolyte_concentrated" => (
            Msg::Preset16ElectrolyteConcentratedName,
            Msg::Preset16ElectrolyteConcentratedSummary,
        ),
        "17_dynamic_ion_traps" => (
            Msg::Preset17DynamicIonTrapsName,
            Msg::Preset17DynamicIonTrapsSummary,
        ),
        "18_oled_host_guest" => (
            Msg::Preset18OledHostGuestName,
            Msg::Preset18OledHostGuestSummary,
        ),
        "19_oled_bilayer_interface" => (
            Msg::Preset19OledBilayerInterfaceName,
            Msg::Preset19OledBilayerInterfaceSummary,
        ),
        "20_oled_emitter_aggregation" => (
            Msg::Preset20OledEmitterAggregationName,
            Msg::Preset20OledEmitterAggregationSummary,
        ),
        "21_graphene" => (Msg::Preset21GrapheneName, Msg::Preset21GrapheneSummary),
        "22_mos2" => (Msg::Preset22Mos2Name, Msg::Preset22Mos2Summary),
        "23_cspbbr3" => (Msg::Preset23Cspbbr3Name, Msg::Preset23Cspbbr3Summary),
        "24_cantor_alloy" => (
            Msg::Preset24CantorAlloyName,
            Msg::Preset24CantorAlloySummary,
        ),
        "25_cof_pores" => (Msg::Preset25CofPoresName, Msg::Preset25CofPoresSummary),
        "26_kagome" => (Msg::Preset26KagomeName, Msg::Preset26KagomeSummary),
        "27_hbn_sheet" => (Msg::Preset27HbnSheetName, Msg::Preset27HbnSheetSummary),
        "28_diamond" => (Msg::Preset28DiamondName, Msg::Preset28DiamondSummary),
        "29_fluorite" => (Msg::Preset29FluoriteName, Msg::Preset29FluoriteSummary),
        "30_nial_b2" => (Msg::Preset30NialB2Name, Msg::Preset30NialB2Summary),
        "31_constant_pressure_fluid" => (
            Msg::Preset31ConstantPressureFluidName,
            Msg::Preset31ConstantPressureFluidSummary,
        ),
        _ => return (en_name, en_summary),
    };
    (lang.tr(pair.0), lang.tr(pair.1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hive_core::builtin_presets;

    #[test]
    fn tr_selects_expected_language() {
        assert_eq!(UiLang::Zh.tr(Msg::Play), "运行");
        assert_eq!(UiLang::En.tr(Msg::Play), "Play");
        assert_eq!(UiLang::Uk.tr(Msg::Play), "Пуск");
        assert_eq!(UiLang::Fr.tr(Msg::Play), "Lecture");
        assert_eq!(UiLang::De.tr(Msg::Play), "Starten");
    }

    #[test]
    fn language_button_starts_in_english_and_cycles_in_tooltip_order() {
        let mut lang = UiLang::default();
        for label in ["EN", "中文", "УКР", "FR", "DE"] {
            assert_eq!(lang.toggle_label(), label);
            lang = lang.toggle();
        }
        assert_eq!(lang, UiLang::En);
        assert_eq!(
            UiLang::SWITCH_HINT,
            "Switch language (English / 中文 / Українська / Français / Deutsch)"
        );
    }

    #[test]
    fn every_msg_has_non_empty_translations_in_all_locales() {
        assert!(!ALL_MSGS.is_empty());
        for &msg in ALL_MSGS {
            for lang in UiLang::ALL {
                let text = lang.tr(msg);
                assert!(
                    !text.trim().is_empty(),
                    "empty translation for {msg:?} in {lang:?}"
                );
            }
        }
        assert_ne!(
            UiLang::Uk.tr(Msg::MaterialsCsvFailed),
            UiLang::En.tr(Msg::MaterialsCsvFailed)
        );
        assert_ne!(
            UiLang::Zh.tr(Msg::MaterialsCsvFailed),
            UiLang::En.tr(Msg::MaterialsCsvFailed)
        );
    }

    #[test]
    fn builtin_presets_and_themes_have_ukrainian_names_and_descriptions() {
        for preset in builtin_presets() {
            let (name, desc) = preset_text(UiLang::Uk, preset.id, preset.name, preset.summary);
            assert_ne!(name, preset.name, "{}", preset.id);
            assert_ne!(desc, preset.summary, "{}", preset.id);
        }
        for theme in crate::ui::themes::THEMES {
            assert_ne!(theme.name(UiLang::Uk), theme.name(UiLang::En));
            assert_ne!(theme.desc(UiLang::Uk), theme.desc(UiLang::En));
        }
    }

    #[test]
    fn every_registered_title_has_localized_metadata_and_matching_number() {
        for preset in builtin_presets() {
            let number = preset.id.split('_').next().unwrap();
            let texts: Vec<_> = UiLang::ALL
                .into_iter()
                .map(|lang| preset_text(lang, preset.id, preset.name, preset.summary))
                .collect();
            for (title, summary) in &texts {
                assert!(title.starts_with(number), "{}: {title}", preset.id);
                assert!(!summary.trim().is_empty());
            }
            for (i, text) in texts.iter().enumerate() {
                assert!(
                    !texts[..i].contains(text),
                    "{} duplicates {:?} metadata",
                    preset.id,
                    UiLang::ALL[i]
                );
            }
        }
    }

    #[test]
    fn all_presets_have_non_empty_zh_translations() {
        let presets = builtin_presets();
        assert!(!presets.is_empty());
        for p in presets {
            let (zh_name, zh_summary) = preset_text(UiLang::Zh, p.id, p.name, p.summary);
            assert!(!zh_name.trim().is_empty());
            assert!(!zh_summary.trim().is_empty());
            assert_ne!(
                zh_name, p.name,
                "preset `{}` missing Chinese title translation",
                p.id
            );
            assert_ne!(
                zh_summary, p.summary,
                "preset `{}` missing Chinese summary translation",
                p.id
            );
        }
    }
}
