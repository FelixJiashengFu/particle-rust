//! Options shared by the Studio and command-line front ends.
use crate::ui::i18n::UiLang;
use clap::ValueEnum;

/// GUI interface language override.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum LangChoice {
    Zh,
    En,
    Uk,
}

impl LangChoice {
    pub fn to_ui_lang(self) -> UiLang {
        match self {
            Self::Zh => UiLang::Zh,
            Self::En => UiLang::En,
            Self::Uk => UiLang::Uk,
        }
    }
}

/// Particle coloring modes supported by renderer and UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ColorModeChoice {
    Type,
    Speed,
    Force,
    Energy,
    Neighbors,
    Cluster,
    Order,
}

impl ColorModeChoice {
    pub const ALL: [Self; 7] = [
        Self::Type,
        Self::Speed,
        Self::Force,
        Self::Energy,
        Self::Neighbors,
        Self::Cluster,
        Self::Order,
    ];

    pub const SCALAR_MODES: [Self; 5] = [
        Self::Speed,
        Self::Force,
        Self::Energy,
        Self::Neighbors,
        Self::Order,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Type => "Species Type",
            Self::Speed => "Speed |v|",
            Self::Force => "Force |F|",
            Self::Energy => "Potential Energy",
            Self::Neighbors => "Local Neighbors",
            Self::Cluster => "Cluster ID",
            Self::Order => "Order Parameter",
        }
    }

    pub fn to_gpu(self) -> hive_gpu::ColorMode {
        match self {
            Self::Type => hive_gpu::ColorMode::Type,
            Self::Speed => hive_gpu::ColorMode::Speed,
            Self::Force => hive_gpu::ColorMode::Force,
            Self::Energy => hive_gpu::ColorMode::PotentialEnergy,
            Self::Neighbors => hive_gpu::ColorMode::Neighbors,
            Self::Cluster => hive_gpu::ColorMode::Cluster,
            Self::Order => hive_gpu::ColorMode::OrderParam,
        }
    }
}

/// Scientific colormaps supported by renderer and UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ColormapChoice {
    Inferno,
    Viridis,
    Plasma,
    Magma,
    Turbo,
    Coolwarm,
}

impl ColormapChoice {
    pub const ALL: [Self; 6] = [
        Self::Inferno,
        Self::Viridis,
        Self::Plasma,
        Self::Magma,
        Self::Turbo,
        Self::Coolwarm,
    ];

    #[cfg(test)]
    pub fn label(self) -> &'static str {
        match self {
            Self::Inferno => "Inferno",
            Self::Viridis => "Viridis",
            Self::Plasma => "Plasma",
            Self::Magma => "Magma",
            Self::Turbo => "Turbo",
            Self::Coolwarm => "Coolwarm",
        }
    }

    pub fn to_gpu(self) -> hive_gpu::Colormap {
        match self {
            Self::Inferno => hive_gpu::Colormap::Inferno,
            Self::Viridis => hive_gpu::Colormap::Viridis,
            Self::Plasma => hive_gpu::Colormap::Plasma,
            Self::Magma => hive_gpu::Colormap::Magma,
            Self::Turbo => hive_gpu::Colormap::Turbo,
            Self::Coolwarm => hive_gpu::Colormap::Coolwarm,
        }
    }
}

/// Camera view presets for CLI render and GUI toolbar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CameraPresetChoice {
    Iso,
    Xy,
    Xz,
    Yz,
}

/// Panel arrangements for `--layout`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum LayoutChoice {
    Classic,
    Mirrored,
    BottomDrawer,
    StackedRight,
    Floating,
    Focus,
}

impl LayoutChoice {
    pub fn to_preset(self) -> crate::ui::panels::LayoutPreset {
        use crate::ui::panels::LayoutPreset as L;
        match self {
            Self::Classic => L::Classic,
            Self::Mirrored => L::Mirrored,
            Self::BottomDrawer => L::BottomDrawer,
            Self::StackedRight => L::StackedRight,
            Self::Floating => L::Floating,
            Self::Focus => L::Focus,
        }
    }
}

/// Interface states `--ui-demo` can open at startup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum UiDemo {
    LabScan,
    Palette,
    Help,
    Analytics,
    Brush,
    Inspect,
    Appearance,
    Stats,
    Materials,
}

/// Backdrop of headless renders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum BackdropChoice {
    Solid,
    Gradient,
}

impl BackdropChoice {
    pub fn to_gpu(self) -> hive_gpu::SceneBackground {
        match self {
            Self::Solid => hive_gpu::SceneBackground::Solid,
            Self::Gradient => hive_gpu::SceneBackground::studio(),
        }
    }
}
