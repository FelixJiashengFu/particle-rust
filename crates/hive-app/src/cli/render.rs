use std::path::PathBuf;

use clap::Args;

use crate::choices::{BackdropChoice, CameraPresetChoice, ColorModeChoice, ColormapChoice};

use super::common::{ConfigSourceArgs, MAX_IMAGE_DIMENSION};

#[derive(Debug, Clone, Args)]
pub struct RenderArgs {
    #[command(flatten)]
    pub source: ConfigSourceArgs,

    /// Number of simulation steps to run before rendering
    #[arg(long, default_value_t = 500)]
    pub steps: u64,

    /// Output PNG file path
    #[arg(long, value_name = "PATH")]
    pub out: PathBuf,

    /// Output image width in pixels
    #[arg(long, default_value_t = 1440, value_parser = clap::value_parser!(u32).range(1..=MAX_IMAGE_DIMENSION as i64))]
    pub width: u32,

    /// Output image height in pixels
    #[arg(long, default_value_t = 900, value_parser = clap::value_parser!(u32).range(1..=MAX_IMAGE_DIMENSION as i64))]
    pub height: u32,

    /// Particle coloring mode
    #[arg(long, value_enum, default_value_t = ColorModeChoice::Type)]
    pub color_mode: ColorModeChoice,

    /// Scientific colormap used for scalar coloring modes
    #[arg(long, value_enum, default_value_t = ColormapChoice::Inferno)]
    pub colormap: ColormapChoice,

    /// Render dynamic covalent/hydrogen/weak bond cylinders
    #[arg(long, default_value_t = false)]
    pub bonds: bool,

    /// Deterministic PRNG seed
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    /// Optional camera preset override (`iso`, `xy`, `xz`, `yz`)
    #[arg(long, value_enum)]
    pub camera: Option<CameraPresetChoice>,

    /// Scene backdrop: one flat colour, or the studio's gradient with a soft glow
    #[arg(long, value_enum, default_value_t = BackdropChoice::Solid)]
    pub backdrop: BackdropChoice,

    /// Draw the scene on a studio theme's backdrop instead (see `particle-hive-rs themes`)
    #[arg(long, value_name = "ID")]
    pub theme: Option<String>,

    /// Override a simulation, species, or interaction parameter (repeatable: `PATH=VALUE`)
    #[arg(long = "set", value_name = "PATH=VALUE")]
    pub set: Vec<String>,
}
