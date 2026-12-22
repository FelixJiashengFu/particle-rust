use crate::choices::{LayoutChoice, UiDemo};
use crate::ui::i18n::UiLang;
use clap::Args;
use std::path::PathBuf;

#[derive(Debug, Clone, Default, Args)]
pub struct GuiArgs {
    /// Open Free Energy directly on the two-coordinate landscape
    #[arg(long, conflicts_with_all = [
        "umbrella", "deepmd", "energy", "energy_csv", "lab", "zao", "zao_bundle", "zao_smiles",
        "zao_port", "bundle", "file", "ui_demo", "config", "preset"
    ])]
    pub landscape: bool,

    /// Open Free Energy in Studio for harmonic umbrella sampling and WHAM analysis
    #[arg(long, conflicts_with_all = [
        "deepmd", "energy", "energy_csv", "lab", "zao", "zao_bundle", "zao_smiles", "zao_port",
        "bundle", "file", "ui_demo", "config", "preset"
    ])]
    pub umbrella: bool,

    /// Open the offline cyclohexane neural molecular dynamics workspace
    #[arg(long, conflicts_with_all=["energy","lab","zao","zao_bundle","bundle","file","ui_demo","config","preset"])]
    pub deepmd: bool,

    /// Open Energy Lab in Studio (defaults to the hydrogen example)
    #[arg(long, value_enum, num_args=0..=1, default_missing_value="hydrogen",
          conflicts_with_all=["lab", "zao", "zao_bundle", "bundle", "file", "ui_demo"])]
    pub energy: Option<crate::energy::Mode>,

    /// Read an Energy Lab CSV instead of the bundled example
    #[arg(long, value_name = "PATH", requires = "energy")]
    pub energy_csv: Option<PathBuf>,

    /// Open the materials laboratory. Defaults to the graphene preset.
    #[arg(long)]
    pub lab: bool,

    /// Open the local ZAO Workbench panel without starting a job
    #[arg(long, conflicts_with = "lab")]
    pub zao: bool,

    /// On opening the panel, explicitly request 3D conformers for one molecule
    #[arg(long, requires = "zao")]
    pub zao_smiles: Option<String>,

    /// Local ZAO Workbench port (127.0.0.1, default 8765)
    #[arg(long, requires = "zao", value_parser = clap::value_parser!(u16).range(1..))]
    pub zao_port: Option<u16>,

    /// Open ZAO Workbench offline with an exported bundle directory or local .sdf/.xyz file
    #[arg(long, value_name = "PATH", conflicts_with = "lab")]
    pub zao_bundle: Option<PathBuf>,

    /// Open a `hive-study/2` study bundle directory in Studio
    #[arg(long, value_name = "DIR", conflicts_with_all = ["file", "lab", "zao", "zao_bundle"])]
    pub bundle: Option<PathBuf>,

    /// Optional YAML configuration, Extended XYZ trajectory, or study bundle directory to open at startup
    #[arg(value_name = "FILE")]
    pub file: Option<PathBuf>,

    /// Optional YAML simulation configuration file for species colors, masses, bond rules, and forces
    #[arg(long, value_name = "CONFIG_YML", conflicts_with = "preset")]
    pub config: Option<PathBuf>,

    /// Built-in preset ID or substring to load at startup
    #[arg(long, conflicts_with = "config")]
    pub preset: Option<String>,

    /// Automatically exit cleanly after rendering N frames (for automated QA)
    #[arg(long, value_name = "N")]
    pub exit_after_frames: Option<u64>,

    /// Capture a PNG screenshot of the live GUI window before exiting (requires `--exit-after-frames`)
    #[arg(long, value_name = "PATH", requires = "exit_after_frames")]
    pub screenshot: Option<PathBuf>,

    /// Set the interface language for this session
    #[arg(long, value_enum, default_value_t)]
    pub lang: UiLang,

    /// Ignore (and do not overwrite) the interface preferences saved by earlier sessions
    #[arg(long)]
    pub fresh: bool,

    /// Start with a theme (see `particle-hive-rs themes`), e.g. `rice_paper` or `nebula`
    #[arg(long, value_name = "ID")]
    pub theme: Option<String>,

    /// Start with a panel arrangement
    #[arg(long, value_enum)]
    pub layout: Option<LayoutChoice>,

    /// Open a part of the interface at startup (for screenshots and QA)
    #[arg(long, value_enum, hide = true)]
    pub ui_demo: Option<UiDemo>,
}
