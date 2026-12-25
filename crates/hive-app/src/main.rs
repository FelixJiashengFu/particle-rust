#![cfg_attr(test, allow(clippy::too_many_lines))]

mod actions;
mod analytics_worker;
mod app_state;
mod choices;
mod cli;
mod config_io;
mod deepmd;
mod energy;
mod experiment;
mod export_helpers;
mod fluid;
mod headless;
mod history;
mod lab;
mod landscape;
mod orchestration;
mod paired_sweep;
mod png_worker;
mod process_lock;
mod report;
mod studio;
mod studio_app;
mod study_bundle;
mod trajectory;
mod ui;
mod umbrella;
mod zao;

use std::path::PathBuf;

use clap::Parser;

use crate::cli::{Cli, Command, GuiArgs};
use crate::config_io::{load_config_source, LoadedConfig};
use crate::studio::replay;
use crate::studio_app::StudioApp;

pub(crate) struct GuiStartup {
    pub loaded: Option<LoadedConfig>,
    pub startup_trajectory: Option<PathBuf>,
    pub startup_bundle: Option<PathBuf>,
}

pub(crate) fn resolve_gui_startup(gui_args: &GuiArgs) -> anyhow::Result<GuiStartup> {
    let default_preset = if gui_args.lab {
        "21_graphene"
    } else {
        "01_morse_liquids"
    };
    let explicit_bundle = gui_args.bundle.as_deref().or_else(|| {
        gui_args
            .file
            .as_deref()
            .filter(|p| crate::studio::bundle::is_study_bundle_dir(p))
    });
    if let Some(bundle_dir) = explicit_bundle {
        let loaded = if gui_args.config.is_some() || gui_args.preset.is_some() {
            Some(load_config_source(
                gui_args.config.as_deref(),
                gui_args.preset.as_deref(),
                default_preset,
            )?)
        } else {
            None
        };
        return Ok(GuiStartup {
            loaded,
            startup_trajectory: None,
            startup_bundle: Some(bundle_dir.to_path_buf()),
        });
    }
    if let Some(path) = gui_args.file.as_deref() {
        if replay::is_trajectory_path(path) {
            let loaded = if gui_args.config.is_some() || gui_args.preset.is_some() {
                Some(load_config_source(
                    gui_args.config.as_deref(),
                    gui_args.preset.as_deref(),
                    default_preset,
                )?)
            } else {
                None
            };
            return Ok(GuiStartup {
                loaded,
                startup_trajectory: Some(path.to_path_buf()),
                startup_bundle: None,
            });
        }
        if gui_args.config.is_some() {
            anyhow::bail!(
                "Cannot specify both a positional YAML file `{}` and `--config`",
                path.display()
            );
        }
    }
    let yaml_path = gui_args.file.as_deref().or(gui_args.config.as_deref());
    let loaded = load_config_source(yaml_path, gui_args.preset.as_deref(), default_preset)?;
    Ok(GuiStartup {
        loaded: Some(loaded),
        startup_trajectory: None,
        startup_bundle: None,
    })
}

fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();

    let cli = Cli::parse_from(crate::cli::sanitized_os_args());
    match cli.command {
        None => {
            let startup = resolve_gui_startup(&cli.gui)?;
            StudioApp::launch(
                startup.loaded,
                startup.startup_trajectory,
                startup.startup_bundle,
                cli.gui,
            )
        }
        Some(Command::Gui(gui_args)) => {
            let startup = resolve_gui_startup(&gui_args)?;
            StudioApp::launch(
                startup.loaded,
                startup.startup_trajectory,
                startup.startup_bundle,
                gui_args,
            )
        }
        Some(Command::Run(args)) => headless::cmd_run(*args),
        Some(Command::Analyze(args)) => headless::cmd_analyze(*args),
        Some(Command::Sweep(args)) => experiment::cmd_sweep(*args),
        Some(Command::PairedSweep(args)) => paired_sweep::run(args),
        Some(Command::Trajectory(args)) => trajectory::run(args),
        Some(Command::Compare(args)) => experiment::cmd_compare(args),
        Some(Command::Deepmd(cmd)) => deepmd::run(cmd),
        Some(Command::Energy(cmd)) => energy::run(cmd),
        Some(Command::Fluid(cmd)) => fluid::run(cmd),
        Some(Command::Umbrella(args)) => umbrella::run(args),
        Some(Command::Landscape(args)) => landscape::run(*args),
        Some(Command::Bench(args)) => headless::cmd_bench(args),
        Some(Command::Render(args)) => headless::cmd_render(args),
        Some(Command::Validate(args)) => config_io::cmd_validate(&args.configs),
        Some(Command::Zao(args)) => zao::run(args),
        Some(Command::Lab(args)) => lab::cli::lab(*args),
        Some(Command::Crystal(args)) => lab::cli::crystal(args),
        Some(Command::Presets) => config_io::cmd_presets(),
        Some(Command::Themes) => config_io::cmd_themes(),
    }
}
