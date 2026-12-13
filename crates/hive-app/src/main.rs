mod actions;
mod analytics_worker;
mod app_state;
mod choices;
mod cli;
mod config_io;
mod experiment;
mod export_helpers;
mod headless;
mod history;
mod lab;
mod orchestration;
mod paired_sweep;
mod png_worker;
mod studio;
mod studio_app;
mod study_bundle;
mod trajectory;
mod ui;
mod zao;

use clap::Parser;

use crate::cli::{Cli, Command};
use crate::config_io::load_config_source;
use crate::studio_app::StudioApp;

fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();

    let cli = Cli::parse_from(crate::cli::sanitized_os_args());
    match cli.command {
        None => {
            let loaded = load_config_source(
                cli.gui.file.as_deref(),
                cli.gui.preset.as_deref(),
                if cli.gui.lab {
                    "21_graphene"
                } else {
                    "01_morse_liquids"
                },
            )?;
            let lang = cli.gui.lang.map(|l| l.to_ui_lang());
            StudioApp::launch(loaded, cli.gui, lang)
        }
        Some(Command::Gui(gui_args)) => {
            let loaded = load_config_source(
                gui_args.file.as_deref(),
                gui_args.preset.as_deref(),
                if gui_args.lab {
                    "21_graphene"
                } else {
                    "01_morse_liquids"
                },
            )?;
            let lang = gui_args.lang.map(|l| l.to_ui_lang());
            StudioApp::launch(loaded, gui_args, lang)
        }
        Some(Command::Run(args)) => headless::cmd_run(*args),
        Some(Command::Analyze(args)) => headless::cmd_analyze(*args),
        Some(Command::Sweep(args)) => experiment::cmd_sweep(*args),
        Some(Command::PairedSweep(args)) => paired_sweep::run(args),
        Some(Command::Trajectory(args)) => trajectory::run(args),
        Some(Command::Compare(args)) => experiment::cmd_compare(args),
        Some(Command::Bench(args)) => headless::cmd_bench(args),
        Some(Command::Render(args)) => headless::cmd_render(args),
        Some(Command::Validate(args)) => config_io::cmd_validate(&args.configs),
        Some(Command::Zao(args)) => zao::run(args),
        Some(Command::Lab(args)) => lab::cli::lab(args),
        Some(Command::Crystal(args)) => lab::cli::crystal(args),
        Some(Command::Presets) => config_io::cmd_presets(),
        Some(Command::Themes) => config_io::cmd_themes(),
    }
}
