use super::{analyze, export, Mode, Settings, UiLang};
use std::path::PathBuf;

#[derive(Debug, clap::Args)]
pub struct Files {
    /// UTF-8 input CSV
    source: PathBuf,
    /// New directory for a self-contained study
    #[arg(long)]
    out: PathBuf,
    /// Identify synthetic measurements
    #[arg(long)]
    synthetic: bool,
    /// HTML language
    #[arg(long,default_value="en",value_parser=["en","zh"])]
    lang: String,
}

#[derive(Debug, clap::Subcommand)]
pub enum Command {
    /// Integrate electrolysis current, stack voltage and optional collected hydrogen
    Hydrogen {
        #[command(flatten)]
        files: Files,
        /// Number of cells in series
        #[arg(long,default_value_t=1,value_parser=clap::value_parser!(u32).range(1..))]
        cells: u32,
    },
    /// Screen single-H adsorption energies at 0 V vs RHE
    Her {
        #[command(flatten)]
        files: Files,
    },
    /// Analyze measured capacity fade with optional linear scenarios
    Battery {
        #[command(flatten)]
        files: Files,
        #[arg(long, default_value_t = 80.0)]
        eol_pct: f64,
        #[arg(long)]
        project: bool,
    },
    /// Fit native charge-transport data in an explicit lag window
    Transport {
        #[command(flatten)]
        files: Files,
        #[arg(long)]
        start: f64,
        #[arg(long)]
        stop: f64,
    },
}

pub fn run(command: Command) -> anyhow::Result<()> {
    let mut settings = Settings::default();
    let (mode, files) = match command {
        Command::Hydrogen { files, cells } => {
            settings.cells = cells;
            (Mode::Hydrogen, files)
        }
        Command::Her { files } => (Mode::Her, files),
        Command::Battery {
            files,
            eol_pct,
            project,
        } => {
            settings.eol_pct = eol_pct;
            settings.project = project;
            (Mode::Battery, files)
        }
        Command::Transport { files, start, stop } => {
            settings.start = start;
            settings.stop = stop;
            (Mode::Transport, files)
        }
    };
    settings.synthetic = files.synthetic;
    let lang = if files.lang == "zh" {
        UiLang::Zh
    } else {
        UiLang::En
    };
    let result = analyze(mode, Some(&files.source), settings, lang)?;
    export::write(&files.out, mode, &result, lang)?;
    println!("{}", files.out.join("index.html").display());
    Ok(())
}
