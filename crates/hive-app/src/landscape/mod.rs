//! Direct equilibrium probability estimates in two coordinates.
//! Biased trajectories require independently justified weights before analysis.
mod export;
mod input;
#[cfg(test)]
mod tests;
mod view;
pub(crate) use view::{Action, Page};

use anyhow::{ensure, Context, Result};
use hive_analytics::landscape::{
    analyze, compare_regions_interruptible, Axis, Bootstrap, Comparison, Region, Surface,
};
use input::Series;
use serde::Serialize;
use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

#[derive(Debug, clap::Args)]
pub struct Args {
    /// Paired coordinates (frame,time_ps,x,y,weight), optional adjacent .csv.json metadata
    #[arg(required_unless_present = "example", conflicts_with = "example")]
    input: Option<PathBuf>,
    /// Load the bundled equilibrium two-rotor benchmark
    #[arg(long)]
    example: bool,
    /// Destination directory (must be new)
    #[arg(long)]
    out: PathBuf,
    /// X and Y bin counts, each from 2 to 512
    #[arg(long, default_value_t = 36)]
    bins_x: usize,
    #[arg(long, default_value_t = 36)]
    bins_y: usize,
    /// Explicit X bounds (one full period for a periodic axis)
    #[arg(long, num_args = 2, allow_negative_numbers = true)]
    x_range: Vec<f64>,
    #[arg(long, num_args = 2, allow_negative_numbers = true)]
    y_range: Vec<f64>,
    /// Wrap to X bounds. Metadata-defined periodic axes wrap automatically.
    #[arg(long, requires = "x_range")]
    periodic_x: bool,
    #[arg(long, requires = "y_range")]
    periodic_y: bool,
    /// Zero-based inclusive start and end data rows
    #[arg(long, default_value_t = 0)]
    first_row: usize,
    #[arg(long)]
    last_row: Option<usize>,
    /// Comma-separated zero-based inclusive bin indices x0,x1,y0,y1. Start>end crosses a periodic seam.
    #[arg(long,requires="region_b",value_parser=parse_region)]
    region_a: Option<Region>,
    #[arg(long,requires="region_a",value_parser=parse_region)]
    region_b: Option<Region>,
    /// Circular block bootstrap replicates for region delta F (50..1000)
    #[arg(long, requires = "block_size")]
    bootstrap: Option<usize>,
    /// Observations per block. Provide at least four blocks.
    #[arg(long, requires = "bootstrap")]
    block_size: Option<usize>,
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

fn parse_region(text: &str) -> Result<Region> {
    let v: Vec<usize> = text
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()?;
    let [x_start, x_end, y_start, y_end] = v
        .try_into()
        .map_err(|_| anyhow::anyhow!("Expected x0,x1,y0,y1"))?;
    Ok(Region {
        x_start,
        x_end,
        y_start,
        y_end,
    })
}

#[derive(Copy, Clone, Debug, PartialEq)]
struct Settings {
    x: Axis,
    y: Axis,
    first: usize,
    last: usize,
    compare: bool,
    a: Region,
    b: Region,
    use_blocks: bool,
    bootstrap: Bootstrap,
}

impl Settings {
    fn initial(data: &Series) -> Self {
        let demo = data.example || data.metadata["source"] == "coupled-rotor benchmark";
        let a = if demo {
            Region {
                x_start: 33,
                x_end: 2,
                y_start: 33,
                y_end: 2,
            }
        } else {
            Region {
                x_start: 7,
                x_end: 11,
                y_start: 7,
                y_end: 11,
            }
        };
        let b = Region {
            x_start: 21,
            x_end: 26,
            y_start: 21,
            y_end: 26,
        };
        Self {
            x: data.axis("x"),
            y: data.axis("y"),
            first: 0,
            last: data.observations.len() - 1,
            compare: demo,
            a,
            b,
            use_blocks: false,
            bootstrap: Bootstrap {
                replicates: 200,
                block_size: if demo { 1 } else { 20 },
                seed: 42,
            },
        }
    }

    fn cli(data: &Series, args: &Args) -> Self {
        let mut s = Self::initial(data);
        s.first = args.first_row;
        if let Some(n) = args.last_row {
            s.last = n
        }
        s.x.bins = args.bins_x;
        s.y.bins = args.bins_y;
        if let [min, max] = args.x_range.as_slice() {
            s.x.min = *min;
            s.x.max = *max;
        }
        if let [min, max] = args.y_range.as_slice() {
            s.y.min = *min;
            s.y.max = *max;
        }
        s.x.periodic |= args.periodic_x;
        s.y.periodic |= args.periodic_y;
        s.compare &= s.x == data.axis("x") && s.y == data.axis("y");
        if let Some((a, b)) = args.region_a.zip(args.region_b) {
            s.a = a;
            s.b = b;
            s.compare = true;
        }
        if let Some((replicates, block_size)) = args.bootstrap.zip(args.block_size) {
            s.use_blocks = true;
            s.bootstrap = Bootstrap {
                replicates,
                block_size,
                seed: args.seed,
            };
        }
        s
    }
}

#[derive(Serialize)]
struct Selection {
    first_row: usize,
    last_row: usize,
    first_frame: u64,
    last_frame: u64,
    stride: u64,
    first_time: f64,
    last_time: f64,
}

#[derive(Serialize)]
struct Frames {
    a: Option<u64>,
    b: Option<u64>,
}

#[derive(Serialize)]
struct Regions {
    a: Region,
    b: Region,
    bootstrap: Option<Bootstrap>,
    comparison: Comparison,
    frames: Frames,
}

struct Study {
    data: Arc<Series>,
    settings: Settings,
    surface: Surface,
    selection: Selection,
    regions: Option<Regions>,
}

impl Study {
    fn new(data: Arc<Series>, s: Settings, cancel: &AtomicBool) -> Result<Self> {
        ensure!(
            s.first < s.last && s.last < data.observations.len(),
            "Select at least two consecutive rows inside the input"
        );
        ensure!(s.compare || !s.use_blocks, "Bootstrap requires two regions");
        data.validate_axis("x", s.x)?;
        data.validate_axis("y", s.y)?;
        let samples = &data.observations[s.first..=s.last];
        let surface = analyze(samples, s.x, s.y)?;
        ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
        let selection = Selection {
            first_row: s.first,
            last_row: s.last,
            first_frame: data.frame(s.first),
            last_frame: data.frame(s.last),
            first_time: data.times[s.first],
            last_time: data.times[s.last],
            stride: data.stride,
        };
        let regions = if s.compare {
            let bootstrap = s.use_blocks.then_some(s.bootstrap);
            let comparison =
                compare_regions_interruptible(samples, s.x, s.y, s.a, s.b, bootstrap, cancel)?;
            let frame = |i: usize| data.frame(s.first + i);
            let frames = Frames {
                a: comparison.a.representative.map(frame),
                b: comparison.b.representative.map(frame),
            };
            Some(Regions {
                a: s.a,
                b: s.b,
                bootstrap,
                comparison,
                frames,
            })
        } else {
            None
        };
        Ok(Self {
            data,
            settings: s,
            surface,
            selection,
            regions,
        })
    }
}

pub fn run(args: Args) -> Result<()> {
    ensure!(
        args.out.symlink_metadata().is_err(),
        "Output path already exists"
    );
    let data =
        Series::load(args.input.as_deref()).context("Loading paired collective variables")?;
    let settings = Settings::cli(&data, &args);
    let study = Study::new(Arc::new(data), settings, &AtomicBool::new(false))?;
    export::write(&study, &args.out, None)?;
    let s = &study.surface;
    println!(
        "{} observations, {} occupied cells, weight ESS {:.2}, {} components",
        s.count, s.occupied_cells, s.kish_ess, s.components
    );
    if let Some(r) = &study.regions {
        if let Some(f) = r.comparison.delta_f_kbt {
            println!("F(B) - F(A) = {f:.6} kBT");
        } else {
            println!("Undefined region delta: missing support");
        }
    }
    println!("{}", args.out.join("index.html").display());
    Ok(())
}
