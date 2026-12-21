use super::dynamics::{Frame, DT, MAX_STEPS};
use super::network::{Coordinates, Model};
use anyhow::{ensure, Context, Result};
use serde_json::json;
use std::{
    fs,
    io::{BufWriter, Read, Write},
    path::{Path, PathBuf},
};

#[derive(Debug, clap::Args)]
pub struct Args {
    /// Number of 0.5 fs velocity-Verlet steps. Zero gives just the initial state
    #[arg(long, default_value_t = 0)]
    steps: usize,
    /// Initial internal temperature (50 to 450 K). No thermostat
    #[arg(long, default_value_t = 300.0, conflicts_with = "xyz")]
    temperature: f64,
    /// Single point only. One XYZ with six ring carbons then two H per carbon
    #[arg(long, value_name = "FILE", conflicts_with = "steps")]
    xyz: Option<PathBuf>,
    /// Create a new folder with Extended XYZ, CSV and model provenance
    #[arg(long, value_name = "NEW_DIR")]
    out: Option<PathBuf>,
}

fn read_xyz(path: &Path) -> Result<Coordinates> {
    let mut data = String::new();
    fs::File::open(path)?
        .take(65537)
        .read_to_string(&mut data)?;
    ensure!(data.len() <= 65536, "XYZ input exceeds 64 KiB");
    let mut lines = data.lines();
    ensure!(
        lines.next().map(str::trim) == Some("18") && lines.next().is_some(),
        "Expected one 18-atom XYZ frame with a comment line"
    );
    let mut x = [[0.; 3]; 18];
    for (i, p) in x.iter_mut().enumerate() {
        let row = lines.next().context("Missing atom")?;
        let mut cols = row.split_whitespace();
        ensure!(
            cols.next() == Some(if i < 6 { "C" } else { "H" }),
            "Expected C1..C6 then H pairs in carbon order"
        );
        for c in p {
            *c = cols
                .next()
                .context("Missing Cartesian coordinate")?
                .parse()?;
        }
    }
    ensure!(
        lines.all(|s| s.trim().is_empty()),
        "Only a single XYZ frame is supported"
    );
    Ok(x)
}

pub fn run(args: Args) -> Result<()> {
    ensure!(args.steps <= MAX_STEPS, "Maximum {MAX_STEPS} steps per run");
    let model = Model::load();
    let start = if let Some(input) = &args.xyz {
        Frame::at(&model, read_xyz(input)?)
            .context("Outside the local chair geometry limits or incorrect atom order")?
    } else {
        Frame::start(&model, args.temperature).context("Initial temperature must be 50 to 450 K")?
    };
    let mut frames = vec![start];
    for step in 1..=args.steps {
        let next = frames
            .last()
            .unwrap()
            .next(&model)
            .with_context(|| format!("Geometry guard stopped step {step}"))?;
        frames.push(next);
    }
    let last = frames.last().unwrap();
    let value = json!({
        "scope":"C6H12 isolated chair, PBE/def2-SVP, local model",
        "model_sha256":hash(),"steps":args.steps,"time_fs":last.time(),
        "potential_eV":last.potential,"force_eV_A":last.f,"mean_cc_A":last.mean_cc(),
        "delta_total_meV":1000.*(last.total()-frames[0].total()),
        "initial_internal_K":if args.xyz.is_some(){None}else{Some(args.temperature)},
        "out":args.out,
    });
    if let Some(out) = &args.out {
        export(out, &frames)?;
    }
    println!("{}", serde_json::to_string_pretty(&value)?);
    Ok(())
}

fn hash() -> String {
    crate::study_bundle::sha256_hex(include_bytes!("cyclohexane.bin"))
}
pub(super) fn export(dir: &Path, frames: &[Frame]) -> Result<()> {
    let first = frames.first().context("Empty trajectory")?;
    fs::create_dir(dir).context("Choose a new export directory")?;
    let mut xyz = BufWriter::new(fs::File::create_new(dir.join("cyclohexane.xyz"))?);
    let mut csv = BufWriter::new(fs::File::create_new(dir.join("observables.csv"))?);
    writeln!(
        csv,
        "step,time_fs,potential_eV,kinetic_eV,total_eV,delta_total_meV,internal_K,mean_cc_A"
    )?;
    for fr in frames {
        writeln!(xyz,"18\nProperties=species:S:1:pos:R:3:forces:R:3 time_fs={:.1} energy={:.12} pbc=\"F F F\"",fr.time(),fr.potential)?;
        for (j, (p, f)) in fr.x.iter().zip(&fr.f).enumerate() {
            writeln!(
                xyz,
                "{} {:.10} {:.10} {:.10} {:.10} {:.10} {:.10}",
                if j < 6 { "C" } else { "H" },
                p[0],
                p[1],
                p[2],
                f[0],
                f[1],
                f[2]
            )?;
        }
        writeln!(
            csv,
            "{},{:.1},{:.12},{:.12},{:.12},{:.8},{:.6},{:.8}",
            fr.step,
            fr.time(),
            fr.potential,
            fr.kinetic(),
            fr.total(),
            1000. * (fr.total() - first.total()),
            fr.temperature(),
            fr.mean_cc()
        )?;
    }
    xyz.flush()?;
    csv.flush()?;
    let meta = json!({
        "format":"cyclohexane-se-a/1","model_sha256":hash(),"reference":"PySCF DF-RKS PBE/def2-SVP",
        "domain":"Neutral isolated C6H12 near a chair only. No barrier, equilibrium or reaction inference.",
        "frames":frames.len(),"timestep_fs":DT,"internal_dof":48,
        "initial_internal_K":first.temperature(),
        "units":{"x":"angstrom","f":"eV/angstrom","energy":"eV"},
        "method":if frames.len()>1 {"NVE velocity Verlet"} else {"single frame"}
    });
    fs::write(dir.join("metadata.json"), serde_json::to_vec_pretty(&meta)?)?;
    Ok(())
}
