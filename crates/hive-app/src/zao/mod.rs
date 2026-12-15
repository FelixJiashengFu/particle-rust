#![cfg_attr(not(test), warn(clippy::too_many_lines))]
//! Local ZAO Workbench integration. Molecular coordinates stay in Å and never
//! replace the simulation's reduced-unit coordinates.
mod client;
mod molecule;
#[cfg(test)]
mod tests;
pub(crate) mod view;

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::study_bundle::{publish_staged_dir, seal_bundle, validate_output_dir};
use molecule::Molecule;

#[derive(Debug, Clone, clap::Args)]
pub struct Args {
    #[command(flatten)]
    query: Query,
    /// Create a new bundle directory for XYZ, SDF, metadata and optional embedding
    #[arg(long)]
    out: PathBuf,
}

#[derive(Debug, Clone, PartialEq, clap::Args)]
pub(crate) struct Query {
    /// One connected molecule, as a plain SMILES string
    #[arg(long)]
    smiles: String,
    /// Maximum candidate count before conformer pruning
    #[arg(long, default_value_t = 6, value_parser = clap::value_parser!(u8).range(1..=8))]
    count: u8,
    /// Also submit a ZAO 4D embedding job. Workbench saves the SMILES and output locally.
    #[arg(long)]
    encode: bool,
    /// Local ZAO Workbench port on 127.0.0.1
    #[arg(long, default_value_t = 8765, value_parser = clap::value_parser!(u16).range(1..))]
    port: u16,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct Ensemble {
    canonical: String,
    method: String,
    energy_unit: String,
    seed: u32,
    unspecified_stereo: u32,
    conformers: Vec<Conformer>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct Conformer {
    molblock: String,
    energy: f64,
    relative_energy: f64,
    converged: bool,
}

#[derive(Clone)]
struct Study {
    query: Query,
    ensemble: Ensemble,
    molecules: Vec<Molecule>,
    embedding: Option<Vec<f32>>,
}

impl Query {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.port > 0 && (1..=8).contains(&self.count),
            "Invalid port or conformer count"
        );
        ensure!(
            !self.smiles.is_empty()
                && self.smiles.len() <= 2048
                && self
                    .smiles
                    .bytes()
                    .all(|c| c.is_ascii_graphic() && !matches!(c, b',' | b'"' | b'.')),
            "Enter one connected molecule as plain SMILES (1–2048 characters)"
        );
        Ok(())
    }

    fn run(self) -> Result<Study> {
        self.validate()?;
        let client = client::Workbench::connect(self.port)?;
        let ensemble = client.conformers(&self)?;
        let mut study = Study::new(self, ensemble)?;
        if study.query.encode {
            study.embedding = Some(client.encode(&study.query)?);
        }
        Ok(study)
    }
}

impl Study {
    fn new(query: Query, ensemble: Ensemble) -> Result<Self> {
        ensure!(
            (1..=query.count as usize).contains(&ensemble.conformers.len())
                && matches!(ensemble.method.as_str(), "MMFF94s" | "UFF")
                && ensemble.energy_unit == "kcal/mol"
                && !ensemble.canonical.is_empty()
                && ensemble.canonical.len() <= 4096
                && ensemble.canonical.bytes().all(|b| b.is_ascii_graphic()),
            "Unexpected ZAO conformer response"
        );
        let mut molecules: Vec<Molecule> = Vec::new();
        let mut prev = ensemble.conformers[0].energy;
        for conf in &ensemble.conformers {
            ensure!(
                conf.energy.is_finite()
                    && conf.energy >= prev
                    && conf.relative_energy >= 0.
                    && (conf.energy - ensemble.conformers[0].energy - conf.relative_energy).abs()
                        <= 1e-5,
                "Inconsistent conformer energies"
            );
            prev = conf.energy;
            let mol = Molecule::parse(&conf.molblock)?;
            if let Some(first) = molecules.first() {
                ensure!(
                    mol.elements == first.elements && mol.bonds == first.bonds,
                    "Mismatched conformer topology"
                );
            }
            molecules.push(mol);
        }
        Ok(Self {
            query,
            ensemble,
            molecules,
            embedding: None,
        })
    }

    fn xyz(&self, index: usize) -> String {
        let conf = &self.ensemble.conformers[index];
        let mol = &self.molecules[index];
        let mut out = format!(
            "{}\nParticle/Dance | {} | conformer {} | angstrom | {} {:.8} kcal/mol\n",
            mol.elements.len(),
            self.ensemble.canonical,
            index + 1,
            self.ensemble.method,
            conf.energy
        );
        for (symbol, pos) in mol.elements.iter().zip(&mol.positions) {
            out.push_str(&format!(
                "{} {:.4} {:.4} {:.4}\n",
                symbol, pos.x, pos.y, pos.z
            ));
        }
        out
    }

    fn summary(&self) -> serde_json::Value {
        json!({
            "schema":"particle-dance/zao-1", "version":env!("CARGO_PKG_VERSION"),
            "source":"ZAO Workbench", "smiles":self.query.smiles,
            "canonical":self.ensemble.canonical, "atoms":self.molecules[0].elements.len(),
            "requested":self.query.count, "conformers":self.molecules.len(),
            "coordinates":"angstrom", "method":self.ensemble.method, "energy_unit":self.ensemble.energy_unit,
            "seed":self.ensemble.seed, "unspecified_stereo":self.ensemble.unspecified_stereo,
            "embedding_dimensions": self.embedding.as_ref().map(Vec::len),
            "embedding_input": self.embedding.as_ref().map(|_| "SMILES (ZAO samples its own conformers)")
        })
    }

    fn export(&self, out: &Path) -> Result<()> {
        validate_output_dir(out, false)?;
        let parent = out
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::create_dir_all(parent)?;
        let tmp = tempfile::Builder::new()
            .prefix(".dance-zao-")
            .tempdir_in(parent)?;
        let dir = tmp.path();
        let mut sdf = String::new();
        let mut energies = String::from("conformer,energy_kcal_mol,relative_kcal_mol,converged\n");
        for (i, c) in self.ensemble.conformers.iter().enumerate() {
            let id = i + 1;
            fs::write(dir.join(format!("conformer-{id:02}.xyz")), self.xyz(i))?;
            sdf.push_str(&format!("{}\n>  <Energy_kcal_mol>\n{}\n\n>  <Relative_kcal_mol>\n{}\n\n>  <Converged>\n{}\n\n$$$$\n",
                c.molblock.trim_end(), c.energy, c.relative_energy, c.converged));
            energies.push_str(&format!(
                "{id},{},{},{}\n",
                c.energy, c.relative_energy, c.converged
            ));
        }
        fs::write(dir.join("ensemble.sdf"), sdf)?;
        fs::write(dir.join("energies.csv"), energies)?;
        fs::write(
            dir.join("molecule.json"),
            serde_json::to_vec_pretty(&self.summary())?,
        )?;
        if let Some(values) = &self.embedding {
            let mut csv = String::from("dimension,value\n");
            for (i, v) in values.iter().enumerate() {
                csv.push_str(&format!("zao{i},{v}\n"));
            }
            fs::write(dir.join("embedding.csv"), csv)?;
        }
        seal_bundle(dir, "Particle/Dance · ZAO Workbench", "RDKit conformers in angstrom, force-field energies in kcal/mol. Any 4D embedding comes from a separate ZAO SMILES job.")?;
        publish_staged_dir(dir, out, false).context("publish ZAO bundle")
    }
}

pub fn run(args: Args) -> Result<()> {
    validate_output_dir(&args.out, false)?;
    let study = args.query.run()?;
    study.export(&args.out)?;
    println!("{}", serde_json::to_string_pretty(&study.summary())?);
    Ok(())
}
