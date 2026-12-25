//! Local ZAO Workbench integration. Molecular coordinates stay in Å and never
//! replace the simulation's reduced-unit coordinates.
#[cfg(test)]
mod a11y_tests;
mod analysis;
mod client;
mod loader;
mod molecule;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_inspector;
pub(crate) mod view;
mod xyz;

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::export_helpers::APP_VERSION;
use crate::study_bundle::{
    publish_staged_dir, seal_bundle, validate_output_dir, write_manifest_json, DiagnosticsStatus,
    StudyArtifacts, StudyKind, StudyManifestV2, STUDY_SCHEMA_V2,
};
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
    has_energies: bool,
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
                && matches!(ensemble.method.as_str(), "MMFF94s" | "UFF" | "SDF" | "XYZ")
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
            has_energies: true,
        })
    }

    fn new_xyz(query: Query, ensemble: Ensemble, has_energies: bool) -> Result<Self> {
        ensure!(
            (1..=query.count as usize).contains(&ensemble.conformers.len())
                && ensemble.method == "XYZ"
                && ensemble.energy_unit == "kcal/mol"
                && !ensemble.canonical.is_empty()
                && ensemble.canonical.len() <= 4096
                && ensemble.canonical.bytes().all(|b| b.is_ascii_graphic()),
            "Unexpected ZAO conformer response"
        );
        let min_e = if has_energies {
            ensemble
                .conformers
                .iter()
                .map(|c| c.energy)
                .fold(f64::INFINITY, f64::min)
        } else {
            0.0
        };
        let mut molecules: Vec<Molecule> = Vec::with_capacity(ensemble.conformers.len());
        for conf in &ensemble.conformers {
            if has_energies {
                ensure!(
                    conf.energy.is_finite()
                        && conf.relative_energy.is_finite()
                        && conf.relative_energy >= 0.
                        && (conf.energy - min_e - conf.relative_energy).abs() <= 1e-5,
                    "Inconsistent conformer energies"
                );
            } else {
                ensure!(
                    conf.energy == 0.0 && conf.relative_energy == 0.0,
                    "Inconsistent conformer energies"
                );
            }
            let mol = Molecule::parse(&conf.molblock)?;
            if let Some(first) = molecules.first() {
                ensure!(
                    mol.elements == first.elements,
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
            has_energies,
        })
    }

    fn xyz(&self, index: usize) -> String {
        let conf = &self.ensemble.conformers[index];
        let mol = &self.molecules[index];
        let mut out = if self.has_energies {
            format!(
                "{}\nParticle/Dance | {} | conformer {} | angstrom | {} {:.8} kcal/mol\n",
                mol.elements.len(),
                self.ensemble.canonical,
                index + 1,
                self.ensemble.method,
                conf.energy
            )
        } else {
            format!(
                "{}\nParticle/Dance | {} | conformer {} | angstrom | {}\n",
                mol.elements.len(),
                self.ensemble.canonical,
                index + 1,
                self.ensemble.method
            )
        };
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
        let manifest = StudyManifestV2 {
            schema: STUDY_SCHEMA_V2.to_string(),
            study_kind: StudyKind::Zao,
            name: "Particle/Dance · ZAO Workbench".to_string(),
            preset: None,
            backend: "zao".to_string(),
            seeds: vec![u64::from(self.ensemble.seed)],
            steps: 0,
            units: "physical".to_string(),
            length_unit: Some("angstrom".to_string()),
            energy_unit: Some(self.ensemble.energy_unit.clone()),
            binary_version: APP_VERSION.to_string(),
            config_sha256: None,
            parameter_axes: Vec::new(),
            conditions: Vec::new(),
            artifacts: StudyArtifacts {
                molecule_json: Some("molecule.json".to_string()),
                energies_csv: Some("energies.csv".to_string()),
                ensemble_sdf: Some("ensemble.sdf".to_string()),
                embedding_csv: self.embedding.as_ref().map(|_| "embedding.csv".to_string()),
                diagnostics: None,
                ro_crate: "ro-crate-metadata.json".to_string(),
                ..Default::default()
            },
            diagnostics: DiagnosticsStatus::unavailable(),
            openmm_passed: None,
            failed_runs: Vec::new(),
            execution: None,
        };
        write_manifest_json(dir, &manifest)?;
        seal_bundle(dir, "Particle/Dance · ZAO Workbench", "RDKit conformers in angstrom, force-field energies in kcal/mol. Any 4D embedding comes from a separate ZAO SMILES job.")?;
        publish_staged_dir(dir, out, false).context("publish ZAO bundle")
    }

    pub(crate) fn load_path(path: &Path) -> Result<Self> {
        loader::load_path(path)
    }
}

pub fn run(args: Args) -> Result<()> {
    validate_output_dir(&args.out, false)?;
    let study = args.query.run()?;
    study.export(&args.out)?;
    println!("{}", serde_json::to_string_pretty(&study.summary())?);
    Ok(())
}
