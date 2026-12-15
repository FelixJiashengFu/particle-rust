//! Shared `hive-study/2` manifest contract, pure-Rust SHA-256 checksums,
//! minimal RO-Crate 1.2 JSON-LD metadata, and atomic bundle publishing.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const STUDY_SCHEMA_V2: &str = "hive-study/2";
pub const RO_CRATE_CONTEXT: &str = "https://w3id.org/ro/crate/1.2/context";
pub const RO_CRATE_CONFORMS_TO: &str = "https://w3id.org/ro/crate/1.2";
pub const DEFAULT_DATA_LICENSE: &str = "No data reuse license specified. Ask the data owner.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StudyKind {
    Research,
    Sweep,
    Lab,
    Zao,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParameterAxisRef {
    pub path: String,
    pub values: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConditionRef {
    pub condition_index: usize,
    pub params: BTreeMap<String, f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_files: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thermo_files: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config_file: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StudyArtifacts {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sweep_summary: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sweep_table: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub study_json: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary_csv: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub samples_csv: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sites_csv: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modes_csv: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub report_html: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub molecule_json: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub energies_csv: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ensemble_sdf: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding_csv: Option<String>,
    pub diagnostics: Option<String>,
    pub ro_crate: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticsStatus {
    pub status: String,
    pub file: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub column: Option<String>,
}

impl DiagnosticsStatus {
    pub fn unavailable() -> Self {
        Self {
            status: "unavailable".to_string(),
            file: None,
            column: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudyManifestV2 {
    pub schema: String,
    pub study_kind: StudyKind,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    pub backend: String,
    pub seeds: Vec<u64>,
    pub steps: u64,
    pub units: String,
    pub binary_version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config_sha256: Option<String>,
    pub parameter_axes: Vec<ParameterAxisRef>,
    pub conditions: Vec<ConditionRef>,
    pub artifacts: StudyArtifacts,
    pub diagnostics: DiagnosticsStatus,
    pub openmm_passed: Option<bool>,
}

/// Writes `manifest.json` pretty-printed with a trailing newline.
pub fn write_manifest_json(dir: &Path, manifest: &StudyManifestV2) -> Result<()> {
    let path = dir.join("manifest.json");
    let mut bytes =
        serde_json::to_vec_pretty(manifest).context("serialize hive-study/2 manifest")?;
    bytes.push(b'\n');
    fs::write(&path, bytes).with_context(|| format!("write {}", path.display()))?;
    Ok(())
}

/// Validates that `out_dir` is safe to publish into before launching a study.
///
/// When `allow_empty_existing` is true, an existing non-symlink empty directory is accepted
/// (preserving compatibility with callers that pre-create a temporary directory).
pub fn validate_output_dir(out_dir: &Path, allow_empty_existing: bool) -> Result<()> {
    match fs::symlink_metadata(out_dir) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err).with_context(|| format!("inspect output path {}", out_dir.display())),
        Ok(meta) => {
            ensure!(
                !meta.file_type().is_symlink(),
                "Output path must not be a symbolic link: {}",
                out_dir.display()
            );
            ensure!(
                allow_empty_existing && meta.is_dir(),
                "Output already exists: {}",
                out_dir.display()
            );
            ensure!(
                fs::read_dir(out_dir)?.next().is_none(),
                "Output directory already exists and is not empty: {}",
                out_dir.display()
            );
            Ok(())
        }
    }
}

/// Atomically publishes a staged directory to `out_dir`.
pub fn publish_staged_dir(
    stage_dir: &Path,
    out_dir: &Path,
    allow_empty_existing: bool,
) -> Result<()> {
    validate_output_dir(out_dir, allow_empty_existing)?;
    match fs::rename(stage_dir, out_dir) {
        Ok(()) => Ok(()),
        Err(rename_err) if allow_empty_existing => {
            // On Windows, renaming a directory over an existing empty directory fails.
            let meta = fs::symlink_metadata(out_dir)?;
            if !meta.file_type().is_symlink()
                && meta.is_dir()
                && fs::read_dir(out_dir)?.next().is_none()
            {
                fs::remove_dir(out_dir).with_context(|| {
                    format!("replace empty output directory {}", out_dir.display())
                })?;
                fs::rename(stage_dir, out_dir)
                    .with_context(|| format!("finalize study folder {}", out_dir.display()))?;
                Ok(())
            } else {
                Err(rename_err)
                    .with_context(|| format!("finalize study folder {}", out_dir.display()))
            }
        }
        Err(err) => {
            Err(err).with_context(|| format!("finalize study folder {}", out_dir.display()))
        }
    }
}

fn is_safe_flat_filename(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

fn collect_files(dir: &Path, root: bool) -> Result<Vec<(String, u64)>> {
    let mut files = Vec::new();
    for entry in fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
        let entry = entry?;
        let meta = fs::symlink_metadata(entry.path())?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| anyhow::anyhow!("non-UTF-8 filename in study bundle"))?;
        // The optional --out-bundles output contains one flat directory per run.
        if root && meta.is_dir() && is_safe_flat_filename(&name) && name.starts_with("run_c") {
            for (child, len) in collect_files(&entry.path(), false)? {
                files.push((format!("{name}/{child}"), len));
            }
            continue;
        }
        if meta.file_type().is_symlink() || !meta.is_file() || !is_safe_flat_filename(&name) {
            bail!("expected a flat bundle with regular ASCII files (found `{name}`)");
        }
        if !root || name != "SHA256SUMS.txt" {
            files.push((name, meta.len()));
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(files)
}

/// Writes minimal RO-Crate 1.2 `ro-crate-metadata.json` and `SHA256SUMS.txt` into `dir`.
pub fn seal_bundle(dir: &Path, name: &str, description: &str) -> Result<()> {
    let payload_files: Vec<(String, u64)> = collect_files(dir, true)?
        .into_iter()
        .filter(|(fname, _)| fname != "ro-crate-metadata.json")
        .collect();

    let has_part: Vec<Value> = payload_files
        .iter()
        .map(|(fname, _)| json!({ "@id": fname }))
        .collect();

    let mut graph = Vec::with_capacity(payload_files.len() + 2);
    graph.push(json!({
        "@id": "ro-crate-metadata.json",
        "@type": "CreativeWork",
        "about": { "@id": "./" },
        "conformsTo": { "@id": RO_CRATE_CONFORMS_TO }
    }));
    graph.push(json!({
        "@id": "./",
        "@type": "Dataset",
        "name": name,
        "description": description,
        "license": DEFAULT_DATA_LICENSE,
        "hasPart": has_part
    }));
    for (fname, size) in &payload_files {
        graph.push(json!({
            "@id": fname,
            "@type": "File",
            "contentSize": size.to_string()
        }));
    }

    let crate_doc = json!({
        "@context": RO_CRATE_CONTEXT,
        "@graph": graph
    });
    let mut crate_bytes =
        serde_json::to_vec_pretty(&crate_doc).context("serialize ro-crate-metadata.json")?;
    crate_bytes.push(b'\n');
    let crate_path = dir.join("ro-crate-metadata.json");
    fs::write(&crate_path, crate_bytes)
        .with_context(|| format!("write {}", crate_path.display()))?;

    let all_files = collect_files(dir, true)?;
    let sums_path = dir.join("SHA256SUMS.txt");
    let sums_file =
        File::create(&sums_path).with_context(|| format!("create {}", sums_path.display()))?;
    let mut writer = BufWriter::new(sums_file);
    for (fname, _) in &all_files {
        let digest = sha256_file(&dir.join(fname))?;
        writeln!(writer, "{digest}  {fname}")?;
    }
    writer.flush()?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Pure-Rust FIPS 180-4 SHA-256 (zero external crate dependencies)
// ---------------------------------------------------------------------------

const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: SHA256_H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, &chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().expect("64-byte chunk");
            Self::compress(&mut self.state, block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            Self::compress(&mut self.state, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.state, &block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 16 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        let _ = write!(hex, "{b:02x}");
    }
    Ok(hex)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn seal_bundle_writes_ro_crate_and_sha256sums() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        fs::write(dir.join("a.txt"), b"alpha\n").unwrap();
        fs::write(
            dir.join("manifest.json"),
            b"{\"schema\":\"hive-study/2\"}\n",
        )
        .unwrap();

        seal_bundle(dir, "Test Study", "Minimal test study.").unwrap();

        let crate_val: Value =
            serde_json::from_slice(&fs::read(dir.join("ro-crate-metadata.json")).unwrap()).unwrap();
        assert_eq!(crate_val["@context"], RO_CRATE_CONTEXT);
        let graph = crate_val["@graph"].as_array().unwrap();
        assert_eq!(graph[0]["@id"], "ro-crate-metadata.json");
        assert_eq!(graph[1]["@id"], "./");
        let parts: Vec<&str> = graph[1]["hasPart"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["@id"].as_str().unwrap())
            .collect();
        assert_eq!(parts, vec!["a.txt", "manifest.json"]);

        let sums = fs::read_to_string(dir.join("SHA256SUMS.txt")).unwrap();
        let lines: Vec<&str> = sums.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].ends_with("  a.txt"));
        assert!(lines[1].ends_with("  manifest.json"));
        assert!(lines[2].ends_with("  ro-crate-metadata.json"));
        assert_eq!(
            lines[0],
            format!("{}  a.txt", sha256_file(&dir.join("a.txt")).unwrap())
        );
    }

    #[test]
    fn study_kind_zao_and_artifacts_serialize_as_hive_study_v2() {
        let artifacts = StudyArtifacts {
            molecule_json: Some("molecule.json".to_string()),
            energies_csv: Some("energies.csv".to_string()),
            ensemble_sdf: Some("ensemble.sdf".to_string()),
            embedding_csv: Some("embedding.csv".to_string()),
            diagnostics: None,
            ro_crate: "ro-crate-metadata.json".to_string(),
            ..Default::default()
        };
        let manifest = StudyManifestV2 {
            schema: STUDY_SCHEMA_V2.to_string(),
            study_kind: StudyKind::Zao,
            name: "ZAO test".to_string(),
            preset: None,
            backend: "zao".to_string(),
            seeds: vec![42],
            steps: 0,
            units: "angstrom".to_string(),
            binary_version: "0.12.0".to_string(),
            config_sha256: None,
            parameter_axes: Vec::new(),
            conditions: Vec::new(),
            artifacts,
            diagnostics: DiagnosticsStatus::unavailable(),
            openmm_passed: None,
        };
        let val = serde_json::to_value(&manifest).unwrap();
        assert_eq!(val["schema"], STUDY_SCHEMA_V2);
        assert_eq!(val["study_kind"], "zao");
        assert_eq!(val["artifacts"]["molecule_json"], "molecule.json");
        assert_eq!(val["artifacts"]["energies_csv"], "energies.csv");
        assert_eq!(val["artifacts"]["ensemble_sdf"], "ensemble.sdf");
        assert_eq!(val["artifacts"]["embedding_csv"], "embedding.csv");
        assert!(val["artifacts"].get("sweep_summary").is_none());
    }
}
