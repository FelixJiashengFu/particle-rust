use std::path::PathBuf;

use crate::cli::{BackendChoice, RunArgs};

mod analyze_and_render;
mod analyze_order_gating;
mod cmd_run_exports;
mod health;
mod order_and_clusters;
pub(super) mod outputs;
mod start_and_pressure;
mod thermo_and_driver;

pub(super) fn tiny_yaml_config() -> &'static str {
    r#"
name: "Tiny Headless Test"
simulation:
  count: 8
  minGridSize: 5.0
  dT: 0.005
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: langevin
  targetVelocity: 2.0
  size:
    width: 20
    height: 20
    depth: 20
particles:
  A:
    color: "38bdf8"
    radius: 0.5
    distribution: 1
"#
}

pub(super) const SMALL_TEST_CONFIG_YAML: &str = r#"
name: "Headless MSD Test"
simulation:
  count: 64
  minGridSize: 12.0
  dT: 0.004
  conversionRate: 100
  maxVelocity: 10.0
  maxForce: 5000.0
  targetVelocity: 2.5
  targetVelocityStrength: 2.0
  threeDimensions: false
  passesPerFrame: 1
  boundary: periodic
  integrator: velocityVerlet
  thermostat: berendsen
  size:
    width: 40
    height: 40
    depth: 40
particles:
  ligand:
    color: "38bdf8"
    radius: 1.35
    distribution: 2
  monomer:
    color: "f43f5e"
    radius: 1.35
    distribution: 1
interactions:
  morse:
    ligand-monomer:
      De: 10.0
      a: 1.2
      re: 2.8
    ligand-ligand:
      De: 2.0
      a: 1.0
      re: 4.5
    monomer-monomer:
      De: 2.0
      a: 1.0
      re: 4.5
"#;

pub(super) fn cpu_run_args(config: PathBuf, steps: u64, out_json: PathBuf) -> RunArgs {
    RunArgs {
        source: crate::cli::ConfigSourceArgs {
            config: Some(config),
            preset: None,
        },
        steps,
        backend: BackendChoice::Cpu,
        seed: 42,
        start_from: None,
        start_frame: Default::default(),
        out_xyz: None,
        out_csv: None,
        out_json: Some(out_json),
        out_speeds: None,
        out_rdf: None,
        out_msd: None,
        out_clusters: None,
        out_sq: None,
        out_density: None,
        out_materials: None,
        out_mixing: None,
        out_dir: None,
        restart: Default::default(),
        include_curves: false,
        render_png: None,
        width: 640,
        height: 480,
        xyz_every: None,
        xyz_include_analytics: false,
        set: Vec::new(),
        analysis: crate::cli::AnalysisWindowArgs::default(),
        materials: Default::default(),
        analytics: Default::default(),
    }
}

pub(super) fn gzip_stored(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 32);
    // Standard GZIP header: ID1, ID2, CM=DEFLATE, FLG=0, MTIME=0, XFL=0, OS=255
    out.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff]);

    let mut offset = 0usize;
    loop {
        let remaining = data.len() - offset;
        let chunk_len = remaining.min(u16::MAX as usize);
        let is_final = offset + chunk_len >= data.len();
        out.push(if is_final { 0x01 } else { 0x00 });
        let len_u16 = chunk_len as u16;
        out.extend_from_slice(&len_u16.to_le_bytes());
        out.extend_from_slice(&(!len_u16).to_le_bytes());
        out.extend_from_slice(&data[offset..offset + chunk_len]);
        offset += chunk_len;
        if is_final {
            break;
        }
    }

    // IEEE 802.3 CRC32
    let mut crc: u32 = 0xffff_ffff;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xedb8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    crc ^= 0xffff_ffff;
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out
}
