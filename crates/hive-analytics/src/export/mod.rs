mod csv;
mod csv_curves;
mod json;
mod mixing_csv;
mod species_name;
mod xyz_read;
mod xyz_write;

use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};

pub use csv::{
    format_csv_field, write_bonds_csv, write_bonds_csv_with_header, write_clusters_csv,
    write_clusters_csv_with_header, write_density_profile_csv,
    write_density_profile_csv_with_header, write_materials_csv, write_materials_csv_with_header,
    write_materials_pairs_csv_with_header, write_msd_csv, write_msd_csv_with_header,
    write_order_history_csv, write_order_history_csv_with_header, write_rdf_csv,
    write_rdf_csv_with_header, write_thermo_csv, write_thermo_csv_with_header,
};
pub use csv_curves::{
    write_structure_factor_csv, write_structure_factor_csv_with_header,
    write_structure_factor_csv_with_pairs, write_velocity_csv,
    write_velocity_histogram_csv_with_header,
};
pub(crate) use json::finite_json_bytes;
pub use json::{
    to_finite_json_value, write_finite_json_pretty, write_summary_json, FiniteJsonSerializer,
};
pub use mixing_csv::{
    write_mixing_frames_csv, write_mixing_frames_csv_with_header, write_mixing_frames_rows,
    write_mixing_pairs_csv, write_mixing_pairs_csv_with_header, write_mixing_pairs_rows,
};
pub(crate) use species_name::configured_species;
pub use xyz_read::{
    estimate_extended_xyz_frame_bytes, read_extended_xyz, read_extended_xyz_frame,
    read_extended_xyz_frames, read_extended_xyz_frames_from_reader,
    read_extended_xyz_frames_from_reader_with_budget, read_extended_xyz_frames_with_budget,
    read_extended_xyz_from_reader, ExtendedXyzFrame, MAX_EXTXYZ_COLUMNS, MAX_TRAJECTORY_BYTES,
    MAX_TRAJECTORY_FRAMES, MAX_TRAJECTORY_TOTAL_PARTICLES,
};
pub(crate) use xyz_read::{parse_extxyz_header_kv, parse_orthorhombic_lattice, trajectory_reader};
pub use xyz_write::{write_extended_xyz, write_extended_xyz_trajectory};

pub(crate) fn ensure_finite_f32(val: f32, context: &str) -> Result<()> {
    if !val.is_finite() {
        bail!("non-finite value ({val}) in {context}");
    }
    Ok(())
}

pub(crate) fn ensure_finite_f64(val: f64, context: &str) -> Result<()> {
    if !val.is_finite() {
        bail!("non-finite value ({val}) in {context}");
    }
    Ok(())
}

pub(crate) fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create parent directory {}", parent.display())
            })?;
        }
    }
    Ok(())
}
