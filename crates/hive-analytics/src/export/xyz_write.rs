use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{bail, Context, Result};
use hive_core::{BoundaryMode, ParticleSnapshot, SimulationConfig};

use crate::clustering::ClusterResult;
use crate::order::OrderMetrics;

use super::{ensure_finite_f32, ensure_finite_f64, ensure_parent_dir};

/// Sanitizes an Extended XYZ token or property name to remove spaces, commas, quotes, and delimiters.
fn sanitize_xyz_token(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for c in raw.trim().chars() {
        if c == '"' || c == '\'' {
            continue;
        } else if c.is_whitespace() || c == ',' || c == ':' || c == '=' {
            if !out.ends_with('_') {
                out.push('_');
            }
        } else {
            out.push(c);
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}

fn validate_and_resolve_lattice(
    snapshot: &ParticleSnapshot,
    config: &SimulationConfig,
) -> Result<[f32; 3]> {
    ensure_finite_f64(snapshot.sim_time, "Extended XYZ snapshot.sim_time")?;
    ensure_finite_f32(snapshot.box_size[0], "Extended XYZ snapshot.box_size[0]")?;
    ensure_finite_f32(snapshot.box_size[1], "Extended XYZ snapshot.box_size[1]")?;
    if snapshot.is_3d {
        ensure_finite_f32(snapshot.box_size[2], "Extended XYZ snapshot.box_size[2]")?;
    }

    let lx = if snapshot.box_size[0] > 0.0 {
        snapshot.box_size[0]
    } else {
        config.simulation.size.width.max(1e-3)
    };
    let ly = if snapshot.box_size[1] > 0.0 {
        snapshot.box_size[1]
    } else {
        config.simulation.size.height.max(1e-3)
    };
    let lz = if snapshot.is_3d {
        if snapshot.box_size[2] > 0.0 {
            snapshot.box_size[2]
        } else {
            config.simulation.size.depth.max(1e-3)
        }
    } else {
        1.0
    };
    ensure_finite_f32(lx, "Extended XYZ lattice lx")?;
    ensure_finite_f32(ly, "Extended XYZ lattice ly")?;
    ensure_finite_f32(lz, "Extended XYZ lattice lz")?;
    Ok([lx, ly, lz])
}

fn ensure_finite_particle_f32(name: &str, value: f32, oid: u32) -> Result<()> {
    if !value.is_finite() {
        bail!("cannot export Extended XYZ: non-finite {name} ({value}) for particle orig_id={oid}");
    }
    Ok(())
}

fn order_header_scalars(ord: &OrderMetrics) -> [(&'static str, f32); 11] {
    [
        ("Psi4Global", ord.psi4_global),
        ("Psi6Global", ord.psi6_global),
        ("Q4Global", ord.q4_global),
        ("Q6Global", ord.q6_global),
        ("Psi4LocalMean", ord.psi4_local_mean),
        ("Psi6LocalMean", ord.psi6_local_mean),
        ("Q4LocalMean", ord.q4_local_mean),
        ("Q6LocalMean", ord.q6_local_mean),
        ("OrderCutoff", ord.cutoff_used),
        ("OrderQualifiedFraction", ord.qualified_fraction),
        ("OrderMeanNeighbors", ord.mean_neighbors),
    ]
}

fn validate_particle_fields(
    snapshot: &ParticleSnapshot,
    cols: OptionalColumns,
    order: Option<&OrderMetrics>,
) -> Result<()> {
    for i in 0..snapshot.len() {
        let pos = snapshot.positions[i];
        let vel = snapshot.velocities.get(i).copied().unwrap_or([0.0; 3]);
        let frc = snapshot.forces.get(i).copied().unwrap_or([0.0; 3]);
        let oid = snapshot.orig_ids.get(i).copied().unwrap_or(i as u32);
        let z_or_zero = |v: f32| if snapshot.is_3d { v } else { 0.0 };
        for (name, v) in [
            ("pos.x", pos[0]),
            ("pos.y", pos[1]),
            ("pos.z", z_or_zero(pos[2])),
            ("vel.x", vel[0]),
            ("vel.y", vel[1]),
            ("vel.z", z_or_zero(vel[2])),
            ("force.x", frc[0]),
            ("force.y", frc[1]),
            ("force.z", z_or_zero(frc[2])),
        ] {
            ensure_finite_particle_f32(name, v, oid)?;
        }
        if cols.has_pe {
            ensure_finite_particle_f32("potential_energy", snapshot.potential_energies[i], oid)?;
        }
        if cols.has_unwrapped {
            let up = snapshot.unwrapped_positions[i];
            for (name, v) in [
                ("unwrapped_pos.x", up[0]),
                ("unwrapped_pos.y", up[1]),
                ("unwrapped_pos.z", z_or_zero(up[2])),
            ] {
                ensure_finite_particle_f32(name, v, oid)?;
            }
        }
        if cols.has_local_count {
            ensure_finite_particle_f32("local_count", snapshot.local_counts[i], oid)?;
        }
        if let Some(ord) = order {
            for (enabled, name, values) in [
                (cols.has_psi4, "psi4", &ord.per_particle_psi4),
                (cols.has_psi6, "psi6", &ord.per_particle_psi6),
                (cols.has_q4, "q4", &ord.per_particle_q4),
                (cols.has_q6, "q6", &ord.per_particle_q6),
            ] {
                if enabled {
                    ensure_finite_particle_f32(name, values[i], oid)?;
                }
            }
        }
    }
    Ok(())
}

fn validate_frame(
    snapshot: &ParticleSnapshot,
    config: &SimulationConfig,
    order: Option<&OrderMetrics>,
    clusters: Option<&ClusterResult>,
) -> Result<([f32; 3], OptionalColumns)> {
    let lattice = validate_and_resolve_lattice(snapshot, config)?;
    let cols = OptionalColumns::detect(snapshot, order, clusters);
    if let Some(ord) = order {
        for (key, value) in order_header_scalars(ord) {
            ensure_finite_f32(value, key)?;
        }
    }
    validate_particle_fields(snapshot, cols, order)?;
    Ok((lattice, cols))
}

#[derive(Clone, Copy)]
struct OptionalColumns {
    has_pe: bool,
    has_unwrapped: bool,
    has_local_count: bool,
    has_clusters: bool,
    has_psi4: bool,
    has_psi6: bool,
    has_q4: bool,
    has_q6: bool,
}

impl OptionalColumns {
    fn detect(
        snapshot: &ParticleSnapshot,
        order: Option<&OrderMetrics>,
        clusters: Option<&ClusterResult>,
    ) -> Self {
        let n = snapshot.len();
        Self {
            has_pe: n > 0 && snapshot.potential_energies.len() == n,
            has_unwrapped: n > 0 && snapshot.unwrapped_positions.len() == n,
            has_local_count: n > 0 && snapshot.local_counts.len() == n,
            has_clusters: clusters.is_some()
                || (n > 0 && snapshot.cluster_ids.as_ref().is_some_and(|c| c.len() == n)),
            has_psi4: !snapshot.is_3d
                && n > 0
                && order.is_some_and(|o| o.per_particle_psi4.len() == n),
            has_psi6: !snapshot.is_3d
                && n > 0
                && order.is_some_and(|o| o.per_particle_psi6.len() == n),
            has_q4: snapshot.is_3d && n > 0 && order.is_some_and(|o| o.per_particle_q4.len() == n),
            has_q6: snapshot.is_3d && n > 0 && order.is_some_and(|o| o.per_particle_q6.len() == n),
        }
    }

    fn properties_descriptor(&self) -> String {
        let mut props = String::from("species:S:1:pos:R:3:velo:R:3:force:R:3:id:I:1");
        for (enabled, spec) in [
            (self.has_pe, ":potential_energy:R:1"),
            (self.has_unwrapped, ":unwrapped_pos:R:3"),
            (self.has_local_count, ":local_count:R:1"),
            (self.has_clusters, ":cluster_id:I:1"),
            (self.has_psi4, ":psi4:R:1"),
            (self.has_psi6, ":psi6:R:1"),
            (self.has_q4, ":q4:R:1"),
            (self.has_q6, ":q6:R:1"),
        ] {
            if enabled {
                props.push_str(spec);
            }
        }
        props
    }
}

fn build_species_name_table(snapshot: &ParticleSnapshot, config: &SimulationConfig) -> Vec<String> {
    let num_species = snapshot.species_names.len().max(config.particles.len());
    (0..num_species)
        .map(|type_id| {
            let raw_name = snapshot
                .species_names
                .get(type_id)
                .or_else(|| config.particles.get(type_id).map(|s| &s.name))
                .map(String::as_str)
                .unwrap_or("X");
            let fallback = format!("S{type_id}");
            sanitize_xyz_token(raw_name, &fallback)
        })
        .collect()
}

fn species_name_from_table(species_names: &[String], type_id: usize) -> &str {
    species_names
        .get(type_id)
        .map(String::as_str)
        .unwrap_or("X")
}

fn collect_species_metadata_tokens(
    snapshot: &ParticleSnapshot,
    config: &SimulationConfig,
    species_names: &[String],
) -> (Vec<String>, Vec<String>) {
    let num_species = species_names
        .len()
        .max(snapshot.species_masses.len())
        .max(snapshot.species_radii.len());
    let mut masses = Vec::with_capacity(num_species);
    let mut radii = Vec::with_capacity(num_species);
    for type_id in 0..num_species {
        let sp_name = species_name_from_table(species_names, type_id);
        if let Some(m) = snapshot
            .species_masses
            .get(type_id)
            .copied()
            .or_else(|| config.particles.get(type_id).map(|s| s.def.mass))
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            masses.push(format!("{sp_name}:{m:.6}"));
        }
        if let Some(r) = snapshot
            .species_radii
            .get(type_id)
            .copied()
            .or_else(|| config.particles.get(type_id).map(|s| s.def.radius))
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            radii.push(format!("{sp_name}:{r:.6}"));
        }
    }
    (masses, radii)
}

fn write_frame_header<W: Write>(w: &mut W, ctx: &RowWriteCtx<'_>, lattice: [f32; 3]) -> Result<()> {
    let snapshot = ctx.snapshot;
    let [lx, ly, lz] = lattice;
    let pbc = match (snapshot.boundary, snapshot.is_3d) {
        (BoundaryMode::Periodic, true) => "T T T",
        (BoundaryMode::Periodic, false) => "T T F",
        (_, _) => "F F F",
    };
    let props = ctx.cols.properties_descriptor();
    let (species_masses_tokens, species_radii_tokens) =
        collect_species_metadata_tokens(snapshot, ctx.config, ctx.species_names);

    write!(
        w,
        "Lattice=\"{lx:.6} 0.0 0.0 0.0 {ly:.6} 0.0 0.0 0.0 {lz:.6}\" pbc=\"{pbc}\" Properties={props} Step={} Time={:.8}",
        snapshot.step, snapshot.sim_time
    )?;
    if !species_masses_tokens.is_empty() {
        write!(w, " SpeciesMasses=\"{}\"", species_masses_tokens.join(" "))?;
    }
    if !species_radii_tokens.is_empty() {
        write!(w, " SpeciesRadii=\"{}\"", species_radii_tokens.join(" "))?;
    }
    if let Some(ord) = ctx.order {
        for (key, value) in order_header_scalars(ord) {
            write!(w, " {key}={value}")?;
        }
    }
    writeln!(w)?;
    Ok(())
}

struct RowWriteCtx<'a> {
    snapshot: &'a ParticleSnapshot,
    config: &'a SimulationConfig,
    species_names: &'a [String],
    cols: OptionalColumns,
    order: Option<&'a OrderMetrics>,
    clusters: Option<&'a ClusterResult>,
}

fn resolve_cluster_id(ctx: &RowWriteCtx<'_>, i: usize, oid: u32) -> i32 {
    if let Some(cl) = ctx.clusters {
        cl.assignment_for_id(oid).unwrap_or(-1)
    } else if let Some(cids) = &ctx.snapshot.cluster_ids {
        let raw = cids[i];
        if raw == u32::MAX {
            -1
        } else {
            raw as i32
        }
    } else {
        -1
    }
}

fn write_particle_row<W: Write>(w: &mut W, ctx: &RowWriteCtx<'_>, i: usize) -> Result<()> {
    let snapshot = ctx.snapshot;
    let type_id = snapshot.types.get(i).copied().unwrap_or(0) as usize;
    let sp_name = species_name_from_table(ctx.species_names, type_id);
    let pos = snapshot.positions[i];
    let vel = snapshot.velocities.get(i).copied().unwrap_or([0.0; 3]);
    let frc = snapshot.forces.get(i).copied().unwrap_or([0.0; 3]);
    let oid = snapshot.orig_ids.get(i).copied().unwrap_or(i as u32);
    let pz = if snapshot.is_3d { pos[2] } else { 0.0 };
    let vz = if snapshot.is_3d { vel[2] } else { 0.0 };
    let fz = if snapshot.is_3d { frc[2] } else { 0.0 };

    write!(
        w,
        "{sp_name} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {oid}",
        pos[0], pos[1], pz, vel[0], vel[1], vz, frc[0], frc[1], fz
    )?;
    if ctx.cols.has_pe {
        write!(w, " {:.6}", snapshot.potential_energies[i])?;
    }
    if ctx.cols.has_unwrapped {
        let up = snapshot.unwrapped_positions[i];
        let uz = if snapshot.is_3d { up[2] } else { 0.0 };
        write!(w, " {:.6} {:.6} {:.6}", up[0], up[1], uz)?;
    }
    if ctx.cols.has_local_count {
        write!(w, " {:.6}", snapshot.local_counts[i])?;
    }
    if ctx.cols.has_clusters {
        write!(w, " {}", resolve_cluster_id(ctx, i, oid))?;
    }
    if let Some(ord) = ctx.order {
        if ctx.cols.has_psi4 {
            write!(w, " {:.6}", ord.per_particle_psi4[i])?;
        }
        if ctx.cols.has_psi6 {
            write!(w, " {:.6}", ord.per_particle_psi6[i])?;
        }
        if ctx.cols.has_q4 {
            write!(w, " {:.6}", ord.per_particle_q4[i])?;
        }
        if ctx.cols.has_q6 {
            write!(w, " {:.6}", ord.per_particle_q6[i])?;
        }
    }
    writeln!(w)?;
    Ok(())
}

fn open_xyz_file(path: &Path, append: bool) -> Result<File> {
    ensure_parent_dir(path)?;
    if append {
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .with_context(|| format!("failed to open {} for append", path.display()))
    } else {
        File::create(path).with_context(|| format!("failed to create {}", path.display()))
    }
}

fn with_xyz_writer<F>(path: &Path, append: bool, write_fn: F) -> Result<()>
where
    F: FnOnce(&mut BufWriter<&mut dyn Write>) -> Result<()>,
{
    let file = open_xyz_file(path, append)?;
    // One gzip member per call supports append-only streaming for single-frame
    // writes and a single compact gzip stream for multi-frame trajectories.
    let mut gzip = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"))
        .then(|| flate2::write::GzEncoder::new(&file, flate2::Compression::fast()));
    let mut plain = &file;
    let sink: &mut dyn Write = match &mut gzip {
        Some(encoder) => encoder,
        None => &mut plain,
    };
    let mut w = BufWriter::new(sink);
    write_fn(&mut w)?;
    w.flush()?;
    drop(w);
    if let Some(encoder) = gzip {
        encoder.finish()?;
    }
    Ok(())
}

fn write_validated_frame<W: Write>(
    w: &mut W,
    ctx: &RowWriteCtx<'_>,
    lattice: [f32; 3],
) -> Result<()> {
    let n = ctx.snapshot.len();
    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by_key(|&i| ctx.snapshot.orig_ids.get(i).copied().unwrap_or(i as u32));

    writeln!(w, "{n}")?;
    write_frame_header(w, ctx, lattice)?;

    for &i in &indices {
        write_particle_row(w, ctx, i)?;
    }
    Ok(())
}

/// Writes an OVITO-compatible Extended XYZ frame (creating or appending when `append` is true).
///
/// Preserves the leading 5 columns (`species:S:1:pos:R:3:velo:R:3:force:R:3:id:I:1`) and appends
/// optional per-particle columns (`potential_energy`, `unwrapped_pos`, `local_count`, `cluster_id`,
/// and `psi4`/`psi6` in 2D or `q4`/`q6` in 3D) when present.
pub fn write_extended_xyz(
    path: &Path,
    snapshot: &ParticleSnapshot,
    config: &SimulationConfig,
    order: Option<&OrderMetrics>,
    clusters: Option<&ClusterResult>,
    append: bool,
) -> Result<()> {
    let (lattice, cols) = validate_frame(snapshot, config, order, clusters)?;
    let species_names = build_species_name_table(snapshot, config);
    let ctx = RowWriteCtx {
        snapshot,
        config,
        species_names: &species_names,
        cols,
        order,
        clusters,
    };
    with_xyz_writer(path, append, |w| write_validated_frame(w, &ctx, lattice))
}

/// Writes a sequence of snapshots as a multi-frame OVITO-compatible Extended XYZ trajectory.
pub fn write_extended_xyz_trajectory(
    path: &Path,
    snapshots: &[impl std::borrow::Borrow<ParticleSnapshot>],
    config: &SimulationConfig,
) -> Result<()> {
    if snapshots.is_empty() {
        bail!("cannot export an empty trajectory");
    }
    let mut validated = Vec::with_capacity(snapshots.len());
    for (frame_idx, snapshot) in snapshots.iter().enumerate() {
        let meta = validate_frame(snapshot.borrow(), config, None, None)
            .map_err(|err| anyhow::anyhow!("frame {frame_idx}: {err}"))?;
        validated.push(meta);
    }
    with_xyz_writer(path, false, |w| {
        for (snapshot, (lattice, cols)) in snapshots.iter().zip(validated) {
            let snapshot = snapshot.borrow();
            let species_names = build_species_name_table(snapshot, config);
            let ctx = RowWriteCtx {
                snapshot,
                config,
                species_names: &species_names,
                cols,
                order: None,
                clusters: None,
            };
            write_validated_frame(w, &ctx, lattice)?;
        }
        Ok(())
    })
}
