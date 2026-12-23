//! Shared axis-aligned orthorhombic `Lattice` validation for Extended XYZ readers.

use anyhow::{bail, Context, Result};

/// Maximum allowed off-diagonal `Lattice` entry magnitude relative to the largest
/// diagonal length. Tolerates tiny floating-point serialization noise while rejecting
/// tilted, sheared, hexagonal, or rotated cells.
pub(crate) const ORTHORHOMBIC_OFF_DIAGONAL_REL_TOL: f64 = 1e-6;

const ORTHORHOMBIC_HINT: &str =
    "HIVE requires an axis-aligned orthorhombic cell; orthogonalize the cell before import";

/// Parses and validates an Extended XYZ `Lattice` 3x3 matrix string as an axis-aligned
/// orthorhombic cell, returning `[lx, ly, lz]` in `f64`.
///
/// Validation rules:
/// - Exactly 9 finite `f64` values must be present.
/// - All 6 off-diagonal entries must be within [`ORTHORHOMBIC_OFF_DIAGONAL_REL_TOL`]
///   relative to the largest diagonal magnitude.
/// - Diagonal entries must be non-negative on all axes, and strictly positive on active
///   axes (`x`, `y`, and `z` when `require_positive_z` is true).
pub(crate) fn parse_orthorhombic_lattice(
    raw: &str,
    require_positive_z: bool,
    frame_no: usize,
    line_no: usize,
) -> Result<[f64; 3]> {
    let nums: Vec<f64> = raw
        .split_whitespace()
        .map(str::parse::<f64>)
        .collect::<std::result::Result<Vec<_>, _>>()
        .with_context(|| {
            format!("frame {frame_no}, line {line_no}: invalid Lattice values `{}` ({ORTHORHOMBIC_HINT})", super::shown(raw))
        })?;

    if nums.len() != 9 {
        bail!(
            "frame {frame_no}, line {line_no}: Lattice must contain 9 finite numbers, got {} ({ORTHORHOMBIC_HINT})",
            nums.len()
        );
    }

    if nums.iter().any(|x| !x.is_finite()) {
        bail!(
            "frame {frame_no}, line {line_no}: Lattice must contain 9 finite numbers (found non-finite entry; {ORTHORHOMBIC_HINT})"
        );
    }

    let diag = [nums[0], nums[4], nums[8]];
    let scale = diag[0].abs().max(diag[1].abs()).max(diag[2].abs());
    let tol = scale * ORTHORHOMBIC_OFF_DIAGONAL_REL_TOL;
    let max_off_diag = [nums[1], nums[2], nums[3], nums[5], nums[6], nums[7]]
        .into_iter()
        .map(f64::abs)
        .fold(0.0_f64, f64::max);

    if max_off_diag > tol {
        bail!(
            "frame {frame_no}, line {line_no}: unsupported non-orthogonal Lattice matrix (max |off-diagonal| = {max_off_diag:.3e} exceeds tolerance {tol:.3e}); {ORTHORHOMBIC_HINT}"
        );
    }

    const AXES: [&str; 3] = ["x", "y", "z"];
    for (axis, &len) in AXES.iter().zip(&diag) {
        if len < 0.0 {
            bail!(
                "frame {frame_no}, line {line_no}: negative diagonal Lattice length along {axis}-axis ({len}); {ORTHORHOMBIC_HINT}"
            );
        }
    }

    let active_axes = if require_positive_z { 3 } else { 2 };
    for (&axis, &len) in AXES[..active_axes].iter().zip(&diag[..active_axes]) {
        if len <= 0.0 {
            bail!(
                "frame {frame_no}, line {line_no}: degenerate zero-length Lattice along {axis}-axis; {ORTHORHOMBIC_HINT}"
            );
        }
    }

    Ok(diag)
}

/// Validates that a 3D frame's z-axis `Lattice` length is strictly positive when 3D
/// dimensionality is inferred from particle coordinates after header parsing.
pub(crate) fn ensure_positive_z_lattice_length(
    lz: f32,
    frame_no: usize,
    line_no: usize,
) -> Result<()> {
    if !lz.is_finite() || lz <= 0.0 {
        bail!(
            "frame {frame_no}, line {line_no}: degenerate zero-length Lattice along z-axis for 3D frame; {ORTHORHOMBIC_HINT}"
        );
    }
    Ok(())
}
