//! Client-side 3D molecular geometry, Boltzmann population, Kabsch RMSD, and
//! 2048-D embedding statistics. All coordinates remain in angstroms.

use glam::{DMat3, DVec3, Vec3};

/// Molar gas constant times 298.15 K in kcal/mol (`R * 298.15`).
const RT_298_15_KCAL_MOL: f64 = 0.001_987_204_258_640_83 * 298.15;

/// Threshold for counting near-zero embedding dimensions.
pub(crate) const EMBEDDING_ZERO_EPS: f32 = 1e-3;

/// Euclidean distance between two atoms in angstroms.
pub(crate) fn bond_distance(a: Vec3, b: Vec3) -> f32 {
    (a - b).length()
}

/// Planar bond angle `∠ABC` in degrees (`[0, 180]`), returning `None` for degenerate vertices.
pub(crate) fn bond_angle_deg(a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
    let ba = a - b;
    let bc = c - b;
    let la = ba.length();
    let lc = bc.length();
    if la < 1e-6 || lc < 1e-6 {
        return None;
    }
    let cos = (ba.dot(bc) / (la * lc)).clamp(-1.0, 1.0);
    Some(cos.acos().to_degrees())
}

/// Signed IUPAC dihedral (torsion) angle `A–B–C–D` in degrees (`(-180, 180]`).
pub(crate) fn dihedral_angle_deg(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> Option<f32> {
    let b1 = b - a;
    let b2 = c - b;
    let b3 = d - c;
    let b2_len = b2.length();
    if b2_len < 1e-6 {
        return None;
    }
    let n1 = b1.cross(b2);
    let n2 = b2.cross(b3);
    if n1.length_squared() < 1e-12 || n2.length_squared() < 1e-12 {
        return None;
    }
    let b2_u = b2 / b2_len;
    let m1 = n1.cross(b2_u);
    let x = n1.dot(n2);
    let y = m1.dot(n2);
    Some((-y).atan2(x).to_degrees())
}

/// Boltzmann population percentages at 298.15 K from relative energies in kcal/mol.
pub(crate) fn boltzmann_weights_pct(relative_energies_kcal: &[f64]) -> Vec<f64> {
    if relative_energies_kcal.is_empty() {
        return Vec::new();
    }
    let min_e = relative_energies_kcal
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let raw: Vec<f64> = relative_energies_kcal
        .iter()
        .map(|&e| (-(e - min_e) / RT_298_15_KCAL_MOL).exp())
        .collect();
    let sum: f64 = raw.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        let uniform = 100.0 / relative_energies_kcal.len() as f64;
        return vec![uniform; relative_energies_kcal.len()];
    }
    raw.into_iter().map(|w| 100.0 * w / sum).collect()
}

/// Optimal Kabsch-aligned copy of `mobile` onto `reference`, plus RMSD in angstroms.
pub(crate) fn kabsch_align(mobile: &[Vec3], reference: &[Vec3]) -> (Vec<Vec3>, f64) {
    let n = mobile.len();
    if n == 0 || n != reference.len() {
        return (mobile.to_vec(), 0.0);
    }
    let inv_n = 1.0 / n as f64;
    let cm = mobile
        .iter()
        .fold(DVec3::ZERO, |acc, &p| acc + p.as_dvec3())
        * inv_n;
    let cr = reference
        .iter()
        .fold(DVec3::ZERO, |acc, &q| acc + q.as_dvec3())
        * inv_n;

    let mut h = [[0.0_f64; 3]; 3];
    for (&pm, &qr) in mobile.iter().zip(reference) {
        let p = pm.as_dvec3() - cm;
        let q = qr.as_dvec3() - cr;
        let pa = [p.x, p.y, p.z];
        let qa = [q.x, q.y, q.z];
        for r in 0..3 {
            for c in 0..3 {
                h[r][c] += pa[r] * qa[c];
            }
        }
    }

    let rot = kabsch_rotation(h);
    let mut sq_sum = 0.0_f64;
    let mut aligned = Vec::with_capacity(n);
    for (&pm, &qr) in mobile.iter().zip(reference) {
        let p = pm.as_dvec3() - cm;
        let q = qr.as_dvec3() - cr;
        let rp = rot * p;
        sq_sum += (rp - q).length_squared();
        aligned.push((rp + cr).as_vec3());
    }
    (aligned, (sq_sum * inv_n).sqrt())
}

/// Kabsch-aligned RMSD in angstroms between two matched conformer coordinate arrays.
pub(crate) fn kabsch_rmsd(mobile: &[Vec3], reference: &[Vec3]) -> f64 {
    kabsch_align(mobile, reference).1
}

/// Computes the proper rotation matrix `R` maximizing `tr(R * H)` where `H = P^T * Q`.
fn kabsch_rotation(h: [[f64; 3]; 3]) -> DMat3 {
    let mut hth = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            hth[a][b] = h[0][a] * h[0][b] + h[1][a] * h[1][b] + h[2][a] * h[2][b];
        }
    }
    let (eigvals, v_cols) = jacobi_sym3(hth);
    let s0 = eigvals[0].max(0.0).sqrt();
    if s0 <= 1e-12 {
        return DMat3::IDENTITY;
    }
    let h_mat = DMat3::from_cols_array_2d(&[
        [h[0][0], h[1][0], h[2][0]],
        [h[0][1], h[1][1], h[2][1]],
        [h[0][2], h[1][2], h[2][2]],
    ]);
    let s1 = eigvals[1].max(0.0).sqrt();
    let s2 = eigvals[2].max(0.0).sqrt();

    let u0 = (h_mat * v_cols[0]).normalize();
    let u1 = if s1 > 1e-12 {
        let raw = h_mat * v_cols[1] / s1;
        let ortho = raw - u0 * u0.dot(raw);
        if ortho.length_squared() > 1e-18 {
            ortho.normalize()
        } else {
            arbitrary_orthogonal(u0)
        }
    } else {
        arbitrary_orthogonal(u0)
    };

    let (u_mat, v_mat, sign) = if s2 > 1e-12 {
        let raw = h_mat * v_cols[2] / s2;
        let ortho = raw - u0 * u0.dot(raw) - u1 * u1.dot(raw);
        let u2 = if ortho.length_squared() > 1e-18 {
            ortho.normalize()
        } else {
            u0.cross(u1).normalize()
        };
        let u = DMat3::from_cols(u0, u1, u2);
        let v = DMat3::from_cols(v_cols[0], v_cols[1], v_cols[2]);
        let d = if (v * u.transpose()).determinant() < 0.0 {
            -1.0
        } else {
            1.0
        };
        (u, v, d)
    } else {
        let u2 = u0.cross(u1).normalize();
        let v2 = v_cols[0].cross(v_cols[1]).normalize();
        let u = DMat3::from_cols(u0, u1, u2);
        let v = DMat3::from_cols(v_cols[0], v_cols[1], v2);
        (u, v, 1.0)
    };

    let diag = DMat3::from_diagonal(DVec3::new(1.0, 1.0, sign));
    v_mat * diag * u_mat.transpose()
}

fn arbitrary_orthogonal(u: DVec3) -> DVec3 {
    let axis = if u.x.abs() < 0.8 { DVec3::X } else { DVec3::Y };
    u.cross(axis).normalize()
}

/// Cyclic Jacobi eigendecomposition of a 3×3 symmetric matrix, sorted descending.
fn jacobi_sym3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [DVec3; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = a[0][1].abs();
        for &(i, j) in &[(0, 2), (1, 2)] {
            if a[i][j].abs() > max_off {
                max_off = a[i][j].abs();
                p = i;
                q = j;
            }
        }
        if max_off < 1e-15 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
        }
        for row in &mut v {
            let vp = row[p];
            let vq = row[q];
            row[p] = c * vp - s * vq;
            row[q] = s * vp + c * vq;
        }
    }

    let mut pairs = [
        (a[0][0], DVec3::new(v[0][0], v[1][0], v[2][0])),
        (a[1][1], DVec3::new(v[0][1], v[1][1], v[2][1])),
        (a[2][2], DVec3::new(v[0][2], v[1][2], v[2][2])),
    ];
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
    (
        [pairs[0].0, pairs[1].0, pairs[2].0],
        [pairs[0].1, pairs[1].1, pairs[2].1],
    )
}

#[derive(Debug, Clone)]
pub(crate) struct HistogramBin {
    pub center: f64,
    pub width: f64,
    pub count: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct EmbeddingStats {
    pub dim: usize,
    pub l2_norm: f64,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub std_dev: f64,
    pub near_zero_count: usize,
    pub near_zero_pct: f64,
    pub bins: Vec<HistogramBin>,
}

impl EmbeddingStats {
    pub(crate) fn compute(values: &[f32], bin_count: usize) -> Self {
        let dim = values.len();
        if dim == 0 {
            return Self {
                dim: 0,
                l2_norm: 0.0,
                min: 0.0,
                max: 0.0,
                mean: 0.0,
                std_dev: 0.0,
                near_zero_count: 0,
                near_zero_pct: 0.0,
                bins: Vec::new(),
            };
        }
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        let mut sum = 0.0_f64;
        let mut sq_sum = 0.0_f64;
        let mut near_zero_count = 0usize;
        for &v in values {
            let vf = f64::from(v);
            min = min.min(vf);
            max = max.max(vf);
            sum += vf;
            sq_sum += vf * vf;
            if v.abs() < EMBEDDING_ZERO_EPS {
                near_zero_count += 1;
            }
        }
        let n = dim as f64;
        let mean = sum / n;
        let variance = (sq_sum / n - mean * mean).max(0.0);
        let std_dev = variance.sqrt();
        let l2_norm = sq_sum.sqrt();
        let near_zero_pct = 100.0 * near_zero_count as f64 / n;

        let nb = bin_count.max(1);
        let span = max - min;
        let bins = if span <= 1e-12 {
            vec![HistogramBin {
                center: min,
                width: 0.1,
                count: dim,
            }]
        } else {
            let width = span / nb as f64;
            let mut counts = vec![0usize; nb];
            for &v in values {
                let idx = (((f64::from(v) - min) / span) * nb as f64).floor() as usize;
                counts[idx.min(nb - 1)] += 1;
            }
            counts
                .into_iter()
                .enumerate()
                .map(|(i, count)| HistogramBin {
                    center: min + (i as f64 + 0.5) * width,
                    width: width * 0.88,
                    count,
                })
                .collect()
        };

        Self {
            dim,
            l2_norm,
            min,
            max,
            mean,
            std_dev,
            near_zero_count,
            near_zero_pct,
            bins,
        }
    }
}

/// Pairwise cosine similarity in `[-1, 1]`, or `None` if lengths mismatch or either norm is zero.
pub(crate) fn cosine_similarity(a: &[f32], b: &[f32]) -> Option<f64> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-15 {
        return None;
    }
    Some((dot / denom).clamp(-1.0, 1.0))
}

/// Pairwise Euclidean distance between two equal-length embeddings.
pub(crate) fn euclidean_distance(a: &[f32], b: &[f32]) -> Option<f64> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let sq: f64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum();
    Some(sq.sqrt())
}
