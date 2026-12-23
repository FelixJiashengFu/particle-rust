use serde::{Deserialize, Serialize};

use super::schema::{ForceKind, SimulationConfig};

/// Maximum spatial-hash cell count supported by the multi-level GPU prefix sum.
pub const MAX_GRID_CELLS: u32 = 262_144;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BoxSize {
    pub width: f32,
    pub height: f32,
    pub depth: f32,
}

impl Default for BoxSize {
    fn default() -> Self {
        Self {
            width: 1000.0,
            height: 1000.0,
            depth: 1000.0,
        }
    }
}

impl From<[f32; 3]> for BoxSize {
    fn from([width, height, depth]: [f32; 3]) -> Self {
        Self {
            width,
            height,
            depth,
        }
    }
}

impl BoxSize {
    pub fn as_array(&self, is_3d: bool) -> [f32; 3] {
        [
            self.width.max(1e-3),
            self.height.max(1e-3),
            if is_3d { self.depth.max(1e-3) } else { 0.0 },
        ]
    }

    pub fn volume(&self, is_3d: bool) -> f32 {
        if is_3d {
            self.width.max(1e-3) * self.height.max(1e-3) * self.depth.max(1e-3)
        } else {
            self.width.max(1e-3) * self.height.max(1e-3)
        }
    }

    /// Double-precision volume (area in 2D) of the active edges.
    pub fn volume_f64(&self, is_3d: bool) -> f64 {
        let area = f64::from(self.width) * f64::from(self.height);
        if is_3d {
            area * f64::from(self.depth)
        } else {
            area
        }
    }

    pub fn shortest_edge(&self, is_3d: bool) -> f32 {
        let shortest = self.width.min(self.height);
        if is_3d {
            shortest.min(self.depth)
        } else {
            shortest
        }
    }

    /// Scales every active edge; a 2D box keeps its unused depth.
    #[must_use]
    pub fn scaled(&self, factor: f32, is_3d: bool) -> Self {
        Self {
            width: self.width * factor,
            height: self.height * factor,
            depth: if is_3d {
                self.depth * factor
            } else {
                self.depth
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum BoundaryMode {
    #[serde(alias = "periodic", alias = "Periodic", alias = "pbc")]
    Periodic,
    #[default]
    #[serde(
        alias = "soft_wall",
        alias = "softWall",
        alias = "SoftWall",
        alias = "softwall"
    )]
    SoftWall,
    #[serde(alias = "reflect", alias = "Reflect", alias = "reflective")]
    Reflect,
}

impl BoundaryMode {
    pub fn to_u32(self) -> u32 {
        match self {
            Self::Periodic => 0,
            Self::SoftWall => 1,
            Self::Reflect => 2,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Periodic => "Periodic (PBC)",
            Self::SoftWall => "Soft Wall",
            Self::Reflect => "Reflect",
        }
    }
}

impl SimulationConfig {
    /// Computes effective spatial-hash `(cell_size, [nx, ny, nz])` with uniform per-axis cell
    /// widths `cell_size = [bx / nx, by / ny, bz / nz]`. Cell counts use `floor()`, so every axis
    /// with `L_k >= min_grid_size` has `cell_size[k] >= min_grid_size` and no narrow last cell:
    /// with periodic wrap, the `-1..=1` neighbour search then never misses a pair. Scales
    /// `min_grid_size` up if needed so that `nx * ny * nz <= MAX_GRID_CELLS` (262,144).
    pub fn effective_grid(&self) -> ([f32; 3], [u32; 3]) {
        let is_3d = self.simulation.three_dimensions;
        let valid_inputs = self.simulation.min_grid_size.is_finite()
            && self.simulation.min_grid_size > 0.0
            && self.simulation.size.width.is_finite()
            && self.simulation.size.width > 0.0
            && self.simulation.size.height.is_finite()
            && self.simulation.size.height > 0.0
            && (!is_3d
                || (self.simulation.size.depth.is_finite() && self.simulation.size.depth > 0.0));
        if !valid_inputs {
            let fallback_g = if self.simulation.min_grid_size.is_finite()
                && self.simulation.min_grid_size > 0.0
            {
                self.simulation.min_grid_size.max(1e-3)
            } else {
                1.0
            };
            return ([fallback_g; 3], [1, 1, 1]);
        }

        let bx = self.simulation.size.width.max(1e-3);
        let by = self.simulation.size.height.max(1e-3);
        let bz = if is_3d {
            self.simulation.size.depth.max(1e-3)
        } else {
            1.0
        };
        let mut g = self.simulation.min_grid_size.max(1e-3);

        let compute_cells = |cell_size: f32| -> [u32; 3] {
            let nx = (bx / cell_size).floor().max(1.0) as u32;
            let ny = (by / cell_size).floor().max(1.0) as u32;
            let nz = if is_3d {
                (bz / cell_size).floor().max(1.0) as u32
            } else {
                1
            };
            [nx, ny, nz]
        };

        let total = |c: [u32; 3]| -> u128 { c[0] as u128 * c[1] as u128 * c[2] as u128 };
        let max_cells = MAX_GRID_CELLS as u128;

        let scale_for_raw = |cell_size: f32| -> f64 {
            let raw_nx = (bx as f64 / cell_size as f64).floor().max(1.0);
            let raw_ny = (by as f64 / cell_size as f64).floor().max(1.0);
            let raw_nz = if is_3d {
                (bz as f64 / cell_size as f64).floor().max(1.0)
            } else {
                1.0
            };
            let ratio = (raw_nx * raw_ny * raw_nz) / MAX_GRID_CELLS as f64;
            let active_dims =
                (raw_nx > 1.0) as u32 + (raw_ny > 1.0) as u32 + (is_3d && raw_nz > 1.0) as u32;
            match active_dims {
                3 => ratio.cbrt(),
                2 => ratio.sqrt(),
                _ => ratio,
            }
        };

        let mut cells = compute_cells(g);
        if total(cells) > max_cells {
            let scale = scale_for_raw(g);
            let next_g = (g as f64 * scale * 1.002) as f32;
            if next_g.is_finite() && next_g > g {
                g = next_g;
            } else if !next_g.is_finite() {
                g = f32::MAX;
            }
            cells = compute_cells(g);
            while total(cells) > max_cells {
                let step_scale = scale_for_raw(g).max(1.02);
                let candidate = (g as f64 * step_scale) as f32;
                if !candidate.is_finite() || candidate <= g {
                    g = f32::MAX;
                    cells = compute_cells(g);
                    if total(cells) > max_cells {
                        cells = [1, 1, 1];
                    }
                    break;
                }
                g = candidate;
                cells = compute_cells(g);
            }
        }
        let cell_size = [
            bx / cells[0] as f32,
            by / cells[1] as f32,
            bz / cells[2] as f32,
        ];
        (cell_size, cells)
    }

    /// The narrowest active-axis cell width (the scalar the GPU uniforms carry).
    pub fn effective_grid_size(&self) -> f32 {
        let (cell_size, _) = self.effective_grid();
        if self.simulation.three_dimensions {
            cell_size[0].min(cell_size[1]).min(cell_size[2])
        } else {
            cell_size[0].min(cell_size[1])
        }
    }

    /// Linear spatial-hash cell index of `pos`, binned exactly as the CPU and GPU engines do.
    pub fn cell_index_for_pos(&self, pos: [f32; 3]) -> usize {
        let is_3d = self.simulation.three_dimensions;
        let is_pbc = self.simulation.boundary == crate::BoundaryMode::Periodic;
        let box_arr = self.simulation.size.as_array(is_3d);
        let box_size = [box_arr[0], box_arr[1], if is_3d { box_arr[2] } else { 1.0 }];
        let (cell_size, cells) = self.effective_grid();
        crate::cpu_sim::pos_to_cell_id(
            [pos[0], pos[1], pos[2], 0.0],
            box_size,
            cell_size,
            cells,
            is_3d,
            is_pbc,
        )
    }

    pub fn effective_grid_cells(&self) -> [u32; 3] {
        self.effective_grid().1
    }

    /// Row-major pair table index: `a * species_count + b`.
    pub fn pair_index(&self, a: usize, b: usize) -> usize {
        a * self.particles.len() + b
    }

    pub fn requires_local_count(&self) -> bool {
        self.pairwise
            .iter()
            .any(|p| p.kind == ForceKind::TersoffSimple)
    }

    pub fn has_stillinger_weber(&self) -> bool {
        self.three_body
            .iter()
            .any(|t| t.kind == ForceKind::StillingerWeber)
    }

    pub fn min_image_delta(&self, pos_a: [f32; 3], pos_b: [f32; 3]) -> [f32; 3] {
        let mut dx = pos_a[0] - pos_b[0];
        let mut dy = pos_a[1] - pos_b[1];
        let mut dz = if self.simulation.three_dimensions {
            pos_a[2] - pos_b[2]
        } else {
            0.0
        };
        if self.simulation.boundary == BoundaryMode::Periodic {
            let w = self.simulation.size.width.max(1e-3);
            let h = self.simulation.size.height.max(1e-3);
            dx -= (dx / w).round() * w;
            dy -= (dy / h).round() * h;
            if self.simulation.three_dimensions {
                let d = self.simulation.size.depth.max(1e-3);
                dz -= (dz / d).round() * d;
            }
        }
        [dx, dy, dz]
    }

    pub fn wrap_position(&self, mut pos: [f32; 3]) -> [f32; 3] {
        let w = self.simulation.size.width.max(1e-3);
        let h = self.simulation.size.height.max(1e-3);
        pos[0] = pos[0].rem_euclid(w);
        pos[1] = pos[1].rem_euclid(h);
        if self.simulation.three_dimensions {
            let d = self.simulation.size.depth.max(1e-3);
            pos[2] = pos[2].rem_euclid(d);
        } else {
            pos[2] = 0.0;
        }
        pos
    }
}
