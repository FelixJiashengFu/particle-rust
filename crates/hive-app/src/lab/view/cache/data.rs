use super::super::plots::{spot, MapProjection, PlotTheme};
use super::super::Paint;
use crate::ui::themes::pal;
use egui::{vec2, Color32, Pos2, Rect};
use hive_analytics::{
    local::LocalMap,
    scattering::{ReciprocalPlane, ReciprocalPoint},
};

pub(in crate::lab::view) struct MapGeometryCache {
    pub ratio: f32,
    pub norm_pos: Vec<[f32; 2]>,
    pub bonds: Vec<(usize, usize)>,
    pub draw_order: Vec<usize>,
}

impl MapGeometryCache {
    pub fn closest(&self, rect: Rect, hover: Option<Pos2>) -> Option<usize> {
        let mut closest = None;
        if let Some(pos) = hover {
            let mut best_d2 = 12.0_f32 * 12.0_f32;
            let left = rect.left();
            let bottom = rect.bottom();
            let w = rect.width();
            let h = rect.height();
            for (i, &[nx, ny]) in self.norm_pos.iter().enumerate() {
                let dx = left + nx * w - pos.x;
                let dy = bottom - ny * h - pos.y;
                let d2 = dx * dx + dy * dy;
                if d2 < best_d2 {
                    best_d2 = d2;
                    closest = Some(i);
                }
            }
        }
        closest
    }
}

pub(in crate::lab::view) struct MapPaintCache {
    pub max: f64,
    pub site_colors: Vec<Color32>,
    pub mismatch_flags: Vec<bool>,
}

pub(in crate::lab::view) struct CachedSpot {
    pub index: [i32; 2],
    pub has_halo: bool,
    pub halo_extra: f32,
    pub spot_extra: f32,
    pub halo_color: Color32,
    pub spot_color: Color32,
}

pub(in crate::lab::view) struct DiffractionDataCache {
    pub order: i32,
    pub top_peaks: [ReciprocalPoint; 3],
    pub top_peaks_len: usize,
    pub spots: Vec<CachedSpot>,
    grid_lookup: Vec<Option<usize>>,
}

impl DiffractionDataCache {
    pub fn top_peaks(&self) -> &[ReciprocalPoint] {
        &self.top_peaks[..self.top_peaks_len]
    }

    pub fn hit_test(
        &self,
        section: &ReciprocalPlane,
        rect: Rect,
        mouse: Pos2,
    ) -> Option<(Pos2, i32, i32, f64)> {
        if self.order <= 0 {
            return None;
        }
        let mid = rect.center();
        let scale = rect.size() / (2.0 * self.order as f32);
        if scale.x <= 0.0 || scale.y <= 0.0 {
            return None;
        }
        let fh = (mouse.x - mid.x) / scale.x;
        let fk = -(mouse.y - mid.y) / scale.y;
        let dh = (10.0 / scale.x).ceil() as i32;
        let dk = (10.0 / scale.y).ceil() as i32;
        let h_min = (fh.floor() as i32).saturating_sub(dh).max(-self.order);
        let h_max = (fh.ceil() as i32).saturating_add(dh).min(self.order);
        let k_min = (fk.floor() as i32).saturating_sub(dk).max(-self.order);
        let k_max = (fk.ceil() as i32).saturating_add(dk).min(self.order);
        if h_min > h_max || k_min > k_max {
            return None;
        }
        let stride = (2 * self.order + 1) as usize;
        let mut nearest = 10.0_f32;
        let mut info = None;
        for sh in h_min..=h_max {
            for sk in k_min..=k_max {
                if sh == 0 && sk == 0 {
                    continue;
                }
                let (ch, ck) = if sh > 0 || (sh == 0 && sk > 0) {
                    (sh, sk)
                } else {
                    (-sh, -sk)
                };
                let idx = (ch as usize) * stride + (ck + self.order) as usize;
                let Some(pt_idx) = self.grid_lookup.get(idx).copied().flatten() else {
                    continue;
                };
                let xy = mid + vec2(sh as f32, -sk as f32) * scale;
                let dist = xy.distance(mouse);
                if dist < nearest {
                    nearest = dist;
                    info = Some((xy, sh, sk, section.points[pt_idx].intensity));
                }
            }
        }
        info
    }
}

pub(in crate::lab::view) fn top_three_peaks(
    points: &[ReciprocalPoint],
) -> ([ReciprocalPoint; 3], usize) {
    let dummy = ReciprocalPoint {
        index: [0, 0],
        intensity: f64::NEG_INFINITY,
    };
    let mut top = [dummy; 3];
    let mut len = 0usize;
    for &pt in points {
        let mut insert_at = len;
        for (i, existing) in top.iter().enumerate().take(len) {
            if pt.intensity.total_cmp(&existing.intensity).is_gt() {
                insert_at = i;
                break;
            }
        }
        if insert_at < 3 {
            let new_len = (len + 1).min(3);
            for j in (insert_at + 1..new_len).rev() {
                top[j] = top[j - 1];
            }
            top[insert_at] = pt;
            len = new_len;
        }
    }
    (top, len)
}

pub(super) fn build_map_geometry(map: &LocalMap, axes: [usize; 2]) -> MapGeometryCache {
    let [a, b] = axes;
    let lengths = map.lengths;
    let projection = MapProjection::new(map, axes);
    let ratio = projection.ratio;

    let mut norm_pos = Vec::with_capacity(map.sites.len());
    let mut bonds = Vec::new();
    for (i, site) in map.sites.iter().enumerate() {
        norm_pos.push(projection.normalize(site.position));

        if let Some(list) = &site.neighbors {
            for &j in list {
                let other = &map.sites[j];
                if j < i && other.neighbors.is_some() {
                    continue;
                }
                if map.periodic
                    && [a, b].iter().any(|&ax| {
                        (site.position[ax] - other.position[ax]).abs() > lengths[ax] * 0.5
                    })
                {
                    continue;
                }
                bonds.push((i, j));
            }
        }
    }

    let mut draw_order: Vec<usize> = (0..map.sites.len()).collect();
    if map.is_3d {
        let z = 3 - a - b;
        draw_order.sort_unstable_by(|&i, &j| {
            map.sites[i].position[z].total_cmp(&map.sites[j].position[z])
        });
    }

    MapGeometryCache {
        ratio,
        norm_pos,
        bonds,
        draw_order,
    }
}

pub(super) fn build_map_paint(map: &LocalMap, colors: &[Color32], mode: Paint) -> MapPaintCache {
    let theme = PlotTheme::from_palette(&pal());
    let max = map
        .sites
        .iter()
        .filter_map(|s| spot(mode, s, map.probe.target))
        .fold(0.0_f64, f64::max);
    let denom = max.max(1e-15);

    let mut site_colors = Vec::with_capacity(map.sites.len());
    let mut mismatch_flags = Vec::with_capacity(map.sites.len());
    for site in &map.sites {
        let color = match mode {
            Paint::Species => colors
                .get(site.kind as usize)
                .copied()
                .unwrap_or(theme.primary),
            _ => spot(mode, site, map.probe.target)
                .map_or(theme.grid, |v| theme.heat((v / denom) as f32)),
        };
        site_colors.push(color);
        let mismatch = mode == Paint::Species
            && site
                .neighbors
                .as_ref()
                .is_some_and(|q| map.probe.target.is_some_and(|n| q.len() != n as usize));
        mismatch_flags.push(mismatch);
    }

    MapPaintCache {
        max,
        site_colors,
        mismatch_flags,
    }
}

pub(super) fn build_diffraction_data(section: &ReciprocalPlane) -> DiffractionDataCache {
    let theme = PlotTheme::from_palette(&pal());
    let (top_peaks, top_peaks_len) = top_three_peaks(&section.points);
    let max_log = section
        .points
        .iter()
        .map(|x| x.intensity)
        .fold(0.0_f64, f64::max)
        .ln_1p()
        .max(1e-12);

    let order = section.order.max(0);
    let stride = (2 * order + 1) as usize;
    let mut grid_lookup = vec![None; (order as usize + 1) * stride];
    let mut spots = Vec::with_capacity(section.points.len());

    for (i, point) in section.points.iter().enumerate() {
        let [h, k] = point.index;
        let (ch, ck) = if h > 0 || (h == 0 && k > 0) {
            (h, k)
        } else {
            (-h, -k)
        };
        if (0..=order).contains(&ch) && (-order..=order).contains(&ck) {
            grid_lookup[(ch as usize) * stride + (ck + order) as usize] = Some(i);
        }
        let v = (point.intensity.ln_1p() / max_log) as f32;
        let has_halo = v > 0.3;
        let halo_color = if has_halo {
            theme.primary.gamma_multiply(0.12 * v)
        } else {
            Color32::TRANSPARENT
        };
        let spot_color = theme
            .peak_low
            .lerp_to_gamma(theme.primary, (v * 1.8).min(1.0))
            .lerp_to_gamma(theme.peak_high, (v * 2.0 - 1.0).max(0.0));
        spots.push(CachedSpot {
            index: point.index,
            has_halo,
            halo_extra: 7.0 * v,
            spot_extra: 2.5 * v,
            halo_color,
            spot_color,
        });
    }

    DiffractionDataCache {
        order,
        top_peaks,
        top_peaks_len,
        spots,
        grid_lookup,
    }
}
