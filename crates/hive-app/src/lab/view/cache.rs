//! Layered view cache and HiDPI software rasterization for Materials Laboratory plots.
use super::plots::{aspect, spot, MapProjection, PlotTheme};
use super::{Observation, Paint};
use crate::ui::themes::pal;
use egui::{vec2, Color32, ColorImage, Context, Pos2, Rect, TextureHandle, TextureOptions};
use hive_analytics::{
    local::LocalMap,
    scattering::{ReciprocalPlane, ReciprocalPoint},
};

const CORNER_RADIUS_PT: f32 = 10.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ObsKey {
    version: u64,
    obs_ptr: usize,
    show_example: bool,
    case: usize,
}

impl ObsKey {
    pub fn new(version: u64, obs: &Observation, show_example: bool, case: usize) -> Self {
        Self {
            version,
            obs_ptr: obs as *const Observation as usize,
            show_example,
            case,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MapGeometryKey {
    obs: ObsKey,
    axes: [usize; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MapPaintKey {
    obs: ObsKey,
    mode: Paint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MapTextureKey {
    obs: ObsKey,
    axes: [usize; 2],
    mode: Paint,
    pixel_size: [usize; 2],
    ppp_bits: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DiffractionTextureKey {
    obs: ObsKey,
    pixel_size: [usize; 2],
    ppp_bits: u32,
}

pub(super) struct MapGeometryCache {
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

pub(super) struct MapPaintCache {
    pub max: f64,
    pub has_data: bool,
    pub site_colors: Vec<Color32>,
    pub mismatch_flags: Vec<bool>,
}

pub(super) struct CachedSpot {
    pub index: [i32; 2],
    pub has_halo: bool,
    pub halo_extra: f32,
    pub spot_extra: f32,
    pub halo_color: Color32,
    pub spot_color: Color32,
}

pub(super) struct DiffractionDataCache {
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

#[derive(Default)]
pub(super) struct ViewCache {
    theme: Option<PlotTheme>,
    map_geom_key: Option<MapGeometryKey>,
    map_geom: Option<MapGeometryCache>,

    map_paint_key: Option<MapPaintKey>,
    map_paint: Option<MapPaintCache>,

    map_tex_key: Option<MapTextureKey>,
    map_tex: Option<TextureHandle>,

    diff_data_key: Option<ObsKey>,
    diff_data: Option<DiffractionDataCache>,

    diff_tex_key: Option<DiffractionTextureKey>,
    diff_tex: Option<TextureHandle>,

    #[cfg(test)]
    pub(super) stats: CacheStats,
}

#[cfg(test)]
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CacheStats {
    pub map_geometry_rebuilds: u64,
    pub map_paint_rebuilds: u64,
    pub map_texture_rebuilds: u64,
    pub diffraction_data_rebuilds: u64,
    pub diffraction_texture_rebuilds: u64,
}

pub(super) fn top_three_peaks(points: &[ReciprocalPoint]) -> ([ReciprocalPoint; 3], usize) {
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

fn build_map_geometry(map: &LocalMap, axes: [usize; 2]) -> MapGeometryCache {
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

fn build_map_paint(map: &LocalMap, colors: &[Color32], mode: Paint) -> MapPaintCache {
    let theme = PlotTheme::from_palette(&pal());
    let target = map.probe.target;
    let vals = map.sites.iter().filter_map(|s| spot(mode, s, target));
    let (max, has_data) = vals.fold((0.0_f64, mode == Paint::Species), |(m, _), v| {
        (m.max(v), true)
    });
    let denom = max.max(1e-15);
    let mut site_colors = Vec::with_capacity(map.sites.len());
    let mut mismatch_flags = Vec::with_capacity(map.sites.len());
    for site in &map.sites {
        site_colors.push(if mode == Paint::Species {
            colors
                .get(site.kind as usize)
                .copied()
                .unwrap_or(theme.primary)
        } else {
            spot(mode, site, target).map_or(theme.grid, |v| theme.heat((v / denom) as f32))
        });
        mismatch_flags.push(
            mode == Paint::Species
                && site
                    .neighbors
                    .as_ref()
                    .is_some_and(|q| target.is_some_and(|n| q.len() != n as usize)),
        );
    }
    MapPaintCache {
        max,
        has_data,
        site_colors,
        mismatch_flags,
    }
}

fn build_diffraction_data(section: &ReciprocalPlane) -> DiffractionDataCache {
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

fn pixel_dimensions(ctx: &Context, size_pt: egui::Vec2, ppp: f32) -> [usize; 2] {
    let max_side = ctx.input(|i| i.max_texture_side).clamp(1, 4096) as f32;
    let ppp = ppp.min(max_side / size_pt.x.max(size_pt.y).max(1.));
    [
        (size_pt.x * ppp).round().max(1.0) as usize,
        (size_pt.y * ppp).round().max(1.0) as usize,
    ]
}

impl ViewCache {
    /// Palette changes do not affect projection or bond geometry.
    fn refresh_theme(&mut self) {
        let theme = PlotTheme::from_palette(&pal());
        if self.theme != Some(theme) {
            self.theme = Some(theme);
            self.map_paint_key = None;
            self.map_tex_key = None;
            self.diff_data_key = None;
            self.diff_tex_key = None;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn ensure_map(
        &mut self,
        ctx: &Context,
        obs_key: ObsKey,
        map: &LocalMap,
        axes: [usize; 2],
        colors: &[Color32],
        mode: Paint,
        outer_rect: Rect,
    ) -> (&MapGeometryCache, &MapPaintCache, &TextureHandle) {
        self.refresh_theme();
        let geom_key = MapGeometryKey { obs: obs_key, axes };
        if self.map_geom_key != Some(geom_key) {
            self.map_geom = Some(build_map_geometry(map, axes));
            self.map_geom_key = Some(geom_key);
            #[cfg(test)]
            {
                self.stats.map_geometry_rebuilds += 1;
            }
        }

        let paint_key = MapPaintKey { obs: obs_key, mode };
        if self.map_paint_key != Some(paint_key) {
            self.map_paint = Some(build_map_paint(map, colors, mode));
            self.map_paint_key = Some(paint_key);
            #[cfg(test)]
            {
                self.stats.map_paint_rebuilds += 1;
            }
        }

        let ppp = ctx.pixels_per_point();
        let pixel_size = pixel_dimensions(ctx, outer_rect.size(), ppp);
        let tex_key = MapTextureKey {
            obs: obs_key,
            axes,
            mode,
            pixel_size,
            ppp_bits: ppp.to_bits(),
        };

        if self.map_tex_key != Some(tex_key) || self.map_tex.is_none() {
            let geom = self.map_geom.as_ref().expect("map geometry cached");
            let paint = self.map_paint.as_ref().expect("map paint cached");
            let image = rasterize_map(geom, paint, outer_rect, pixel_size, ppp);
            match &mut self.map_tex {
                Some(handle) => handle.set(image, TextureOptions::LINEAR),
                None => {
                    self.map_tex =
                        Some(ctx.load_texture("lab-map-plot", image, TextureOptions::LINEAR));
                }
            }
            self.map_tex_key = Some(tex_key);
            #[cfg(test)]
            {
                self.stats.map_texture_rebuilds += 1;
            }
        }

        (
            self.map_geom.as_ref().expect("map geometry cached"),
            self.map_paint.as_ref().expect("map paint cached"),
            self.map_tex.as_ref().expect("map texture cached"),
        )
    }

    pub(super) fn ensure_diffraction_data(
        &mut self,
        obs_key: ObsKey,
        section: &ReciprocalPlane,
    ) -> &DiffractionDataCache {
        self.refresh_theme();
        if self.diff_data_key != Some(obs_key) || self.diff_data.is_none() {
            self.diff_data = Some(build_diffraction_data(section));
            self.diff_data_key = Some(obs_key);
            #[cfg(test)]
            {
                self.stats.diffraction_data_rebuilds += 1;
            }
        }
        self.diff_data.as_ref().expect("diffraction data cached")
    }

    pub(super) fn ensure_diffraction(
        &mut self,
        ctx: &Context,
        obs_key: ObsKey,
        section: &ReciprocalPlane,
        outer_rect: Rect,
    ) -> (&DiffractionDataCache, &TextureHandle) {
        self.ensure_diffraction_data(obs_key, section);

        let ppp = ctx.pixels_per_point();
        let pixel_size = pixel_dimensions(ctx, outer_rect.size(), ppp);
        let tex_key = DiffractionTextureKey {
            obs: obs_key,
            pixel_size,
            ppp_bits: ppp.to_bits(),
        };

        if self.diff_tex_key != Some(tex_key) || self.diff_tex.is_none() {
            let data = self.diff_data.as_ref().expect("diffraction data cached");
            let image = rasterize_diffraction(data, section, outer_rect, pixel_size, ppp);
            match &mut self.diff_tex {
                Some(handle) => handle.set(image, TextureOptions::LINEAR),
                None => {
                    self.diff_tex = Some(ctx.load_texture(
                        "lab-diffraction-plot",
                        image,
                        TextureOptions::LINEAR,
                    ));
                }
            }
            self.diff_tex_key = Some(tex_key);
            #[cfg(test)]
            {
                self.stats.diffraction_texture_rebuilds += 1;
            }
        }

        (
            self.diff_data.as_ref().expect("diffraction data cached"),
            self.diff_tex.as_ref().expect("diffraction texture cached"),
        )
    }
}

pub(super) fn rasterize_map(
    geom: &MapGeometryCache,
    paint: &MapPaintCache,
    outer_rect: Rect,
    pixel_size: [usize; 2],
    ppp: f32,
) -> ColorImage {
    let theme = PlotTheme::from_palette(&pal());
    let mut canvas = Canvas::new(pixel_size[0], pixel_size[1], theme.canvas);
    let sx = pixel_size[0] as f32 / outer_rect.width().max(1e-5);
    let sy = pixel_size[1] as f32 / outer_rect.height().max(1e-5);
    let to_px = |p: Pos2| {
        (
            (p.x - outer_rect.left()) * sx,
            (p.y - outer_rect.top()) * sy,
        )
    };

    let ppp = ppp.min(sx.max(sy));
    let inner = aspect(outer_rect.shrink(23.0), geom.ratio);
    let (ix0, iy0) = to_px(inner.min);
    let (ix1, iy1) = to_px(inner.max);
    canvas.stroke_rect_inside(ix0, iy0, ix1, iy1, 1.0 * ppp, theme.grid);

    let inner_w = inner.width();
    let inner_h = inner.height();
    let inner_left = inner.left();
    let inner_bottom = inner.bottom();

    let site_px = |idx: usize| {
        let [nx, ny] = geom.norm_pos[idx];
        let x = inner_left + nx * inner_w;
        let y = inner_bottom - ny * inner_h;
        ((x - outer_rect.left()) * sx, (y - outer_rect.top()) * sy)
    };

    let bond_w = 1.0 * ppp;
    for &(i, j) in &geom.bonds {
        let (x0, y0) = site_px(i);
        let (x1, y1) = site_px(j);
        canvas.stroke_line(x0, y0, x1, y1, bond_w, theme.link);
    }

    let site_count = geom.norm_pos.len().max(1) as f32;
    let radius_pt = ((inner.area() / site_count).sqrt() * 0.23).clamp(1.4, 7.0);
    let radius_px = radius_pt * ppp;
    let ring_r_px = (radius_pt + 1.8) * ppp;
    let ring_w_px = 1.6 * ppp;

    for &i in &geom.draw_order {
        let (cx, cy) = site_px(i);
        canvas.fill_circle(cx, cy, radius_px, paint.site_colors[i]);
        if paint.mismatch_flags[i] {
            canvas.stroke_circle(cx, cy, ring_r_px, ring_w_px, theme.alert);
        }
    }

    canvas.apply_rounded_corner_mask(CORNER_RADIUS_PT * ppp);
    canvas.into_color_image()
}

pub(super) fn rasterize_diffraction(
    data: &DiffractionDataCache,
    section: &ReciprocalPlane,
    outer_rect: Rect,
    pixel_size: [usize; 2],
    ppp: f32,
) -> ColorImage {
    let theme = PlotTheme::from_palette(&pal());
    let mut canvas = Canvas::new(pixel_size[0], pixel_size[1], theme.canvas);
    let sx = pixel_size[0] as f32 / outer_rect.width().max(1e-5);
    let sy = pixel_size[1] as f32 / outer_rect.height().max(1e-5);
    let to_px = |p: Pos2| {
        (
            (p.x - outer_rect.left()) * sx,
            (p.y - outer_rect.top()) * sy,
        )
    };

    let ppp = ppp.min(sx.max(sy));
    let [sp_x, sp_y] = section.spacing.map(|s| s as f32);
    let ppp = ppp.min(sx.max(sy));
    let inner = aspect(outer_rect.shrink(23.0), (sp_x / sp_y).clamp(1e-4, 1e4));
    let mid = inner.center();
    let n = section.order.max(1) as f32;
    let scale = inner.size() / (2.0 * n);

    let (ix0, iy0) = to_px(inner.min);
    let (ix1, iy1) = to_px(inner.max);
    let grid_w = 1.0 * ppp;
    for step in -2..=2 {
        let f = step as f32 / 2.0;
        let y_pt = mid.y + f * inner.height() / 2.0;
        let x_pt = mid.x + f * inner.width() / 2.0;
        let (x_px, y_px) = to_px(egui::pos2(x_pt, y_pt));
        canvas.stroke_hline(ix0, ix1, y_px, grid_w, theme.grid);
        canvas.stroke_vline(x_px, iy0, iy1, grid_w, theme.grid);
    }

    let base_radius_pt = (scale.x.min(scale.y) * 0.26).clamp(0.8, 2.4);
    for spot in &data.spots {
        let [h, k] = spot.index;
        let halo_r = (base_radius_pt + spot.halo_extra) * ppp;
        let spot_r = (base_radius_pt + spot.spot_extra) * ppp;
        for sign in [-1, 1] {
            let xy = mid + vec2((h * sign) as f32, -(k * sign) as f32) * scale;
            let (cx, cy) = to_px(xy);
            if spot.has_halo {
                canvas.fill_circle(cx, cy, halo_r, spot.halo_color);
            }
            canvas.fill_circle(cx, cy, spot_r, spot.spot_color);
        }
    }

    let (mx, my) = to_px(mid);
    canvas.stroke_circle(mx, my, 3.0 * ppp, 1.0 * ppp, theme.label);

    canvas.apply_rounded_corner_mask(CORNER_RADIUS_PT * ppp);
    canvas.into_color_image()
}

struct Canvas {
    width: usize,
    height: usize,
    pixels: Vec<Color32>,
}

impl Canvas {
    fn new(width: usize, height: usize, bg: Color32) -> Self {
        Self {
            width,
            height,
            pixels: vec![bg; width * height],
        }
    }

    fn into_color_image(self) -> ColorImage {
        ColorImage::new([self.width, self.height], self.pixels)
    }

    #[inline]
    fn blend_pixel(&mut self, ix: usize, iy: usize, color: Color32, coverage: f32) {
        if coverage <= 0.0 {
            return;
        }
        let idx = iy * self.width + ix;
        if coverage >= 1.0 && color.a() == 255 {
            self.pixels[idx] = color;
            return;
        }
        let cov = coverage.min(1.0);
        let sa = (color.a() as f32 / 255.0) * cov;
        let inv_sa = 1.0 - sa;
        let dst = self.pixels[idx];
        let r = (color.r() as f32 * cov + dst.r() as f32 * inv_sa + 0.5).clamp(0.0, 255.0) as u8;
        let g = (color.g() as f32 * cov + dst.g() as f32 * inv_sa + 0.5).clamp(0.0, 255.0) as u8;
        let b = (color.b() as f32 * cov + dst.b() as f32 * inv_sa + 0.5).clamp(0.0, 255.0) as u8;
        self.pixels[idx] = Color32::from_rgba_premultiplied(r, g, b, 255);
    }

    fn fill_circle(&mut self, cx: f32, cy: f32, radius: f32, color: Color32) {
        if radius <= 0.0 || color.a() == 0 {
            return;
        }
        let r_outer = radius + 0.5;
        let r_outer2 = r_outer * r_outer;
        let r_inner = (radius - 0.5).max(0.0);
        let r_inner2 = r_inner * r_inner;
        let has_solid = radius >= 0.5;

        let x0 = ((cx - r_outer - 0.5).floor() as isize).max(0) as usize;
        let x1 = ((cx + r_outer + 0.5).ceil() as isize).min(self.width as isize - 1);
        let y0 = ((cy - r_outer - 0.5).floor() as isize).max(0) as usize;
        let y1 = ((cy + r_outer + 0.5).ceil() as isize).min(self.height as isize - 1);
        if x1 < x0 as isize || y1 < y0 as isize {
            return;
        }
        let (x1, y1) = (x1 as usize, y1 as usize);

        for iy in y0..=y1 {
            let dy = iy as f32 + 0.5 - cy;
            let dy2 = dy * dy;
            for ix in x0..=x1 {
                let dx = ix as f32 + 0.5 - cx;
                let d2 = dx * dx + dy2;
                if d2 >= r_outer2 {
                    continue;
                }
                let cov = if has_solid && d2 <= r_inner2 {
                    1.0
                } else {
                    (r_outer - d2.sqrt()).clamp(0.0, 1.0)
                };
                self.blend_pixel(ix, iy, color, cov);
            }
        }
    }

    fn stroke_circle(&mut self, cx: f32, cy: f32, radius: f32, width: f32, color: Color32) {
        if radius <= 0.0 || width <= 0.0 || color.a() == 0 {
            return;
        }
        let hw = 0.5 * width;
        let r_hi = radius + hw + 0.5;
        let r_hi2 = r_hi * r_hi;
        let r_lo = (radius - hw - 0.5).max(0.0);
        let r_lo2 = r_lo * r_lo;

        let x0 = ((cx - r_hi - 0.5).floor() as isize).max(0) as usize;
        let x1 = ((cx + r_hi + 0.5).ceil() as isize).min(self.width as isize - 1);
        let y0 = ((cy - r_hi - 0.5).floor() as isize).max(0) as usize;
        let y1 = ((cy + r_hi + 0.5).ceil() as isize).min(self.height as isize - 1);
        if x1 < x0 as isize || y1 < y0 as isize {
            return;
        }
        let (x1, y1) = (x1 as usize, y1 as usize);

        for iy in y0..=y1 {
            let dy = iy as f32 + 0.5 - cy;
            let dy2 = dy * dy;
            for ix in x0..=x1 {
                let dx = ix as f32 + 0.5 - cx;
                let d2 = dx * dx + dy2;
                if d2 >= r_hi2 || (r_lo > 0.0 && d2 <= r_lo2) {
                    continue;
                }
                let d = d2.sqrt();
                let cov = (hw + 0.5 - (d - radius).abs()).clamp(0.0, 1.0);
                if cov > 0.0 {
                    self.blend_pixel(ix, iy, color, cov);
                }
            }
        }
    }

    fn stroke_hline(&mut self, x0: f32, x1: f32, y: f32, width: f32, color: Color32) {
        let (xa, xb) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
        let hw = 0.5 * width;
        let ix0 = (xa.floor() as isize).max(0) as usize;
        let ix1 = (xb.ceil() as isize).min(self.width as isize - 1);
        let iy0 = ((y - hw - 0.5).floor() as isize).max(0) as usize;
        let iy1 = ((y + hw + 0.5).ceil() as isize).min(self.height as isize - 1);
        if ix1 < ix0 as isize || iy1 < iy0 as isize {
            return;
        }
        let (ix1, iy1) = (ix1 as usize, iy1 as usize);
        for iy in iy0..=iy1 {
            let cy = iy as f32 + 0.5;
            let cov_y = (hw + 0.5 - (cy - y).abs()).clamp(0.0, 1.0);
            if cov_y <= 0.0 {
                continue;
            }
            for ix in ix0..=ix1 {
                let cx = ix as f32 + 0.5;
                let cov_x = ((cx - xa + 0.5).min(xb - cx + 0.5)).clamp(0.0, 1.0);
                let cov = cov_x * cov_y;
                if cov > 0.0 {
                    self.blend_pixel(ix, iy, color, cov);
                }
            }
        }
    }

    fn stroke_vline(&mut self, x: f32, y0: f32, y1: f32, width: f32, color: Color32) {
        let (ya, yb) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
        let hw = 0.5 * width;
        let ix0 = ((x - hw - 0.5).floor() as isize).max(0) as usize;
        let ix1 = ((x + hw + 0.5).ceil() as isize).min(self.width as isize - 1);
        let iy0 = (ya.floor() as isize).max(0) as usize;
        let iy1 = (yb.ceil() as isize).min(self.height as isize - 1);
        if ix1 < ix0 as isize || iy1 < iy0 as isize {
            return;
        }
        let (ix1, iy1) = (ix1 as usize, iy1 as usize);
        for iy in iy0..=iy1 {
            let cy = iy as f32 + 0.5;
            let cov_y = ((cy - ya + 0.5).min(yb - cy + 0.5)).clamp(0.0, 1.0);
            if cov_y <= 0.0 {
                continue;
            }
            for ix in ix0..=ix1 {
                let cx = ix as f32 + 0.5;
                let cov_x = (hw + 0.5 - (cx - x).abs()).clamp(0.0, 1.0);
                let cov = cov_x * cov_y;
                if cov > 0.0 {
                    self.blend_pixel(ix, iy, color, cov);
                }
            }
        }
    }

    fn stroke_rect_inside(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        width: f32,
        color: Color32,
    ) {
        let half = 0.5 * width;
        self.stroke_hline(x0, x1, y0 + half, width, color);
        self.stroke_hline(x0, x1, y1 - half, width, color);
        self.stroke_vline(x0 + half, y0 + width, y1 - width, width, color);
        self.stroke_vline(x1 - half, y0 + width, y1 - width, width, color);
    }

    fn stroke_line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, width: f32, color: Color32) {
        let dx = x1 - x0;
        let dy = y1 - y0;
        let len2 = dx * dx + dy * dy;
        if len2 < 1e-6 || width <= 0.0 || color.a() == 0 {
            return;
        }
        let inv_len2 = 1.0 / len2;
        let hw = 0.5 * width;
        let pad = hw + 0.5;

        if dx.abs() >= dy.abs() {
            let (xa, xb) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
            let ix0 = ((xa - pad).floor() as isize).max(0) as usize;
            let ix1 = ((xb + pad).ceil() as isize).min(self.width as isize - 1);
            if ix1 < ix0 as isize {
                return;
            }
            let slope = dy / dx;
            let band = pad * (1.0 + slope * slope).sqrt() + 0.5;
            for ix in ix0..=ix1 as usize {
                let cx = ix as f32 + 0.5;
                let y_mid = y0 + (cx.clamp(xa, xb) - x0) * slope;
                let iy0 = ((y_mid - band).floor() as isize).max(0) as usize;
                let iy1 = ((y_mid + band).ceil() as isize).min(self.height as isize - 1);
                if iy1 < iy0 as isize {
                    continue;
                }
                for iy in iy0..=iy1 as usize {
                    let px = cx - x0;
                    let py = iy as f32 + 0.5 - y0;
                    let t = ((px * dx + py * dy) * inv_len2).clamp(0.0, 1.0);
                    let ex = px - t * dx;
                    let ey = py - t * dy;
                    let d2 = ex * ex + ey * ey;
                    if d2 < pad * pad {
                        let cov = (pad - d2.sqrt()).clamp(0.0, 1.0);
                        self.blend_pixel(ix, iy, color, cov);
                    }
                }
            }
        } else {
            let (ya, yb) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
            let iy0 = ((ya - pad).floor() as isize).max(0) as usize;
            let iy1 = ((yb + pad).ceil() as isize).min(self.height as isize - 1);
            if iy1 < iy0 as isize {
                return;
            }
            let inv_slope = dx / dy;
            let band = pad * (1.0 + inv_slope * inv_slope).sqrt() + 0.5;
            for iy in iy0..=iy1 as usize {
                let cy = iy as f32 + 0.5;
                let x_mid = x0 + (cy.clamp(ya, yb) - y0) * inv_slope;
                let ix0 = ((x_mid - band).floor() as isize).max(0) as usize;
                let ix1 = ((x_mid + band).ceil() as isize).min(self.width as isize - 1);
                if ix1 < ix0 as isize {
                    continue;
                }
                for ix in ix0..=ix1 as usize {
                    let px = ix as f32 + 0.5 - x0;
                    let py = cy - y0;
                    let t = ((px * dx + py * dy) * inv_len2).clamp(0.0, 1.0);
                    let ex = px - t * dx;
                    let ey = py - t * dy;
                    let d2 = ex * ex + ey * ey;
                    if d2 < pad * pad {
                        let cov = (pad - d2.sqrt()).clamp(0.0, 1.0);
                        self.blend_pixel(ix, iy, color, cov);
                    }
                }
            }
        }
    }

    fn apply_rounded_corner_mask(&mut self, radius: f32) {
        let r = radius
            .min(0.5 * self.width as f32)
            .min(0.5 * self.height as f32);
        if r <= 0.5 {
            return;
        }
        let span = (r + 1.0).ceil() as usize;
        let w = self.width;
        let h = self.height;
        let corners = [
            (0..span.min(w), 0..span.min(h), r, r),
            (w.saturating_sub(span)..w, 0..span.min(h), w as f32 - r, r),
            (0..span.min(w), h.saturating_sub(span)..h, r, h as f32 - r),
            (
                w.saturating_sub(span)..w,
                h.saturating_sub(span)..h,
                w as f32 - r,
                h as f32 - r,
            ),
        ];
        for (xr, yr, cx, cy) in corners {
            for iy in yr {
                let py = iy as f32 + 0.5;
                let dy = if cy < h as f32 * 0.5 {
                    (cy - py).max(0.0)
                } else {
                    (py - cy).max(0.0)
                };
                if dy <= 0.0 {
                    continue;
                }
                for ix in xr.clone() {
                    let px = ix as f32 + 0.5;
                    let dx = if cx < w as f32 * 0.5 {
                        (cx - px).max(0.0)
                    } else {
                        (px - cx).max(0.0)
                    };
                    if dx <= 0.0 {
                        continue;
                    }
                    let d = (dx * dx + dy * dy).sqrt();
                    let cov = (r + 0.5 - d).clamp(0.0, 1.0);
                    if cov < 1.0 {
                        let idx = iy * w + ix;
                        if cov <= 0.0 {
                            self.pixels[idx] = Color32::TRANSPARENT;
                        } else {
                            let p = self.pixels[idx];
                            self.pixels[idx] = Color32::from_rgba_premultiplied(
                                (p.r() as f32 * cov + 0.5) as u8,
                                (p.g() as f32 * cov + 0.5) as u8,
                                (p.b() as f32 * cov + 0.5) as u8,
                                (p.a() as f32 * cov + 0.5) as u8,
                            );
                        }
                    }
                }
            }
        }
    }
}
