//! HiDPI CPU 2D software rasterizer for Materials Laboratory map and diffraction plots.
use super::cache::{DiffractionDataCache, MapGeometryCache, MapPaintCache};
use super::plots::{aspect, PlotTheme};
use super::viewport::Viewport2D;
use crate::ui::themes::pal;
use egui::{vec2, Color32, ColorImage, Pos2, Rect};
use hive_analytics::scattering::ReciprocalPlane;

const CORNER_RADIUS_PT: f32 = 10.0;

pub(super) fn rasterize_map(
    geom: &MapGeometryCache,
    paint: &MapPaintCache,
    outer_rect: Rect,
    pixel_size: [usize; 2],
    ppp: f32,
    viewport: Viewport2D,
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
    let inner = viewport.transform_rect(aspect(outer_rect.shrink(23.0), geom.ratio));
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
    viewport: Viewport2D,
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

    let [sp_x, sp_y] = section.spacing.map(|s| s as f32);
    let ppp = ppp.min(sx.max(sy));
    let inner = viewport.transform_rect(aspect(
        outer_rect.shrink(23.0),
        (sp_x / sp_y).clamp(1e-4, 1e4),
    ));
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
