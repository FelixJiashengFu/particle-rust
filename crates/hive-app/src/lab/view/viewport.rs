//! Independent 2D pan and cursor-centered zoom viewport for Materials Lab plots.
use egui::{vec2, Pos2, Rect, Response, Ui, Vec2};

pub(super) const DRAG_THRESHOLD_PX: f32 = 4.0;
pub(super) const MIN_ZOOM: f32 = 1.0;
pub(super) const MAX_ZOOM: f32 = 32.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct ViewportCacheKey {
    zoom_bits: u32,
    pan_x_bits: u32,
    pan_y_bits: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Viewport2D {
    pub zoom: f32,
    /// Normalized offset in fractions of `base_rect.size()`.
    pub pan: Vec2,
    drag_distance: f32,
    is_panning: bool,
}

impl Default for Viewport2D {
    fn default() -> Self {
        Self {
            zoom: MIN_ZOOM,
            pan: Vec2::ZERO,
            drag_distance: 0.0,
            is_panning: false,
        }
    }
}

fn norm_bits(v: f32) -> u32 {
    let clean = if v == 0.0 { 0.0 } else { v };
    clean.to_bits()
}

impl Viewport2D {
    pub fn is_default(&self) -> bool {
        (self.zoom - MIN_ZOOM).abs() < 1e-4 && self.pan.length_sq() < 1e-8
    }

    pub fn reset(&mut self) {
        self.zoom = MIN_ZOOM;
        self.pan = Vec2::ZERO;
        self.drag_distance = 0.0;
        self.is_panning = false;
    }

    pub fn cache_key(&self) -> ViewportCacheKey {
        ViewportCacheKey {
            zoom_bits: norm_bits(self.zoom),
            pan_x_bits: norm_bits(self.pan.x),
            pan_y_bits: norm_bits(self.pan.y),
        }
    }

    fn clamp_pan(&mut self) {
        let max_pan = 0.5 * (self.zoom - 1.0).max(0.0);
        self.pan.x = self.pan.x.clamp(-max_pan, max_pan);
        self.pan.y = self.pan.y.clamp(-max_pan, max_pan);
    }

    pub fn transform_rect(&self, base_rect: Rect) -> Rect {
        if self.is_default() {
            return base_rect;
        }
        let size = base_rect.size() * self.zoom;
        let center = base_rect.center()
            + vec2(
                self.pan.x * base_rect.width(),
                self.pan.y * base_rect.height(),
            );
        Rect::from_center_size(center, size)
    }

    pub fn zoom_at(&mut self, base_rect: Rect, cursor: Pos2, factor: f32) {
        if !factor.is_finite() || factor <= 0.0 {
            return;
        }
        let old_zoom = self.zoom;
        let new_zoom = (old_zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
        if (new_zoom - old_zoom).abs() < 1e-6 {
            return;
        }
        let w = base_rect.width().max(1e-5);
        let h = base_rect.height().max(1e-5);
        let old_center = base_rect.center()
            + vec2(
                self.pan.x * base_rect.width(),
                self.pan.y * base_rect.height(),
            );
        let rel = (cursor - old_center) / old_zoom;
        let new_center = cursor - rel * new_zoom;
        self.zoom = new_zoom;
        self.pan = vec2(
            (new_center.x - base_rect.center().x) / w,
            (new_center.y - base_rect.center().y) / h,
        );
        self.clamp_pan();
    }

    pub fn pan_by_pixels(&mut self, base_rect: Rect, delta: Vec2) {
        let w = base_rect.width().max(1e-5);
        let h = base_rect.height().max(1e-5);
        self.pan += vec2(delta.x / w, delta.y / h);
        self.clamp_pan();
    }

    /// Processes scroll-zoom and thresholded drag-pan on `resp`.
    /// Returns `true` if a genuine single click occurred (below drag threshold).
    pub fn handle_input(&mut self, ui: &Ui, resp: &Response, base_rect: Rect) -> bool {
        if resp.hovered() {
            let (scroll_y, pinch) = ui
                .ctx()
                .input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
            let factor = if (pinch - 1.0).abs() > 1e-4 {
                pinch
            } else if scroll_y.abs() > 1e-4 {
                (scroll_y * 0.0025).exp()
            } else {
                1.0
            };
            if (factor - 1.0).abs() > 1e-4 {
                let cursor = resp.hover_pos().unwrap_or_else(|| base_rect.center());
                self.zoom_at(base_rect, cursor, factor);
            }
        }

        if resp.drag_started() {
            self.drag_distance = 0.0;
            self.is_panning = false;
        }
        if resp.dragged() {
            let delta = resp.drag_delta();
            self.drag_distance += delta.length();
            if self.drag_distance >= DRAG_THRESHOLD_PX {
                self.is_panning = true;
                self.pan_by_pixels(base_rect, delta);
            }
        }
        let genuine_click =
            resp.clicked() && !self.is_panning && self.drag_distance < DRAG_THRESHOLD_PX;
        if resp.drag_stopped() {
            self.is_panning = false;
            self.drag_distance = 0.0;
        }
        genuine_click
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::pos2;

    #[test]
    fn zoom_at_keeps_cursor_data_point_stationary() {
        let base = Rect::from_min_size(pos2(100.0, 50.0), vec2(200.0, 200.0));
        let cursor = pos2(160.0, 120.0);
        let mut vp = Viewport2D::default();

        // Normalized data point under cursor before zoom.
        let before_rect = vp.transform_rect(base);
        let nx_before = (cursor.x - before_rect.left()) / before_rect.width();
        let ny_before = (before_rect.bottom() - cursor.y) / before_rect.height();

        vp.zoom_at(base, cursor, 3.0);
        let after_rect = vp.transform_rect(base);
        let nx_after = (cursor.x - after_rect.left()) / after_rect.width();
        let ny_after = (after_rect.bottom() - cursor.y) / after_rect.height();

        assert!((nx_before - nx_after).abs() < 1e-4);
        assert!((ny_before - ny_after).abs() < 1e-4);
        assert!(!vp.is_default());

        // Panning moves the transformed rect while clamped to content bounds.
        vp.pan_by_pixels(base, vec2(40.0, -20.0));
        let panned = vp.transform_rect(base);
        assert!((panned.center().x - after_rect.center().x - 40.0).abs() < 1e-3);
        assert!((panned.center().y - after_rect.center().y + 20.0).abs() < 1e-3);

        // Reset restores identity transform.
        vp.reset();
        assert!(vp.is_default());
        assert_eq!(vp.transform_rect(base), base);
    }

    #[test]
    fn pan_clamps_to_zero_at_unit_zoom() {
        let base = Rect::from_min_size(Pos2::ZERO, vec2(300.0, 300.0));
        let mut vp = Viewport2D::default();
        vp.pan_by_pixels(base, vec2(50.0, -30.0));
        assert!(vp.is_default());
        assert_eq!(vp.transform_rect(base), base);
    }
}
