use crate::app_state::StudioState;
use crate::choices::ColorModeChoice;
use crate::studio::viewport_controller::ViewportController;
use crate::ui::visuals_tab::LegendRange;

use super::selection::SelectionCacheKey;
use super::AnalyticsController;

impl AnalyticsController {
    /// The live data range of the current colour mode over visible particles only, cached per
    /// snapshot, order, cluster, filter, slab, brush, and colour mode.
    pub fn legend_range(&mut self, state: &StudioState) -> LegendRange {
        let v = &state.filters;
        let mode = state.visuals.color_mode;
        match mode {
            ColorModeChoice::Type => return LegendRange::Species,
            ColorModeChoice::Cluster => return LegendRange::Discrete,
            _ => {}
        }
        if v.range_lock {
            return LegendRange::Locked(v.range_min, v.range_max);
        }
        let vis = ViewportController::build_visual_options_for_state(
            state,
            1.0,
            None,
            self.cache.clusters.as_ref(),
        );
        let sel_key = SelectionCacheKey::from_options(
            self.snapshot_gen,
            self.cache.order_gen,
            self.cache.cluster_gen,
            &vis,
        );
        let key = (sel_key, mode);
        if let Some((cached_key, cached_range)) = self.cached_legend_range {
            if cached_key == key {
                return cached_range;
            }
        }
        let Some(snap) = &self.cached_snapshot else {
            return LegendRange::Unknown;
        };
        if mode == ColorModeChoice::Order && self.cache.order.is_none() {
            return LegendRange::Unknown;
        }
        let clusters_by_orig_id = self
            .cache
            .clusters
            .as_ref()
            .map(|c| c.assignments_by_orig_id.as_slice());
        let order_by_orig_id = &self.cache.order_by_orig_id;
        let mag = |a: [f32; 3]| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();

        let mut visible_count = 0usize;
        let visible_vals = (0..snap.len()).filter_map(|idx| {
            let order_val = snap
                .orig_ids
                .get(idx)
                .and_then(|&oid| order_by_orig_id.get(oid as usize).copied());
            if !vis.is_particle_visible_with_clusters(snap, idx, order_val, clusters_by_orig_id) {
                return None;
            }
            visible_count += 1;
            let val = match mode {
                ColorModeChoice::Type | ColorModeChoice::Cluster => 0.0,
                ColorModeChoice::Speed => {
                    mag(snap.velocities.get(idx).copied().unwrap_or([0.0; 3]))
                }
                ColorModeChoice::Force => mag(snap.forces.get(idx).copied().unwrap_or([0.0; 3])),
                ColorModeChoice::Energy => snap.potential_energies.get(idx).copied().unwrap_or(0.0),
                ColorModeChoice::Neighbors => snap.local_counts.get(idx).copied().unwrap_or(0.0),
                ColorModeChoice::Order => order_val.unwrap_or(0.0),
            };
            Some(val)
        });
        let mut range = legend_range_from_iter(mode, visible_vals);
        if visible_count == 0 && !snap.is_empty() {
            range = LegendRange::Auto(0.0, 1.0);
        }
        self.cached_legend_range = Some((key, range));
        range
    }
}

/// Folds finite `(min, max)` directly over an iterator without intermediate allocations.
pub(super) fn finite_min_max(values: impl IntoIterator<Item = f32>) -> Option<(f32, f32)> {
    let (lo, hi) = values
        .into_iter()
        .filter(|x| x.is_finite())
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), x| {
            (lo.min(x), hi.max(x))
        });
    (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
}

pub(super) fn legend_range_from_iter(
    mode: ColorModeChoice,
    values: impl IntoIterator<Item = f32>,
) -> LegendRange {
    let Some((lo, hi)) = finite_min_max(values) else {
        return LegendRange::Unknown;
    };
    // The shader keeps order parameters on 0..1 when they fit in it.
    if mode == ColorModeChoice::Order && lo >= 0.0 && hi <= 1.0 {
        return LegendRange::Auto(0.0, 1.0);
    }
    LegendRange::Auto(lo, hi)
}
