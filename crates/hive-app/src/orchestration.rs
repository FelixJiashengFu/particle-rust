use anyhow::{ensure, Result};
use hive_analytics::{
    compute_order_metrics, compute_rdf, dbscan_clusters, number_density, rdf_shells,
    AnalyticsParams, ClusterOptions, ClusterResult, OrderMetrics, RdfResult,
};
use hive_core::{CpuSimulation, ParticleSnapshot, SimulationConfig};
use hive_gpu::{BrushPreview, GpuSimulation, SceneBackground, VisualOptions};

use crate::app_state::VisualSettingsState;
use crate::cli::{BackdropChoice, ColorModeChoice};
use crate::ui::themes::{find_theme, AppearanceState};

/// Executes `total_steps` in chunks capped at `max_chunk.clamp(1, u32::MAX as u64)`.
/// Calls `on_chunk(chunk_steps, cumulative_done_steps)` after computing each chunk size.
pub fn step_chunked_with_stride<E>(
    total_steps: u64,
    max_chunk: u64,
    mut on_chunk: impl FnMut(u32, u64) -> std::result::Result<(), E>,
) -> std::result::Result<(), E> {
    let limit = max_chunk.clamp(1, u32::MAX as u64);
    let mut done = 0u64;
    while done < total_steps {
        let chunk = (total_steps - done).min(limit) as u32;
        done += chunk as u64;
        on_chunk(chunk, done)?;
    }
    Ok(())
}

/// Default batch size for cancellable CPU stepping loops in interactive / lab pipelines.
pub const CANCELLABLE_STEP_CHUNK: u64 = 16;

/// Advances `sim` by `steps` in chunks capped at `max_chunk`, checking `progress(*done, total)`
/// before and after each chunk and failing with `"Cancelled"` if `progress` returns `false`.
pub fn step_cpu_cancellable(
    sim: &mut CpuSimulation,
    steps: u64,
    max_chunk: u64,
    done: &mut u64,
    total: u64,
    mut progress: impl FnMut(u64, u64) -> bool,
) -> Result<()> {
    if steps == 0 {
        return Ok(());
    }
    step_chunked_with_stride(steps, max_chunk, |chunk, _| {
        ensure!(progress(*done, total), "Cancelled");
        sim.step(chunk);
        *done += u64::from(chunk);
        ensure!(progress(*done, total), "Cancelled");
        Ok(())
    })
}

/// Executes `total_steps` in `u32::MAX`-bounded chunks without intermediate stride callbacks.
pub fn step_chunked(total_steps: u64, mut step_fn: impl FnMut(u32)) {
    let Ok(()) = step_chunked_with_stride::<std::convert::Infallible>(
        total_steps,
        u32::MAX as u64,
        |c, _| {
            step_fn(c);
            Ok(())
        },
    );
}

/// Default DBSCAN clustering cutoff radius derived from bond rules or grid spacing.
pub fn default_cluster_radius(cfg: &SimulationConfig) -> f32 {
    if let Some(br) = cfg.bond_rules.first() {
        return br.cutoff.max(1.0);
    }
    (cfg.simulation.min_grid_size * 0.4).clamp(2.0, 8.0)
}

/// Default DBSCAN clustering options for a simulation configuration.
pub fn default_cluster_options(cfg: &SimulationConfig) -> ClusterOptions {
    ClusterOptions {
        species_filter: None,
        radius: default_cluster_radius(cfg),
        min_points: 3,
    }
}

/// Upload sink for derived analytics arrays (`order_params` and `clusters`).
pub trait AnalyticsUploadTarget {
    fn upload_order_params(&mut self, order_by_orig_id: &[f32]);
    fn upload_clusters(&mut self, cluster_by_orig_id: &[i32]);
}

impl AnalyticsUploadTarget for GpuSimulation {
    fn upload_order_params(&mut self, order_by_orig_id: &[f32]) {
        GpuSimulation::upload_order_params(self, order_by_orig_id);
    }

    fn upload_clusters(&mut self, cluster_by_orig_id: &[i32]) {
        GpuSimulation::upload_clusters(self, cluster_by_orig_id);
    }
}

/// Result of synchronizing color-mode-specific analytics with a GPU target.
#[cfg_attr(not(test), allow(dead_code))]
pub struct ColorModeAnalytics {
    pub order: Option<OrderMetrics>,
    pub clusters: Option<ClusterResult>,
}

/// First-minimum of g(r) after the first peak, used as the order-parameter neighbour cutoff.
/// Skipped above 20 000 particles (RDF too costly) or when no clean first shell exists.
pub fn rdf_first_shell_cutoff(
    snap: &ParticleSnapshot,
    cfg: &SimulationConfig,
    rdf: Option<&RdfResult>,
) -> Option<f32> {
    if snap.len() > 20_000 {
        return None;
    }
    let computed;
    let rdf = match rdf {
        Some(r) => r,
        None => {
            let params = AnalyticsParams::for_config(cfg);
            computed = compute_rdf(snap, cfg, params.rdf_r_max, params.rdf_bins);
            &computed
        }
    };
    let rho = number_density(snap);
    rdf_shells(&rdf.r_bins, &rdf.total_gr, rho, snap.is_3d)
        .and_then(|sh| sh.first_min_r)
        .map(|r| r as f32)
        .filter(|r| r.is_finite() && *r > 0.0)
}

/// Computes order metrics (`psi4`/`psi6`/`q4`/`q6`) from `snap` and uploads the primary
/// per-particle order parameter array to `target`.
pub fn compute_and_upload_order<T: AnalyticsUploadTarget + ?Sized>(
    target: &mut T,
    snap: &ParticleSnapshot,
    cutoff: Option<f32>,
) -> OrderMetrics {
    let ord = compute_order_metrics(snap, cutoff);
    target.upload_order_params(&ord.primary_by_orig_id(snap));
    ord
}

/// Runs DBSCAN clustering on `snap` with `opts` and uploads cluster assignments to `target`.
pub fn compute_and_upload_clusters<T: AnalyticsUploadTarget + ?Sized>(
    target: &mut T,
    snap: &ParticleSnapshot,
    opts: &ClusterOptions,
) -> ClusterResult {
    let res = dbscan_clusters(snap, opts);
    target.upload_clusters(&res.assignments_by_orig_id);
    res
}

/// Computes and uploads the analytics buffers required by `color_mode` (`Order` or `Cluster`).
pub fn sync_color_mode_analytics<T: AnalyticsUploadTarget + ?Sized>(
    target: &mut T,
    snap: &ParticleSnapshot,
    color_mode: ColorModeChoice,
    cluster_opts: &ClusterOptions,
    order_cutoff: Option<f32>,
) -> ColorModeAnalytics {
    match color_mode {
        ColorModeChoice::Order => ColorModeAnalytics {
            order: Some(compute_and_upload_order(target, snap, order_cutoff)),
            clusters: None,
        },
        ColorModeChoice::Cluster => ColorModeAnalytics {
            order: None,
            clusters: Some(compute_and_upload_clusters(target, snap, cluster_opts)),
        },
        _ => ColorModeAnalytics {
            order: None,
            clusters: None,
        },
    }
}

/// Canonical fog attenuation rule shared by Studio and headless CLI renders:
/// 3D scenes preserve `base_fog`, while 2D orthographic scenes disable depth fog (`0.0`).
pub fn canonical_fog_strength(base_fog: f32, is_3d: bool) -> f32 {
    if is_3d {
        base_fog
    } else {
        0.0
    }
}

/// Builds `(background_color, SceneBackground::Styled)` from an `AppearanceState` and pattern scale.
pub fn backdrop_from_appearance(
    appearance: &AppearanceState,
    pattern_scale: f32,
) -> ([f32; 4], SceneBackground) {
    let style = appearance.backdrop_style(pattern_scale);
    let bg = style.stops[1];
    ([bg[0], bg[1], bg[2], 1.0], SceneBackground::Styled(style))
}

/// Resolves a named theme ID into `(background_color, SceneBackground)` scaled for `render_height`.
pub fn resolve_theme_backdrop(
    theme_id: &str,
    render_height: u32,
) -> Result<([f32; 4], SceneBackground)> {
    let theme = find_theme(theme_id).ok_or_else(|| {
        anyhow::anyhow!("unknown theme `{theme_id}`; `particle-hive-rs themes` lists them")
    })?;
    let appearance = AppearanceState {
        theme_id: theme.id.to_string(),
        ..Default::default()
    };
    // Patterns are sized for a ~1440p window; scale them with the render.
    let scale = (render_height as f32 / 1080.0).max(0.5);
    Ok(backdrop_from_appearance(&appearance, scale))
}

/// Builds `(background_color, SceneBackground)` for a headless CLI `BackdropChoice`.
pub fn backdrop_from_choice(choice: BackdropChoice) -> ([f32; 4], SceneBackground) {
    (VisualOptions::default().background_color, choice.to_gpu())
}

/// Assembles `VisualOptions` from `VisualSettingsState` using the canonical 2D/3D fog rule.
pub fn build_visual_options(
    settings: &VisualSettingsState,
    is_3d: bool,
    background_color: [f32; 4],
    background: SceneBackground,
    selected_orig_id: Option<u32>,
    brush_preview: Option<BrushPreview>,
) -> VisualOptions {
    VisualOptions {
        color_mode: settings.color_mode.to_gpu(),
        colormap: settings.colormap.to_gpu(),
        sphere_scale: settings.sphere_scale,
        bond_radius_scale: settings.bond_radius_scale,
        show_bonds: settings.show_bonds,
        show_box: settings.show_box,
        show_grid: settings.show_grid,
        show_hidden_sites: settings.show_hidden_sites,
        show_trails: settings.show_trails,
        trail_length: settings.trail_length,
        ambient: settings.ambient,
        fog_strength: canonical_fog_strength(settings.fog_strength, is_3d),
        background_color,
        background,
        selected_orig_id,
        brush_preview,
        color_range_min: settings.range_lock.then_some(settings.range_min),
        color_range_max: settings.range_lock.then_some(settings.range_max),
        ..VisualOptions::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hive_core::{builtin_presets, parse_yaml_config};

    #[derive(Default)]
    struct MockUploadTarget {
        order_uploads: Vec<Vec<f32>>,
        cluster_uploads: Vec<Vec<i32>>,
    }

    impl AnalyticsUploadTarget for MockUploadTarget {
        fn upload_order_params(&mut self, order_by_orig_id: &[f32]) {
            self.order_uploads.push(order_by_orig_id.to_vec());
        }

        fn upload_clusters(&mut self, cluster_by_orig_id: &[i32]) {
            self.cluster_uploads.push(cluster_by_orig_id.to_vec());
        }
    }

    #[test]
    fn step_chunked_handles_zero_small_and_u32_overflow_counts() {
        let mut zero_chunks = Vec::new();
        step_chunked(0, |c| zero_chunks.push(c));
        assert!(zero_chunks.is_empty());

        let mut small_chunks = Vec::new();
        step_chunked(250, |c| small_chunks.push(c));
        assert_eq!(small_chunks, vec![250]);

        let huge = (u32::MAX as u64) * 2 + 17;
        let mut huge_chunks = Vec::new();
        step_chunked(huge, |c| huge_chunks.push(c));
        assert_eq!(huge_chunks, vec![u32::MAX, u32::MAX, 17]);
        let sum: u64 = huge_chunks.iter().map(|&c| c as u64).sum();
        assert_eq!(sum, huge);
    }

    #[test]
    fn step_chunked_with_stride_tracks_cumulative_progress() {
        let mut seen = Vec::new();
        step_chunked_with_stride::<std::convert::Infallible>(10, 4, |chunk, done| {
            seen.push((chunk, done));
            Ok(())
        })
        .expect("infallible");
        assert_eq!(seen, vec![(4, 4), (4, 8), (2, 10)]);
    }

    #[test]
    fn step_cpu_cancellable_reports_progress_and_stops_on_cancel() {
        let mut cfg = parse_yaml_config(builtin_presets()[0].yaml).expect("parse preset");
        cfg.simulation.count = 16;

        let mut sim = CpuSimulation::new(&cfg, 7);
        let mut done = 0;
        let mut seen = Vec::new();
        step_cpu_cancellable(&mut sim, 0, CANCELLABLE_STEP_CHUNK, &mut done, 0, |d, t| {
            seen.push((d, t));
            true
        })
        .expect("zero steps");
        assert!(seen.is_empty());
        assert_eq!(sim.step_count(), 0);

        step_cpu_cancellable(
            &mut sim,
            20,
            CANCELLABLE_STEP_CHUNK,
            &mut done,
            20,
            |d, t| {
                seen.push((d, t));
                true
            },
        )
        .expect("complete 20 steps");
        assert_eq!(sim.step_count(), 20);
        assert_eq!(done, 20);
        assert_eq!(seen.last().copied(), Some((20, 20)));

        let mut sim_cancel = CpuSimulation::new(&cfg, 7);
        let mut done_cancel = 0;
        let err = step_cpu_cancellable(
            &mut sim_cancel,
            40,
            CANCELLABLE_STEP_CHUNK,
            &mut done_cancel,
            40,
            |d, _| d < 16,
        )
        .expect_err("should cancel after first chunk");
        assert_eq!(err.to_string(), "Cancelled");
        assert_eq!(sim_cancel.step_count(), 16);
        assert_eq!(done_cancel, 16);
    }

    #[test]
    fn visual_options_applies_canonical_2d_and_3d_fog_and_theme_backdrop() {
        let settings = VisualSettingsState::default();
        let (bg_color, bg) = resolve_theme_backdrop("studio_navy", 1080).expect("valid theme");

        let vis_2d = build_visual_options(&settings, false, bg_color, bg, None, None);
        let vis_3d = build_visual_options(&settings, true, bg_color, bg, None, None);

        assert_eq!(vis_2d.fog_strength, 0.0);
        assert_eq!(vis_3d.fog_strength, settings.fog_strength);
        assert_eq!(vis_2d.ambient, settings.ambient);
        assert_eq!(vis_3d.ambient, settings.ambient);
        assert!(matches!(vis_2d.background, SceneBackground::Styled(_)));

        let studio_appearance = AppearanceState {
            theme_id: "studio_navy".to_string(),
            ..Default::default()
        };
        let (studio_bg_color, studio_bg) = backdrop_from_appearance(&studio_appearance, 1.0);
        let studio_vis_2d =
            build_visual_options(&settings, false, studio_bg_color, studio_bg, None, None);
        assert_eq!(vis_2d, studio_vis_2d);

        assert!(resolve_theme_backdrop("does_not_exist_theme", 1080).is_err());
    }

    #[test]
    fn sync_color_mode_analytics_uploads_only_matching_buffers() {
        let mut cfg = parse_yaml_config(builtin_presets()[0].yaml).expect("parse preset");
        cfg.simulation.count = 24;
        let sim = CpuSimulation::new(&cfg, 11);
        let snap = sim.snapshot();
        let opts = default_cluster_options(&cfg);

        let mut target = MockUploadTarget::default();
        let res_type =
            sync_color_mode_analytics(&mut target, &snap, ColorModeChoice::Type, &opts, None);
        assert!(res_type.order.is_none());
        assert!(res_type.clusters.is_none());
        assert!(target.order_uploads.is_empty());
        assert!(target.cluster_uploads.is_empty());

        let res_order =
            sync_color_mode_analytics(&mut target, &snap, ColorModeChoice::Order, &opts, None);
        assert!(res_order.order.is_some());
        assert!(res_order.clusters.is_none());
        assert_eq!(target.order_uploads.len(), 1);
        assert_eq!(target.order_uploads[0].len(), snap.len());
        assert!(target.cluster_uploads.is_empty());

        let res_cluster =
            sync_color_mode_analytics(&mut target, &snap, ColorModeChoice::Cluster, &opts, None);
        assert!(res_cluster.order.is_none());
        assert!(res_cluster.clusters.is_some());
        assert_eq!(target.order_uploads.len(), 1);
        assert_eq!(target.cluster_uploads.len(), 1);
        assert_eq!(target.cluster_uploads[0].len(), snap.len());
    }
}
