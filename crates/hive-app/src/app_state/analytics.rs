/// Active 2D-to-3D linked plot brush selection driven from the Analytics tab.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ActivePlotBrush {
    Velocity { min: f32, max: f32 },
    ClusterSize { min_size: f32, max_size: f32 },
    Density { axis: usize, min: f32, max: f32 },
}

/// Persistent analytics panel display preferences carried across YAML reloads.
#[derive(Debug, Clone)]
pub struct AnalyticsUiState {
    pub show_ke: bool,
    pub show_pe: bool,
    pub show_tot: bool,
    pub show_temp: bool,
    pub show_msqv: bool,
    pub show_pressure: bool,
    pub velocity_bins: usize,
    pub rdf_bins: usize,
    pub auto_order: bool,
    /// Thermo plot y-axis ignores start-up spikes.
    pub robust_y: bool,
    /// Share of the history treated as equilibration and left out of the statistics.
    pub stats_discard: f32,
    /// Share of the MSD's time span skipped (ballistic regime) before fitting D.
    pub msd_fit_skip: f32,
    pub density_bins: usize,
}

impl AnalyticsUiState {
    pub fn from_params(params: &hive_analytics::AnalyticsParams) -> Self {
        Self {
            velocity_bins: params.velocity_bins,
            rdf_bins: params.rdf_bins,
            stats_discard: params.stats_discard as f32,
            msd_fit_skip: params.msd_fit_skip as f32,
            density_bins: params.density_bins,
            ..Self::default()
        }
    }
}

impl Default for AnalyticsUiState {
    fn default() -> Self {
        Self {
            show_ke: true,
            show_pe: true,
            show_tot: true,
            show_temp: true,
            show_msqv: false,
            show_pressure: false,
            velocity_bins: 32,
            rdf_bins: 80,
            auto_order: true,
            robust_y: true,
            stats_discard: 0.2,
            msd_fit_skip: 0.3,
            density_bins: 40,
        }
    }
}

/// Per-simulation analytics parameters, section scroll target, and active 2D-to-3D plot brush.
/// Reset whenever a new YAML configuration or trajectory is loaded.
#[derive(Debug, Clone)]
pub struct AnalyticsSimState {
    pub rdf_r_max: f32,
    pub rdf_show_pairs: bool,
    pub rdf_selected_pair: Option<String>,
    pub sq_selected_pair: Option<String>,
    pub order_species: Option<usize>,
    pub order_cutoff_override: Option<f32>,
    pub order_min_neighbors: usize,
    pub dbscan_species: Option<usize>,
    pub dbscan_radius: f32,
    pub dbscan_min_points: usize,
    pub dbscan_auto: bool,
    pub materials: hive_analytics::MaterialsOptions,
    /// Density profile axis (0 = x, 1 = y, 2 = z).
    pub density_axis: usize,
    /// A section to scroll to (the quick-jump chips); consumed when reached.
    pub jump_to: Option<u8>,
    /// Active 2D analytics plot brush driving 3D particle highlighting.
    pub active_brush: Option<ActivePlotBrush>,
    /// Transient `(plot_id, start_x)` anchor while dragging a horizontal brush range.
    pub brush_drag_anchor: Option<(u8, f64)>,
    /// Per-plot draft `(min, max)` bounds for the inline numeric brush controls.
    pub velocity_brush_draft: (f64, f64),
    pub cluster_brush_draft: (f64, f64),
    pub density_brush_draft: (f64, f64),
    pub materials_brush_draft: (f64, f64),
}

impl AnalyticsSimState {
    pub fn from_params(params: &hive_analytics::AnalyticsParams) -> Self {
        Self {
            rdf_r_max: params.rdf_r_max,
            order_species: params
                .order_species_filter
                .as_ref()
                .and_then(|v| v.first().copied().map(|id| id as usize)),
            order_min_neighbors: params
                .order_min_neighbors
                .unwrap_or(hive_analytics::DEFAULT_MIN_NEIGHBORS),
            dbscan_species: params
                .dbscan_species_filter
                .as_ref()
                .and_then(|v| v.first().copied().map(|id| id as usize)),
            dbscan_radius: params.dbscan_radius,
            dbscan_min_points: params.dbscan_min_points,
            materials: params.materials.unwrap_or_default(),
            density_axis: params.density_axis,
            ..Self::default()
        }
    }
}

impl Default for AnalyticsSimState {
    fn default() -> Self {
        Self {
            rdf_r_max: 16.0,
            rdf_show_pairs: true,
            rdf_selected_pair: None,
            sq_selected_pair: None,
            order_species: None,
            order_cutoff_override: None,
            order_min_neighbors: hive_analytics::DEFAULT_MIN_NEIGHBORS,
            dbscan_species: None,
            dbscan_radius: 3.6,
            dbscan_min_points: 3,
            dbscan_auto: false,
            materials: hive_analytics::MaterialsOptions::default(),
            density_axis: 0,
            jump_to: None,
            active_brush: None,
            brush_drag_anchor: None,
            velocity_brush_draft: (0.0, 1.0),
            cluster_brush_draft: (1.0, 2.0),
            density_brush_draft: (0.0, 10.0),
            materials_brush_draft: (0.0, 10.0),
        }
    }
}
