use anyhow::{bail, Result};
use hive_analytics::{AnalyticsParams, MaterialsOptions};
use hive_core::SimulationConfig;

fn parse_species_index(cfg: &SimulationConfig, raw: &str, flag: &str) -> Result<usize> {
    let trimmed = raw.trim();
    if let Some(idx) = cfg.particles.iter().position(|sp| sp.name == trimmed) {
        return Ok(idx);
    }
    if let Some(idx) = cfg
        .particles
        .iter()
        .position(|sp| sp.name.eq_ignore_ascii_case(trimmed))
    {
        return Ok(idx);
    }
    if let Ok(idx) = trimmed.parse::<usize>() {
        if idx < cfg.particles.len() {
            return Ok(idx);
        }
        bail!(
            "{flag} index {idx} is out of range (simulation has {} species)",
            cfg.particles.len()
        );
    }
    let known: Vec<&str> = cfg.particles.iter().map(|s| s.name.as_str()).collect();
    bail!(
        "Unknown {flag} `{trimmed}` (available species: {})",
        known.join(", ")
    );
}

fn parse_species_filter_list(
    cfg: &SimulationConfig,
    species_list: &[String],
    flag: &str,
) -> Result<Vec<u32>> {
    if cfg.particles.is_empty() {
        bail!("Cannot filter species with {flag}: simulation has no species.");
    }
    if species_list.is_empty() {
        bail!("{flag} requires at least one species name or index");
    }
    let mut ids = Vec::with_capacity(species_list.len());
    for raw in species_list {
        if raw.trim().is_empty() {
            bail!("{flag} contains an empty species entry");
        }
        let idx = parse_species_index(cfg, raw, flag)? as u32;
        if !ids.contains(&idx) {
            ids.push(idx);
        }
    }
    Ok(ids)
}

fn parse_axis_index(cfg: &SimulationConfig, raw: &str, flag: &str) -> Result<usize> {
    let axis = match raw.trim().to_ascii_lowercase().as_str() {
        "x" | "0" => 0,
        "y" | "1" => 1,
        "z" | "2" => 2,
        other => bail!("Invalid {flag} `{other}` (expected x, y, z, 0, 1, or 2)"),
    };
    let dim = if cfg.simulation.three_dimensions {
        3
    } else {
        2
    };
    if axis >= dim {
        bail!("Invalid {flag} `{raw}` for {dim}D simulation");
    }
    Ok(axis)
}

/// Resolves CLI material morphology overrides against `cfg`, returning `None` only when the
/// configuration defines no particle species.
pub fn resolve_materials_options(
    cfg: &SimulationConfig,
    cli: &crate::cli::MaterialsCliArgs,
) -> Result<Option<MaterialsOptions>> {
    let Some(mut opts) = AnalyticsParams::for_config(cfg).materials else {
        if cli.materials_species_a.is_some()
            || cli.materials_species_b.is_some()
            || cli.materials_cutoff.is_some()
            || cli.materials_axis.is_some()
            || cli.materials_slabs.is_some()
        {
            bail!("Cannot configure material morphology: simulation has no species.");
        }
        return Ok(None);
    };

    if let Some(ref a) = cli.materials_species_a {
        opts.species_a = parse_species_index(cfg, a, "--materials-species-a")?;
    }
    if let Some(ref b) = cli.materials_species_b {
        opts.species_b = parse_species_index(cfg, b, "--materials-species-b")?;
    }
    if let Some(cutoff) = cli.materials_cutoff {
        if !cutoff.is_finite() || cutoff <= 0.0 {
            bail!("--materials-cutoff must be positive and finite (got {cutoff})");
        }
        opts.cutoff = cutoff;
    }
    if let Some(ref axis_str) = cli.materials_axis {
        opts.axis = parse_axis_index(cfg, axis_str, "--materials-axis")?;
    }
    if let Some(slabs) = cli.materials_slabs {
        if !(2..=400).contains(&slabs) {
            bail!("--materials-slabs must be in 2..=400 (got {slabs})");
        }
        opts.bins = slabs;
    }
    Ok(Some(opts))
}

/// Resolves CLI analytics and analysis window overrides against `cfg`, validating all ranges.
pub fn resolve_analytics_params(
    cfg: &SimulationConfig,
    analysis: impl Into<crate::cli::WindowFractionArgs>,
    cli: &crate::cli::AnalyticsCliArgs,
    materials: Option<MaterialsOptions>,
) -> Result<AnalyticsParams> {
    let analysis = analysis.into();
    let mut params = AnalyticsParams::for_config(cfg);
    params.stats_discard = analysis.equilibration_discard;
    params.msd_fit_skip = analysis.msd_fit_skip;
    params.materials = materials;
    params.materials_pairs = materials
        .map(|opts| AnalyticsParams::default_materials_pairs(cfg, opts))
        .unwrap_or_default();

    if let Some(r_max) = cli.rdf_r_max {
        if !r_max.is_finite() || r_max <= 0.0 {
            bail!("--rdf-r-max must be positive and finite (got {r_max})");
        }
        params.rdf_r_max = r_max;
    }
    if let Some(bins) = cli.rdf_bins {
        if !(8..=2000).contains(&bins) {
            bail!("--rdf-bins must be in 8..=2000 (got {bins})");
        }
        params.rdf_bins = bins;
    }
    if let Some(q_points) = cli.sq_q_points {
        if !(16..=2000).contains(&q_points) {
            bail!("--sq-q-points must be in 16..=2000 (got {q_points})");
        }
        params.sq_q_points = q_points;
    }
    if let Some(ref axis_str) = cli.density_axis {
        params.density_axis = parse_axis_index(cfg, axis_str, "--density-axis")?;
    }
    if let Some(bins) = cli.density_bins {
        if !(4..=400).contains(&bins) {
            bail!("--density-bins must be in 4..=400 (got {bins})");
        }
        params.density_bins = bins;
    }
    if let Some(bins) = cli.velocity_bins {
        if !(8..=512).contains(&bins) {
            bail!("--velocity-bins must be in 8..=512 (got {bins})");
        }
        params.velocity_bins = bins;
    }
    if let Some(radius) = cli.dbscan_radius {
        if !radius.is_finite() || radius <= 0.0 {
            bail!("--dbscan-radius must be positive and finite (got {radius})");
        }
        params.dbscan_radius = radius;
    }
    if let Some(min_points) = cli.dbscan_min_points {
        if min_points < 1 {
            bail!("--dbscan-min-points must be at least 1 (got {min_points})");
        }
        params.dbscan_min_points = min_points;
    }
    if let Some(ref species_list) = cli.dbscan_species {
        params.dbscan_species_filter = Some(parse_species_filter_list(
            cfg,
            species_list,
            "--dbscan-species",
        )?);
    }
    if let Some(ref species_list) = cli.order_species {
        params.order_species_filter = Some(parse_species_filter_list(
            cfg,
            species_list,
            "--order-species",
        )?);
    }
    if let Some(min_neighbors) = cli.order_min_neighbors {
        if min_neighbors < 1 {
            bail!("--order-min-neighbors must be at least 1 (got {min_neighbors})");
        }
        params.order_min_neighbors = Some(min_neighbors);
    }
    if let Some(limit) = cli.max_heavy_particles {
        params.max_heavy_particles = limit;
    }

    Ok(params.sanitized())
}
