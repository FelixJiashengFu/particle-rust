//! Within-ensemble and cross-ensemble checks for all 14 `AnalyticsParams` fields and materials metadata.

use std::collections::BTreeSet;

use crate::materials::MaterialsOptions;
use crate::pipeline::AnalyticsParams;

use super::compatibility::{push_cross, push_het, CompatibilityWarning};
use super::metadata::{
    floats_differ, format_float_list, unique_floats, MaterialsMetadata, RunMetadata,
};

type UsizeFieldExtractor = fn(&AnalyticsParams) -> usize;

pub(super) fn float_sets_differ(a: &[f64], b: &[f64]) -> bool {
    a.len() != b.len() || a.iter().any(|&x| !b.iter().any(|&y| !floats_differ(x, y)))
}

fn format_usize_set(set: &BTreeSet<usize>) -> String {
    set.iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

fn format_species_filter(filter: &Option<Vec<u32>>) -> String {
    match filter {
        None => "all".to_string(),
        Some(ids) => format!(
            "[{}]",
            ids.iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn format_materials_pair_list(pairs: &[MaterialsOptions]) -> String {
    if pairs.is_empty() {
        return "[]".to_string();
    }
    let items: Vec<String> = pairs
        .iter()
        .map(|m| {
            format!(
                "({}-{},cutoff={},axis={},bins={})",
                m.species_a,
                m.species_b,
                format_float_list(&[f64::from(m.cutoff)]),
                m.axis,
                m.bins
            )
        })
        .collect();
    format!("[{}]", items.join(", "))
}

fn unique_materials_pairs<'a>(
    iter: impl IntoIterator<Item = &'a Vec<MaterialsOptions>>,
) -> Vec<&'a Vec<MaterialsOptions>> {
    let mut out: Vec<&'a Vec<MaterialsOptions>> = Vec::new();
    for item in iter {
        if !out.contains(&item) {
            out.push(item);
        }
    }
    out
}

fn materials_pair_sets_differ(a: &[&Vec<MaterialsOptions>], b: &[&Vec<MaterialsOptions>]) -> bool {
    a.len() != b.len() || a.iter().any(|x| !b.iter().any(|y| x == y))
}

pub(super) fn check_cross_float_param(
    base_vals: &[f64],
    cand_vals: &[f64],
    code: &str,
    field: &str,
    label: &str,
    warnings: &mut Vec<CompatibilityWarning>,
) {
    if !base_vals.is_empty() && !cand_vals.is_empty() && float_sets_differ(base_vals, cand_vals) {
        push_cross(
            warnings,
            code,
            field,
            format!(
                "{label} mismatch: baseline [{}] vs candidate [{}]",
                format_float_list(base_vals),
                format_float_list(cand_vals)
            ),
        );
    }
}

fn check_cross_usize_param(
    base_runs: &[RunMetadata],
    cand_runs: &[RunMetadata],
    code: &str,
    field: &str,
    extract: fn(&AnalyticsParams) -> usize,
    warnings: &mut Vec<CompatibilityWarning>,
) {
    let base: BTreeSet<usize> = base_runs
        .iter()
        .filter_map(|r| r.analytics_params().map(extract))
        .collect();
    let cand: BTreeSet<usize> = cand_runs
        .iter()
        .filter_map(|r| r.analytics_params().map(extract))
        .collect();
    if !base.is_empty() && !cand.is_empty() && base != cand {
        push_cross(
            warnings,
            code,
            field,
            format!(
                "{field} mismatch: baseline [{}] vs candidate [{}]",
                format_usize_set(&base),
                format_usize_set(&cand)
            ),
        );
    }
}

fn collect_float_param(runs: &[RunMetadata], extract: fn(&AnalyticsParams) -> f64) -> Vec<f64> {
    unique_floats(
        runs.iter()
            .filter_map(|r| r.analytics_params().map(extract)),
    )
}

pub(super) fn check_within_analytics_params(
    runs: &[RunMetadata],
    label: &str,
    warnings: &mut Vec<CompatibilityWarning>,
) {
    for (field, vals) in [
        (
            "stats_discard",
            unique_floats(runs.iter().filter_map(|r| r.stats_discard)),
        ),
        (
            "msd_fit_skip",
            unique_floats(runs.iter().filter_map(|r| r.msd_fit_skip)),
        ),
        (
            "rdf_r_max",
            collect_float_param(runs, |p| f64::from(p.rdf_r_max)),
        ),
        (
            "dbscan_radius",
            collect_float_param(runs, |p| f64::from(p.dbscan_radius)),
        ),
    ] {
        if vals.len() > 1 {
            push_het(warnings, label, field, format_float_list(&vals));
        }
    }

    let usize_fields: [(&str, UsizeFieldExtractor); 7] = [
        ("rdf_bins", |p| p.rdf_bins),
        ("sq_q_points", |p| p.sq_q_points),
        ("density_axis", |p| p.density_axis),
        ("density_bins", |p| p.density_bins),
        ("velocity_bins", |p| p.velocity_bins),
        ("dbscan_min_points", |p| p.dbscan_min_points),
        ("max_heavy_particles", |p| p.max_heavy_particles),
    ];
    for (field, extract) in usize_fields {
        let vals: BTreeSet<usize> = runs
            .iter()
            .filter_map(|r| r.analytics_params().map(extract))
            .collect();
        if vals.len() > 1 {
            push_het(warnings, label, field, format_usize_set(&vals));
        }
    }

    let filters: BTreeSet<Option<Vec<u32>>> = runs
        .iter()
        .filter_map(|r| {
            r.analytics_params()
                .map(|p| p.dbscan_species_filter.clone())
        })
        .collect();
    if filters.len() > 1 {
        let desc = filters
            .iter()
            .map(format_species_filter)
            .collect::<Vec<_>>()
            .join(", ");
        push_het(warnings, label, "dbscan_species_filter", desc);
    }

    let pairs = unique_materials_pairs(
        runs.iter()
            .filter_map(|r| r.analytics_params().map(|p| &p.materials_pairs)),
    );
    if pairs.len() > 1 {
        let desc = pairs
            .iter()
            .map(|p| format_materials_pair_list(p))
            .collect::<Vec<_>>()
            .join("; ");
        push_het(warnings, label, "materials_pairs", desc);
    }
}

pub(super) fn check_within_materials(
    runs: &[RunMetadata],
    label: &str,
    warnings: &mut Vec<CompatibilityWarning>,
) {
    let mat_present = runs.iter().filter(|r| r.materials.is_some()).count();
    if mat_present > 0 && mat_present < runs.len() {
        push_het(
            warnings,
            label,
            "materials",
            format!("present in {mat_present}/{} runs", runs.len()),
        );
    }

    let species_pairs: BTreeSet<String> = runs
        .iter()
        .filter_map(|r| {
            r.materials
                .as_ref()
                .and_then(MaterialsMetadata::species_pair)
        })
        .collect();
    if species_pairs.len() > 1 {
        push_het(
            warnings,
            label,
            "materials.species",
            species_pairs.into_iter().collect::<Vec<_>>().join(", "),
        );
    }

    let cutoffs = unique_floats(
        runs.iter()
            .filter_map(|r| r.materials.as_ref().and_then(|m| m.cutoff)),
    );
    if cutoffs.len() > 1 {
        push_het(
            warnings,
            label,
            "materials.cutoff",
            format_float_list(&cutoffs),
        );
    }

    let axes: BTreeSet<usize> = runs
        .iter()
        .filter_map(|r| r.materials.as_ref().and_then(|m| m.axis))
        .collect();
    if axes.len() > 1 {
        push_het(warnings, label, "materials.axis", format_usize_set(&axes));
    }

    let bins: BTreeSet<usize> = runs
        .iter()
        .filter_map(|r| r.materials.as_ref().and_then(|m| m.bins))
        .collect();
    if bins.len() > 1 {
        push_het(warnings, label, "materials.bins", format_usize_set(&bins));
    }
}

pub(super) fn check_cross_analytics_params(
    base_runs: &[RunMetadata],
    cand_runs: &[RunMetadata],
    warnings: &mut Vec<CompatibilityWarning>,
) {
    check_cross_float_param(
        &unique_floats(base_runs.iter().filter_map(|r| r.stats_discard)),
        &unique_floats(cand_runs.iter().filter_map(|r| r.stats_discard)),
        "stats_discard_mismatch",
        "stats_discard",
        "stats_discard",
        warnings,
    );
    check_cross_float_param(
        &unique_floats(base_runs.iter().filter_map(|r| r.msd_fit_skip)),
        &unique_floats(cand_runs.iter().filter_map(|r| r.msd_fit_skip)),
        "msd_fit_skip_mismatch",
        "msd_fit_skip",
        "msd_fit_skip",
        warnings,
    );
    check_cross_float_param(
        &collect_float_param(base_runs, |p| f64::from(p.rdf_r_max)),
        &collect_float_param(cand_runs, |p| f64::from(p.rdf_r_max)),
        "rdf_r_max_mismatch",
        "rdf_r_max",
        "rdf_r_max",
        warnings,
    );
    check_cross_float_param(
        &collect_float_param(base_runs, |p| f64::from(p.dbscan_radius)),
        &collect_float_param(cand_runs, |p| f64::from(p.dbscan_radius)),
        "dbscan_radius_mismatch",
        "dbscan_radius",
        "dbscan_radius",
        warnings,
    );

    let usize_fields: [(&str, &str, UsizeFieldExtractor); 7] = [
        ("rdf_bins_mismatch", "rdf_bins", |p| p.rdf_bins),
        ("sq_q_points_mismatch", "sq_q_points", |p| p.sq_q_points),
        ("density_axis_mismatch", "density_axis", |p| p.density_axis),
        ("density_bins_mismatch", "density_bins", |p| p.density_bins),
        ("velocity_bins_mismatch", "velocity_bins", |p| {
            p.velocity_bins
        }),
        ("dbscan_min_points_mismatch", "dbscan_min_points", |p| {
            p.dbscan_min_points
        }),
        ("max_heavy_particles_mismatch", "max_heavy_particles", |p| {
            p.max_heavy_particles
        }),
    ];
    for (code, field, extract) in usize_fields {
        check_cross_usize_param(base_runs, cand_runs, code, field, extract, warnings);
    }

    check_cross_filter_and_pairs(base_runs, cand_runs, warnings);
}

fn check_cross_filter_and_pairs(
    base_runs: &[RunMetadata],
    cand_runs: &[RunMetadata],
    warnings: &mut Vec<CompatibilityWarning>,
) {
    let base_filters: BTreeSet<Option<Vec<u32>>> = base_runs
        .iter()
        .filter_map(|r| {
            r.analytics_params()
                .map(|p| p.dbscan_species_filter.clone())
        })
        .collect();
    let cand_filters: BTreeSet<Option<Vec<u32>>> = cand_runs
        .iter()
        .filter_map(|r| {
            r.analytics_params()
                .map(|p| p.dbscan_species_filter.clone())
        })
        .collect();
    if !base_filters.is_empty() && !cand_filters.is_empty() && base_filters != cand_filters {
        push_cross(
            warnings,
            "dbscan_species_filter_mismatch",
            "dbscan_species_filter",
            format!(
                "dbscan_species_filter mismatch: baseline [{}] vs candidate [{}]",
                base_filters
                    .iter()
                    .map(format_species_filter)
                    .collect::<Vec<_>>()
                    .join(", "),
                cand_filters
                    .iter()
                    .map(format_species_filter)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        );
    }

    let base_pairs = unique_materials_pairs(
        base_runs
            .iter()
            .filter_map(|r| r.analytics_params().map(|p| &p.materials_pairs)),
    );
    let cand_pairs = unique_materials_pairs(
        cand_runs
            .iter()
            .filter_map(|r| r.analytics_params().map(|p| &p.materials_pairs)),
    );
    if !base_pairs.is_empty()
        && !cand_pairs.is_empty()
        && materials_pair_sets_differ(&base_pairs, &cand_pairs)
    {
        push_cross(
            warnings,
            "materials_pairs_mismatch",
            "materials_pairs",
            format!(
                "materials_pairs mismatch: baseline [{}] vs candidate [{}]",
                base_pairs
                    .iter()
                    .map(|p| format_materials_pair_list(p))
                    .collect::<Vec<_>>()
                    .join("; "),
                cand_pairs
                    .iter()
                    .map(|p| format_materials_pair_list(p))
                    .collect::<Vec<_>>()
                    .join("; ")
            ),
        );
    }
}

pub(super) fn check_cross_materials(
    base_runs: &[RunMetadata],
    cand_runs: &[RunMetadata],
    warnings: &mut Vec<CompatibilityWarning>,
) {
    let base_species: BTreeSet<String> = base_runs
        .iter()
        .filter_map(|r| {
            r.materials
                .as_ref()
                .and_then(MaterialsMetadata::species_pair)
        })
        .collect();
    let cand_species: BTreeSet<String> = cand_runs
        .iter()
        .filter_map(|r| {
            r.materials
                .as_ref()
                .and_then(MaterialsMetadata::species_pair)
        })
        .collect();
    if (!base_species.is_empty() || !cand_species.is_empty()) && base_species != cand_species {
        push_cross(
            warnings,
            "materials_species_mismatch",
            "materials.species",
            format!(
                "materials species pair mismatch: baseline [{}] vs candidate [{}]",
                base_species.into_iter().collect::<Vec<_>>().join(", "),
                cand_species.into_iter().collect::<Vec<_>>().join(", ")
            ),
        );
    }

    check_cross_float_param(
        &unique_floats(
            base_runs
                .iter()
                .filter_map(|r| r.materials.as_ref().and_then(|m| m.cutoff)),
        ),
        &unique_floats(
            cand_runs
                .iter()
                .filter_map(|r| r.materials.as_ref().and_then(|m| m.cutoff)),
        ),
        "materials_cutoff_mismatch",
        "materials.cutoff",
        "materials.cutoff",
        warnings,
    );

    let base_axes: BTreeSet<usize> = base_runs
        .iter()
        .filter_map(|r| r.materials.as_ref().and_then(|m| m.axis))
        .collect();
    let cand_axes: BTreeSet<usize> = cand_runs
        .iter()
        .filter_map(|r| r.materials.as_ref().and_then(|m| m.axis))
        .collect();
    if !base_axes.is_empty() && !cand_axes.is_empty() && base_axes != cand_axes {
        push_cross(
            warnings,
            "materials_axis_mismatch",
            "materials.axis",
            format!(
                "materials.axis mismatch: baseline [{}] vs candidate [{}]",
                format_usize_set(&base_axes),
                format_usize_set(&cand_axes)
            ),
        );
    }

    let base_bins: BTreeSet<usize> = base_runs
        .iter()
        .filter_map(|r| r.materials.as_ref().and_then(|m| m.bins))
        .collect();
    let cand_bins: BTreeSet<usize> = cand_runs
        .iter()
        .filter_map(|r| r.materials.as_ref().and_then(|m| m.bins))
        .collect();
    if !base_bins.is_empty() && !cand_bins.is_empty() && base_bins != cand_bins {
        push_cross(
            warnings,
            "materials_bins_mismatch",
            "materials.bins",
            format!(
                "materials.bins mismatch: baseline [{}] vs candidate [{}]",
                format_usize_set(&base_bins),
                format_usize_set(&cand_bins)
            ),
        );
    }
}
