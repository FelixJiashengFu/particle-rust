//! Offline HTML report renderer for native `hive sweep` bundles.
//!
//! Embeds only inert JSON derived from [`SweepManifest`]. User-supplied names,
//! config paths, axis paths, and provenance strings are escaped through
//! [`crate::report::render_html`] and never interpolated into HTML markup.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use hive_analytics::sweep::{list_some, SweepManifest, SWEEP_SUMMARY_FILENAME};
use hive_analytics::{CaveatsSummary, EnsembleStats};
use serde::Serialize;
use serde_json::Value;

use crate::export_helpers::APP_VERSION;

/// Canonical filename for the offline sweep HTML report.
pub const SWEEP_REPORT_FILENAME: &str = "index.html";

const BUNDLE_FILES: &[&str] = &[
    SWEEP_SUMMARY_FILENAME,
    "sweep_table.csv",
    "manifest.json",
    "ro-crate-metadata.json",
    "SHA256SUMS.txt",
];

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SweepReportPayload<'a> {
    version: &'a str,
    name: &'a str,
    preset: Option<&'a str>,
    config: Option<&'a str>,
    backend: &'a str,
    steps: String,
    seeds: Vec<String>,
    total_runs: usize,
    wall_seconds: Option<f64>,
    fixed_overrides: &'a BTreeMap<String, Value>,
    axes: Vec<ReportAxis<'a>>,
    observables: Vec<String>,
    provenance: Option<&'a Value>,
    bundle_files: &'static [&'static str],
    conditions: Vec<ReportCondition<'a>>,
    failed_runs: usize,
    /// Numbers of the conditions that failed runs kept out of the results.
    left_out: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ReportAxis<'a> {
    path: &'a str,
    values: &'a [Value],
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ReportCondition<'a> {
    index: usize,
    params: &'a BTreeMap<String, Value>,
    n_seeds: usize,
    caveats: Option<ReportCaveats<'a>>,
    observables: BTreeMap<String, ReportObservableStats>,
    runs: Vec<ReportRun<'a>>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ReportCaveats<'a> {
    total_runs: usize,
    canonical_fluctuations: bool,
    non_canonical_runs: usize,
    non_canonical_reason: Option<&'a str>,
    runs_with_drift: usize,
    drift_untested_runs: usize,
    unstable_runs: usize,
    off_target_runs: usize,
    unconverged: &'a [String],
    omitted_observables: &'a [String],
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ReportObservableStats {
    n: usize,
    mean: Option<f64>,
    std: Option<f64>,
    sem: Option<f64>,
    min: Option<f64>,
    max: Option<f64>,
    ci95: Option<[f64; 2]>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ReportRun<'a> {
    seed: String,
    file: &'a str,
    thermo_file: Option<&'a str>,
    bundle_dir: Option<&'a str>,
    wall_seconds: Option<f64>,
}

fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

fn build_observable_stats(st: &EnsembleStats) -> ReportObservableStats {
    ReportObservableStats {
        n: st.n,
        mean: finite(st.mean),
        std: st.std.and_then(finite),
        sem: st.sem.and_then(finite),
        min: finite(st.min),
        max: finite(st.max),
        ci95: st
            .ci95
            .filter(|limits| limits.iter().all(|v| v.is_finite())),
    }
}

fn build_caveats(cv: &CaveatsSummary) -> ReportCaveats<'_> {
    ReportCaveats {
        total_runs: cv.total_runs,
        canonical_fluctuations: cv.canonical_fluctuations,
        non_canonical_runs: cv.non_canonical_runs,
        non_canonical_reason: cv.non_canonical_reason.as_deref(),
        runs_with_drift: cv.runs_with_drift,
        drift_untested_runs: cv.drift_untested_runs,
        unstable_runs: cv.unstable_runs,
        off_target_runs: cv.temperature_off_target_runs,
        unconverged: &cv.unconverged_observables,
        omitted_observables: &cv.omitted_observables,
    }
}

/// Number of steps, or its range when the conditions differ in it.
fn length_of_runs(manifest: &SweepManifest) -> String {
    let own = manifest.conditions.iter().filter_map(|cond| cond.steps);
    match own.min() {
        Some(shortest) => format!("{shortest}–{}", manifest.steps),
        None => manifest.steps.to_string(),
    }
}

/// Renders a self-contained offline HTML report directly from an aggregated [`SweepManifest`].
pub fn render_sweep_report_html(manifest: &SweepManifest) -> Result<String> {
    let mut obs_keys = BTreeSet::new();
    for cond in &manifest.conditions {
        for key in cond.observables.keys() {
            obs_keys.insert(key.clone());
        }
    }

    let mut runs_by_cond: BTreeMap<usize, Vec<ReportRun<'_>>> = BTreeMap::new();
    for run in &manifest.runs {
        runs_by_cond
            .entry(run.condition_index)
            .or_default()
            .push(ReportRun {
                seed: run.seed.to_string(),
                file: &run.file,
                thermo_file: run.thermo_file.as_deref(),
                bundle_dir: run.bundle_dir.as_deref(),
                wall_seconds: finite(run.wall_seconds),
            });
    }

    let conditions = manifest
        .conditions
        .iter()
        .map(|cond| {
            let observables = cond
                .observables
                .iter()
                .map(|(k, st)| (k.clone(), build_observable_stats(st)))
                .collect();
            let runs = runs_by_cond
                .remove(&cond.condition_index)
                .unwrap_or_default();
            ReportCondition {
                index: cond.condition_index,
                params: &cond.params,
                n_seeds: cond.n_seeds,
                caveats: cond.caveats.as_ref().map(build_caveats),
                observables,
                runs,
            }
        })
        .collect();

    let left_out: BTreeSet<_> = (manifest.failed_runs.iter())
        .map(|run| run.condition_index)
        .collect();
    let version = manifest
        .provenance_summary
        .as_ref()
        .and_then(|p| p.get("app_version"))
        .and_then(Value::as_str)
        .unwrap_or(APP_VERSION);

    let payload = SweepReportPayload {
        version,
        name: &manifest.name,
        preset: manifest.preset.as_deref(),
        config: manifest.config.as_deref(),
        backend: &manifest.backend,
        steps: length_of_runs(manifest),
        seeds: manifest.seeds.iter().map(u64::to_string).collect(),
        total_runs: manifest.total_runs,
        wall_seconds: finite(manifest.wall_seconds),
        fixed_overrides: &manifest.fixed_overrides,
        axes: manifest
            .axes
            .iter()
            .map(|a| ReportAxis {
                path: &a.path,
                values: &a.values,
            })
            .collect(),
        observables: obs_keys.into_iter().collect(),
        provenance: manifest.provenance_summary.as_ref(),
        bundle_files: BUNDLE_FILES,
        conditions,
        failed_runs: manifest.failed_runs.len(),
        left_out: list_some(left_out),
    };

    crate::report::render_html(
        include_str!("report.html"),
        &payload,
        crate::report::SWEEP_TRANSLATIONS_JSON,
    )
}

/// Renders and writes the offline sweep HTML report to `path`.
pub fn write_sweep_report_html(path: &Path, manifest: &SweepManifest) -> Result<()> {
    let html = render_sweep_report_html(manifest)?;
    fs::write(path, html.as_bytes())
        .with_context(|| format!("failed to write sweep report {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use hive_analytics::sweep::{SweepAxis, SweepCondition, SweepRun};
    use hive_analytics::DriftCounts;
    use serde_json::json;

    fn sample_manifest() -> SweepManifest {
        let mut params = BTreeMap::new();
        params.insert("simulation.targetVelocity".to_string(), json!(1.5));
        let mut obs = BTreeMap::new();
        obs.insert(
            "statistics.thermo.potential.mean".to_string(),
            EnsembleStats {
                n: 2,
                mean: -1.25,
                std: Some(0.1),
                sem: Some(0.0707),
                min: -1.32,
                max: -1.18,
                ci95: Some([-2.148, -0.352]),
            },
        );
        SweepManifest {
            name: "</script><script>alert('xss')</script> & \u{2028}\u{2029} '扫描'".to_string(),
            preset: Some("<img src=x onerror=alert(1)>".to_string()),
            config: Some("/tmp/</script>&evil.yml".to_string()),
            backend: "cpu".to_string(),
            steps: u64::MAX,
            seeds: vec![17, u64::MAX],
            fixed_overrides: BTreeMap::new(),
            axes: vec![SweepAxis {
                path: "simulation.targetVelocity".to_string(),
                values: vec![json!(1.5)],
            }],
            total_runs: 2,
            wall_seconds: 0.42,
            provenance_summary: Some(json!({
                "schema_version": "2.0",
                "app_version": "0.10.0",
                "config_path": "</script><svg onload=alert(2)>",
                "backend": "cpu",
                "dt": 0.005,
                "dt_varies": false,
                "annealing": false,
            })),
            analytics_params: None,
            conditions: vec![SweepCondition {
                condition_index: 0,
                steps: None,
                params,
                n_seeds: 2,
                run_files: vec![
                    "run_c000_s17.json".to_string(),
                    format!("run_c000_s{}.json", u64::MAX),
                ],
                xyz_files: None,
                caveats: Some(CaveatsSummary {
                    total_runs: 2,
                    canonical_fluctuations: false,
                    non_canonical_runs: 1,
                    non_canonical_reason: Some("<b>non-canonical</b>".to_string()),
                    non_canonical_reasons: vec!["<b>non-canonical</b>".to_string()],
                    any_drift_significant: true,
                    runs_with_drift: 1,
                    drift_significant_counts: DriftCounts {
                        temperature: 1,
                        ..Default::default()
                    },
                    drift_significant_series_count: 1,
                    omitted_observables: vec![],
                    omitted_reasons: vec![],
                    missing_caveats_runs: 0,
                    unstable_runs: 1,
                    temperature_off_target_runs: 0,
                    drift_untested_runs: 0,
                    unconverged_observables: vec!["<i>potential</i>".to_string()],
                }),
                observables: obs,
            }],
            runs: vec![
                SweepRun {
                    condition_index: 0,
                    seed: 17,
                    file: "run_c000_s17.json".to_string(),
                    thermo_file: Some("run_c000_s17_thermo.csv".to_string()),
                    xyz_file: None,
                    bundle_dir: None,
                    wall_seconds: 0.2,
                },
                SweepRun {
                    condition_index: 0,
                    seed: u64::MAX,
                    file: format!("run_c000_s{}.json", u64::MAX),
                    thermo_file: Some(format!("run_c000_s{}_thermo.csv", u64::MAX)),
                    xyz_file: None,
                    bundle_dir: None,
                    wall_seconds: 0.22,
                },
            ],
            failed_runs: Vec::new(),
            execution: None,
        }
    }

    #[test]
    fn untrusted_strings_are_escaped_and_csp_and_u64_seeds_are_enforced() {
        let html = render_sweep_report_html(&sample_manifest()).expect("render sweep report");
        assert!(!html.contains("<script>alert('xss')"));
        assert!(!html.contains("<img src=x"));
        assert!(!html.contains("<svg onload=alert(2)>"));
        assert!(!html.contains("<b>non-canonical</b>"));
        assert!(!html.contains("<i>potential</i>"));
        assert!(html.contains("\"unstableRuns\":1"));
        assert!(html.contains("\"ci95\":[-2.148,-0.352]"));
        assert!(html.contains("\\u003c/script\\u003e\\u003cscript\\u003ealert('xss')"));
        assert!(html.contains("\\u003cimg src=x onerror=alert(1)\\u003e"));
        assert!(html.contains("\\u0026"));
        assert!(html.contains("\\u2028"));
        assert!(html.contains("\\u2029"));
        assert!(!html.contains('\u{2028}'));
        assert!(!html.contains('\u{2029}'));
        assert!(html.contains("default-src 'none'"));
        assert!(html.contains("base-uri 'none'"));
        assert!(html.contains("form-action 'none'"));
        assert!(!html.contains("http://"));
        assert!(!html.contains("https://"));
        assert!(html.contains(&format!("\"{}\"", u64::MAX)));
    }

    #[test]
    fn report_enforces_wcag_landmarks_focus_contrast_and_keyboard_hooks() {
        let html = render_sweep_report_html(&sample_manifest()).expect("render sweep report");

        let header_end = html.find("</header>").expect("closing </header>");
        let main_start = html.find("<main>").expect("opening <main>");
        let main_end = html.find("</main>").expect("closing </main>");
        let footer_start = html.find("<footer>").expect("opening <footer>");
        assert!(html.contains("<div class=\"page\">"));
        assert!(header_end < main_start, "<header> must precede <main>");
        assert!(main_end < footer_start, "<footer> must follow </main>");

        assert!(html.contains(
            "<canvas id=\"plot\" role=\"img\" tabindex=\"0\" aria-labelledby=\"chartTitle\" aria-describedby=\"plotReadout\"></canvas>"
        ));
        assert!(
            html.contains("<div id=\"plotReadout\" role=\"status\" aria-live=\"polite\"></div>")
        );
        assert!(html.contains(
            "<div class=\"scroll\" tabindex=\"0\" role=\"region\" aria-labelledby=\"tableTitle\">"
        ));
        assert!(html.contains(
            "<div class=\"scroll\" tabindex=\"0\" role=\"region\" aria-labelledby=\"runFilesTitle\">"
        ));

        assert!(html.contains("tbl.createCaption()"));
        assert!(html.contains("th.scope='col'"));
        assert!(html.contains("aria-pressed"));
        assert!(html.contains("$('plot').onkeydown="));
        assert!(html.contains("ArrowLeft"));
        assert!(html.contains("ArrowRight"));
        assert!(html.contains("ArrowUp"));
        assert!(html.contains("ArrowDown"));
        assert!(html.contains("Home"));
        assert!(html.contains("End"));

        assert!(html.contains(
            "a.link{color:var(--hive-accent);text-decoration:underline;text-underline-offset:3px}"
        ));
        assert!(!html.contains("all:unset"));
        assert!(html.contains(":focus-visible{outline:3px solid var(--hive-focus)"));
        assert!(html.contains("th button.sort:focus-visible{outline:3px solid var(--hive-focus)"));
        assert!(html.contains(".scroll:focus-visible{outline:3px solid var(--hive-focus)"));
        assert!(html.contains("heatTextColor("));
        assert!(html.contains("ctx.strokeStyle='#081522';ctx.lineWidth=2;ctx.stroke()"));
    }
}
