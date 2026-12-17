//! Embed only inert JSON. User-supplied model names, paths, and YAML never become HTML.
use super::{reading::Metric, study::Study};
use anyhow::Result;
use serde_json::json;

pub fn render(study: &Study) -> Result<String> {
    let metrics: Vec<_> = Metric::ALL.into_iter().map(|m| m.key()).collect();
    let baseline = study.baseline_condition();
    let cases = study
        .conditions
        .iter()
        .map(|c| {
            let rows = Metric::ALL
                .into_iter()
                .map(|m| {
                    let ms = c.metric_summary(m);
                    let stats = ms.and_then(|x| x.stats).or_else(|| c.stats(m));
                    let paired = ms
                        .and_then(|x| x.paired.estimate)
                        .or_else(|| c.paired(baseline, m));
                    let (valid_frames, total_frames) =
                        ms.map_or_else(|| c.frame_counts(m), |x| (x.valid_frames, x.total_frames));
                    let valid_seeds = ms.map_or_else(|| c.valid_seed_count(m), |x| x.valid_seeds);
                    let total_seeds = ms.map_or(c.trials.len(), |x| x.total_seeds);
                    json!({
                        "stats": stats,
                        "paired": paired,
                        "ci95": ms.and_then(|x| x.paired.ci95),
                        "signTestP": ms.and_then(|x| x.paired.sign_test_p),
                        "holmP": ms.and_then(|x| x.paired.holm_p),
                        "validSeeds": valid_seeds,
                        "totalSeeds": total_seeds,
                        "validFrames": valid_frames,
                        "totalFrames": total_frames,
                        "collapseReason": ms.and_then(|x| x.collapse_reason.as_deref()),
                        "means": c.trials.iter().map(|trial| trial.mean(m)).collect::<Vec<_>>(),
                    })
                })
                .collect::<Vec<_>>();
            json!({
                "value": c.value,
                "metrics": rows,
                "example": c.example,
                "yaml": c.yaml,
                "equilibration": c.equilibration,
                "exampleOutlier": c.example_outlier,
            })
        })
        .collect::<Vec<_>>();
    let data = json!({
        "peakMismatch": study.peak_mismatch(),
        "version": study.version,
        "name": study.name,
        "baseline": study.plan.baseline,
        "provenance": study.provenance,
        "power": study.power,
        "seeds": study.plan.seeds.iter().map(u64::to_string).collect::<Vec<_>>(),
        "steps": study.plan.steps,
        "discard": study.plan.discard,
        "samples": study.plan.samples,
        "parameter": study.plan.parameter,
        "cases": cases,
        "metrics": metrics,
        "scatterSpecies": study.plan.scatter_species,
    });
    crate::report::render_html(
        include_str!("report.html"),
        &data,
        crate::report::LAB_TRANSLATIONS_JSON,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lab::provenance::ProvenanceInput;
    use crate::lab::study::{run, run_with_provenance, Plan};
    #[test]
    fn untrusted_names_cannot_terminate_the_embedded_data_or_inject_markup() {
        let mut cfg =
            hive_core::parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
        cfg.name = "</script><script>malicious()</script> & \u{2028}\u{2029} '晶胞'".into();
        let mut p = Plan::new(&cfg);
        p.steps = 2;
        p.samples = 1;
        p.discard = 0;
        p.order = 5;
        p.seeds = vec![u64::MAX];
        let report = render(&run(&cfg, p, |_, _| true).unwrap()).unwrap();
        assert!(!report.contains("<script>malicious"));
        assert!(report.contains("\\u003c/script\\u003e"));
        assert!(report.contains("\\u0026"));
        assert!(report.contains("\\u2028"));
        assert!(report.contains("\\u2029"));
        assert!(!report.contains('\u{2028}'));
        assert!(!report.contains('\u{2029}'));
        assert!(report.contains("base-uri 'none'"));
        assert!(report.contains("form-action 'none'"));
        assert!(!report.contains("http://"));
        assert!(!report.contains("https://"));
        assert!(report.contains(&format!("\"{}\"", u64::MAX)));
    }

    #[test]
    fn malicious_cli_provenance_strings_are_escaped_as_inert_json() {
        let cfg = hive_core::parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
        let mut p = Plan::new(&cfg);
        p.steps = 2;
        p.samples = 1;
        p.discard = 0;
        p.order = 5;
        p.seeds = vec![17];
        let prov = ProvenanceInput {
            origin: "cli".to_owned(),
            cli_args: Some(vec![
                "particle-hive-rs".to_owned(),
                "lab".to_owned(),
                "--out".to_owned(),
                "</script><script>alert('xss')</script>".to_owned(),
            ]),
            source_preset: None,
            source_config_path: Some("<img src=x onerror=alert(1)>&foo.yml".to_owned()),
            input_yaml: None,
        };
        let study = run_with_provenance(&cfg, p, prov, |_, _| true).unwrap();
        let report = render(&study).unwrap();
        assert!(!report.contains("<script>alert('xss')"));
        assert!(!report.contains("<img src=x"));
        assert!(report.contains("\\u003c/script\\u003e\\u003cscript\\u003ealert('xss')"));
        assert!(report.contains("\\u003cimg src=x onerror=alert(1)\\u003e\\u0026foo.yml"));
    }

    #[test]
    fn report_embeds_three_state_equilibration_status_and_localized_badges() {
        let cfg = hive_core::parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
        let mut p = Plan::new(&cfg);
        p.steps = 20;
        p.discard = 8;
        p.samples = 4;
        p.order = 5;
        p.seeds = vec![17];
        let study = run(&cfg, p, |_, _| true).unwrap();
        let report = render(&study).unwrap();

        assert!(report.contains("\"status\":\"inconclusive\""));
        assert!(report.contains("\"equilibrated\":false"));
        assert!(report.contains("\"single_seed\""));
        assert!(report.contains("function eqBadge("));
        assert!(report.contains(".badge.fail"));

        let catalog: serde_json::Value =
            serde_json::from_str(crate::report::LAB_TRANSLATIONS_JSON).unwrap();
        for key in [
            "equilibrated",
            "inconclusive",
            "notEquilibrated",
            "single_seed",
        ] {
            let entries = catalog[key]
                .as_array()
                .unwrap_or_else(|| panic!("missing translation array for `{key}`"));
            assert_eq!(entries.len(), 5, "expected 5 locales for `{key}`");
            assert!(entries
                .iter()
                .all(|v| v.as_str().is_some_and(|s| !s.is_empty())));
        }
    }

    #[test]
    fn rendered_report_includes_accessibility_landmarks_controls_and_contrast_tokens() {
        let cfg = hive_core::parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
        let mut p = Plan::new(&cfg);
        p.steps = 2;
        p.samples = 1;
        p.discard = 0;
        p.order = 5;
        p.seeds = vec![17];
        let report = render(&run(&cfg, p, |_, _| true).unwrap()).unwrap();
        // Top-level landmarks: header and footer outside main.
        let header_end = report.find("</header>").unwrap();
        let main_start = report.find("<main>").unwrap();
        let main_end = report.find("</main>").unwrap();
        let footer_start = report.find("<footer>").unwrap();
        assert!(header_end < main_start);
        assert!(main_end < footer_start);
        // Canvas accessibility attributes and paired native controls.
        assert!(report.contains(
            r#"id="plot" role="img" aria-labelledby="charttitle" aria-describedby="summary""#
        ));
        assert!(report.contains(r#"id="space" role="img" tabindex="0" aria-labelledby="real" aria-describedby="spacehelp""#));
        assert!(report.contains(r#"id="fourier" role="img" tabindex="0" aria-labelledby="reciprocal" aria-describedby="fourierhelp""#));
        assert!(report.contains(r#"<label for="paint">"#));
        assert!(report.contains(r#"id="site-select""#));
        assert!(report.contains(r#"id="peak-select""#));
        assert!(report.contains(r#"id="warning" role="status" aria-live="polite""#));
        assert!(report.contains(r#"id="outlier" role="status" aria-live="polite""#));
        assert!(report.contains(r#"id="details" role="status" aria-live="polite""#));
        assert!(report.contains(r#"id="peak" role="status" aria-live="polite""#));
        // Contrast tokens and canvas graphic colors (>= 3:1).
        assert!(report.contains("--hive-border-strong: #7c98be;"));
        assert!(report.contains("#5f86a8"));
        assert!(report.contains("#6b7d99"));
        assert!(report.contains("46+norm*45"));
    }
}
