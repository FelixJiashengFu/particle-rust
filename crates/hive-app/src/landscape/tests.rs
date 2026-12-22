use super::*;
use crate::cli::{Cli, Command};
use crate::study_bundle::sha256_file;
use clap::Parser;
use serde_json::{json, Value};
use std::fs;

const HEADER: &str = "frame,time_ps,x,y,weight\n";

fn paired(rows: &str) -> Result<Series> {
    Series::parse(format!("{HEADER}{rows}").into_bytes(), None, false)
}

#[test]
fn bounds_and_provenance_are_checked_before_sampling() {
    for rows in [
        "0,0,1,1,1\n",
        "0,0,1,1,1\n1,2,0,1,-2\n",
        "0,0,1,1,1\n1,1,2,3,1\n3,2,2,3,1\n",
        "1,0,0,1,1\n2,1,0,1,1\n3,3,2,2,1\n",
        "0,0,1,1,1\n1,1,NaN,0,1\n",
        "0,0,1,1,1\n1,1,0,1,2,3\n",
    ] {
        assert!(paired(rows).is_err(), "{rows}");
    }
    let data = paired("0,0,1,1,1\n1,1,1,2,1\n").unwrap();
    let mut side = data.metadata;
    side["csv_sha256"] = json!("different");
    assert!(Series::parse(data.raw, Some(serde_json::to_vec(&side).unwrap()), false).is_err());
}

#[test]
fn region_representatives_keep_absolute_frame_indices_and_positive_weights() {
    let d = Arc::new(
        paired("12,0,0,0,1\n14,1,0,0,0\n16,2,0.2,0.2,3\n18,3,0.8,0.8,1\n20,4,1,1,0\n").unwrap(),
    );
    let mut s = Settings::initial(&d);
    s.first = 1;
    s.last = 3;
    s.x.bins = 2;
    s.y.bins = 2;
    s.a = parse_region("0,0,0,0").unwrap();
    s.b = parse_region("1,1,1,1").unwrap();
    s.compare = true;
    let study = Study::new(d, s, &AtomicBool::new(false)).unwrap();
    let r = study.regions.unwrap();
    assert_eq!((r.frames.a, r.frames.b), (Some(16), Some(18)));
    assert!((r.comparison.delta_f_kbt.unwrap() - 3f64.ln()).abs() < 1e-12);
}

#[test]
fn two_rotor_profile_roundtrips_with_an_explicit_boundary_and_null_gaps() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("example");
    let cli = Cli::try_parse_from([
        "particle-dance",
        "landscape",
        "--example",
        "--bootstrap",
        "50",
        "--block-size",
        "1",
        "--out",
        path.to_str().unwrap(),
    ])
    .unwrap();
    let Some(Command::Landscape(args)) = cli.command else {
        panic!("expected landscape")
    };
    run(*args).unwrap();
    let raw = fs::read(path.join("landscape.json")).unwrap();
    let doc: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(doc["surface"]["count"], 36000);
    assert_eq!(doc["metadata"]["time_kind"], "index");
    assert_eq!(doc["regions"]["a"]["x_start"], 33);
    let comp = &doc["regions"]["comparison"];
    assert_eq!(comp["interval"]["valid"], 50);
    assert!((comp["a"]["probability"].as_f64().unwrap() - 0.1795833333).abs() < 1e-8);
    assert!((comp["b"]["probability"].as_f64().unwrap() - 0.1289166667).abs() < 1e-8);
    assert_eq!(
        doc["sha256"],
        sha256_file(&path.join("paired.csv")).unwrap()
    );
    let input = Series::load(Some(&path.join("paired.csv"))).unwrap();
    let s = Settings::initial(&input);
    assert!(s.compare && s.x.periodic && s.y.periodic);
    let copy = Study::new(Arc::new(input), s, &AtomicBool::new(false)).unwrap();
    assert!(export::write(&copy, &path, None).is_err());
    assert_eq!(fs::read(path.join("landscape.json")).unwrap(), raw);
    assert!(fs::read_to_string(path.join("index.html"))
        .unwrap()
        .contains("particle-landscape/1"));
    assert_eq!(
        fs::read_to_string(path.join("cells.csv"))
            .unwrap()
            .lines()
            .count(),
        1297
    );
    assert_eq!(
        fs::read_to_string(path.join("marginals.csv"))
            .unwrap()
            .lines()
            .count(),
        73
    );
}

#[test]
fn cli_and_gui_accept_explicit_landscapes_only() {
    for bad in [
        "p landscape --out a",
        "p landscape input.csv --example --out a",
        "p landscape input.csv --region-a 1,2,3,4 --out a",
        "p gui --landscape --umbrella",
        "p gui --landscape --energy",
        "p gui --landscape --preset abc",
    ] {
        assert!(
            Cli::try_parse_from(bad.split_whitespace()).is_err(),
            "{bad}"
        );
    }
    for good in [
        "p gui --landscape --lang zh",
        "p landscape input.csv --x-range -180 180 --periodic-x --out analysis",
    ] {
        assert!(
            Cli::try_parse_from(good.split_whitespace()).is_ok(),
            "{good}"
        );
    }
}

#[test]
fn raw_labels_cannot_break_out_of_the_html_payload() {
    let mut d = paired("0,0,0,1,1\n1,1,1,1,1\n").unwrap();
    d.metadata["source"] = json!("</script><script>bad()</script>");
    let s = Settings::initial(&d);
    let study = Study::new(Arc::new(d), s, &AtomicBool::new(false)).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let file = export::save_new(&study, tmp.path(), None).unwrap();
    let html = fs::read_to_string(file).unwrap();
    assert!(!html.contains("<script>bad()"));
    assert!(!html.contains("__LANDSCAPE_DATA__"));
}
