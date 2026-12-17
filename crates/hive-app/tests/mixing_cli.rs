#![allow(clippy::too_many_lines)]

use std::{
    fs,
    process::{Command, Output},
};

fn mixing(path: &str, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_particle-hive-rs"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(["trajectory", "mixing", path, "--cutoff", "3.6"])
        .args(args)
        .output()
        .unwrap()
}
const DEMIX: &str = "../../docs/phase-gallery/frames/colloid-demixing.xyz.gz";
fn stdout(out: Output) -> String {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn step_windows_strides_and_pair_outputs_agree() {
    let csv = stdout(mixing(
        DEMIX,
        &["--pairs", "--start-step", "1", "--stop-step", "2000"],
    ));
    assert_eq!(csv.lines().count(), 4);
    assert!(csv.contains(",A,B,256,256,122,963,"));
    let summary = stdout(mixing(DEMIX, &["--every", "2"]));
    assert_eq!(summary.lines().count(), 3);
    let json = stdout(mixing(DEMIX, &["--every", "2", "--format", "json"]));
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(v["frames"][1]["step"], 12000);
    assert_eq!(v["frames"][1]["unlike"], 11);
    for options in [
        vec!["--every", "0"],
        vec!["--format", "html", "--pairs"],
        vec!["--start-step", "12001"],
    ] {
        assert!(!mixing(DEMIX, &options).status.success());
    }
}

#[test]
fn html_escapes_species_preserves_large_steps_and_refuses_overwrite() {
    let tmp = tempfile::tempdir().unwrap();
    let xyz = tmp.path().join("input.xyz");
    fs::write(
        &xyz,
        "2\nLattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"T T F\" Properties=species:S:1:pos:R:3:id:I:1 Step=9007199254740993 Time=1.25\n</script>& 0 0 0 1\nB 1 0 0 2\n",
    )
    .unwrap();
    let report = tmp.path().join("report.html");
    let args = ["--format", "html", "--out", report.to_str().unwrap()];
    assert!(stdout(mixing(xyz.to_str().unwrap(), &args)).is_empty());
    let html = fs::read_to_string(&report).unwrap();
    assert!(html.contains(r#"\u003c/script\u003e\u0026"#));
    assert!(!html.contains("</script>&"));
    assert!(html.contains("base-uri 'none'"));
    assert!(html.contains("form-action 'none'"));
    assert!(html.contains("--hive-bg:"));
    assert!(!html.contains("http://"));
    assert!(!html.contains("https://"));
    assert!(html.contains(r#""step":"9007199254740993""#));
    assert!(!mixing(DEMIX, &args).status.success());
    assert_eq!(fs::read_to_string(&report).unwrap(), html);
}

#[test]
fn html_meets_keyboard_scrolling_contrast_and_table_semantics() {
    let html = stdout(mixing(DEMIX, &["--every", "2", "--format", "html"]));
    assert!(html.contains(
        r#"<div id="pairScroll" class="scroll" tabindex="0" role="region" aria-label="Contact pairs">"#
    ));
    assert!(html.contains(
        r#"<div id="speciesScroll" class="scroll" tabindex="0" role="region" aria-label="Composition">"#
    ));
    assert!(html.contains(r#"$("pairScroll").setAttribute("aria-label",t("pairs"));"#));
    assert!(html.contains(r#"$("speciesScroll").setAttribute("aria-label",t("species"));"#));
    assert!(!html.contains("#b6cbd6"));
    assert!(html.contains("--hive-border-strong: #6e8692;"));
    assert!(html.contains(
        r#"<div class="row chartHead"><h2 id="metric"></h2><div class="legend"><span data-t="observed"></span><span id="ref" data-t="random"></span></div></div>"#
    ));
    let chart_head_end = html
        .find(r#"<div class="row chartHead">"#)
        .and_then(|start| {
            html[start..]
                .find("</div></div>")
                .map(|offset| start + offset)
        })
        .expect("closed .chartHead div");
    let canvas_start = html.find(r#"<canvas id="chart""#).expect("chart canvas");
    assert!(chart_head_end < canvas_start);
    assert!(html.contains(r#"<caption class="sr-only" data-t="pairs"></caption>"#));
    assert!(html.contains(r#"<caption class="sr-only" data-t="species"></caption>"#));
    assert!(html.contains(r#"<th scope="col" data-t="pair"></th>"#));
    assert!(html.contains(r#"<th scope="col" data-t="name"></th>"#));
    assert!(html.contains(r#"cell.scope="row""#));
    assert!(html.contains("thead th{"));
}
