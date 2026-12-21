use super::*;
use crate::cli::Cli;
use clap::Parser;
use std::fs;

#[test]
fn startup_shortcuts_and_workspace_conflicts() {
    let gui = Cli::try_parse_from(["particle-dance", "--energy"])
        .unwrap()
        .gui;
    assert_eq!(gui.energy, Some(Mode::Hydrogen));
    assert!(Cli::try_parse_from([
        "particle-dance",
        "gui",
        "--energy",
        "battery",
        "--lang",
        "zh"
    ])
    .is_ok());
    for option in ["--zao", "--lab", "--bundle", "--ui-demo"] {
        assert!(
            Cli::try_parse_from(["particle-dance", "gui", "--energy", "her", option, "x"]).is_err()
        );
    }
    assert!(Cli::try_parse_from(["particle-dance", "--energy-csv", "data.csv"]).is_err());
}

#[test]
fn embedded_examples_export_even_without_source_tree() {
    let root = tempfile::tempdir().unwrap();
    for mode in Mode::ALL {
        let result = analyze(mode, None, Settings::default(), UiLang::En).unwrap();
        assert_eq!(result["synthetic"], true);
        let first = export::export_new(root.path(), mode, &result, UiLang::Zh).unwrap();
        let second = export::export_new(root.path(), mode, &result, UiLang::En).unwrap();
        assert_ne!(first, second);
        assert!(export::write(&first, mode, &result, UiLang::En).is_err());
        let localized: Value =
            serde_json::from_slice(&fs::read(first.join("results.json")).unwrap()).unwrap();
        assert_eq!(localized["lang"], "zh");
        assert_eq!(result["lang"], "en");
        let html = fs::read_to_string(first.join("index.html")).unwrap();
        assert!(!html.contains("__ENERGY_DATA__"));
        assert!(html.contains(result["source_sha256"].as_str().unwrap()));
        assert_eq!(
            fs::read_to_string(first.join("SHA256SUMS.txt"))
                .unwrap()
                .lines()
                .count(),
            4
        );
    }
}

#[test]
fn input_labels_remain_data() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.csv");
    let key = "=1+2</script><script>bad()";
    fs::write(
        &path,
        format!("condition,cell_id,cycle,discharge_ah\n{key},a,1,2\n{key},a,5,1.5\n"),
    )
    .unwrap();
    let result = analyze(Mode::Battery, Some(&path), Settings::default(), UiLang::En).unwrap();
    let report = export::export_new(dir.path(), Mode::Battery, &result, UiLang::En).unwrap();
    assert!(!fs::read_to_string(report.join("index.html"))
        .unwrap()
        .contains(key));
    assert!(fs::read_to_string(report.join("summary.csv"))
        .unwrap()
        .contains("'=1+2"));
    assert_eq!(result["cells"][0]["condition"], key);
}

#[test]
fn native_header_and_row_checks() {
    for data in [
        "condition,cell_id,cycle,discharge_ah\na,b,1,2\n\na,b,2,2",
        "condition,cell_id,cycle,cycle,discharge_ah\na,b,1,2,3",
        "condition,cell_id,cycle,voltage\na,b,1,2",
        "condition,cell_id,cycle,discharge_ah\na,b,1",
        "condition,cell_id,cycle,discharge_ah\n",
    ] {
        assert!(read_csv(Mode::Battery, data).is_err());
    }
}
