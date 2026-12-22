use super::*;
use crate::cli::{Cli, Command};
use clap::Parser;

const EXAMPLE: &str = "window,step,cv,center,kappa\n\
a,10,0.75,0.75,2\n\
a,20,0.25,0.75,2\n\
a,30,0.25,0.75,2\n\
a,40,0.25,0.75,2\n\
b,0,1.25,1.25,2\n\
b,5,1.75,1.25,2\n\
b,10,0.75,1.25,2\n\
b,15,1.75,1.25,2\n";

fn options() -> Options {
    Options {
        min: 0.,
        max: 3.,
        bins: 6,
        tolerance: 1e-10,
        max_iterations: 1000,
    }
}

#[test]
fn rejects_changed_bias_bad_grid_labels_and_headers() {
    for bad in [
        EXAMPLE.replace("a,20", "a,19"),
        EXAMPLE.replace("a,30", "a,20"),
        EXAMPLE.replace("a,20,0.25,0.75,2", "a,20,0.25,0.75,3"),
        EXAMPLE.replace("b,0", "a,0"),
        EXAMPLE.replace("a,30", "=a,30"),
        EXAMPLE.replace("b,5", "b,+5"),
        EXAMPLE.replace("kappa", "kappa_kj_mol"),
        EXAMPLE.replace("b,5,1.75", "b,5,NaN"),
        EXAMPLE.replace("a,10", "a,10,0"),
        format!("{EXAMPLE}a,50,0.25,0.75,2\n"),
    ] {
        assert!(Input::read(bad.as_bytes()).is_err(), "{bad}");
    }
}

#[test]
fn bootstrap_is_reproducible_and_never_interpolates_a_gap() {
    let data = Input::read(EXAMPLE.as_bytes()).unwrap();
    assert_eq!(data.grids[1].stride, 5);
    let w = &data.windows;
    let p = solve(w, options()).unwrap();
    let estimate =
        |block| bootstrap::estimate(w, options(), &p, 50, block, 17, &AtomicBool::new(false));
    assert!(estimate(0).is_err());
    assert!(estimate(2).is_err());
    let stats = estimate(1).unwrap();
    assert_eq!(stats, estimate(1).unwrap());
    assert!(stats.solved_with_reference < 45);
    assert_eq!(stats.intervals[5].valid, 0);
    assert!(stats.intervals.iter().all(|ci| ci.lower_kbt.is_none()));
}

#[test]
fn bootstrap_holds_the_original_reference_fixed() {
    let mut data = Input::read(EXAMPLE.as_bytes()).unwrap();
    for w in &mut data.windows {
        w.samples = w.samples.repeat(8);
    }
    let p = solve(&data.windows, options()).unwrap();
    let stats = bootstrap::estimate(
        &data.windows,
        options(),
        &p,
        50,
        3,
        7,
        &AtomicBool::new(false),
    )
    .unwrap();
    let anchor = &stats.intervals[stats.reference_bin];
    assert_eq!(anchor.valid, 50);
    let expected = p.bins[stats.reference_bin].free_energy_kbt.unwrap();
    assert!((anchor.lower_kbt.unwrap() - expected).abs() < 1e-12);
    assert!((anchor.upper_kbt.unwrap() - expected).abs() < 1e-12);
    assert!(stats.intervals.iter().any(|v| v.lower_kbt < v.upper_kbt));
}

#[test]
fn cli_requires_explicit_block_size_and_units() {
    let args = [
        "particle-dance",
        "umbrella",
        "a.csv",
        "--min",
        "-1.5",
        "--max",
        "2",
        "--out",
        "run",
    ];
    let parse = |flags: &[&str]| Cli::try_parse_from(args.iter().chain(flags));
    assert!(parse(&[]).is_err());
    assert!(parse(&["--unit", "nm", "--bootstrap", "50"]).is_err());
    assert!(parse(&["--unit", "nm", "--block-size", "1"]).is_err());
    assert!(parse(&["--unit", "nm", "--bootstrap", "10", "--block-size", "1"]).is_err());
    assert!(matches!(
        parse(&["--unit", "nm"]).unwrap().command,
        Some(Command::Umbrella(_))
    ));
}

#[test]
fn sidecar_mismatch_does_not_publish_and_existing_outputs_survive() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("data.csv");
    let output = dir.path().join("analysis");
    let sidecar = file.with_extension("csv.json");
    std::fs::write(&file, EXAMPLE).unwrap();
    let args = || Args {
        input: file.clone(),
        min: 0.,
        max: 3.,
        bins: 6,
        unit: "nm".into(),
        tolerance: 1e-8,
        max_iterations: 1000,
        bootstrap: None,
        block_size: None,
        seed: 1,
        out: output.clone(),
    };
    let meta = |hash: &str, unit: &str| {
        let src = serde_json::json!({"csv_sha256":hash,"temperature_k":300,"cv_unit":unit,
            "source":"value</script><script>alert(1)</script>"});
        std::fs::write(&sidecar, src.to_string()).unwrap();
    };
    let hash = crate::study_bundle::sha256_hex(EXAMPLE.as_bytes());
    meta("wrong", "nm");
    assert!(run(args()).is_err());
    meta(&hash, "angstrom");
    assert!(run(args()).is_err());
    assert!(!output.exists());
    meta(&hash, "nm");
    let mut incompatible: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&sidecar).unwrap()).unwrap();
    incompatible["kappa_unit"] = serde_json::json!("kJ/mol/nm^2");
    std::fs::write(&sidecar, incompatible.to_string()).unwrap();
    assert!(run(args()).is_err());
    assert!(!output.exists());
    meta(&hash, "nm");
    run(args()).unwrap();
    let html = std::fs::read_to_string(output.join("index.html")).unwrap();
    assert!(!html.contains("value</script>") && !html.contains("__WHAM_DATA__"));
    assert!(run(args()).is_err());
    for name in [
        "profile.csv",
        "overlap.csv",
        "profile.json",
        "SHA256SUMS.txt",
    ] {
        assert!(output.join(name).is_file());
    }
}
