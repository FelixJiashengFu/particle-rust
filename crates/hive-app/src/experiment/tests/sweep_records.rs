//! What a finished sweep says about its runs: their length, the GPU and what went wrong.

use super::super::sweep::condition_warnings;
use super::super::*;
use clap::Parser;

fn read_json(path: PathBuf) -> Value {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

fn args(dir: &Path) -> SweepArgs {
    SweepArgs {
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
        },
        set: vec!["simulation.count=100".to_string()],
        seeds: Some(vec![1, 2]),
        steps: 40,
        out_dir: dir.to_path_buf(),
        ..Default::default()
    }
}

/// Conditions with different time steps have runs of different lengths, and the readers check them.
#[test]
fn paired_sweep_reads_conditions_of_different_length() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("sweep");
    cmd_sweep(SweepArgs {
        params: vec!["simulation.dT=0.002,0.004,0.001".to_string()],
        time: Some(0.16),
        ..args(&dir)
    })
    .unwrap();

    for file in [SWEEP_SUMMARY_FILENAME, "manifest.json"] {
        let study = read_json(dir.join(file));
        assert_eq!(study["steps"], 160, "{file}");
        let conditions = study["conditions"].as_array().unwrap();
        let lengths: Vec<_> = conditions.iter().map(|c| c["steps"].as_u64()).collect();
        assert_eq!(lengths, [Some(80), Some(40), None], "{file}");
    }
    let html = fs::read_to_string(dir.join("index.html")).unwrap();
    assert!(html.contains("\"steps\":\"40–160\""));

    #[derive(Parser)]
    struct Paired {
        #[command(flatten)]
        args: crate::paired_sweep::Args,
    }
    let out = tmp.path().join("paired.json");
    let paired = Paired::parse_from([
        "paired-sweep",
        dir.to_str().unwrap(),
        "--baseline=2",
        "--all-conditions",
        "--metric=statistics.thermo.temperature.mean",
        "--out",
        out.to_str().unwrap(),
    ]);
    crate::paired_sweep::run(paired.args).unwrap();
    assert_eq!(read_json(out)["comparison_count"], 2);
    let metric = "statistics.thermo.temperature.mean";
    hive_analytics::sweep::compare_paired_sweep(&dir, 0, 1, metric).unwrap();
}

#[test]
fn a_gpu_sweep_names_its_gpu_and_a_cpu_sweep_none() {
    let config = hive_core::find_preset("01_morse_liquids").unwrap().yaml;
    let config = hive_core::parse_yaml_config(config).unwrap();
    let gpu = GpuSimulation::new_headless(&config, 1).ok();
    let tmp = tempfile::tempdir().unwrap();
    for backend in [BackendChoice::Cpu, BackendChoice::Gpu] {
        if backend == BackendChoice::Gpu && gpu.is_none() {
            eprintln!("Skipping the GPU sweep: no adapter");
            return;
        }
        let dir = tmp.path().join(format!("{backend:?}"));
        cmd_sweep(SweepArgs {
            backend,
            ..args(&dir)
        })
        .unwrap();
        let expected = match (backend, &gpu) {
            (BackendChoice::Gpu, Some(gpu)) => json!(gpu.adapter_name()),
            _ => Value::Null,
        };
        for file in [SWEEP_SUMMARY_FILENAME, "manifest.json"] {
            let found = &read_json(dir.join(file))["execution"]["gpu_adapter"];
            match expected.as_str() {
                Some(name) => assert!(found.as_str().unwrap().starts_with(name), "{found}"),
                None => assert!(found.is_null(), "{found}"),
            }
        }
    }
}

#[test]
fn unreliable_conditions_are_named_with_their_parameters_and_counted_beyond_twenty() {
    let condition = |index: usize| -> ManifestCondition {
        let mut caveats = summarize_caveats([]);
        caveats.total_runs = 2;
        caveats.unstable_runs = index % 2;
        if index == 1 {
            caveats.unconverged_observables = vec!["pressure".to_string()];
        }
        serde_json::from_value(json!({
            "condition_index": index,
            "params": { "simulation.targetVelocity": index },
            "caveats": caveats,
        }))
        .unwrap()
    };
    let few: Vec<_> = (0..3).map(condition).collect();
    let warnings = condition_warnings(&few);
    assert_eq!(warnings.len(), 2, "{warnings:?}");
    let label = "condition 1 (simulation.targetVelocity=1): ";
    assert!(warnings.iter().all(|w| w.starts_with(label)));
    assert!(warnings[0].contains("1/2 run(s) are unstable"));
    assert!(warnings[1].contains("[pressure]"));

    let many: Vec<_> = (0..100).map(condition).collect();
    let warnings = condition_warnings(&many);
    assert_eq!(warnings.len(), 22);
    assert!(
        warnings[21].starts_with("30 more condition(s)"),
        "{}",
        warnings[21]
    );
}
