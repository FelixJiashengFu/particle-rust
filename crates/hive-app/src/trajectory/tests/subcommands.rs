use std::fs;
use std::path::Path;

use serde_json::{json, Value};

use super::super::{run, Analysis, OutputFormat, Window};

use tempfile::TempDir;

fn write_2d_ions(path: &Path, shift: f64) {
    let mut s = String::new();
    for t in 0..4 {
        s.push_str("2\n");
        s.push_str(&format!(
            "Lattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"T T F\" Properties=id:I:1:species:S:1:pos:R:3:unwrapped_pos:R:3:velo:R:3 Step={t} Time={}\n",
            t as f64 * 0.5
        ));
        let ax = 9.5 - (t % 2) as f64 * (0.8 + shift);
        let ux = ax + t as f64 * (0.4 + shift);
        s.push_str(&format!("9 A {ax} 0 0 {ux} 0 0 {} 0 0\n", 1.0 + shift));
        s.push_str(&format!(
            "2 B 0.5 0 0 {} 0 0 {} 0 0\n",
            0.5 - t as f64 * 0.1,
            -0.5
        ));
    }
    fs::write(path, s).unwrap();
}

fn write_3d_silicon(path: &Path, jitter: f64) {
    let mut s = String::new();
    let base = [
        (0.0, 0.0, 0.0),
        (1.0, 1.0, 1.0),
        (1.0, -1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
    ];
    for t in 0..3 {
        s.push_str("5\n");
        s.push_str(&format!(
            "Lattice=\"12 0 0 0 12 0 0 0 12\" pbc=\"T T T\" Properties=id:I:1:species:S:1:pos:R:3 Step={t} Time={}\n",
            t as f64
        ));
        for (idx, &(x, y, z)) in base.iter().enumerate() {
            let dx = if idx == 1 { t as f64 * jitter } else { 0.0 };
            s.push_str(&format!(
                "{} Si {} {} {}\n",
                idx + 1,
                x + 6.0 + dx,
                y + 6.0,
                z + 6.0
            ));
        }
    }
    fs::write(path, s).unwrap();
}

#[test]
fn csv_with_provenance_prepends_comment_lines() {
    let dir = TempDir::new().unwrap();
    let traj = dir.path().join("ions.xyz");
    let out = dir.path().join("out.csv");
    write_2d_ions(&traj, 0.0);

    run(Analysis::ContactSurvival {
        window: Window {
            trajectories: vec![traj],
            start_step: 0,
            stop_step: None,
            out: Some(out.clone()),
            format: OutputFormat::Csv,
            with_provenance: true,
            omit_curves: false,
        },
        tracer: "A".into(),
        site: "B".into(),
        cutoff: 1.5,
        max_lag: Some(2),
    })
    .unwrap();

    let text = fs::read_to_string(&out).unwrap();
    let lines: Vec<_> = text.lines().collect();
    assert!(lines[0].starts_with("# command: particle-hive-rs trajectory contact-survival"));
    assert!(lines.iter().any(|l| l.starts_with("# inputs:")));
    assert!(lines.iter().any(|l| l.starts_with("# step_window:")));
    assert!(lines.iter().any(|l| l.starts_with("# params:")));
    let header = lines.iter().find(|l| !l.starts_with("# ")).unwrap();
    assert!(header.starts_with("lag_frames,lag_time,origins,"));
}

#[test]
fn multi_replicate_json_summaries_all_subcommands() {
    let dir = TempDir::new().unwrap();
    let r1 = dir.path().join("ions_s1.xyz");
    let r2 = dir.path().join("ions_s2.xyz");
    write_2d_ions(&r1, 0.0);
    write_2d_ions(&r2, 0.25);

    // 1. ContactSurvival
    let out_cs = dir.path().join("cs.json");
    run(Analysis::ContactSurvival {
        window: Window {
            trajectories: vec![r1.clone(), r2.clone()],
            start_step: 0,
            stop_step: None,
            out: Some(out_cs.clone()),
            format: OutputFormat::Json,
            with_provenance: false,
            omit_curves: false,
        },
        tracer: "A".into(),
        site: "B".into(),
        cutoff: 1.5,
        max_lag: Some(2),
    })
    .unwrap();
    let cs: Value = serde_json::from_str(&fs::read_to_string(&out_cs).unwrap()).unwrap();
    assert_eq!(cs["provenance"]["replicate_count"], json!(2));
    assert_eq!(cs["summary"]["continuous_residence_time"]["n"], json!(2));
    assert!(cs["summary"]["endpoint_retention"]["mean"].is_number());
    assert!(cs["replicates"][0]["curve"].is_array());

    // 2. ChargeTransport
    let out_ct = dir.path().join("ct.json");
    run(Analysis::ChargeTransport {
        window: Window {
            trajectories: vec![r1.clone(), r2.clone()],
            start_step: 0,
            stop_step: None,
            out: Some(out_ct.clone()),
            format: OutputFormat::Json,
            with_provenance: false,
            omit_curves: true,
        },
        charge: vec!["A=1".into(), "B=-1".into()],
        kbt: 0.5,
        max_lag: Some(2),
    })
    .unwrap();
    let ct: Value = serde_json::from_str(&fs::read_to_string(&out_ct).unwrap()).unwrap();
    assert_eq!(
        ct["provenance"]["plateau_window"]["rule"],
        json!("upper_half_of_lag_grid")
    );
    assert_eq!(ct["summary"]["plateau_sigma_collective"]["n"], json!(2));
    assert!(ct["summary"]["plateau_sigma_collective"]["sd"].is_number());
    assert!(ct["summary"]["plateau_sigma_collective"]["sem"].is_number());
    assert!(ct["summary"]["haven_ratio"]["mean"].is_number());
    assert!(ct["replicates"][0].get("curve").is_none());

    // 3. TracerDynamics
    let out_td = dir.path().join("td.json");
    run(Analysis::TracerDynamics {
        window: Window {
            trajectories: vec![r1.clone(), r2.clone()],
            start_step: 0,
            stop_step: None,
            out: Some(out_td.clone()),
            format: OutputFormat::Json,
            with_provenance: false,
            omit_curves: false,
        },
        species: "A".into(),
        max_lag: Some(2),
    })
    .unwrap();
    let td: Value = serde_json::from_str(&fs::read_to_string(&out_td).unwrap()).unwrap();
    assert_eq!(
        td["provenance"]["plateau_window"]["rule"],
        json!("upper_half_of_lag_grid")
    );
    assert_eq!(td["summary"]["plateau_diffusion_msd"]["n"], json!(2));
    assert_eq!(td["summary"]["vacf_running_diffusion"]["n"], json!(2));
    assert_eq!(td["summary"]["peak_alpha2"]["n"], json!(2));

    // 4. StructureFactor
    let out_sf = dir.path().join("sf.json");
    run(Analysis::StructureFactor {
        window: Window {
            trajectories: vec![r1, r2],
            start_step: 0,
            stop_step: None,
            out: Some(out_sf.clone()),
            format: OutputFormat::Json,
            with_provenance: false,
            omit_curves: false,
        },
        species: None,
        k_max: Some(3.0),
        bins: 16,
        per_mode: false,
    })
    .unwrap();
    let sf: Value = serde_json::from_str(&fs::read_to_string(&out_sf).unwrap()).unwrap();
    assert_eq!(sf["summary"]["peak_k"]["n"], json!(2));
    assert_eq!(sf["summary"]["peak_s_k"]["n"], json!(2));

    // 5. SiliconOrder
    let si1 = dir.path().join("si1.xyz");
    let si2 = dir.path().join("si2.xyz");
    write_3d_silicon(&si1, 0.05);
    write_3d_silicon(&si2, 0.15);
    let out_si = dir.path().join("si.json");
    run(Analysis::SiliconOrder {
        window: Window {
            trajectories: vec![si1, si2],
            start_step: 0,
            stop_step: None,
            out: Some(out_si.clone()),
            format: OutputFormat::Json,
            with_provenance: false,
            omit_curves: false,
        },
        species: "Si".into(),
        cutoff: 2.5,
        per_site: false,
    })
    .unwrap();
    let si: Value = serde_json::from_str(&fs::read_to_string(&out_si).unwrap()).unwrap();
    assert_eq!(si["summary"]["mean_tetrahedral_q"]["n"], json!(2));
    assert_eq!(si["summary"]["mean_coordination"]["n"], json!(2));
    assert_eq!(si["summary"]["four_neighbors_fraction"]["n"], json!(2));
    assert_eq!(si["summary"]["neighbor_exchange_rate"]["n"], json!(2));
}

#[test]
fn rejects_mismatched_replicates_and_multi_file_csv() {
    let dir = TempDir::new().unwrap();
    let a = dir.path().join("a.xyz");
    let b = dir.path().join("b.xyz");
    write_2d_ions(&a, 0.0);
    write_3d_silicon(&b, 0.1);

    let err = run(Analysis::StructureFactor {
        window: Window {
            trajectories: vec![a.clone(), b],
            start_step: 0,
            stop_step: None,
            out: None,
            format: OutputFormat::Json,
            with_provenance: false,
            omit_curves: true,
        },
        species: None,
        k_max: Some(2.0),
        bins: 8,
        per_mode: false,
    })
    .unwrap_err();
    assert!(err.to_string().contains("dimension mismatch"));

    let csv_err = run(Analysis::StructureFactor {
        window: Window {
            trajectories: vec![a.clone(), a],
            start_step: 0,
            stop_step: None,
            out: None,
            format: OutputFormat::Csv,
            with_provenance: false,
            omit_curves: false,
        },
        species: None,
        k_max: Some(2.0),
        bins: 8,
        per_mode: false,
    })
    .unwrap_err();
    assert!(csv_err.to_string().contains("single trajectory"));
}
