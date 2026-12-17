#![allow(clippy::too_many_lines)]

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use serde_json::Value;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_particle-hive-rs")
}

fn run_cli(args: &[String]) -> Output {
    Command::new(bin())
        .args(args)
        .output()
        .expect("failed to execute particle-hive-rs")
}

fn write_2d_ions(path: &Path) {
    let mut s = String::new();
    for t in 0..4 {
        s.push_str("2\n");
        s.push_str(&format!(
            "Lattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"T T F\" Properties=id:I:1:species:S:1:pos:R:3:unwrapped_pos:R:3:velo:R:3 Step={t} Time={}\n",
            t as f64 * 0.5
        ));
        let ax = 9.5 - (t % 2) as f64 * 0.8;
        let ux = ax + t as f64 * 0.4;
        s.push_str(&format!("9 A {ax} 0 0 {ux} 0 0 1 0 0\n"));
        s.push_str(&format!(
            "2 B 0.5 0 0 {} 0 0 -0.5 0 0\n",
            0.5 - t as f64 * 0.1
        ));
    }
    fs::write(path, s).unwrap();
}

fn write_3d_silicon(path: &Path) {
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
            let dx = if idx == 1 { t as f64 * 0.05 } else { 0.0 };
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

fn dir_entries(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

struct SubcommandCase {
    name: &'static str,
    valid_args: Vec<String>,
    invalid_args: Vec<String>,
    missing_input_args: Vec<String>,
    expected_csv_header_prefix: &'static str,
}

fn build_cases(ions: &Path, silicon: &Path, missing: &Path) -> Vec<SubcommandCase> {
    let ions = ions.to_str().unwrap().to_string();
    let silicon = silicon.to_str().unwrap().to_string();
    let missing = missing.to_str().unwrap().to_string();

    vec![
        SubcommandCase {
            name: "contact-survival",
            valid_args: vec![
                "trajectory".into(),
                "contact-survival".into(),
                ions.clone(),
                "--tracer".into(),
                "A".into(),
                "--site".into(),
                "B".into(),
                "--cutoff".into(),
                "1.5".into(),
                "--max-lag".into(),
                "2".into(),
            ],
            invalid_args: vec![
                "trajectory".into(),
                "contact-survival".into(),
                ions.clone(),
                "--tracer".into(),
                "A".into(),
                "--site".into(),
                "B".into(),
                "--cutoff".into(),
                "0.0".into(),
            ],
            missing_input_args: vec![
                "trajectory".into(),
                "contact-survival".into(),
                missing.clone(),
                "--tracer".into(),
                "A".into(),
                "--site".into(),
                "B".into(),
                "--cutoff".into(),
                "1.5".into(),
            ],
            expected_csv_header_prefix: "lag_frames,lag_time,origins,",
        },
        SubcommandCase {
            name: "charge-transport",
            valid_args: vec![
                "trajectory".into(),
                "charge-transport".into(),
                ions.clone(),
                "--charge".into(),
                "A=1".into(),
                "--charge".into(),
                "B=-1".into(),
                "--kbt".into(),
                "0.5".into(),
                "--max-lag".into(),
                "2".into(),
            ],
            invalid_args: vec![
                "trajectory".into(),
                "charge-transport".into(),
                ions.clone(),
                "--charge".into(),
                "A=1".into(),
                "--charge".into(),
                "B=-1".into(),
                "--kbt".into(),
                "0.0".into(),
            ],
            missing_input_args: vec![
                "trajectory".into(),
                "charge-transport".into(),
                missing.clone(),
                "--charge".into(),
                "A=1".into(),
                "--charge".into(),
                "B=-1".into(),
                "--kbt".into(),
                "0.5".into(),
            ],
            expected_csv_header_prefix: "lag_frames,lag_time,origins,dimensions,",
        },
        SubcommandCase {
            name: "tracer-dynamics",
            valid_args: vec![
                "trajectory".into(),
                "tracer-dynamics".into(),
                ions.clone(),
                "--species".into(),
                "A".into(),
                "--max-lag".into(),
                "2".into(),
            ],
            invalid_args: vec![
                "trajectory".into(),
                "tracer-dynamics".into(),
                ions.clone(),
                "--species".into(),
                "UNKNOWN".into(),
            ],
            missing_input_args: vec![
                "trajectory".into(),
                "tracer-dynamics".into(),
                missing.clone(),
                "--species".into(),
                "A".into(),
            ],
            expected_csv_header_prefix: "lag_frames,lag_time,origins,particles,",
        },
        SubcommandCase {
            name: "structure-factor",
            valid_args: vec![
                "trajectory".into(),
                "structure-factor".into(),
                ions.clone(),
                "--k-max".into(),
                "3.0".into(),
                "--bins".into(),
                "16".into(),
            ],
            invalid_args: vec![
                "trajectory".into(),
                "structure-factor".into(),
                ions,
                "--species".into(),
                "UNKNOWN".into(),
            ],
            missing_input_args: vec![
                "trajectory".into(),
                "structure-factor".into(),
                missing.clone(),
                "--k-max".into(),
                "3.0".into(),
            ],
            expected_csv_header_prefix: "k_min,k_max,k_mean,modes,",
        },
        SubcommandCase {
            name: "silicon-order",
            valid_args: vec![
                "trajectory".into(),
                "silicon-order".into(),
                silicon.clone(),
                "--species".into(),
                "Si".into(),
                "--cutoff".into(),
                "2.5".into(),
            ],
            invalid_args: vec![
                "trajectory".into(),
                "silicon-order".into(),
                silicon,
                "--species".into(),
                "Si".into(),
                "--cutoff".into(),
                "0.0".into(),
            ],
            missing_input_args: vec![
                "trajectory".into(),
                "silicon-order".into(),
                missing,
                "--species".into(),
                "Si".into(),
                "--cutoff".into(),
                "2.5".into(),
            ],
            expected_csv_header_prefix: "step,time,particles,mean_tetrahedral_q,",
        },
    ]
}

#[test]
fn missing_input_preserves_existing_out_file_for_all_five_subcommands() {
    let dir = tempfile::tempdir().unwrap();
    let ions = dir.path().join("ions.xyz");
    let silicon = dir.path().join("silicon.xyz");
    let missing = dir.path().join("does-not-exist.xyz");
    write_2d_ions(&ions);
    write_3d_silicon(&silicon);

    let sentinel = b"existing-analysis-data\n";
    for case in build_cases(&ions, &silicon, &missing) {
        for format in ["csv", "json"] {
            let sub_dir = dir.path().join(format!("missing_{}_{format}", case.name));
            fs::create_dir_all(&sub_dir).unwrap();
            let out_path = sub_dir.join(format!("results.{format}"));
            fs::write(&out_path, sentinel).unwrap();

            let mut args = case.missing_input_args.clone();
            args.extend([
                "--format".into(),
                format.into(),
                "--out".into(),
                out_path.to_str().unwrap().into(),
            ]);

            let output = run_cli(&args);
            assert!(
                !output.status.success(),
                "{} ({format}) unexpectedly succeeded on missing input",
                case.name
            );
            assert_eq!(
                fs::read(&out_path).unwrap(),
                sentinel,
                "{} ({format}) modified existing --out file",
                case.name
            );
            assert_eq!(
                dir_entries(&sub_dir),
                vec![format!("results.{format}")],
                "{} ({format}) left orphaned files behind",
                case.name
            );
        }
    }
}

#[test]
fn invalid_params_with_provenance_emit_nothing_to_disk_or_stdout() {
    let dir = tempfile::tempdir().unwrap();
    let ions = dir.path().join("ions.xyz");
    let silicon = dir.path().join("silicon.xyz");
    let missing = dir.path().join("missing.xyz");
    write_2d_ions(&ions);
    write_3d_silicon(&silicon);

    let sentinel = b"do-not-truncate-me\n";
    for case in build_cases(&ions, &silicon, &missing) {
        // 1. Non-existent --out inside a non-existent parent directory: nothing created.
        let nested_parent = dir.path().join(format!("unused_{}", case.name));
        let nested_out = nested_parent.join("sub").join("out.csv");
        let mut args = case.invalid_args.clone();
        args.extend([
            "--with-provenance".into(),
            "--out".into(),
            nested_out.to_str().unwrap().into(),
        ]);
        let output = run_cli(&args);
        assert!(
            !output.status.success(),
            "{} unexpectedly succeeded on invalid params",
            case.name
        );
        assert!(
            !nested_out.exists(),
            "{} created output file on invalid params",
            case.name
        );
        assert!(
            !nested_parent.exists(),
            "{} created unused parent directory on invalid params",
            case.name
        );

        // 2. Existing --out file: preserved byte-for-byte, no temp files.
        let existing_dir = dir.path().join(format!("existing_{}", case.name));
        fs::create_dir_all(&existing_dir).unwrap();
        let existing_out = existing_dir.join("out.csv");
        fs::write(&existing_out, sentinel).unwrap();
        let mut existing_args = case.invalid_args.clone();
        existing_args.extend([
            "--with-provenance".into(),
            "--out".into(),
            existing_out.to_str().unwrap().into(),
        ]);
        let output = run_cli(&existing_args);
        assert!(!output.status.success());
        assert_eq!(
            fs::read(&existing_out).unwrap(),
            sentinel,
            "{} modified existing --out file on invalid params",
            case.name
        );
        assert_eq!(dir_entries(&existing_dir), vec!["out.csv"]);

        // 3. Omitted --out (stdout): zero bytes written to stdout.
        let mut stdout_args = case.invalid_args.clone();
        stdout_args.push("--with-provenance".into());
        let output = run_cli(&stdout_args);
        assert!(!output.status.success());
        assert!(
            output.stdout.is_empty(),
            "{} leaked bytes to stdout on error: {:?}",
            case.name,
            String::from_utf8_lossy(&output.stdout)
        );
    }
}

#[test]
fn valid_runs_atomically_replace_existing_out_files_for_all_five_subcommands() {
    let dir = tempfile::tempdir().unwrap();
    let ions = dir.path().join("ions.xyz");
    let silicon = dir.path().join("silicon.xyz");
    let missing = dir.path().join("missing.xyz");
    write_2d_ions(&ions);
    write_3d_silicon(&silicon);

    let stale = b"stale-previous-output\n";
    for case in build_cases(&ions, &silicon, &missing) {
        // 1. CSV with provenance replacing existing file
        let csv_dir = dir.path().join(format!("valid_csv_{}", case.name));
        fs::create_dir_all(&csv_dir).unwrap();
        let csv_out = csv_dir.join("out.csv");
        fs::write(&csv_out, stale).unwrap();

        let mut csv_args = case.valid_args.clone();
        csv_args.extend([
            "--with-provenance".into(),
            "--out".into(),
            csv_out.to_str().unwrap().into(),
        ]);
        let output = run_cli(&csv_args);
        assert!(
            output.status.success(),
            "{} CSV failed: {}",
            case.name,
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.stdout.is_empty());
        let text = fs::read_to_string(&csv_out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert!(
            lines[0].starts_with(&format!(
                "# command: particle-hive-rs trajectory {}",
                case.name
            )),
            "{} missing provenance header: {:?}",
            case.name,
            lines.first()
        );
        let header = lines
            .iter()
            .find(|line| !line.starts_with("# "))
            .expect("missing CSV header after provenance");
        assert!(
            header.starts_with(case.expected_csv_header_prefix),
            "{} unexpected CSV header: {header}",
            case.name
        );
        assert_eq!(dir_entries(&csv_dir), vec!["out.csv"]);

        // 2. JSON replacing existing file
        let json_dir = dir.path().join(format!("valid_json_{}", case.name));
        fs::create_dir_all(&json_dir).unwrap();
        let json_out = json_dir.join("out.json");
        fs::write(&json_out, stale).unwrap();

        let mut json_args = case.valid_args.clone();
        json_args.extend([
            "--format".into(),
            "json".into(),
            "--out".into(),
            json_out.to_str().unwrap().into(),
        ]);
        let output = run_cli(&json_args);
        assert!(
            output.status.success(),
            "{} JSON failed: {}",
            case.name,
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.stdout.is_empty());
        let parsed: Value = serde_json::from_str(&fs::read_to_string(&json_out).unwrap()).unwrap();
        assert_eq!(parsed["analysis"], case.name);
        assert_eq!(parsed["provenance"]["replicate_count"], 1);
        assert_eq!(dir_entries(&json_dir), vec!["out.json"]);
    }
}
