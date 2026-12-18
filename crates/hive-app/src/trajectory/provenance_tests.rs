use std::fs;
use std::path::{Path, PathBuf};

use tempfile::TempDir;

use super::{
    run, sanitize_csv_comment_value, write_csv_provenance, Analysis, OutputFormat, Window,
};

fn write_minimal_2d_ions(path: &Path) {
    let mut s = String::new();
    for t in 0..3 {
        s.push_str("2\n");
        s.push_str(&format!(
            "Lattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"T T F\" Properties=id:I:1:species:S:1:pos:R:3 Step={t} Time={}\n",
            f64::from(t) * 0.5
        ));
        s.push_str(&format!("1 A {} 0 0\n", 1.0 + f64::from(t) * 0.1));
        s.push_str("2 B 2.0 0 0\n");
    }
    fs::write(path, s).unwrap();
}

#[cfg(unix)]
fn assert_all_provenance_lines_prefixed_and_cr_free(raw: &str, expected_header_prefix: &str) {
    assert!(
        !raw.as_bytes().contains(&b'\r'),
        "provenance CSV output must not contain raw carriage returns: {raw:?}"
    );
    let mut saw_header = false;
    for line in raw.split('\n') {
        if line.starts_with(expected_header_prefix) {
            saw_header = true;
            break;
        }
        assert!(
            line.starts_with("# "),
            "every line before CSV header must start with \"# \", got: {line:?}"
        );
    }
    assert!(
        saw_header,
        "expected CSV header starting with {expected_header_prefix:?} in output:\n{raw}"
    );
}

#[test]
fn sanitize_csv_comment_value_preserves_normal_text_and_escapes_controls() {
    assert_eq!(
        sanitize_csv_comment_value("/tmp/run_01/ions.xyz"),
        "/tmp/run_01/ions.xyz"
    );
    assert_eq!(
        sanitize_csv_comment_value("species=all k_max=auto bins=32 per_mode=false"),
        "species=all k_max=auto bins=32 per_mode=false"
    );
    assert_eq!(
        sanitize_csv_comment_value("traj\n=1+1,MARKER"),
        "traj\\n=1+1,MARKER"
    );
    assert_eq!(
        sanitize_csv_comment_value("traj\r=1+1,MARKER"),
        "traj\\r=1+1,MARKER"
    );
    assert_eq!(
        sanitize_csv_comment_value("traj\r\n=1+1,MARKER"),
        "traj\\r\\n=1+1,MARKER"
    );
    assert_eq!(
        sanitize_csv_comment_value("a\0b\tc\x1bd\u{2028}e\u{2029}f"),
        "a\\0b\\tc\\u{1b}d\\u{2028}e\\u{2029}f"
    );
}

#[test]
fn write_csv_provenance_sanitizes_subcommand_inputs_and_params() {
    for sep in ["\n", "\r", "\r\n"] {
        let injected = "=1+1,MARKER";
        let window = Window {
            trajectories: vec![PathBuf::from(format!("/tmp/traj{sep}{injected}.xyz"))],
            sweep_dir: None,
            start_step: 0,
            stop_step: None,
            out: None,
            format: OutputFormat::Csv,
            with_provenance: true,
            omit_curves: false,
        };
        let subcommand = format!("structure-factor{sep}{injected}");
        let params = format!("species=A{sep}{injected} bins=16");
        let mut buf = Vec::new();
        write_csv_provenance(&mut buf, &subcommand, &window, &params).unwrap();
        let text = String::from_utf8(buf).unwrap();

        assert!(
            !text.as_bytes().contains(&b'\r'),
            "raw CR leaked for separator {sep:?}: {text:?}"
        );
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines.len(),
            5,
            "expected exactly 5 provenance comment lines"
        );
        for line in &lines {
            assert!(
                line.starts_with("# "),
                "unprefixed provenance line for separator {sep:?}: {line:?}"
            );
            assert_ne!(*line, injected);
        }
    }
}

#[cfg(unix)]
#[test]
fn write_csv_provenance_sanitizes_non_utf8_paths_with_line_breaks() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;

    let raw_path = OsString::from_vec(b"/tmp/bad\xff\ntraj\r=1+1,MARKER.xyz".to_vec());
    let window = Window {
        trajectories: vec![PathBuf::from(raw_path)],
        sweep_dir: None,
        start_step: 0,
        stop_step: Some(10),
        out: None,
        format: OutputFormat::Csv,
        with_provenance: true,
        omit_curves: false,
    };
    let mut buf = Vec::new();
    write_csv_provenance(&mut buf, "structure-factor", &window, "species=all").unwrap();
    let text = String::from_utf8(buf).unwrap();
    assert!(!text.as_bytes().contains(&b'\r'));
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 5);
    assert!(lines.iter().all(|l| l.starts_with("# ")));
    assert!(lines[2].contains("\\ntraj\\r=1+1,MARKER.xyz"));
}

#[cfg(unix)]
#[test]
fn csv_with_provenance_blocks_filename_line_break_injection() {
    let dir = TempDir::new().unwrap();
    for (idx, sep) in ["\n", "\r", "\r\n"].into_iter().enumerate() {
        let injected = "=1+1,MARKER.xyz";
        let traj = dir.path().join(format!("traj_{idx}{sep}{injected}"));
        let out = dir.path().join(format!("out_{idx}.csv"));
        write_minimal_2d_ions(&traj);

        run(Analysis::StructureFactor {
            window: Window {
                trajectories: vec![traj],
                sweep_dir: None,
                start_step: 0,
                stop_step: None,
                out: Some(out.clone()),
                format: OutputFormat::Csv,
                with_provenance: true,
                omit_curves: false,
            },
            species: None,
            k_max: Some(3.0),
            bins: 8,
            per_mode: false,
        })
        .unwrap();

        let raw = fs::read_to_string(&out).unwrap();
        assert_all_provenance_lines_prefixed_and_cr_free(&raw, "k_min,k_max,");
        assert!(
            !raw.lines().any(|line| line == injected),
            "injected line must not appear as an unprefixed CSV row"
        );
    }
}

#[test]
fn csv_with_provenance_blocks_param_line_break_injection() {
    let dir = TempDir::new().unwrap();
    let traj = dir.path().join("ions.xyz");
    write_minimal_2d_ions(&traj);

    for (idx, sep) in ["\n", "\r", "\r\n"].into_iter().enumerate() {
        let injected = "=1+1,MARKER";
        let out = dir.path().join(format!("param_{idx}.csv"));

        // A species name with line breaks matches nothing, so the run fails. Outputs are
        // published atomically, so a failed run must leave no file; if one is written, its
        // provenance must still stay single-line. `write_csv_provenance_sanitizes_subcommand_inputs_and_params`
        // covers the sanitizer directly.
        let result = run(Analysis::ContactSurvival {
            window: Window {
                trajectories: vec![traj.clone()],
                sweep_dir: None,
                start_step: 0,
                stop_step: None,
                out: Some(out.clone()),
                format: OutputFormat::Csv,
                with_provenance: true,
                omit_curves: false,
            },
            tracer: format!("A{sep}{injected}"),
            site: "B".into(),
            cutoff: 2.5,
            max_lag: Some(1),
        });
        if !out.exists() {
            assert!(result.is_err(), "a successful run must publish its output");
            continue;
        }

        let raw = fs::read_to_string(&out).unwrap();
        assert!(!raw.as_bytes().contains(&b'\r'));
        let lines: Vec<&str> = raw.lines().collect();
        assert!(lines.len() >= 5);
        for line in &lines[..5] {
            assert!(
                line.starts_with("# "),
                "every provenance line must start with \"# \", got: {line:?}"
            );
        }
        assert!(!lines.contains(&injected));
    }
}
