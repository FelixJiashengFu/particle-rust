use super::*;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::time::Duration;

fn query() -> Query {
    Query {
        smiles: "CC(=O)Oc1ccccc1C(=O)O".into(),
        count: 6,
        encode: true,
        port: 8765,
    }
}

fn example() -> Ensemble {
    serde_json::from_str(include_str!("aspirin.json")).unwrap()
}

fn csv() -> String {
    format!(
        "name,smiles,{}\r\nDance,{},{}\r\n",
        (0..2048)
            .map(|i| format!("zao{i}"))
            .collect::<Vec<_>>()
            .join(","),
        query().smiles,
        vec!["-0.25"; 2048].join(",")
    )
}

#[test]
fn checks_geometry_and_energies_before_exposing_results() {
    for bad in ["", "CCO name", "A.B", "CC\nN", "CC,O"] {
        assert!(Query {
            smiles: bad.to_string(),
            ..query()
        }
        .validate()
        .is_err());
    }
    let mut bad = example();
    bad.conformers[0].relative_energy = 5.;
    assert!(Study::new(query(), bad).is_err());
    let block = &example().conformers[0].molblock;
    for text in [
        block.replace("V2000", "V3000"),
        block.replace("M  END", "$$$$"),
        block.replace(" 21 21 ", "  0 21 "),
        block.replace("  1  2  1", "  0  2  1"),
        block.replace("3.1998", "   NaN"),
        format!("{block}\n$$$$\n"),
    ] {
        assert!(
            Molecule::parse(&text).is_err(),
            "accepted malformed molfile"
        );
    }
}

#[test]
fn reject_missing_nonfinite_reordered_and_cross_molecule_embeddings() {
    let src = csv();
    for bad in [
        src.replacen("-0.25", "NaN", 1),
        src.replacen("-0.25", "", 1),
        src.replace("zao2047", "zao2048"),
        src.replace(&query().smiles, "CCCC"),
        format!("{src}unexpected\n"),
        src.replacen("-0.25", "1e100", 1),
    ] {
        assert!(client::parse_embedding(&bad, &query().smiles).is_err());
    }
}

// Real HTTP exchange against a bounded loopback fixture. Never contact an
// installed model or rely on the Workbench process in CI.
fn mock(routes: Vec<(&'static str, u16, String)>) -> (u16, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = std::thread::spawn(move || {
        for (request, code, body) in routes {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(4)))
                .unwrap();
            let mut reader = BufReader::new(&socket);
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            assert_eq!(line.trim(), format!("{request} HTTP/1.1"));
            let mut len = 0;
            loop {
                line.clear();
                assert!(reader.read_line(&mut line).unwrap() > 0);
                if line.trim().is_empty() {
                    break;
                }
                if let Some(v) = line.to_lowercase().strip_prefix("content-length:") {
                    len = v.trim().parse::<usize>().unwrap();
                }
            }
            if request.starts_with("POST") {
                assert!((1..4096).contains(&len));
                let mut data = vec![0; len];
                reader.read_exact(&mut data).unwrap();
                let value: serde_json::Value = serde_json::from_slice(&data).unwrap();
                if request.ends_with("encode") {
                    assert_eq!(value["smiles"][0], query().smiles);
                } else {
                    assert_eq!(value["smiles"], query().smiles);
                }
            }
            write!(
                socket,
                "HTTP/1.1 {code} Test\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        }
    });
    (port, server)
}

fn routes() -> Vec<(&'static str, u16, String)> {
    vec![
        (
            "GET /api/health",
            200,
            json!({"status":"ok","pid":31}).to_string(),
        ),
        (
            "POST /api/studio/conformers",
            200,
            include_str!("aspirin.json").into(),
        ),
        (
            "POST /api/encode",
            200,
            json!({"job_id":"b1c09a1ab8"}).to_string(),
        ),
    ]
}

#[test]
fn local_zao_bundle_is_complete_and_never_clobbers_existing_data() {
    let mut plan = routes();
    plan.extend([
        ("GET /api/jobs/b1c09a1ab8",200,json!({"status":"done","result":{"ok":true,"valid_count":1,"total_count":1,"dim":2048,"output_csv_name":"test.csv"}}).to_string()),
        ("GET /api/download/outputs/test.csv",200,csv())
    ]);
    let (port, server) = mock(plan);
    let study = Query { port, ..query() }.run().unwrap();
    server.join().unwrap();
    assert_eq!(study.embedding.as_ref().unwrap().len(), 2048);
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("molecule");
    study.export(&out).unwrap();
    assert_eq!(
        fs::read_to_string(out.join("embedding.csv"))
            .unwrap()
            .lines()
            .count(),
        2049
    );
    assert_eq!(
        fs::read_to_string(out.join("ensemble.sdf"))
            .unwrap()
            .matches("$$$$")
            .count(),
        2
    );
    assert_eq!(
        fs::read_to_string(out.join("conformer-01.xyz"))
            .unwrap()
            .lines()
            .count(),
        23
    );
    assert!(fs::read_to_string(out.join("SHA256SUMS.txt"))
        .unwrap()
        .contains("molecule.json"));
    assert!(study.export(&out).is_err());
}

#[test]
fn completed_job_with_zero_valid_molecules_and_malformed_job_id_are_errors() {
    let mut plan = routes();
    plan.push((
        "GET /api/jobs/b1c09a1ab8",
        200,
        json!({"status":"done","result":{"ok":true,"valid_count":0,"total_count":1,"dim":2048}})
            .to_string(),
    ));
    let (port, server) = mock(plan);
    let err = Query { port, ..query() }.run().err().unwrap();
    assert!(err.to_string().contains("no valid"));
    server.join().unwrap();
    let mut plan = routes();
    plan[2].2 = json!({"job_id":"../shutdown"}).to_string();
    let (port, server) = mock(plan);
    assert!(Query { port, ..query() }.run().is_err());
    server.join().unwrap();
}

#[test]
fn example_renders_offline_in_every_locale() {
    use crate::ui::i18n::UiLang;
    let mut panel = view::Panel::new(None, None);
    let ctx = egui::Context::default();
    for mut l in UiLang::ALL {
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(960., 620.),
            )),
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw, |ui| {
            assert!(!panel.show(ui, &mut l));
        });
        out.textures_delta.clear();
        assert!(!panel.busy());
        assert!(!out.shapes.is_empty());
    }
}

#[test]
fn export_poll_handles_success_cancel_failure_and_disconnect() {
    use crate::ui::i18n::{Msg, UiLang};
    use std::sync::mpsc;

    let ctx = egui::Context::default();

    // Pending channel keeps panel busy without setting error or message.
    let mut panel = view::Panel::new(None, None);
    let (tx, rx) = mpsc::channel();
    panel.job = Some(rx);
    assert!(panel.busy());
    panel.poll(&ctx, UiLang::En);
    assert!(panel.busy());
    assert!(panel.error.is_none());
    assert!(panel.message.is_empty());

    // Export success clears error, sets localized saved message, and clears job.
    panel.error = Some("stale error".into());
    let exported = PathBuf::from("/tmp/Particle-Dance-ZAO-12345");
    tx.send(Ok(view::Output::Exported(Some(exported.clone()))))
        .unwrap();
    panel.poll(&ctx, UiLang::En);
    assert!(!panel.busy());
    assert!(panel.error.is_none());
    assert_eq!(
        panel.message,
        format!("{} · {}", UiLang::En.tr(Msg::LabSaved), exported.display())
    );

    // Dialog cancellation clears job without setting an error.
    let mut panel = view::Panel::new(None, None);
    let (tx, rx) = mpsc::channel();
    panel.job = Some(rx);
    tx.send(Ok(view::Output::Exported(None))).unwrap();
    panel.poll(&ctx, UiLang::En);
    assert!(!panel.busy());
    assert!(panel.error.is_none());
    assert!(panel.message.is_empty());

    // Export failure records error and clears job.
    let mut panel = view::Panel::new(None, None);
    let (tx, rx) = mpsc::channel();
    panel.job = Some(rx);
    tx.send(Err(anyhow::anyhow!("disk full"))).unwrap();
    panel.poll(&ctx, UiLang::En);
    assert!(!panel.busy());
    assert_eq!(panel.error.as_deref(), Some("disk full"));
    assert!(panel.message.is_empty());

    // Worker disconnection records worker stopped error and clears job.
    let mut panel = view::Panel::new(None, None);
    let (tx, rx) = mpsc::channel();
    panel.job = Some(rx);
    drop(tx);
    panel.poll(&ctx, UiLang::En);
    assert!(!panel.busy());
    assert_eq!(panel.error.as_deref(), Some("ZAO worker stopped"));
    assert!(panel.message.is_empty());
}
