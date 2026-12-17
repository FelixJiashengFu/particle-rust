use super::*;

#[test]
fn sha256_matches_nist_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

#[test]
fn seal_bundle_writes_ro_crate_and_sha256sums() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::write(dir.join("a.txt"), b"alpha\n").unwrap();
    fs::write(
        dir.join("manifest.json"),
        b"{\"schema\":\"hive-study/2\"}\n",
    )
    .unwrap();

    seal_bundle(dir, "Test Study", "Minimal test study.").unwrap();

    let crate_val: Value =
        serde_json::from_slice(&fs::read(dir.join("ro-crate-metadata.json")).unwrap()).unwrap();
    assert_eq!(crate_val["@context"], RO_CRATE_CONTEXT);
    let graph = crate_val["@graph"].as_array().unwrap();
    assert_eq!(graph[0]["@id"], "ro-crate-metadata.json");
    assert_eq!(graph[1]["@id"], "./");
    let parts: Vec<&str> = graph[1]["hasPart"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["@id"].as_str().unwrap())
        .collect();
    assert_eq!(parts, vec!["a.txt", "manifest.json"]);

    let sums = fs::read_to_string(dir.join("SHA256SUMS.txt")).unwrap();
    let lines: Vec<&str> = sums.lines().collect();
    assert_eq!(lines.len(), 3);
    assert!(lines[0].ends_with("  a.txt"));
    assert!(lines[1].ends_with("  manifest.json"));
    assert!(lines[2].ends_with("  ro-crate-metadata.json"));
    assert_eq!(
        lines[0],
        format!("{}  a.txt", sha256_file(&dir.join("a.txt")).unwrap())
    );
}

#[test]
fn study_kind_zao_and_artifacts_serialize_as_hive_study_v2() {
    let artifacts = StudyArtifacts {
        molecule_json: Some("molecule.json".to_string()),
        energies_csv: Some("energies.csv".to_string()),
        ensemble_sdf: Some("ensemble.sdf".to_string()),
        embedding_csv: Some("embedding.csv".to_string()),
        diagnostics: None,
        ro_crate: "ro-crate-metadata.json".to_string(),
        ..Default::default()
    };
    let manifest = StudyManifestV2 {
        schema: STUDY_SCHEMA_V2.to_string(),
        study_kind: StudyKind::Zao,
        name: "ZAO test".to_string(),
        preset: None,
        backend: "zao".to_string(),
        seeds: vec![42],
        steps: 0,
        units: "physical".to_string(),
        length_unit: Some("angstrom".to_string()),
        energy_unit: Some("kcal/mol".to_string()),
        binary_version: "0.12.0".to_string(),
        config_sha256: None,
        parameter_axes: Vec::new(),
        conditions: Vec::new(),
        artifacts,
        diagnostics: DiagnosticsStatus::unavailable(),
        openmm_passed: None,
    };
    let val = serde_json::to_value(&manifest).unwrap();
    assert_eq!(val["schema"], STUDY_SCHEMA_V2);
    assert_eq!(val["study_kind"], "zao");
    assert_eq!(val["units"], "physical");
    assert_eq!(val["length_unit"], "angstrom");
    assert_eq!(val["energy_unit"], "kcal/mol");
    assert_eq!(val["artifacts"]["molecule_json"], "molecule.json");
    assert_eq!(val["artifacts"]["energies_csv"], "energies.csv");
    assert_eq!(val["artifacts"]["ensemble_sdf"], "ensemble.sdf");
    assert_eq!(val["artifacts"]["embedding_csv"], "embedding.csv");
    assert!(val["artifacts"].get("sweep_summary").is_none());
}
