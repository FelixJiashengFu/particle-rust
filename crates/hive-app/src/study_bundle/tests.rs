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
