use std::collections::BTreeMap;

use serde::Serialize;

use super::*;

#[derive(Serialize)]
struct NestedPayload {
    temperature: f64,
    optional_metric: Option<f64>,
    box_size: [f32; 3],
    scores: BTreeMap<String, f64>,
}

#[derive(Serialize)]
struct OuterPayload {
    wall_seconds: Option<f64>,
    nested: NestedPayload,
}

#[test]
fn accepts_none_as_null_and_finite_floats() {
    let mut scores = BTreeMap::new();
    scores.insert("alpha".to_string(), 1.5);
    let payload = OuterPayload {
        wall_seconds: None,
        nested: NestedPayload {
            temperature: 1.25,
            optional_metric: None,
            box_size: [10.0, 20.0, 30.0],
            scores,
        },
    };
    let val = to_finite_json_value(&payload).expect("finite payload must serialize");
    assert!(val["wall_seconds"].is_null());
    assert!(val["nested"]["optional_metric"].is_null());
    assert_eq!(val["nested"]["temperature"], 1.25);
}

#[test]
fn rejects_nan_and_infinities_with_field_path() {
    let mut payload = OuterPayload {
        wall_seconds: Some(f64::NAN),
        nested: NestedPayload {
            temperature: 1.0,
            optional_metric: Some(2.0),
            box_size: [1.0, 2.0, 3.0],
            scores: BTreeMap::new(),
        },
    };
    let err = to_finite_json_value(&payload).unwrap_err().to_string();
    assert!(err.contains("wall_seconds"), "unexpected error: {err}");

    payload.wall_seconds = None;
    payload.nested.box_size[1] = f32::INFINITY;
    let err = to_finite_json_value(&payload).unwrap_err().to_string();
    assert!(
        err.contains("nested.box_size[1]"),
        "unexpected error: {err}"
    );

    payload.nested.box_size[1] = 2.0;
    payload.nested.optional_metric = Some(f64::NEG_INFINITY);
    let err = to_finite_json_value(&payload).unwrap_err().to_string();
    assert!(
        err.contains("nested.optional_metric"),
        "unexpected error: {err}"
    );

    payload.nested.optional_metric = None;
    payload.nested.scores.insert("beta".to_string(), f64::NAN);
    let err = to_finite_json_value(&payload).unwrap_err().to_string();
    assert!(
        err.contains("nested.scores.beta"),
        "unexpected error: {err}"
    );
}

#[test]
fn write_finite_json_pretty_does_not_create_file_on_error() {
    let _tmp_dir_1 = tempfile::tempdir().expect("create temp dir");
    let path = _tmp_dir_1.path().join(format!(
        "hive_finite_json_no_file_{}.json",
        std::process::id()
    ));
    let bad = OuterPayload {
        wall_seconds: Some(f64::NAN),
        nested: NestedPayload {
            temperature: 1.0,
            optional_metric: None,
            box_size: [1.0, 2.0, 3.0],
            scores: BTreeMap::new(),
        },
    };
    assert!(write_finite_json_pretty(&path, &bad).is_err());
    assert!(!path.exists());
}
