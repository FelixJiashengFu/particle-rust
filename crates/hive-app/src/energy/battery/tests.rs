use super::*;

fn trace(cell: &str, ah: &[f64]) -> Vec<Row> {
    ah.iter()
        .enumerate()
        .map(|(i, capacity)| {
            Row::from([
                ("condition".into(), "A".into()),
                ("cell_id".into(), cell.into()),
                ("cycle".into(), (10 * i).to_string()),
                ("discharge_ah".into(), capacity.to_string()),
            ])
        })
        .collect()
}

fn settings() -> Settings {
    Settings {
        eol_pct: 80.0,
        project: true,
        ..Default::default()
    }
}

#[test]
fn observes_crossing_once_and_reports_recovery_and_incomplete_charge() {
    let mut rows = trace("Y", &[2.0, 1.8, 1.5, 1.7]);
    rows[2].insert("cycle".into(), "28".into());
    rows[3].insert("charge_ah".into(), "1.6".into());
    let report = analyze(&rows, &settings()).unwrap();
    let cell = &report["cells"][0];
    assert_eq!(cell["last_above_cycle"], 10);
    assert_eq!(cell["eol_cycle"], 28);
    assert_eq!(cell["interpolated_eol_cycle"], 22.0);
    assert_eq!(cell["status"], "observed");
    assert_eq!(cell["projection_status"], "already_observed");
    assert!(cell["projected_eol_cycle"].is_null());
    assert_eq!(cell["n_ce"], 1);
    assert_eq!(cell["mean_ce_pct"], 106.25);
    assert!(cell["series"][0]["ce_pct"].is_null());
    assert_eq!(report["warnings"].as_array().unwrap().len(), 3);
}

#[test]
fn decimal_rounding_is_consistent_between_detection_and_recovery() {
    let report = analyze(&trace("Y", &[1.4, 1.12, 1.12]), &settings()).unwrap();
    assert_eq!(report["cells"][0]["eol_cycle"], 10);
    assert!(!report["warnings"].to_string().contains("rose above"));
    let near = Settings {
        eol_pct: 100.0_f64.next_down(),
        ..settings()
    };
    let flat = analyze(&trace("Y", &[2.0, 2.0]), &near).unwrap();
    assert!(flat["cells"][0]["eol_cycle"].is_null());
}

#[test]
fn km_handles_simultaneous_detections_and_withdrawals_but_ignores_later_visits() {
    let mut rows = trace("X", &[1., 0.79, 0.91]);
    rows[2].insert("cycle".into(), "15".into());
    rows.extend(trace("Y", &[1., 0.91]));
    rows.extend(trace("Z", &[1., 0.97, 0.78]));
    let report = analyze(&rows, &settings()).unwrap();
    let group = &report["conditions"][0];
    assert_eq!(group["km_status"], "estimated");
    assert_eq!(group["n_right_censored"], 1);
    assert_eq!(group["km_median_detection_cycle"], 20);
    let visits = &group["series"];
    assert_eq!(visits[1]["at_risk"], 3);
    assert_eq!(visits[1]["detected"], 1);
    assert_eq!(visits[1]["censored"], 1);
    assert!((visits[1]["survival_pct"].as_f64().unwrap() - 200. / 3.).abs() < 1e-10);
    assert_eq!(visits[2]["cycle"], 15);
    assert!(visits[2]["survival_pct"].is_null());
    assert_eq!(visits[3]["at_risk"], 1);
    assert_eq!(visits[3]["survival_pct"], 0.);
}

#[test]
fn unaligned_inspections_do_not_infer_survival() {
    let mut rows = trace("X", &[1., 0.9, 0.7]);
    rows.extend(trace("Y", &[2., 1.9, 1.7]));
    rows[4].insert("cycle".into(), "9".into());
    let report = analyze(&rows, &settings()).unwrap();
    let group = &report["conditions"][0];
    assert_eq!(group["km_status"], "unaligned_cycles");
    assert!(group["series"][1]["at_risk"].is_null());
    assert!(group["series"][1]["sd_retention_pct"].is_null());
}

#[test]
fn projection_is_guarded_and_never_changes_censoring() {
    let mut rows = trace("A", &[100., 98., 96., 94., 92., 90., 88., 86.]);
    for (idx, row) in rows.iter_mut().enumerate() {
        row.insert("cycle".into(), (37 + idx * 10).to_string());
    }
    let report = analyze(&rows, &settings()).unwrap();
    let cell = &report["cells"][0];
    assert_eq!(cell["projection_status"], "projected");
    assert_eq!(cell["backtest_train_n"], 6);
    assert_eq!(cell["projected_eol_cycle"], 137.);
    assert_eq!(cell["status"], "right_censored");
    assert!(cell["eol_cycle"].is_null());
    let off = Settings {
        project: false,
        ..settings()
    };
    assert_eq!(
        analyze(&rows, &off).unwrap()["cells"][0]["projection_status"],
        "disabled"
    );
    for (ah, reason) in [
        ([100.; 8], "non_declining"),
        ([100., 99., 98., 97., 96., 95., 94., 93.], "outside_horizon"),
        (
            [100., 99., 98., 97., 96., 95., 90., 82.],
            "poor_fit_or_backtest",
        ),
    ] {
        let r = analyze(&trace("A", &ah), &settings()).unwrap();
        assert_eq!(r["cells"][0]["projection_status"], reason);
        assert!(r["cells"][0]["projected_eol_cycle"].is_null());
    }
}

#[test]
fn rejects_bad_baseline_duplicate_cycle_and_ambiguous_cells() {
    assert!(analyze(&trace("A", &[0., 1.]), &settings()).is_err());
    for (key, value) in [
        ("cycle", "0"),
        ("cell_id", ""),
        ("condition", "B"),
        ("charge_ah", "0"),
        ("discharge_ah", "NaN"),
        ("charge_ah", "1e-320"),
    ] {
        let mut rows = trace("A", &[1., 0.8]);
        rows[1].insert(key.into(), value.into());
        assert!(analyze(&rows, &settings()).is_err());
    }
}
