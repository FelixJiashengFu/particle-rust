use super::*;

#[test]
fn format_csv_field_neutralizes_formulas_and_applies_rfc4180_quoting() {
    // Normal identifiers remain untouched.
    assert_eq!(format_csv_field("ligand"), "ligand");
    assert_eq!(format_csv_field("monomer"), "monomer");
    assert_eq!(
        format_csv_field("thermodynamics.temperature"),
        "thermodynamics.temperature"
    );
    assert_eq!(format_csv_field(""), "");

    // Formula trigger characters at start are prefixed with single quote.
    assert_eq!(format_csv_field("=1+1"), "'=1+1");
    assert_eq!(format_csv_field("+1+1"), "'+1+1");
    assert_eq!(format_csv_field("-1+1"), "'-1+1");
    assert_eq!(format_csv_field("@SUM(A1)"), "'@SUM(A1)");
    assert_eq!(format_csv_field("\t=1+1"), "'\t=1+1");
    assert_eq!(format_csv_field("\r=1+1"), "\"'\r=1+1\"");
    assert_eq!(format_csv_field("\rfoo"), "\"'\rfoo\"");

    // Leading whitespace before a formula trigger is also neutralized.
    assert_eq!(format_csv_field("  =2+2"), "'  =2+2");
    assert_eq!(format_csv_field(" +cmd"), "' +cmd");
    assert_eq!(format_csv_field("\n=2+2"), "\"'\n=2+2\"");

    // RFC 4180 quoting for commas, quotes, newlines, and carriage returns.
    assert_eq!(
        format_csv_field("particles.a,+1+1.radius"),
        "\"particles.a,+1+1.radius\""
    );
    assert_eq!(format_csv_field("say \"hi\""), "\"say \"\"hi\"\"\"");
    assert_eq!(
        format_csv_field("thermodynamics.x,col2\n=2+2"),
        "\"thermodynamics.x,col2\n=2+2\""
    );

    // Combined formula trigger and RFC 4180 special characters.
    assert_eq!(format_csv_field("=1+1,\"a\"\nb"), "\"'=1+1,\"\"a\"\"\nb\"");
}

#[test]
fn sanitize_csv_header_blocks_leading_formula_triggers() {
    assert_eq!(sanitize_csv_header("ligand", "species_0"), "ligand");
    assert_eq!(sanitize_csv_header("Host-Guest", "pair_0"), "Host-Guest");
    assert_eq!(
        sanitize_csv_header("Heavy \"A\", 1", "species_0"),
        "Heavy_A_1"
    );
    assert_eq!(sanitize_csv_header("   ", "species_1"), "species_1");

    assert_eq!(sanitize_csv_header("=1+1", "species_0"), "col_=1+1");
    assert_eq!(sanitize_csv_header("+1+1", "species_0"), "col_+1+1");
    assert_eq!(sanitize_csv_header("-1+1", "species_0"), "col_-1+1");
    assert_eq!(sanitize_csv_header("@SUM(A1)", "species_0"), "col_@SUM(A1)");
    assert_eq!(sanitize_csv_header("\t=1+1", "species_0"), "col_=1+1");
    assert_eq!(sanitize_csv_header("\r=1+1", "species_0"), "col_=1+1");
    assert_eq!(sanitize_csv_header("\"=1+1\"", "species_0"), "col_=1+1");
    assert_eq!(sanitize_csv_header("'=1+1", "species_0"), "col_=1+1");
    assert_eq!(sanitize_csv_header("=1+1-=1+1", "pair_0"), "col_=1+1-=1+1");
    assert_eq!(sanitize_csv_header("a,\n=2+2", "species_0"), "a_=2+2");
}

fn sample_morphology() -> crate::MaterialMorphology {
    crate::MaterialMorphology {
        options: crate::MaterialsOptions {
            species_a: 0,
            species_b: 1,
            cutoff: 1.5,
            axis: 1,
            bins: 2,
        },
        step: 10,
        sim_time: 1.25,
        species_a_name: "A".to_string(),
        species_b_name: "B".to_string(),
        boundary: hive_core::BoundaryMode::Periodic,
        dimensions: 3,
        count_a: 4,
        count_b: 4,
        pair_count: 3,
        coordination_a: Some(0.75),
        coordination_b: Some(0.75),
        aggregate_count: None,
        largest_aggregate: None,
        overlap: Some(0.5),
        axis_min: 0.0,
        axis_length: 10.0,
        bins_a: vec![2, 2],
        bins_b: vec![1, 3],
    }
}

#[test]
fn rdf_csv_rejects_non_finite_floats_without_creating_file() {
    let dir = tempfile::tempdir().unwrap();
    for (idx, bad) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
        .into_iter()
        .enumerate()
    {
        let cases = [
            RdfResult {
                r_bins: vec![bad],
                total_gr: vec![1.0],
                pair_gr: vec![("A-B".to_string(), vec![1.0])],
            },
            RdfResult {
                r_bins: vec![0.5],
                total_gr: vec![bad],
                pair_gr: vec![("A-B".to_string(), vec![1.0])],
            },
            RdfResult {
                r_bins: vec![0.5],
                total_gr: vec![1.0],
                pair_gr: vec![("A-B".to_string(), vec![bad])],
            },
        ];
        for (c, rdf) in cases.iter().enumerate() {
            let path = dir.path().join(format!("rdf_bad_{idx}_{c}.csv"));
            assert!(write_rdf_csv_with_header(&path, rdf, Some("test")).is_err());
            assert!(!path.exists(), "file should not be created on error");
        }
    }

    let empty_path = dir.path().join("rdf_empty.csv");
    let empty = RdfResult {
        r_bins: vec![],
        total_gr: vec![],
        pair_gr: vec![],
    };
    write_rdf_csv(&empty_path, &empty).unwrap();
    assert_eq!(
        std::fs::read_to_string(&empty_path).unwrap(),
        "r,total_gr\n"
    );

    let ok_path = dir.path().join("rdf_ok.csv");
    let ok = RdfResult {
        r_bins: vec![0.5],
        total_gr: vec![1.25],
        pair_gr: vec![("A-B".to_string(), vec![0.75])],
    };
    write_rdf_csv(&ok_path, &ok).unwrap();
    assert_eq!(
        std::fs::read_to_string(&ok_path).unwrap(),
        "r,total_gr,A-B\n0.500000,1.250000,0.750000\n"
    );
}

#[test]
fn order_history_csv_rejects_non_finite_floats_without_creating_file() {
    let dir = tempfile::tempdir().unwrap();
    for (idx, bad) in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY]
        .into_iter()
        .enumerate()
    {
        for (c, history) in [vec![[bad, 0.5]], vec![[1.0, bad]]].iter().enumerate() {
            let path = dir.path().join(format!("order_bad_{idx}_{c}.csv"));
            assert!(write_order_history_csv_with_header(&path, history, true, None).is_err());
            assert!(!path.exists(), "file should not be created on error");
        }
    }

    let empty_path = dir.path().join("order_empty.csv");
    write_order_history_csv(&empty_path, &[], false).unwrap();
    assert_eq!(std::fs::read_to_string(&empty_path).unwrap(), "time,psi6\n");

    let ok_path = dir.path().join("order_ok.csv");
    write_order_history_csv(&ok_path, &[[1.5, 0.25]], true).unwrap();
    assert_eq!(
        std::fs::read_to_string(&ok_path).unwrap(),
        "time,q6\n1.50000000,0.250000\n"
    );
}

#[test]
fn density_profile_csv_rejects_non_finite_floats_without_creating_file() {
    let dir = tempfile::tempdir().unwrap();
    for (idx, bad) in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY]
        .into_iter()
        .enumerate()
    {
        let cases = [
            crate::stats::DensityProfile {
                axis: 0,
                centers: vec![bad],
                total: vec![1.0],
                per_species: vec![("A".to_string(), vec![1.0])],
                segregation: 0.0,
            },
            crate::stats::DensityProfile {
                axis: 0,
                centers: vec![0.5],
                total: vec![bad],
                per_species: vec![("A".to_string(), vec![1.0])],
                segregation: 0.0,
            },
            crate::stats::DensityProfile {
                axis: 0,
                centers: vec![0.5],
                total: vec![1.0],
                per_species: vec![("A".to_string(), vec![bad])],
                segregation: 0.0,
            },
        ];
        for (c, profile) in cases.iter().enumerate() {
            let path = dir.path().join(format!("density_bad_{idx}_{c}.csv"));
            assert!(write_density_profile_csv_with_header(&path, profile, None).is_err());
            assert!(!path.exists(), "file should not be created on error");
        }
    }

    let empty_path = dir.path().join("density_empty.csv");
    let empty = crate::stats::DensityProfile {
        axis: 0,
        centers: vec![],
        total: vec![],
        per_species: vec![],
        segregation: 0.0,
    };
    write_density_profile_csv(&empty_path, &empty).unwrap();
    assert_eq!(
        std::fs::read_to_string(&empty_path).unwrap(),
        "position,total_density\n"
    );

    let ok_path = dir.path().join("density_ok.csv");
    let ok = crate::stats::DensityProfile {
        axis: 0,
        centers: vec![0.5],
        total: vec![2.0],
        per_species: vec![("A".to_string(), vec![1.25])],
        segregation: 0.0,
    };
    write_density_profile_csv(&ok_path, &ok).unwrap();
    assert_eq!(
        std::fs::read_to_string(&ok_path).unwrap(),
        "position,total_density,A\n0.500000,2.000000,1.250000\n"
    );
}

#[test]
fn materials_csv_rejects_invalid_axis_bins_and_non_finite_floats() {
    let dir = tempfile::tempdir().unwrap();
    let mut bad_cases: Vec<crate::MaterialMorphology> = Vec::new();

    for axis in [3, usize::MAX] {
        let mut m = sample_morphology();
        m.options.axis = axis;
        bad_cases.push(m);
    }
    let mut zero_bins = sample_morphology();
    zero_bins.options.bins = 0;
    bad_cases.push(zero_bins);

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut m = sample_morphology();
        m.sim_time = bad;
        bad_cases.push(m);

        let mut m = sample_morphology();
        m.axis_min = bad;
        bad_cases.push(m);

        let mut m = sample_morphology();
        m.axis_length = bad;
        bad_cases.push(m);

        let mut m = sample_morphology();
        m.coordination_a = Some(bad);
        bad_cases.push(m);

        let mut m = sample_morphology();
        m.coordination_b = Some(bad);
        bad_cases.push(m);

        let mut m = sample_morphology();
        m.overlap = Some(bad);
        bad_cases.push(m);
    }

    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut m = sample_morphology();
        m.options.cutoff = bad;
        bad_cases.push(m);
    }

    // Extreme finite axis_min and axis_length overflowing computed slab bounds to infinity.
    let mut overflow = sample_morphology();
    overflow.axis_min = f64::MAX;
    overflow.axis_length = f64::MAX;
    bad_cases.push(overflow);

    for (idx, bad) in bad_cases.iter().enumerate() {
        let path = dir.path().join(format!("materials_bad_{idx}.csv"));
        assert!(
            write_materials_csv(&path, bad).is_err(),
            "case {idx} should fail"
        );
        assert!(!path.exists(), "case {idx} must not create file");
    }

    // Multi-morphology slice with a valid first entry and invalid second entry must not create file.
    let multi_path = dir.path().join("materials_multi_bad.csv");
    assert!(write_materials_pairs_csv_with_header(
        &multi_path,
        &[sample_morphology(), bad_cases[0].clone()],
        None
    )
    .is_err());
    assert!(!multi_path.exists());
}

#[test]
fn materials_csv_accepts_empty_slices_and_none_optional_metrics() {
    let dir = tempfile::tempdir().unwrap();

    let empty_path = dir.path().join("materials_empty.csv");
    write_materials_pairs_csv_with_header(&empty_path, &[], None).unwrap();
    let empty_text = std::fs::read_to_string(&empty_path).unwrap();
    assert_eq!(empty_text.lines().count(), 1);

    let mut none_metrics = sample_morphology();
    none_metrics.coordination_a = None;
    none_metrics.coordination_b = None;
    none_metrics.overlap = None;
    let none_path = dir.path().join("materials_none_metrics.csv");
    write_materials_csv(&none_path, &none_metrics).unwrap();
    let none_text = std::fs::read_to_string(&none_path).unwrap();
    assert_eq!(none_text.lines().count(), 3);
    assert!(none_text.contains(",,,y,2,0,0,5,2,1"));
}
