use super::ar1;
use crate::stats::*;

#[test]
fn ensemble_stats_handles_empty_single_and_multi_seed() {
    assert!(ensemble_stats(&[]).is_none());
    assert!(ensemble_stats(&[f64::NAN, f64::INFINITY]).is_none());

    let s1 = ensemble_stats(&[4.2]).unwrap();
    assert_eq!(s1.n, 1);
    assert!((s1.mean - 4.2).abs() < 1e-12);
    assert_eq!(s1.std, None);
    assert_eq!(s1.sem, None);
    assert_eq!(s1.ci95, None);

    let s4 = ensemble_stats(&[2.0, 4.0, 4.0, 6.0, f64::NAN]).unwrap();
    assert_eq!(s4.n, 4);
    assert!((s4.mean - 4.0).abs() < 1e-12);
    let expected_std = (8.0f64 / 3.0).sqrt();
    assert!((s4.std.unwrap() - expected_std).abs() < 1e-12);
    assert!((s4.sem.unwrap() - expected_std / 2.0).abs() < 1e-12);
    // t(0.975, 3) = 3.182446 times the standard error 0.816497, on either side of 4.
    let [low, high] = s4.ci95.unwrap();
    assert!((low - 1.401_543).abs() < 1e-6 && (high - 6.598_457).abs() < 1e-6);
    assert!((s4.min - 2.0).abs() < 1e-12);
    assert!((s4.max - 6.0).abs() < 1e-12);
}

#[test]
fn welch_df_student_t_p_value_and_bh_fdr_match_reference_values() {
    // Equal variance, equal n=3 -> df = 4.0
    let df_eq = welch_satterthwaite_df(2.0, 3, 2.0, 3).unwrap();
    assert!((df_eq - 4.0).abs() < 1e-12, "df_eq={df_eq}");
    // Unequal variance: std_a=1, n_a=2 (va=0.5); std_b=2, n_b=4 (vb=1.0)
    // num = 1.5^2 = 2.25; den = 0.25/1 + 1.0/3 = 7/12; df = 2.25 / (7/12) = 27/7
    let df_uneq = welch_satterthwaite_df(1.0, 2, 2.0, 4).unwrap();
    assert!((df_uneq - 27.0 / 7.0).abs() < 1e-12, "df_uneq={df_uneq}");
    // Single-sided zero variance -> df = n_nonzero - 1
    let df_one_zero = welch_satterthwaite_df(0.0, 3, 1.5, 5).unwrap();
    assert!((df_one_zero - 4.0).abs() < 1e-12);
    // Invalid inputs
    assert!(welch_satterthwaite_df(1.0, 1, 1.0, 3).is_none());
    assert!(welch_satterthwaite_df(0.0, 3, 0.0, 3).is_none());

    // Reference two-sided Student-t p-values (standard statistical tables / SciPy)
    let cases = [
        (0.0, 1.0, 1.0),
        (1.0, 1.0, 0.5),
        (12.706_204_736_432_095, 1.0, 0.05),
        (4.302_652_729_911_275, 2.0, 0.05),
        (2.570_581_836_614_739_5, 5.0, 0.05),
        (2.228_138_851_964_938_5, 10.0, 0.05),
        (3.169_272_667_175_838, 10.0, 0.01),
        (2.042_272_456_301_237_3, 30.0, 0.05),
        (1.962_339_080_826_407_4, 1000.0, 0.05),
        (-2.228_138_851_964_938_5, 10.0, 0.05),
    ];
    for (t, df, expected_p) in cases {
        let p = student_t_two_sided_p_value(t, df).unwrap();
        assert!(
            (p - expected_p).abs() < 1e-10,
            "t={t}, df={df}: got p={p}, expected {expected_p}"
        );
    }
    // Extreme t-statistic: accurate tiny tail at 1e9 (~6e-36 for df=4) and clean 0.0 on overflow
    let p_huge = student_t_two_sided_p_value(1e9, 4.0).unwrap();
    assert!(p_huge > 0.0 && p_huge < 1e-35, "p_huge={p_huge}");
    assert_eq!(student_t_two_sided_p_value(1e200, 4.0), Some(0.0));
    assert!(student_t_two_sided_p_value(f64::NAN, 4.0).is_none());
    assert!(student_t_two_sided_p_value(1.0, 0.0).is_none());

    // Benjamini-Hochberg FDR adjustment (with None preserved and excluded from m)
    let qs = benjamini_hochberg_fdr(&[Some(0.04), None, Some(0.01), Some(0.03), Some(0.20)]);
    // m = 4; sorted p: 0.01 (rank 1), 0.03 (rank 2), 0.04 (rank 3), 0.20 (rank 4)
    // raw q: 0.04, 0.06, 0.053333..., 0.20 -> step-up min: 0.04, 0.053333..., 0.053333..., 0.20
    assert!(qs[1].is_none());
    assert!((qs[2].unwrap() - 0.04).abs() < 1e-12);
    assert!((qs[3].unwrap() - 0.16 / 3.0).abs() < 1e-12);
    assert!((qs[0].unwrap() - 0.16 / 3.0).abs() < 1e-12);
    assert!((qs[4].unwrap() - 0.20).abs() < 1e-12);
}

#[test]
fn strict_ensemble_stats_rejects_non_finite_and_omits_single_seed_sem() {
    assert!(strict_ensemble_stats(&[]).is_none());
    assert!(strict_ensemble_stats(&[1.0, f64::NAN]).is_none());
    assert!(strict_ensemble_stats(&[1.0, f64::INFINITY]).is_none());
    assert!(strict_ensemble_stats(&[1.0, f64::NEG_INFINITY]).is_none());

    let s1 = strict_ensemble_stats(&[4.2]).unwrap();
    assert_eq!(s1.n, 1);
    assert!((s1.mean - 4.2).abs() < 1e-12);
    assert!(s1.std.is_none());
    assert!(s1.sem.is_none());
    assert!((s1.min - 4.2).abs() < 1e-12);
    assert!((s1.max - 4.2).abs() < 1e-12);

    let s3 = strict_ensemble_stats(&[1.0, 3.0, 5.0]).unwrap();
    assert_eq!(s3.n, 3);
    assert!((s3.mean - 3.0).abs() < 1e-12);
    assert!((s3.std.unwrap() - 2.0).abs() < 1e-12);
    assert!((s3.sem.unwrap() - 2.0 / 3.0_f64.sqrt()).abs() < 1e-12);
}

#[test]
fn sign_test_and_holm_bonferroni_and_paired_ci() {
    assert_eq!(sign_test(0, 0), None);
    assert!((sign_test(4, 1).unwrap() - 0.375).abs() < 1e-15);
    assert_eq!(sign_test(0, 3), Some(0.25));
    assert_eq!(sign_test(6, 0), Some(0.03125));
    assert_eq!(sign_test(5000, 5000), Some(1.0));
    assert_eq!(sign_test(0, 1100), Some(0.0));
    assert!((sign_test(600, 400).unwrap() - 2.728_464_156_065_976e-10).abs() < 1e-22);

    let adj = holm_bonferroni(&[Some(0.01), None, Some(0.04), Some(0.03), Some(0.005)]);
    assert!((adj[4].unwrap() - 0.02).abs() < 1e-12);
    assert!((adj[0].unwrap() - 0.03).abs() < 1e-12);
    assert!((adj[3].unwrap() - 0.06).abs() < 1e-12);
    assert!((adj[2].unwrap() - 0.06).abs() < 1e-12);
    assert_eq!(adj[1], None);

    assert!(paired_t_ci95(1.0, 0.2, 1).is_none());
    let [lo, hi] = paired_t_ci95(10.0, 0.5, 3).unwrap();
    let half = 4.302_652_729_911_275 * 0.5;
    assert!((lo - (10.0 - half)).abs() < 1e-12);
    assert!((hi - (10.0 + half)).abs() < 1e-12);
    assert!((t_critical_95(1000).unwrap() - 1.9623).abs() < 1e-3);
}

#[test]
fn split_rhat_distinguishes_mixed_and_diverged_replicas() {
    // Well-mixed stationary chains with different seeds should have R-hat close to 1.0.
    let c1 = ar1(200, 0.2, 11);
    let c2 = ar1(200, 0.2, 29);
    let c3 = ar1(200, 0.2, 47);
    let mixed = split_rhat(&[&c1, &c2, &c3]).unwrap();
    assert!(
        mixed.rhat.unwrap() < 1.05,
        "mixed chains R-hat should be near 1.0, got {:?}",
        mixed.rhat
    );

    // Diverged chains with shifted means should have large R-hat and trigger warning.
    let shifted: Vec<f64> = c2.iter().map(|x| x + 8.0).collect();
    let bad = split_rhat(&[&c1, &shifted, &c3]).unwrap();
    assert!(bad.rhat.unwrap() > 1.2, "got {:?}", bad.rhat);
    assert!(bad.warnings.iter().any(|w| w == "check_replica_agreement"));

    // Short chains and identical chains emit structured warnings.
    let short = split_rhat(&[&c1[..6], &c2[..6]]).unwrap();
    assert!(short.rhat.is_none());
    assert!(short.warnings.iter().any(|w| w == "short_tail"));

    let dup = split_rhat(&[&c1, &c1]).unwrap();
    assert!(dup.rhat.is_none());
    assert!(dup.warnings.iter().any(|w| w == "identical_series"));

    assert!(split_rhat(&[&c1]).is_none());
}
