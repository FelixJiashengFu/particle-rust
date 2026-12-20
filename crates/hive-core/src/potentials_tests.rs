use glam::Vec3;

use crate::gpu_types::{
    PairInteractionGpu, SpeciesGpu, INDIV_ELECTRIC, INDIV_GRAVITY, INDIV_HARMONIC_TRAP,
    INDIV_MAGNETIC, INDIV_VORTEX, PAIR_BUCKINGHAM, PAIR_GAUSSIAN, PAIR_HARMONIC,
    PAIR_LENNARD_JONES, PAIR_MIE, PAIR_MORSE, PAIR_STILLINGER_WEBER, PAIR_TERSOFF_SIMPLE, PAIR_WCA,
    PAIR_YUKAWA,
};

use super::*;

fn sample_pair_entry() -> PairInteractionGpu {
    PairInteractionGpu {
        meta: [0; 4],
        lj_wca: [2.4, 1.5, 2.2, 1.2],
        morse: [12.0, 1.8, 2.5, 0.0],
        tersoff_a: [3264.7, 95.373, 3.2394, 1.3258],
        tersoff_b: [0.33675, 22.956, 3.0, 0.2],
        yukawa_harm: [-15.0, 0.4, 10.0, 25.0],
        buckingham: [120.0, 2.2, 15.0, 0.5],
        mie_gauss: [2.5, 1.8, 10.0, 5.0],
        harm_gauss: [2.2, 5.0, 0.0, 0.0],
        gaussian: [-6.0, 0.8, 3.0, 0.0],
        sw_two: [2.168, 2.0951, 1.80, 7.049_556],
        sw_three: [0.602_224_6, 4.0, 0.0, 21.0],
        sw_angle: [1.20, -1.0 / 3.0, 0.0, 0.0],
        ..PairInteractionGpu::default()
    }
}

#[test]
fn eval_pairwise_entry_dispatches_all_flags_and_clamps_forces() {
    let base = sample_pair_entry();
    let r = 2.1f32;
    let lc = 2.4f32;
    let max_f = 1e6f32;

    // Zero flags -> zero potential and force
    assert_eq!(eval_pairwise_entry(&base, r, lc, max_f), (0.0, 0.0));

    // Each single flag matches its standalone potential
    let cases: [(u32, (f32, f32)); 10] = [
        (PAIR_LENNARD_JONES, lennard_jones(r, 2.4, 1.5)),
        (PAIR_MORSE, morse(r, 12.0, 1.8, 2.5)),
        (
            PAIR_TERSOFF_SIMPLE,
            tersoff_simple(r, lc, TersoffSimpleParams::from_pair_entry(&base)),
        ),
        (PAIR_YUKAWA, yukawa(r, -15.0, 0.4, 10.0)),
        (PAIR_WCA, wca(r, 2.2, 1.2)),
        (PAIR_BUCKINGHAM, buckingham(r, 120.0, 2.2, 15.0, 0.5)),
        (PAIR_HARMONIC, harmonic(r, 25.0, 2.2, 5.0)),
        (PAIR_MIE, mie(r, 2.5, 1.8, 10.0, 5.0)),
        (PAIR_GAUSSIAN, gaussian(r, -6.0, 0.8, 3.0)),
        (
            PAIR_STILLINGER_WEBER,
            stillinger_weber_two_body(r, StillingerWeberTwoBodyParams::from_pair_entry(&base)),
        ),
    ];
    for (flag, expected) in cases {
        let mut entry = base;
        entry.meta[0] = flag;
        let got = eval_pairwise_entry(&entry, r, lc, max_f);
        assert!(
            (got.0 - expected.0).abs() < 1e-5 && (got.1 - expected.1).abs() < 1e-5,
            "flag {flag:#x}: got {got:?}, expected {expected:?}"
        );
    }

    // Shifted-force LJ branch when harm_gauss[2] (rc) > 0
    let mut shifted_lj = base;
    shifted_lj.meta[0] = PAIR_LENNARD_JONES;
    shifted_lj.harm_gauss[2] = 6.0;
    let got_sf = eval_pairwise_entry(&shifted_lj, r, lc, max_f);
    let exp_sf = shifted_force_lj(r, 2.4, 1.5, 6.0);
    assert!((got_sf.0 - exp_sf.0).abs() < 1e-5 && (got_sf.1 - exp_sf.1).abs() < 1e-5);

    // Combined flags sum energies and clamp each pair contribution independently
    let mut combined = base;
    combined.meta[0] = PAIR_LENNARD_JONES | PAIR_MORSE;
    let (v_lj, f_lj) = lennard_jones(r, 2.4, 1.5);
    let (v_m, f_m) = morse(r, 12.0, 1.8, 2.5);
    let clamp = 5.0f32;
    let (v_comb, f_comb) = eval_pairwise_entry(&combined, r, lc, clamp);
    assert!((v_comb - (v_lj + v_m)).abs() < 1e-5);
    let exp_f_comb = f_lj.clamp(-clamp, clamp) + f_m.clamp(-clamp, clamp);
    assert!((f_comb - exp_f_comb).abs() < 1e-5);
}

#[test]
fn eval_individual_forces_covers_all_modes_and_2d_projection() {
    let pos = Vec3::new(3.0, -4.0, 2.0);
    let vel = Vec3::new(1.5, -0.5, 2.5);
    let mut sp = SpeciesGpu {
        color: [1.0; 4],
        phys: [1.0, 2.5, 0.4, -2.0], // radius, mass=2.5, inv_mass=0.4, charge=-2.0
        convert_meta: [-1, 0, 0, 0],
        convert_params: [0.0; 4],
        gravity_vec: [0.0, -9.8, 1.0, 3.0], // gx, gy, gz, vortex_inward=3.0
        electric_vec: [2.0, -1.0, 0.5, 0.0],
        magnetic_vec: [0.0, 0.0, 4.0, 0.0],
        vortex_params: [1.0, 2.0, 0.0, 5.0], // center=(1,2,0), strength=5.0
        trap_params: [0.5, -1.0, 0.5, 4.0],  // center=(0.5,-1,0.5), k=4.0
    };

    // Zero flags -> zero force and PE
    assert_eq!(
        eval_individual_forces(&sp, pos, vel, true),
        (0.0, Vec3::ZERO)
    );

    // Gravity
    sp.convert_meta[1] = INDIV_GRAVITY as i32;
    let (pe_g, f_g) = eval_individual_forces(&sp, pos, vel, true);
    let exp_fg = Vec3::new(0.0, -9.8, 1.0) * 2.5;
    assert!((f_g - exp_fg).length() < 1e-5);
    assert!((pe_g - (-exp_fg.dot(pos))).abs() < 1e-4);

    // Electric with explicit charge and zero-charge fallback to q = 1.0
    sp.convert_meta[1] = INDIV_ELECTRIC as i32;
    let (pe_e, f_e) = eval_individual_forces(&sp, pos, vel, true);
    let exp_fe = Vec3::new(2.0, -1.0, 0.5) * -2.0;
    assert!((f_e - exp_fe).length() < 1e-5);
    assert!((pe_e - (-exp_fe.dot(pos))).abs() < 1e-5);

    let mut neutral = sp;
    neutral.phys[3] = 0.0;
    let (_, f_e_neutral) = eval_individual_forces(&neutral, pos, vel, true);
    assert!((f_e_neutral - Vec3::new(2.0, -1.0, 0.5)).length() < 1e-5);

    // Magnetic Lorentz (zero PE) + zero-charge fallback
    sp.convert_meta[1] = INDIV_MAGNETIC as i32;
    let (pe_m, f_m) = eval_individual_forces(&sp, pos, vel, true);
    assert_eq!(pe_m, 0.0);
    assert!((f_m - vel.cross(Vec3::new(0.0, 0.0, 4.0)) * -2.0).length() < 1e-5);
    neutral.convert_meta[1] = INDIV_MAGNETIC as i32;
    let (_, f_m_neutral) = eval_individual_forces(&neutral, pos, vel, true);
    assert!((f_m_neutral - vel.cross(Vec3::new(0.0, 0.0, 4.0))).length() < 1e-5);

    // Vortex (XY swirl + inward pull, zero PE)
    sp.convert_meta[1] = INDIV_VORTEX as i32;
    let (pe_v, f_v) = eval_individual_forces(&sp, pos, vel, true);
    assert_eq!(pe_v, 0.0);
    let d_xy = Vec3::new(pos.x - 1.0, pos.y - 2.0, 0.0);
    let dist = d_xy.length().max(1.0);
    let exp_fv = Vec3::new(-d_xy.y, d_xy.x, 0.0) / dist * 5.0 - d_xy * (3.0 / dist);
    assert!((f_v - exp_fv).length() < 1e-5);

    // Harmonic trap: 3D vs 2D z-zeroing
    sp.convert_meta[1] = INDIV_HARMONIC_TRAP as i32;
    let (pe_t3, f_t3) = eval_individual_forces(&sp, pos, vel, true);
    let d3 = pos - Vec3::new(0.5, -1.0, 0.5);
    assert!((f_t3 - (-d3 * 4.0)).length() < 1e-5);
    assert!((pe_t3 - 0.5 * 4.0 * d3.length_squared()).abs() < 1e-4);

    let (pe_t2, f_t2) = eval_individual_forces(&sp, pos, vel, false);
    let d2 = Vec3::new(d3.x, d3.y, 0.0);
    assert_eq!(f_t2.z, 0.0);
    assert!((f_t2 - (-d2 * 4.0)).length() < 1e-5);
    assert!((pe_t2 - 0.5 * 4.0 * d2.length_squared()).abs() < 1e-4);

    // Combined flags with 2D z-zeroing
    sp.convert_meta[1] = (INDIV_GRAVITY | INDIV_ELECTRIC) as i32;
    let (_, f_2d) = eval_individual_forces(&sp, pos, vel, false);
    assert_eq!(f_2d.z, 0.0);
    assert!((f_2d.x - (exp_fg.x + exp_fe.x)).abs() < 1e-5);
    assert!((f_2d.y - (exp_fg.y + exp_fe.y)).abs() < 1e-5);
}

#[test]
fn buckingham_short_range_wall_is_repulsive_and_consistent_with_energy() {
    let (a, b, c, r_min) = (120.0, 2.2, 15.0, 0.8);
    let (v_at_min, _) = buckingham(r_min, a, b, c, r_min);
    let (v_below, f_below) = buckingham(0.5, a, b, c, r_min);
    assert!(v_below > v_at_min, "wall potential must rise for r < r_min");
    assert!(
        f_below >= 10.0 + 500.0 * (r_min - 0.5) - 1e-4,
        "wall force should enforce repulsive floor: {f_below}"
    );

    // Finite difference check inside the r < r_min short-range wall
    let r = 0.55f32;
    let h = 5e-4f32;
    let (_, f_ana) = buckingham(r, a, b, c, r_min);
    let (vp, _) = buckingham(r + h, a, b, c, r_min);
    let (vm, _) = buckingham(r - h, a, b, c, r_min);
    let f_fd = -(vp - vm) / (2.0 * h);
    assert!(
        (f_ana - f_fd).abs() / f_ana.abs().max(1.0) < 2e-3,
        "buckingham wall derivative mismatch: ana={f_ana}, fd={f_fd}"
    );

    // r_min <= 0 bypasses the wall branch and evaluates raw exp-6 (attractive collapse at small r)
    let (v_no_wall, _) = buckingham(0.5, a, b, c, 0.0);
    assert!(v_no_wall < 0.0, "r_min=0 should bypass short-range wall");
}

#[test]
fn buckingham_small_r_min_and_large_c_clamps_sixth_power_denominator() {
    let (a, b, r_min, r) = (120.0f32, 2.2f32, 0.0005f32, 0.0003f32);
    assert!(r_min.powi(6) < BUCKINGHAM_R6_MIN);

    // Large C where raw r_min^6 = 1.5625e-20 would overflow f32::MAX (3.4e38) to -inf,
    // while clamping r^6 at BUCKINGHAM_R6_MIN (1e-18) keeps energy and wall force finite.
    let large_c = 1.0e20f32;
    let (v_large, f_large) = buckingham(r, a, b, large_c, r_min);
    assert!(
        v_large.is_finite() && f_large.is_finite(),
        "expected finite energy/force for large C with r_min={r_min}, got v={v_large}, f={f_large}"
    );
    let expected_inv6 = 1.0 / BUCKINGHAM_R6_MIN;
    let expected_v_large = a * (-b * r_min).exp() - large_c * expected_inv6;
    assert!(
        (v_large - expected_v_large).abs() <= 1e-5 * expected_v_large.abs(),
        "wall branch should clamp r_min^6 to 1e-18: got {v_large}, expected {expected_v_large}"
    );

    // Wall-bypass branch (r_min = 0) at r < 0.001 also clamps r_safe^6 at BUCKINGHAM_R6_MIN.
    let c = 15.0f32;
    let (v_raw, f_raw) = buckingham(r, a, b, c, 0.0);
    let expected_v_raw = a * (-b * r).exp() - c * expected_inv6;
    let expected_f_raw = a * b * (-b * r).exp() - 6.0 * c * expected_inv6 / r;
    assert!(v_raw.is_finite() && f_raw.is_finite());
    assert!(
        (v_raw - expected_v_raw).abs() <= 1e-5 * expected_v_raw.abs(),
        "raw branch V should clamp r_safe^6 to 1e-18: got {v_raw}, expected {expected_v_raw}"
    );
    assert!(
        (f_raw - expected_f_raw).abs() <= 1e-5 * expected_f_raw.abs(),
        "raw branch F should clamp r_safe^6 to 1e-18: got {f_raw}, expected {expected_f_raw}"
    );
}

#[test]
fn mie_degenerate_exponents_fall_back_to_lj_12_6() {
    let (r, sigma, epsilon) = (2.6, 2.4, 1.3);
    let expected = mie(r, sigma, epsilon, 12.0, 6.0);
    let lj = lennard_jones(r, sigma, epsilon);
    assert!((expected.0 - lj.0).abs() < 1e-4 && (expected.1 - lj.1).abs() < 1e-4);

    for (n, m) in [
        (6.0, 6.0),
        (8.0, 8.0005),
        (0.0, 6.0),
        (-2.0, 6.0),
        (12.0, 0.0),
        (12.0, -4.0),
    ] {
        let got = mie(r, sigma, epsilon, n, m);
        assert!(
            (got.0 - expected.0).abs() < 1e-6 && (got.1 - expected.1).abs() < 1e-6,
            "mie(n={n}, m={m}) did not fall back to (12, 6): got {got:?}, expected {expected:?}"
        );
    }
}

#[test]
fn cached_pair_invariants_r2_only_flag_gating() {
    let base = sample_pair_entry();

    // Empty flags -> false
    assert!(!CachedPairInvariants::from_entry(&base).r2_only);

    // Unshifted LJ, WCA, and LJ | WCA -> true
    for flag in [PAIR_LENNARD_JONES, PAIR_WCA, PAIR_LENNARD_JONES | PAIR_WCA] {
        let mut entry = base;
        entry.meta[0] = flag;
        entry.harm_gauss[2] = 0.0;
        assert!(
            CachedPairInvariants::from_entry(&entry).r2_only,
            "flag {flag:#x} should enable r2_only"
        );
    }

    // Shifted-force LJ (harm_gauss[2] > 0) -> false
    let mut shifted_lj = base;
    shifted_lj.meta[0] = PAIR_LENNARD_JONES;
    shifted_lj.harm_gauss[2] = 5.0;
    assert!(!CachedPairInvariants::from_entry(&shifted_lj).r2_only);

    // Other potentials or combined potentials with non-LJ/WCA flags -> false
    for flag in [
        PAIR_MORSE,
        PAIR_TERSOFF_SIMPLE,
        PAIR_YUKAWA,
        PAIR_BUCKINGHAM,
        PAIR_HARMONIC,
        PAIR_MIE,
        PAIR_GAUSSIAN,
        PAIR_STILLINGER_WEBER,
        PAIR_LENNARD_JONES | PAIR_MORSE,
        PAIR_WCA | PAIR_YUKAWA,
        PAIR_WCA | PAIR_STILLINGER_WEBER,
    ] {
        let mut entry = base;
        entry.meta[0] = flag;
        assert!(
            !CachedPairInvariants::from_entry(&entry).r2_only,
            "flag {flag:#x} must disable r2_only"
        );
    }
}

#[test]
fn eval_pairwise_r2_fast_matches_r_path_and_falls_back_on_edge_cases() {
    let base = sample_pair_entry();
    let max_force = 10_000.0f32;

    for flag in [PAIR_LENNARD_JONES, PAIR_WCA, PAIR_LENNARD_JONES | PAIR_WCA] {
        let mut entry = base;
        entry.meta[0] = flag;
        let cache = CachedPairInvariants::from_entry(&entry);
        assert!(cache.r2_only);

        // Separations inside WCA cutoff, across WCA cutoff, and in LJ attractive tail
        for &r in &[1.6f32, 2.0, 2.4, 2.469, 2.47, 2.8, 4.0, 6.0] {
            let r2 = r * r;
            let (v_ref, f_ref) = eval_pairwise_entry_cached(&entry, &cache, r, 0.0, max_force);
            let got = eval_pairwise_r2_fast(&entry, &cache, r2, max_force);
            let (v_fast, f_over_r) = got.expect("regular separation should use r2 fast path");
            let f_fast = f_over_r * r;

            let v_scale = v_ref.abs().max(1.0);
            let f_scale = f_ref.abs().max(1.0);
            assert!(
                (v_fast - v_ref).abs() <= 1e-5 * v_scale,
                "flag={flag:#x} r={r}: v mismatch fast={v_fast} ref={v_ref}"
            );
            assert!(
                (f_fast - f_ref).abs() <= 1e-5 * f_scale,
                "flag={flag:#x} r={r}: f mismatch fast={f_fast} ref={f_ref}"
            );
        }

        // Tiny separations (1e-10 <= r2 < R_SAFE_MIN^2) must fall back to None
        assert!(
            eval_pairwise_r2_fast(&entry, &cache, 1e-10, max_force).is_none(),
            "flag={flag:#x}: r2=1e-10 must fall back"
        );
        assert!(
            eval_pairwise_r2_fast(&entry, &cache, (0.5 * R_SAFE_MIN).powi(2), max_force).is_none(),
            "flag={flag:#x}: r2 < R_SAFE_MIN^2 must fall back"
        );

        // Force clamping (small r where |f| > max_force) must fall back to None
        let small_r = 0.8f32;
        assert!(
            eval_pairwise_r2_fast(&entry, &cache, small_r * small_r, 10.0).is_none(),
            "flag={flag:#x}: clamped force must fall back"
        );
    }
}

#[test]
fn pair_cutoff_aligns_cpu_and_gpu_rounding_and_non_positive_cutoffs() {
    use crate::config::{
        ForceKind, PairwiseForceRule, ParticleDef, SimulationConfig, SpeciesSpec,
        ThreeBodyForceRule,
    };
    use std::collections::BTreeMap;

    // 1. Empty entry -> Empty -> CPU 0.0, GPU 0.0.
    let empty = PairInteractionGpu::default();
    assert_eq!(PairCutoff::from_entry(&empty), PairCutoff::Empty);
    assert_eq!(PairCutoff::Empty.to_cpu_max_r_cut_sq(), 0.0);
    assert_eq!(PairCutoff::Empty.to_gpu_max_cutoff_sq(), 0.0);

    // 2. Non-positive Tersoff, WCA, and Stillinger-Weber cutoffs alone -> Empty (skipped).
    let mut non_pos_wca = PairInteractionGpu::default();
    non_pos_wca.meta[0] = PAIR_WCA;
    non_pos_wca.lj_wca = [0.0, 0.0, 0.0, 1.0];
    assert_eq!(PairCutoff::from_entry(&non_pos_wca), PairCutoff::Empty);

    let mut non_pos_tersoff = PairInteractionGpu::default();
    non_pos_tersoff.meta[0] = PAIR_TERSOFF_SIMPLE;
    non_pos_tersoff.tersoff_b = [0.3, 1.0, -0.5, 0.1];
    assert_eq!(PairCutoff::from_entry(&non_pos_tersoff), PairCutoff::Empty);

    let mut non_pos_sw = PairInteractionGpu::default();
    non_pos_sw.meta[0] = PAIR_STILLINGER_WEBER;
    non_pos_sw.sw_two = [1.0, 2.0, 0.0, 7.0];
    assert_eq!(PairCutoff::from_entry(&non_pos_sw), PairCutoff::Empty);

    // 3. Non-positive WCA/Tersoff/SW combined with a finite Harmonic cutoff (5.0):
    // Both CPU and GPU must preserve Finite(5.0) with .next_up() rounding.
    let cfg = SimulationConfig {
        particles: vec![SpeciesSpec {
            name: "A".into(),
            def: ParticleDef::default(),
        }],
        pairwise: vec![
            PairwiseForceRule {
                pair: ["A".into(), "A".into()],
                kind: ForceKind::Wca,
                params: BTreeMap::from([("sigma".into(), 0.0), ("epsilon".into(), 1.0)]),
            },
            PairwiseForceRule {
                pair: ["A".into(), "A".into()],
                kind: ForceKind::TersoffSimple,
                params: BTreeMap::from([("cutoffR".into(), -1.0), ("cutoffD".into(), 0.1)]),
            },
            PairwiseForceRule {
                pair: ["A".into(), "A".into()],
                kind: ForceKind::Harmonic,
                params: BTreeMap::from([
                    ("k".into(), 5.0),
                    ("r0".into(), 1.0),
                    ("cutoff".into(), 5.0),
                ]),
            },
        ],
        three_body: vec![ThreeBodyForceRule {
            triplet: None,
            kind: ForceKind::StillingerWeber,
            params: BTreeMap::from([("sigma".into(), 2.0), ("a".into(), 0.0)]),
        }],
        ..Default::default()
    };
    let gpu_entry = cfg.try_to_gpu_pair_table().unwrap()[0];
    let cpu_cache = CachedPairInvariants::from_entry(&gpu_entry);
    let expected_sq = (5.0f32 * 5.0f32).next_up();
    assert_eq!(PairCutoff::from_entry(&gpu_entry), PairCutoff::Finite(5.0));
    assert_eq!(cpu_cache.max_r_cut_sq, expected_sq);
    assert_eq!(gpu_entry.morse[3], expected_sq);

    // 4. Unbounded entry -> CPU f32::INFINITY, GPU 0.0 sentinel.
    let mut unbounded = PairInteractionGpu::default();
    unbounded.meta[0] = PAIR_MORSE;
    unbounded.morse = [1.0, 1.0, 1.0, 0.0];
    assert_eq!(PairCutoff::from_entry(&unbounded), PairCutoff::Unbounded);
    assert_eq!(
        CachedPairInvariants::from_entry(&unbounded).max_r_cut_sq,
        f32::INFINITY
    );
    assert_eq!(
        PairCutoff::from_entry(&unbounded).to_gpu_max_cutoff_sq(),
        0.0
    );
}
