use crate::common::*;
use hive_core::potentials::*;
use hive_core::*;

#[test]
fn all_9_pairwise_potentials_match_finite_difference() {
    assert_force_matches_fd(
        "LennardJones",
        |r| lennard_jones(r, 2.4, 1.5),
        &[2.2, 2.6, 3.5, 5.0],
        2e-3,
    );
    assert_force_matches_fd(
        "Morse",
        |r| morse(r, 12.0, 1.8, 2.5),
        &[2.1, 2.5, 3.0, 4.2],
        2e-3,
    );
    let tersoff_params = TersoffSimpleParams {
        big_a: 3264.7,
        big_b: 95.373,
        lambda1: 3.2394,
        lambda2: 1.3258,
        beta: 0.33675,
        n: 22.956,
        cutoff_r: 3.0,
        cutoff_d: 0.2,
    };
    assert_force_matches_fd(
        "TersoffSimple(lc=2.4)",
        |r| tersoff_simple(r, 2.4, tersoff_params),
        &[1.6, 2.2, 2.7, 2.95, 3.1, 3.5],
        5e-3,
    );
    assert_force_matches_fd(
        "Yukawa(kappa=0.4)",
        |r| yukawa(r, -15.0, 0.4, 10.0),
        &[1.5, 2.5, 5.0, 8.5],
        2e-3,
    );
    assert_force_matches_fd(
        "Yukawa(coulomb kappa=0)",
        |r| yukawa(r, 12.0, 0.0, 0.0),
        &[1.5, 3.0, 6.0],
        2e-3,
    );
    assert_force_matches_fd("WCA", |r| wca(r, 2.4, 1.2), &[2.1, 2.5, 2.68, 3.0], 2e-3);
    assert_force_matches_fd(
        "Buckingham",
        |r| buckingham(r, 120.0, 2.2, 15.0, 0.5),
        &[1.4, 2.0, 2.8, 4.0],
        2e-3,
    );
    assert_force_matches_fd(
        "Harmonic",
        |r| harmonic(r, 25.0, 2.2, 5.0),
        &[1.4, 2.2, 3.1, 4.5],
        2e-3,
    );
    assert_force_matches_fd(
        "Mie(10,5)",
        |r| mie(r, 2.5, 1.8, 10.0, 5.0),
        &[2.2, 2.6, 3.4, 4.5],
        2e-3,
    );
    assert_force_matches_fd(
        "Gaussian(core r0=0)",
        |r| gaussian(r, 8.0, 1.5, 0.0),
        &[0.5, 1.5, 3.0],
        2e-3,
    );
    assert_force_matches_fd(
        "Gaussian(well r0=3)",
        |r| gaussian(r, -6.0, 0.8, 3.0),
        &[2.2, 3.0, 3.8],
        2e-3,
    );

    // Check Mie(12,6) == LennardJones
    let (v_lj, f_lj) = lennard_jones(2.8, 2.4, 1.3);
    let (v_mie, f_mie) = mie(2.8, 2.4, 1.3, 12.0, 6.0);
    assert!((v_lj - v_mie).abs() < 1e-4);
    assert!((f_lj - f_mie).abs() < 1e-4);
}

#[test]
fn nve_velocity_verlet_conserves_total_energy() {
    let yaml = r#"
simulation:
  count: 120
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 50.0
  maxForce: 50000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.5
  size:
    width: 48
    height: 48
particles:
  A:
    color: "ffffff"
    radius: 1.0
    distribution: 1
interactions:
  morse:
    A-A: { De: 2.0, a: 1.5, re: 2.8 }
"#;
    let cfg = ValidatedConfig::try_from(parse_yaml_config(yaml).unwrap()).unwrap();
    let mut sim = CpuSimulation::new(&cfg, 42);
    // Warm up 50 steps to settle any mild initial overlaps, then check NVE drift over 400 steps
    sim.step(50);
    let s0 = sim.stats();
    let e0 = (s0.sum_ke + s0.sum_pe) as f64;
    sim.step(400);
    let s1 = sim.stats();
    let e1 = (s1.sum_ke + s1.sum_pe) as f64;
    let drift = ((e1 - e0) / e0.abs().max(1.0)).abs();
    assert!(
        drift < 0.01,
        "NVE Morse energy drift too large: e0={e0}, e1={e1}, drift={drift}"
    );
}

#[test]
fn force_kind_wca_yaml_name_matches_cleanly() {
    assert_eq!(
        ForceKind::from_yaml_name("weeksChandlerAndersen"),
        Some(ForceKind::Wca)
    );
    assert_eq!(
        ForceKind::from_yaml_name("weeks_chandler_andersen"),
        Some(ForceKind::Wca)
    );
    assert_eq!(
        ForceKind::from_yaml_name("weeks-chandler-andersen"),
        Some(ForceKind::Wca)
    );
    assert_eq!(ForceKind::from_yaml_name("wca"), Some(ForceKind::Wca));
}

#[test]
fn pair_table_uses_dedicated_buckingham_and_gaussian_slots() {
    use hive_core::{
        PairInteractionGpu, PairwiseForceRule, ParticleDef, SimulationConfig, SpeciesSpec,
        ThreeBodyForceRule,
    };
    use std::collections::BTreeMap;

    assert_eq!(std::mem::size_of::<PairInteractionGpu>(), 240);

    let cfg = SimulationConfig {
        particles: vec![SpeciesSpec {
            name: "A".into(),
            def: ParticleDef::default(),
        }],
        pairwise: vec![
            PairwiseForceRule {
                pair: ["A".into(), "A".into()],
                kind: ForceKind::Buckingham,
                params: BTreeMap::from([
                    ("A".into(), 120.0),
                    ("B".into(), 2.5),
                    ("C".into(), 15.0),
                    ("r_min".into(), 0.65),
                ]),
            },
            PairwiseForceRule {
                pair: ["A".into(), "A".into()],
                kind: ForceKind::Gaussian,
                params: BTreeMap::from([
                    ("A".into(), 4.5),
                    ("sigma".into(), 1.25),
                    ("r0".into(), 2.75),
                ]),
            },
            PairwiseForceRule {
                pair: ["A".into(), "A".into()],
                kind: ForceKind::Harmonic,
                params: BTreeMap::from([
                    ("k".into(), 12.0),
                    ("r0".into(), 1.8),
                    ("cutoff".into(), 3.2),
                ]),
            },
        ],
        three_body: vec![ThreeBodyForceRule {
            triplet: None,
            kind: ForceKind::StillingerWeber,
            params: BTreeMap::from([("gamma".into(), 1.4), ("cosTheta0".into(), -0.5)]),
        }],
        ..Default::default()
    };

    let table = cfg.to_gpu_pair_table();
    assert_eq!(table.len(), 1);
    let entry = table[0];

    // Buckingham uses dedicated [A, B, C, r_min] without touching sw_angle.
    assert_eq!(entry.buckingham, [120.0, 2.5, 15.0, 0.65]);
    // Gaussian uses dedicated [A, sigma, r0, 0.0] without touching harm_gauss or buckingham.
    assert_eq!(entry.gaussian, [4.5, 1.25, 2.75, 0.0]);
    // Harmonic and SW angle slots remain completely isolated.
    assert_eq!(entry.harm_gauss, [1.8, 3.2, 0.0, 0.0]);
    assert_eq!(entry.sw_angle, [1.4, -0.5, 0.0, 0.0]);
}

#[test]
fn shifted_lj_is_conservative_inside_and_continuous_at_cutoff() {
    use hive_core::potentials::eval_pairwise_entry;
    let yaml = include_str!("../../../../tools/examples/shifted-lj.yml");
    let cfg = ValidatedConfig::try_from(parse_yaml_config(yaml).unwrap()).unwrap();
    let pair = cfg.to_gpu_pair_table()[0];
    let eval = |r| eval_pairwise_entry(&pair, r, 0.0, 1e5);
    assert_force_matches_fd("shifted LJ", eval, &[1.0, 1.2, 1.8, 2.49], 2e-3);
    let (v, f) = eval(2.5 - 1e-5);
    assert!(v.abs() < 1e-7 && f.abs() < 2e-6);
    assert_eq!(eval(2.5), (0.0, 0.0));
    assert_eq!(eval(3.0), (0.0, 0.0));

    let old = parse_yaml_config(&yaml.replace(", shiftedForceCutoff: 2.5", "")).unwrap();
    assert_eq!(
        eval_pairwise_entry(&old.to_gpu_pair_table()[0], 3.0, 0.0, 1e5),
        lennard_jones(3.0, 1.0, 1.0)
    );
    for bad in ["-1", "0", "2.51", "oops", "2.5, shifted_force_cutoff: 1"] {
        let text = yaml.replace(
            "shiftedForceCutoff: 2.5",
            &format!("shiftedForceCutoff: {bad}"),
        );
        assert!(ValidatedConfig::try_from(parse_yaml_config(&text).unwrap()).is_err());
    }
    for invalid in [
        yaml.replace("sigma: 1.0", "sigma: text"),
        yaml.replace("sigma: 1.0", "sigma: -1"),
        yaml.replace("epsilon: 1.0", "epsilon: -1"),
        format!("{yaml}  lj:\n    A-A: {{ sigma: 1.0, epsilon: 1.0 }}\n"),
    ] {
        assert!(ValidatedConfig::try_from(parse_yaml_config(&invalid).unwrap()).is_err());
    }
    let small = yaml.replace("depth: 8", "depth: 5");
    assert!(ValidatedConfig::try_from(parse_yaml_config(&small).unwrap()).is_err());
}

#[test]
fn pair_table_precomputes_max_cutoff_sq_yukawa_shift_and_mie_c() {
    use hive_core::{
        ForceKind, PairwiseForceRule, ParticleDef, SimulationConfig, SpeciesSpec,
        ThreeBodyForceRule,
    };
    use std::collections::BTreeMap;

    let make_cfg =
        |pairwise: Vec<PairwiseForceRule>, three_body: Vec<ThreeBodyForceRule>| SimulationConfig {
            particles: vec![SpeciesSpec {
                name: "A".into(),
                def: ParticleDef::default(),
            }],
            pairwise,
            three_body,
            ..Default::default()
        };

    // 1. Finite-only combination: WCA (r_cut = 1.1224621 * 2.0) + Yukawa (cutoff = 5.0) + shifted LJ (rc = 3.5).
    // max_cutoff_sq should be 5.0^2 = 25.0, harm_gauss[2] stays 3.5, harm_gauss[3] holds Yukawa v_shift.
    let finite_cfg = make_cfg(
        vec![
            PairwiseForceRule {
                pair: ["A".into(), "A".into()],
                kind: ForceKind::Wca,
                params: BTreeMap::from([("sigma".into(), 2.0), ("epsilon".into(), 1.5)]),
            },
            PairwiseForceRule {
                pair: ["A".into(), "A".into()],
                kind: ForceKind::Yukawa,
                params: BTreeMap::from([
                    ("strength".into(), 4.0),
                    ("kappa".into(), 0.3),
                    ("cutoff".into(), 5.0),
                ]),
            },
            PairwiseForceRule {
                pair: ["A".into(), "A".into()],
                kind: ForceKind::LennardJones,
                params: BTreeMap::from([
                    ("sigma".into(), 1.0),
                    ("epsilon".into(), 1.0),
                    ("shiftedForceCutoff".into(), 3.5),
                ]),
            },
        ],
        vec![],
    );
    let finite_entry = finite_cfg.try_to_gpu_pair_table().unwrap()[0];
    assert!((finite_entry.morse[3] - 25.0).abs() < 1e-5);
    assert!((finite_entry.harm_gauss[2] - 3.5).abs() < 1e-6);
    let expected_v_shift = 4.0 * (-0.3f32 * 5.0).exp() / 5.0;
    assert!((finite_entry.harm_gauss[3] - expected_v_shift).abs() < 1e-6);

    // 2. Finite-only WCA + Tersoff + SW + Harmonic (cutoff > 0): max_cutoff_sq picks the largest finite cutoff.
    let multi_finite_cfg = make_cfg(
        vec![
            PairwiseForceRule {
                pair: ["A".into(), "A".into()],
                kind: ForceKind::Wca,
                params: BTreeMap::from([("sigma".into(), 1.5), ("epsilon".into(), 1.0)]),
            },
            PairwiseForceRule {
                pair: ["A".into(), "A".into()],
                kind: ForceKind::TersoffSimple,
                params: BTreeMap::from([("cutoffR".into(), 2.8), ("cutoffD".into(), 0.2)]),
            },
            PairwiseForceRule {
                pair: ["A".into(), "A".into()],
                kind: ForceKind::Harmonic,
                params: BTreeMap::from([
                    ("k".into(), 5.0),
                    ("r0".into(), 1.2),
                    ("cutoff".into(), 2.5),
                ]),
            },
        ],
        vec![ThreeBodyForceRule {
            triplet: None,
            kind: ForceKind::StillingerWeber,
            params: BTreeMap::from([("sigma".into(), 2.0), ("a".into(), 1.8)]),
        }],
    );
    let multi_finite_entry = multi_finite_cfg.try_to_gpu_pair_table().unwrap()[0];
    // SW r_cut = 1.8 * 2.0 = 3.6 > Tersoff upper (3.0) > Harmonic (2.5) > WCA (1.6837)
    assert!((multi_finite_entry.morse[3] - 3.6 * 3.6).abs() < 1e-4);

    // 3. Mixed finite + unbounded pairs must set max_cutoff_sq = 0.0.
    for unbounded_rule in [
        PairwiseForceRule {
            pair: ["A".into(), "A".into()],
            kind: ForceKind::Morse,
            params: BTreeMap::from([("De".into(), 1.0), ("a".into(), 1.0), ("re".into(), 1.0)]),
        },
        PairwiseForceRule {
            pair: ["A".into(), "A".into()],
            kind: ForceKind::LennardJones,
            params: BTreeMap::from([("sigma".into(), 1.0), ("epsilon".into(), 1.0)]),
        },
        PairwiseForceRule {
            pair: ["A".into(), "A".into()],
            kind: ForceKind::Gaussian,
            params: BTreeMap::from([("A".into(), 1.0), ("sigma".into(), 1.0), ("r0".into(), 0.0)]),
        },
        PairwiseForceRule {
            pair: ["A".into(), "A".into()],
            kind: ForceKind::Buckingham,
            params: BTreeMap::from([("A".into(), 10.0), ("B".into(), 2.0), ("C".into(), 1.0)]),
        },
        PairwiseForceRule {
            pair: ["A".into(), "A".into()],
            kind: ForceKind::Mie,
            params: BTreeMap::from([
                ("sigma".into(), 1.0),
                ("epsilon".into(), 1.0),
                ("n".into(), 12.0),
                ("m".into(), 6.0),
            ]),
        },
    ] {
        let mixed_cfg = make_cfg(
            vec![
                PairwiseForceRule {
                    pair: ["A".into(), "A".into()],
                    kind: ForceKind::Wca,
                    params: BTreeMap::from([("sigma".into(), 1.0), ("epsilon".into(), 1.0)]),
                },
                unbounded_rule,
            ],
            vec![],
        );
        let entry = mixed_cfg.try_to_gpu_pair_table().unwrap()[0];
        assert_eq!(entry.morse[3], 0.0);
    }

    // 4. Yukawa and Harmonic with cutoff <= 0.0 must have max_cutoff_sq = 0.0 and Yukawa v_shift = 0.0.
    let zero_cut_cfg = make_cfg(
        vec![
            PairwiseForceRule {
                pair: ["A".into(), "A".into()],
                kind: ForceKind::Yukawa,
                params: BTreeMap::from([
                    ("strength".into(), 2.5),
                    ("kappa".into(), 0.5),
                    ("cutoff".into(), 0.0),
                ]),
            },
            PairwiseForceRule {
                pair: ["A".into(), "A".into()],
                kind: ForceKind::Harmonic,
                params: BTreeMap::from([
                    ("k".into(), 10.0),
                    ("r0".into(), 1.0),
                    ("cutoff".into(), -1.0),
                ]),
            },
        ],
        vec![],
    );
    let zero_cut_entry = zero_cut_cfg.try_to_gpu_pair_table().unwrap()[0];
    assert_eq!(zero_cut_entry.morse[3], 0.0);
    assert_eq!(zero_cut_entry.harm_gauss[3], 0.0);

    // 5. Mie precomputed normalization constant c: valid (10, 6) and invalid (6, 6) fallback to (12, 6).
    let mie_valid_cfg = make_cfg(
        vec![PairwiseForceRule {
            pair: ["A".into(), "A".into()],
            kind: ForceKind::Mie,
            params: BTreeMap::from([
                ("sigma".into(), 1.2),
                ("epsilon".into(), 0.8),
                ("n".into(), 10.0),
                ("m".into(), 6.0),
            ]),
        }],
        vec![],
    );
    let mie_valid = mie_valid_cfg.try_to_gpu_pair_table().unwrap()[0];
    let expected_c_10_6 = (10.0f32 / 4.0) * (10.0f32 / 6.0).powf(6.0 / 4.0);
    assert_eq!(mie_valid.mie_gauss[2], 10.0);
    assert_eq!(mie_valid.mie_gauss[3], 6.0);
    assert!((mie_valid.gaussian[3] - expected_c_10_6).abs() < 1e-5);
    assert_eq!(mie_valid.morse[3], 0.0);

    let mie_invalid_cfg = make_cfg(
        vec![PairwiseForceRule {
            pair: ["A".into(), "A".into()],
            kind: ForceKind::Mie,
            params: BTreeMap::from([
                ("sigma".into(), 1.2),
                ("epsilon".into(), 0.8),
                ("n".into(), 6.0),
                ("m".into(), 6.0),
            ]),
        }],
        vec![],
    );
    let mie_invalid = mie_invalid_cfg.try_to_gpu_pair_table().unwrap()[0];
    assert_eq!(mie_invalid.mie_gauss[2], 12.0);
    assert_eq!(mie_invalid.mie_gauss[3], 6.0);
    // For (12, 6), C = (12/6) * (12/6)^(6/6) = 4.0
    assert!((mie_invalid.gaussian[3] - 4.0).abs() < 1e-5);
}

#[test]
fn cached_pair_evaluators_match_uncached_across_all_potentials_and_edge_cases() {
    use hive_core::gpu_flags::{
        PAIR_BUCKINGHAM, PAIR_GAUSSIAN, PAIR_HARMONIC, PAIR_LENNARD_JONES, PAIR_MIE, PAIR_MORSE,
        PAIR_STILLINGER_WEBER, PAIR_TERSOFF_SIMPLE, PAIR_WCA, PAIR_YUKAWA,
    };
    use hive_core::potentials::{
        eval_pairwise_entry, eval_pairwise_entry_cached, mie, mie_validated_norm, mie_with_norm,
        stillinger_weber_two_body, tersoff_b_ij, tersoff_simple, tersoff_simple_with_b_ij, yukawa,
        yukawa_v_shift, yukawa_with_shift, CachedPairInvariants, EXP_CLAMP_MAX, EXP_CLAMP_MIN,
        R_SAFE_MIN, SW_DENOM_EPS, SW_S_MIN,
    };
    use hive_core::PairInteractionGpu;

    let assert_close = |label: &str, a: (f32, f32), b: (f32, f32), tol: f32| {
        let dv = (a.0 - b.0).abs();
        let df = (a.1 - b.1).abs();
        let v_scale = a.0.abs().max(b.0.abs()).max(1.0);
        let f_scale = a.1.abs().max(b.1.abs()).max(1.0);
        assert!(
            dv <= tol * v_scale && df <= tol * f_scale,
            "{label}: cached={a:?} uncached={b:?} dv={dv} df={df}"
        );
    };

    let distances = [0.6f32, 0.9, 1.15, 1.5, 2.0, 2.5, 3.0, 4.5, 6.0, 9.0];
    let local_count = 3.25f32;
    let max_force = 1e5f32;

    // 1. All 10 pair potentials individually (plus shifted-force LJ and unbounded Yukawa/Harmonic).
    let mut entries: Vec<(&str, PairInteractionGpu, bool)> = Vec::new();

    // Legacy LJ (unbounded)
    let mut e = PairInteractionGpu::default();
    e.meta[0] = PAIR_LENNARD_JONES;
    e.lj_wca = [1.5, 2.0, 0.0, 0.0];
    entries.push(("lj_legacy", e, false));

    // Shifted-force LJ (bounded at rc=3.5)
    let mut e = PairInteractionGpu::default();
    e.meta[0] = PAIR_LENNARD_JONES;
    e.lj_wca = [1.5, 2.0, 0.0, 0.0];
    e.harm_gauss[2] = 3.5;
    entries.push(("lj_shifted", e, true));

    // Morse (unbounded)
    let mut e = PairInteractionGpu::default();
    e.meta[0] = PAIR_MORSE;
    e.morse = [4.0, 1.8, 2.2, 0.0];
    entries.push(("morse", e, false));

    // Tersoff simple (bounded at cutoff_r + cutoff_d = 3.1)
    let mut e = PairInteractionGpu::default();
    e.meta[0] = PAIR_TERSOFF_SIMPLE;
    e.tersoff_a = [1800.0, 450.0, 2.6, 1.5];
    e.tersoff_b = [0.25, 0.78, 2.8, 0.3];
    entries.push(("tersoff", e, true));

    // Yukawa bounded (cutoff=5.0)
    let mut e = PairInteractionGpu::default();
    e.meta[0] = PAIR_YUKAWA;
    e.yukawa_harm = [12.0, 0.4, 5.0, 0.0];
    entries.push(("yukawa_bounded", e, true));

    // Yukawa unbounded (cutoff=0.0)
    let mut e = PairInteractionGpu::default();
    e.meta[0] = PAIR_YUKAWA;
    e.yukawa_harm = [-8.0, 0.2, 0.0, 0.0];
    entries.push(("yukawa_unbounded", e, false));

    // WCA (bounded at 2^(1/6)*sigma)
    let mut e = PairInteractionGpu::default();
    e.meta[0] = PAIR_WCA;
    e.lj_wca = [0.0, 0.0, 1.8, 1.5];
    entries.push(("wca", e, true));

    // Buckingham (unbounded)
    let mut e = PairInteractionGpu::default();
    e.meta[0] = PAIR_BUCKINGHAM;
    e.buckingham = [500.0, 2.5, 20.0, 1.1];
    entries.push(("buckingham", e, false));

    // Harmonic bounded (cutoff=4.0)
    let mut e = PairInteractionGpu::default();
    e.meta[0] = PAIR_HARMONIC;
    e.yukawa_harm[3] = 6.0;
    e.harm_gauss = [2.0, 4.0, 0.0, 0.0];
    entries.push(("harmonic_bounded", e, true));

    // Harmonic unbounded (cutoff=0.0)
    let mut e = PairInteractionGpu::default();
    e.meta[0] = PAIR_HARMONIC;
    e.yukawa_harm[3] = 6.0;
    e.harm_gauss = [2.0, 0.0, 0.0, 0.0];
    entries.push(("harmonic_unbounded", e, false));

    // Mie (unbounded, both valid custom exponents and degenerate fallback)
    let mut e = PairInteractionGpu::default();
    e.meta[0] = PAIR_MIE;
    e.mie_gauss = [1.7, 1.2, 9.0, 6.0];
    entries.push(("mie_9_6", e, false));

    let mut e = PairInteractionGpu::default();
    e.meta[0] = PAIR_MIE;
    e.mie_gauss = [1.7, 1.2, 6.0, 6.0];
    entries.push(("mie_fallback", e, false));

    // Gaussian (unbounded)
    let mut e = PairInteractionGpu::default();
    e.meta[0] = PAIR_GAUSSIAN;
    e.gaussian = [3.5, 1.1, 2.4, 0.0];
    entries.push(("gaussian", e, false));

    // Stillinger-Weber standard (p=4, q=0, bounded)
    let mut e = PairInteractionGpu::default();
    e.meta[0] = PAIR_STILLINGER_WEBER;
    e.sw_two = [2.168, 2.0951, 1.8, 7.049556];
    e.sw_three = [0.602225, 4.0, 0.0, 21.0];
    e.sw_angle = [1.2, -1.0 / 3.0, 0.0, 0.0];
    entries.push(("sw_standard", e, true));

    // Stillinger-Weber fractional exponents (p=3.5, q=0.5, bounded)
    let mut e = PairInteractionGpu::default();
    e.meta[0] = PAIR_STILLINGER_WEBER;
    e.sw_two = [2.168, 2.0951, 1.8, 7.049556];
    e.sw_three = [0.602225, 3.5, 0.5, 21.0];
    e.sw_angle = [1.2, -1.0 / 3.0, 0.0, 0.0];
    entries.push(("sw_fractional", e, true));

    // Mixed bounded (Yukawa cutoff=4.0 + WCA) + unbounded (Morse)
    let mut e = PairInteractionGpu::default();
    e.meta[0] = PAIR_MORSE | PAIR_YUKAWA | PAIR_WCA;
    e.morse = [3.0, 1.5, 2.1, 0.0];
    e.yukawa_harm = [10.0, 0.5, 4.0, 0.0];
    e.lj_wca = [0.0, 0.0, 1.4, 1.0];
    entries.push(("mixed_morse_yukawa_wca", e, false));

    // Mixed bounded-only (WCA + Yukawa cutoff=5.0 + Harmonic cutoff=3.5)
    let mut e = PairInteractionGpu::default();
    e.meta[0] = PAIR_WCA | PAIR_YUKAWA | PAIR_HARMONIC;
    e.lj_wca = [0.0, 0.0, 1.4, 1.0];
    e.yukawa_harm = [10.0, 0.5, 5.0, 4.0];
    e.harm_gauss = [2.0, 3.5, 0.0, 0.0];
    entries.push(("mixed_bounded_only", e, true));

    for (name, entry, expect_finite_cut) in &entries {
        let cache = CachedPairInvariants::from_entry(entry);
        assert_eq!(
            cache.max_r_cut_sq.is_finite(),
            *expect_finite_cut,
            "{name}: unexpected max_r_cut_sq={}",
            cache.max_r_cut_sq
        );
        let b_ij = if (cache.flags & PAIR_TERSOFF_SIMPLE) != 0 {
            tersoff_b_ij(local_count, entry.tersoff_b[0], entry.tersoff_b[1])
        } else {
            0.0
        };
        for &r in &distances {
            let uncached = eval_pairwise_entry(entry, r, local_count, max_force);
            let r2 = r * r;
            let cached = if r2 > cache.max_r_cut_sq {
                (0.0, 0.0)
            } else {
                eval_pairwise_entry_cached(entry, &cache, r, b_ij, max_force)
            };
            assert_close(&format!("{name} r={r}"), cached, uncached, 1e-6);
        }
    }

    // 2. Direct helper parity checks.
    let v_shift = yukawa_v_shift(12.0, 0.4, 5.0);
    for &r in &[0.8f32, 2.5, 4.999, 5.0, 6.0] {
        assert_close(
            "yukawa_with_shift",
            yukawa_with_shift(r, 12.0, 0.4, 5.0, v_shift),
            yukawa(r, 12.0, 0.4, 5.0),
            1e-6,
        );
    }
    let (mn, mm, mc) = mie_validated_norm(10.0, 5.0);
    for &r in &[1.0f32, 1.7, 2.5, 5.0] {
        assert_close(
            "mie_with_norm",
            mie_with_norm(r, 1.7, 1.2, mn, mm, mc),
            mie(r, 1.7, 1.2, 10.0, 5.0),
            1e-6,
        );
    }
    let b_ij = tersoff_b_ij(local_count, 0.25, 0.78);
    for &r in &[1.2f32, 2.4, 2.8, 3.05, 3.1, 4.0] {
        assert_close(
            "tersoff_simple_with_b_ij",
            tersoff_simple_with_b_ij(r, b_ij, 1800.0, 450.0, 2.6, 1.5, 2.8, 0.3),
            tersoff_simple(
                r,
                local_count,
                TersoffSimpleParams {
                    big_a: 1800.,
                    big_b: 450.,
                    lambda1: 2.6,
                    lambda2: 1.5,
                    beta: 0.25,
                    n: 0.78,
                    cutoff_r: 2.8,
                    cutoff_d: 0.3,
                },
            ),
            1e-6,
        );
    }

    // 3. Verify Stillinger-Weber fast path (p=4, q=0) matches generic ln/exp reference.
    let sw_generic_ref =
        |r: f32, eps: f32, sigma: f32, a_cut: f32, big_a: f32, big_b: f32, p: f32, q: f32| {
            let sig = sigma.max(R_SAFE_MIN);
            let r_cut = a_cut * sig;
            if r >= r_cut {
                return (0.0, 0.0);
            }
            let denom = r - r_cut;
            if denom >= SW_DENOM_EPS {
                return (0.0, 0.0);
            }
            let r_safe = r.max(R_SAFE_MIN);
            let s = (r_safe / sig).max(SW_S_MIN);
            let log_s = s.ln();
            let sp = (-p * log_s).clamp(EXP_CLAMP_MIN, EXP_CLAMP_MAX).exp();
            let sq = (-q * log_s).clamp(EXP_CLAMP_MIN, EXP_CLAMP_MAX).exp();
            let g = big_b * sp - sq;
            let dg = (-p * big_b * (sp / s) + q * (sq / s)) / sig;
            let exp_term = (sig / denom).clamp(EXP_CLAMP_MIN, 0.0).exp();
            let dexp = exp_term * (-sig / (denom * denom));
            let pref = eps * big_a;
            (pref * g * exp_term, -pref * (dg * exp_term + g * dexp))
        };
    for &r in &[1.5f32, 2.0, 2.35, 3.0, 3.7, 3.8] {
        assert_close(
            &format!("sw_fast_path r={r}"),
            stillinger_weber_two_body(
                r,
                StillingerWeberTwoBodyParams {
                    epsilon: 2.168,
                    sigma: 2.0951,
                    a_cut: 1.8,
                    big_a: 7.049556,
                    big_b: 0.602225,
                    p: 4.0,
                    q: 0.0,
                },
            ),
            sw_generic_ref(r, 2.168, 2.0951, 1.8, 7.049556, 0.602225, 4.0, 0.0),
            1e-5,
        );
        assert_close(
            &format!("sw_fractional_path r={r}"),
            stillinger_weber_two_body(
                r,
                StillingerWeberTwoBodyParams {
                    epsilon: 2.168,
                    sigma: 2.0951,
                    a_cut: 1.8,
                    big_a: 7.049556,
                    big_b: 0.602225,
                    p: 3.5,
                    q: 0.5,
                },
            ),
            sw_generic_ref(r, 2.168, 2.0951, 1.8, 7.049556, 0.602225, 3.5, 0.5),
            1e-6,
        );
    }
}
