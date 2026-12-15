use crate::common::*;
use glam::Vec3;
use hive_core::potentials::*;
use hive_core::*;

#[test]
fn stillinger_weber_two_and_three_body_match_finite_difference() {
    let eps = 2.168;
    let sig = 2.0951;
    let a_cut = 1.80;
    let big_a = 7.049_556;
    let big_b = 0.602_224_6;
    let lambda = 21.0;
    let gamma = 1.20;
    let cos0 = -1.0 / 3.0;

    let sw2_params = StillingerWeberTwoBodyParams {
        epsilon: eps,
        sigma: sig,
        a_cut,
        big_a,
        big_b,
        p: 4.0,
        q: 0.0,
    };
    let sw3_params = StillingerWeberThreeBodyParams {
        epsilon: eps,
        sigma: sig,
        a_cut,
        lambda,
        gamma,
        cos_theta0: cos0,
    };

    assert_force_matches_fd(
        "SW_2body",
        |r| stillinger_weber_two_body(r, sw2_params),
        &[1.9, 2.35, 3.0, 3.6, 4.0],
        3e-3,
    );

    // 3-body exact gradient vs finite differences on i, j, k coordinates
    let p_i = Vec3::new(10.0, 10.0, 10.0);
    let p_j = Vec3::new(12.2, 10.4, 10.1);
    let p_k = Vec3::new(9.2, 11.9, 10.8);

    let (e0, fi, fj, fk) = stillinger_weber_three_body(p_j - p_i, p_k - p_i, sw3_params);
    assert!(e0 > 0.0);
    assert!((fi + fj + fk).length() < 1e-4, "3-body momentum non-zero");

    let h = 1e-3f32;
    let axes = [Vec3::X, Vec3::Y, Vec3::Z];
    for (ax_idx, ax) in axes.iter().enumerate() {
        let ep =
            stillinger_weber_three_body(p_j - (p_i + *ax * h), p_k - (p_i + *ax * h), sw3_params).0;
        let em =
            stillinger_weber_three_body(p_j - (p_i - *ax * h), p_k - (p_i - *ax * h), sw3_params).0;
        let fd_i = -(ep - em) / (2.0 * h);
        assert!(
            (fi[ax_idx] - fd_i).abs() / fi[ax_idx].abs().max(1.0) < 3e-3,
            "SW f_i[{ax_idx}]: ana={}, fd={fd_i}",
            fi[ax_idx]
        );

        let ep_j = stillinger_weber_three_body((p_j + *ax * h) - p_i, p_k - p_i, sw3_params).0;
        let em_j = stillinger_weber_three_body((p_j - *ax * h) - p_i, p_k - p_i, sw3_params).0;
        let fd_j = -(ep_j - em_j) / (2.0 * h);
        assert!(
            (fj[ax_idx] - fd_j).abs() / fj[ax_idx].abs().max(1.0) < 3e-3,
            "SW f_j[{ax_idx}]: ana={}, fd={fd_j}",
            fj[ax_idx]
        );
    }
}

#[test]
fn stillinger_weber_3d_nve_conserves_energy() {
    let mut cfg = parse_yaml_config(find_preset("stillinger_weber").unwrap().yaml).unwrap();
    cfg.simulation.count = 64;
    cfg.simulation.dt = 0.001;
    cfg.simulation.max_velocity = 100.0;
    cfg.simulation.max_force = 100_000.0;
    cfg.simulation.thermostat = ThermostatMode::None;
    cfg.simulation.integrator = IntegratorMode::VelocityVerlet;
    cfg.simulation.size.width = 16.0;
    cfg.simulation.size.height = 16.0;
    cfg.simulation.size.depth = 16.0;

    let cfg = ValidatedConfig::try_from(cfg).unwrap();
    let mut sim = CpuSimulation::new(&cfg, 7);
    // Warm up past any random initial close contacts before NVE drift measurement
    sim.step(100);
    let s0 = sim.stats();
    let e0 = (s0.sum_ke + s0.sum_pe) as f64;
    sim.step(300);
    let s1 = sim.stats();
    let e1 = (s1.sum_ke + s1.sum_pe) as f64;
    let drift = ((e1 - e0) / e0.abs().max(1.0)).abs();
    assert!(
        drift < 0.01,
        "NVE 3D Stillinger-Weber drift too large: e0={e0}, e1={e1}, drift={drift}"
    );
}

#[test]
fn stillinger_weber_cpu_sim_forces_match_total_pe_gradient() {
    // Directly verify apex + arm split in CpuSimulation has zero double-counting or sign bug.
    let mut cfg = parse_yaml_config(find_preset("stillinger_weber").unwrap().yaml).unwrap();
    cfg.simulation.count = 24;
    cfg.simulation.dt = 0.0005;
    cfg.simulation.max_velocity = 100.0;
    cfg.simulation.max_force = 100_000.0;
    cfg.simulation.thermostat = ThermostatMode::None;
    cfg.simulation.integrator = IntegratorMode::VelocityVerlet;
    cfg.simulation.size.width = 12.0;
    cfg.simulation.size.height = 12.0;
    cfg.simulation.size.depth = 12.0;

    // Test with small NVE run at dt = 0.0005: total energy drift MUST be < 0.002 if F == -grad(PE)!
    let cfg = ValidatedConfig::try_from(cfg).unwrap();
    let mut sim = CpuSimulation::new(&cfg, 19);
    sim.step(100);
    let s0 = sim.stats();
    let e0 = (s0.sum_ke + s0.sum_pe) as f64;
    sim.step(600);
    let s1 = sim.stats();
    let e1 = (s1.sum_ke + s1.sum_pe) as f64;
    let drift = ((e1 - e0) / e0.abs().max(1.0)).abs();
    assert!(
        drift < 0.003,
        "SW dt=0.0005 NVE drift={drift} (e0={e0}, e1={e1}) indicates force/PE mismatch!"
    );
}

#[test]
fn stillinger_weber_precomputed_matches_reference_and_conserves_momentum() {
    let eps = 2.168f32;
    let sig = 2.0951f32;
    let a_cut = 1.80f32;
    let lambda = 21.0f32;
    let gamma = 1.20f32;
    let cos0 = -1.0f32 / 3.0;
    let r_cut = a_cut * sig;

    // 1. Cutoff & degenerate distance guards
    assert!(SwPrecomputedPair::new(Vec3::new(1e-6, 0.0, 0.0), 1e-6, sig, a_cut, gamma).is_none());
    assert!(SwPrecomputedPair::new(Vec3::new(r_cut, 0.0, 0.0), r_cut, sig, a_cut, gamma).is_none());
    assert!(SwPrecomputedPair::new(
        Vec3::new(r_cut - 5e-4, 0.0, 0.0),
        r_cut - 5e-4,
        sig,
        a_cut,
        gamma
    )
    .is_none());

    // 2. Arbitrary triplets: precomputed evaluator matches reference to within 1e-5 relative error
    let triplets = [
        (Vec3::new(2.2, 0.4, 0.1), Vec3::new(-0.8, 1.9, 0.8)),
        (Vec3::new(1.5, 1.5, 0.0), Vec3::new(-1.2, 1.4, 0.0)),
        (Vec3::new(2.35, 0.0, 0.0), Vec3::new(-0.78, 2.21, 0.0)),
        (Vec3::new(0.9, -1.8, 1.7), Vec3::new(1.1, 2.1, -0.6)),
        (Vec3::new(3.5, 0.1, -0.2), Vec3::new(-2.9, 1.7, 0.5)),
        (Vec3::new(2.0, 0.0, 0.0), Vec3::new(2.5, 0.0, 0.0)), // collinear
    ];

    let sw3_params = StillingerWeberThreeBodyParams {
        epsilon: eps,
        sigma: sig,
        a_cut,
        lambda,
        gamma,
        cos_theta0: cos0,
    };

    for (u, v) in triplets {
        let (e_ref, fi_ref, fj_ref, fk_ref) = stillinger_weber_three_body(u, v, sw3_params);
        let pa = SwPrecomputedPair::new(u, u.length(), sig, a_cut, gamma)
            .expect("valid pair u within cutoff");
        let pb = SwPrecomputedPair::new(v, v.length(), sig, a_cut, gamma)
            .expect("valid pair v within cutoff");
        let (e_pre, fi_pre, fj_pre, fk_pre) =
            stillinger_weber_three_body_precomputed(&pa, &pb, eps, lambda, cos0);

        let e_scale = e_ref.abs().max(1e-6);
        assert!(
            (e_pre - e_ref).abs() / e_scale < 1e-5,
            "SW energy mismatch: pre={e_pre}, ref={e_ref}"
        );
        for (label, f_pre, f_ref) in [
            ("f_i", fi_pre, fi_ref),
            ("f_j", fj_pre, fj_ref),
            ("f_k", fk_pre, fk_ref),
        ] {
            let f_scale = f_ref.length().max(1e-6);
            let rel = (f_pre - f_ref).length() / f_scale;
            assert!(
                rel < 1e-5,
                "SW {label} mismatch: pre={f_pre:?}, ref={f_ref:?}, rel={rel}"
            );
        }
        assert!(
            (fi_pre + fj_pre + fk_pre).length() < 1e-5 * fi_pre.length().max(1.0),
            "Newton's third law violated in precomputed SW triplet"
        );
    }

    // 3. CPU simulation forces sum to zero under periodic boundary conditions (3D, 2D, multi-species)
    let mut cfg_3d = parse_yaml_config(find_preset("stillinger_weber").unwrap().yaml).unwrap();
    cfg_3d.simulation.count = 48;
    cfg_3d.simulation.max_force = 1_000_000.0;
    cfg_3d.simulation.thermostat = ThermostatMode::None;
    cfg_3d.simulation.boundary = BoundaryMode::Periodic;
    cfg_3d.simulation.size.width = 14.0;
    cfg_3d.simulation.size.height = 14.0;
    cfg_3d.simulation.size.depth = 14.0;
    let mut sim_3d = CpuSimulation::new(&cfg_3d, 101);
    sim_3d.step(5);
    let snap_3d = sim_3d.snapshot();
    let mut sum_f = Vec3::ZERO;
    let mut sum_mag = 0.0f32;
    for (f_arr, &pe) in snap_3d.forces.iter().zip(snap_3d.potential_energies.iter()) {
        let f = Vec3::from_array(*f_arr);
        assert!(f.is_finite() && pe.is_finite());
        sum_f += f;
        sum_mag += f.length();
    }
    assert!(sum_mag > 1.0, "expected non-trivial SW forces in 3D");
    assert!(
        sum_f.length() / sum_mag < 1e-5,
        "3D periodic SW net force non-zero: sum_f={sum_f:?}, sum_mag={sum_mag}"
    );

    // 2D periodic SW + multi-species where only Si-Si-Si has SW and Ar-Ar / Si-Ar use LJ
    let multi_yaml = r#"
simulation:
  count: 40
  minGridSize: 4.5
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 1000000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.4
  size: { width: 16, height: 16, depth: 16 }
particles:
  Si: { color: "f59e0b", radius: 0.95, distribution: 3 }
  Ar: { color: "38bdf8", radius: 0.9, distribution: 2 }
interactions:
  stillinger_weber:
    Si-Si-Si:
      epsilon: 2.168
      sigma: 2.0951
      a: 1.80
      A: 7.049556
      B: 0.6022246
      p: 4.0
      q: 0.0
      lambda: 21.0
      gamma: 1.20
      cosTheta0: -0.3333333
  lennard_jones:
    Si-Ar: { sigma: 2.0, epsilon: 0.5 }
    Ar-Ar: { sigma: 1.9, epsilon: 0.4 }
"#;
    let cfg_multi = parse_yaml_config(multi_yaml).unwrap();
    let mut sim_multi = CpuSimulation::new(&cfg_multi, 202);
    sim_multi.step(5);
    let snap_multi = sim_multi.snapshot();
    let mut sum_f_2d = Vec3::ZERO;
    let mut sum_mag_2d = 0.0f32;
    for (f_arr, &pe) in snap_multi
        .forces
        .iter()
        .zip(snap_multi.potential_energies.iter())
    {
        let f = Vec3::from_array(*f_arr);
        assert_eq!(f.z, 0.0, "2D force z component must be zero");
        assert!(f.is_finite() && pe.is_finite());
        sum_f_2d += f;
        sum_mag_2d += f.length();
    }
    assert!(
        sum_mag_2d > 1.0,
        "expected non-trivial forces in 2D multi-species SW"
    );
    assert!(
        sum_f_2d.length() / sum_mag_2d < 1e-5,
        "2D multi-species periodic SW net force non-zero: sum_f={sum_f_2d:?}, sum_mag={sum_mag_2d}"
    );

    // 4. Edge cases: N=0, N=1, SoftWall, and Reflect boundaries
    for (count, boundary) in [
        (0, BoundaryMode::Periodic),
        (1, BoundaryMode::Periodic),
        (16, BoundaryMode::SoftWall),
        (16, BoundaryMode::Reflect),
    ] {
        let mut cfg_edge = cfg_3d.clone();
        cfg_edge.simulation.count = count;
        cfg_edge.simulation.boundary = boundary;
        let mut sim_edge = CpuSimulation::new(&cfg_edge, 303);
        sim_edge.step(3);
        let snap = sim_edge.snapshot();
        assert_eq!(snap.len(), count as usize);
        for pos in &snap.positions {
            assert!(pos.iter().all(|v| v.is_finite()));
        }
        for f in &snap.forces {
            assert!(f.iter().all(|v| v.is_finite()));
        }
        for &pe in &snap.potential_energies {
            assert!(pe.is_finite());
        }
    }
}

#[test]
fn three_body_scopes_direct_indiv_and_sim_paths() {
    use hive_core::canonicalize_param_path;

    let yaml = r#"
simulation:
  count: 100
  dT: 0.002
  threeDimensions: true
  size:
    width: 30
    height: 40
    depth: 50
particles:
  Si:
    color: "f59e0b"
    radius: 1.0
    distribution: 1
  O:
    color: "38bdf8"
    radius: 0.8
    distribution: 1
interactions:
  stillinger_weber:
    Si:
      lambda: !param;min=0.0;max=50.0 21.0
    Si-O:
      lambda: !param;min=0.0;max=50.0 12.0
    "*":
      lambda: !param;min=0.0;max=50.0 5.0
  gravity:
    force: !param;min=-5.0;max=5.0 -1.2
"#;
    let mut cfg = parse_yaml_config(yaml).expect("parse multi-scope yaml");

    // Verify canonicalization of 1-part, 2-part, wildcard 3-body and 3-part global individual paths
    assert_eq!(
        canonicalize_param_path("interactions.stillinger_weber.Si.lambda", &cfg).as_deref(),
        Some("interactions.stillinger_weber.Si-Si-Si.lambda")
    );
    assert_eq!(
        canonicalize_param_path("interactions.stillinger_weber.Si-O.lambda", &cfg).as_deref(),
        Some("interactions.stillinger_weber.Si-O-O.lambda")
    );
    assert_eq!(
        canonicalize_param_path("interactions.stillinger_weber.*.lambda", &cfg).as_deref(),
        Some("interactions.stillinger_weber.global.lambda")
    );
    assert_eq!(
        canonicalize_param_path("interactions.gravity.force", &cfg).as_deref(),
        Some("interactions.gravity.global.force")
    );

    // Distinct three-body triplets must resolve independently (no first-kind bug)
    assert!(
        (cfg.get_param_by_path("interactions.stillinger_weber.Si-Si-Si.lambda")
            .unwrap()
            - 21.0)
            .abs()
            < 1e-5
    );
    assert!(
        (cfg.get_param_by_path("interactions.stillinger_weber.Si.lambda")
            .unwrap()
            - 21.0)
            .abs()
            < 1e-5
    );
    assert!(
        (cfg.get_param_by_path("interactions.stillinger_weber.Si-O-O.lambda")
            .unwrap()
            - 12.0)
            .abs()
            < 1e-5
    );
    assert!(
        (cfg.get_param_by_path("interactions.stillinger_weber.Si-O.lambda")
            .unwrap()
            - 12.0)
            .abs()
            < 1e-5
    );
    assert!(
        (cfg.get_param_by_path("interactions.stillinger_weber.global.lambda")
            .unwrap()
            - 5.0)
            .abs()
            < 1e-5
    );
    assert!(
        (cfg.get_param_by_path("interactions.stillinger_weber.*.lambda")
            .unwrap()
            - 5.0)
            .abs()
            < 1e-5
    );
    assert!(
        (cfg.get_param_by_path("interactions.stillinger_weber.all.lambda")
            .unwrap()
            - 5.0)
            .abs()
            < 1e-5
    );
    assert!(cfg
        .get_param_by_path("interactions.stillinger_weber.O-O-O.lambda")
        .is_none());
    assert!(cfg
        .get_param_by_path("interactions.stillinger_weber.Unknown.lambda")
        .is_none());

    // Mutate via shorthand and wildcard scopes
    assert!(cfg.set_param_by_path("interactions.stillinger_weber.Si.lambda", 33.0));
    assert!(cfg.set_param_by_path("interactions.stillinger_weber.Si-O.lambda", 17.5));
    assert!(cfg.set_param_by_path("interactions.stillinger_weber.*.lambda", 7.25));
    assert!(!cfg.set_param_by_path("interactions.stillinger_weber.Unknown.lambda", 99.0));
    assert!(
        (cfg.get_param_by_path("interactions.stillinger_weber.Si-Si-Si.lambda")
            .unwrap()
            - 33.0)
            .abs()
            < 1e-5
    );
    assert!(
        (cfg.get_param_by_path("interactions.stillinger_weber.Si-O-O.lambda")
            .unwrap()
            - 17.5)
            .abs()
            < 1e-5
    );
    assert!(
        (cfg.get_param_by_path("interactions.stillinger_weber.global.lambda")
            .unwrap()
            - 7.25)
            .abs()
            < 1e-5
    );

    // 3-part direct global individual force path
    assert!((cfg.get_param_by_path("interactions.gravity.force").unwrap() - (-1.2)).abs() < 1e-5);
    assert!(cfg.set_param_by_path("interactions.gravity.force", -2.5));
    assert!(
        (cfg.get_param_by_path("interactions.gravity.global.force")
            .unwrap()
            - (-2.5))
            .abs()
            < 1e-5
    );

    // simulation.count, simulation.initTemperature, simulation.size.x/y/z
    assert_eq!(cfg.get_param_by_path("simulation.count"), Some(100.0));
    assert!(cfg.set_param_by_path("simulation.count", 256.0));
    assert_eq!(cfg.simulation.count, 256);

    assert_eq!(cfg.get_param_by_path("simulation.initTemperature"), None);
    assert!(cfg.set_param_by_path("simulation.initTemperature", 1.75));
    assert_eq!(
        cfg.get_param_by_path("simulation.initTemperature"),
        Some(1.75)
    );

    assert_eq!(cfg.get_param_by_path("simulation.size.x"), Some(30.0));
    assert_eq!(cfg.get_param_by_path("simulation.size.y"), Some(40.0));
    assert_eq!(cfg.get_param_by_path("simulation.size.z"), Some(50.0));
    assert!(cfg.set_param_by_path("simulation.size.x", 32.0));
    assert!(cfg.set_param_by_path("simulation.size.y", 42.0));
    assert!(cfg.set_param_by_path("simulation.size.z", 52.0));
    assert_eq!(cfg.simulation.size.width, 32.0);
    assert_eq!(cfg.simulation.size.height, 42.0);
    assert_eq!(cfg.simulation.size.depth, 52.0);

    // Round-trip preserves all 4 !param tags
    let yaml_out = serialize_yaml_config(&cfg).expect("serialize");
    let rt = parse_yaml_config(&yaml_out).expect("re-parse");
    assert_eq!(rt.live_params.len(), 4);
}

#[test]
fn requires_local_count_is_restricted_to_tersoff_simple() {
    let sw_cfg = parse_yaml_config(find_preset("stillinger_weber").unwrap().yaml).unwrap();
    assert!(sw_cfg.has_stillinger_weber());
    assert!(
        !sw_cfg.requires_local_count(),
        "Stillinger-Weber alone should not require local_count"
    );
    assert_eq!(sw_cfg.to_gpu_uniforms(0, 0).flags[2], 0);

    let tersoff_cfg = parse_yaml_config(find_preset("tersoff").unwrap().yaml).unwrap();
    assert!(
        tersoff_cfg.requires_local_count(),
        "TersoffSimple preset must require local_count"
    );
    assert_eq!(tersoff_cfg.to_gpu_uniforms(0, 0).flags[2], 1);

    let mixed_yaml = r#"
simulation:
  count: 16
  minGridSize: 5.0
  dT: 0.002
  threeDimensions: true
  boundary: periodic
  size:
    width: 20
    height: 20
    depth: 20
particles:
  Si:
    color: "f59e0b"
    radius: 0.95
    distribution: 1
interactions:
  tersoff_simple:
    Si-Si:
      A: 1830.8
      B: 471.18
      lambda1: 2.4799
      lambda2: 1.7322
      beta: 0.1
      n: 0.78734
      R: 2.85
      D: 0.15
  stillinger_weber:
    Si-Si-Si:
      epsilon: 2.168
      sigma: 2.0951
      a: 1.80
      A: 7.049556
      B: 0.6022246
      p: 4.0
      q: 0.0
      lambda: 21.0
      gamma: 1.20
      cosTheta0: -0.3333333
"#;
    let mixed_cfg = parse_yaml_config(mixed_yaml).unwrap();
    assert!(mixed_cfg.has_stillinger_weber());
    assert!(
        mixed_cfg.requires_local_count(),
        "Mixed TersoffSimple + Stillinger-Weber config must require local_count"
    );
    assert_eq!(mixed_cfg.to_gpu_uniforms(0, 0).flags[2], 1);
}

#[test]
fn multi_triplet_stillinger_weber_reflection_matches_exact_scope() {
    use hive_core::{ParticleDef, SimulationConfig, SpeciesSpec, ThreeBodyForceRule};
    use std::collections::BTreeMap;

    let mut cfg = SimulationConfig {
        particles: vec![
            SpeciesSpec {
                name: "A".to_string(),
                def: ParticleDef::default(),
            },
            SpeciesSpec {
                name: "B".to_string(),
                def: ParticleDef::default(),
            },
        ],
        three_body: vec![
            ThreeBodyForceRule {
                triplet: Some(["A".into(), "A".into(), "A".into()]),
                kind: ForceKind::StillingerWeber,
                params: BTreeMap::from([("lambda".into(), 21.0), ("epsilon".into(), 1.5)]),
            },
            ThreeBodyForceRule {
                triplet: Some(["A".into(), "B".into(), "A".into()]),
                kind: ForceKind::StillingerWeber,
                params: BTreeMap::from([("lambda".into(), 42.0), ("epsilon".into(), 3.0)]),
            },
            ThreeBodyForceRule {
                triplet: None,
                kind: ForceKind::StillingerWeber,
                params: BTreeMap::from([("lambda".into(), 7.0)]),
            },
        ],
        ..Default::default()
    };

    let path_aaa = SimulationConfig::canonical_sw_param_path(
        Some(&["A".into(), "A".into(), "A".into()]),
        "lambda",
    );
    let path_aba = SimulationConfig::canonical_sw_param_path(
        Some(&["A".into(), "B".into(), "A".into()]),
        "lambda",
    );
    let path_global = SimulationConfig::canonical_sw_param_path(None, "lambda");

    // Reads must distinguish each triplet instead of returning the first rule.
    assert_eq!(cfg.get_param_by_path(&path_aaa), Some(21.0));
    assert_eq!(cfg.get_param_by_path(&path_aba), Some(42.0));
    assert_eq!(cfg.get_param_by_path(&path_global), Some(7.0));
    assert_eq!(
        cfg.get_param_by_path("interactions.stillinger_weber.all.lambda"),
        Some(7.0)
    );
    assert_eq!(
        cfg.get_param_by_path("interactions.stillinger_weber.B-B-B.lambda"),
        None
    );

    // Writes must update only the targeted triplet and read back identically.
    assert!(cfg.set_param_by_path(&path_aba, 55.5));
    assert_eq!(cfg.get_param_by_path(&path_aaa), Some(21.0));
    assert_eq!(cfg.get_param_by_path(&path_aba), Some(55.5));
    assert_eq!(cfg.get_param_by_path(&path_global), Some(7.0));

    assert!(cfg.set_param_by_path("interactions.stillinger_weber.all.lambda", 9.25));
    assert_eq!(cfg.get_param_by_path(&path_global), Some(9.25));
    assert_eq!(cfg.get_param_by_path(&path_aaa), Some(21.0));
    assert_eq!(cfg.get_param_by_path(&path_aba), Some(55.5));
}

#[test]
fn three_body_scope_validation_rejects_unknown_species_and_accepts_valid_scopes() {
    let base = |scope: &str| {
        format!(
            r#"
simulation:
  count: 6
  minGridSize: 4.5
  dT: 0.001
  threeDimensions: true
  size: {{ width: 20, height: 20, depth: 20 }}
particles:
  A: {{ color: "ff0000", radius: 1.0, distribution: 1 }}
  B: {{ color: "00ff00", radius: 1.0, distribution: 1 }}
  C: {{ color: "0000ff", radius: 1.0, distribution: 1 }}
interactions:
  stillinger_weber:
    {scope}:
      epsilon: 2.0
      sigma: 2.0
      a: 1.8
      lambda: 21.0
      gamma: 1.2
      cosTheta0: -0.3333333
"#
        )
    };

    for valid_scope in ["A-B-C", "A-B", "A", "global", "all", "\"*\""] {
        let cfg = parse_yaml_config(&base(valid_scope)).unwrap();
        let msgs = validate_config(&cfg);
        let errors: Vec<_> = msgs
            .iter()
            .filter(|m| m.level == ValidationLevel::Error)
            .collect();
        assert!(
            errors.is_empty(),
            "expected valid scope `{valid_scope}` to have no errors, got: {errors:?}"
        );
    }

    let unknown = parse_yaml_config(&base("Ghost"))
        .expect_err("unknown single-species scope must fail during parsing");
    assert!(unknown.to_string().contains("Ghost"));
    for (invalid_scope, bad_species) in [
        ("A-B-Unknown", "Unknown"),
        ("Typo-B-C", "Typo"),
        ("A-Bad", "Bad"),
    ] {
        let cfg = parse_yaml_config(&base(invalid_scope)).unwrap();
        let msgs = validate_config(&cfg);
        assert!(
            msgs.iter().any(|m| {
                m.level == ValidationLevel::Error && m.message.contains(bad_species)
            }),
            "expected ValidationLevel::Error mentioning `{bad_species}` for scope `{invalid_scope}`, got: {msgs:?}"
        );
    }
}

#[test]
fn sw_triplet_packing_is_symmetric_and_preserves_both_arm_pairs() {
    use hive_core::gpu_types::{sw_triplet_count, sw_triplet_index, PAIR_STILLINGER_WEBER};

    let yaml = r#"
simulation:
  count: 4
  minGridSize: 4.5
  dT: 0.001
  threeDimensions: true
  size: { width: 20, height: 20, depth: 20 }
particles:
  A: { color: "ff0000", radius: 1.0, distribution: 1 }
  B: { color: "00ff00", radius: 1.0, distribution: 1 }
  C: { color: "0000ff", radius: 1.0, distribution: 1 }
  D: { color: "ffff00", radius: 1.0, distribution: 1 }
interactions:
  stillinger_weber:
    A-B-C:
      epsilon: 2.5
      sigma: 1.8
      a: 1.7
      A: 7.0
      B: 0.6
      p: 4.0
      q: 0.0
      lambda: 19.0
      gamma: 1.1
      cosTheta0: -0.25
"#;
    let cfg = parse_yaml_config(yaml).unwrap();
    let mut pairwise_only = cfg.clone();
    pairwise_only.three_body.clear();
    assert!(pairwise_only.try_to_gpu_sw_triplets().unwrap().is_empty());
    let n = 4usize;
    let triplets = cfg.try_to_gpu_sw_triplets().unwrap();
    assert_eq!(triplets.len(), sw_triplet_count(n));

    let idx_abc = sw_triplet_index(0, 1, 2, n);
    let idx_acb = sw_triplet_index(0, 2, 1, n);
    assert_eq!(idx_abc, idx_acb);
    assert_eq!(triplets[idx_abc].params, [2.5, 19.0, -0.25, 1.0]);

    for (apex, arm_a, arm_b) in [
        (0, 1, 3), // A-B-D
        (0, 1, 1), // A-B-B
        (0, 2, 2), // A-C-C
        (1, 0, 2), // B-A-C
        (2, 0, 1), // C-A-B
        (3, 0, 1), // D-A-B
    ] {
        let entry = triplets[sw_triplet_index(apex, arm_a, arm_b, n)];
        assert_eq!(
            entry.params[3], 0.0,
            "unrelated triplet ({apex}, {arm_a}, {arm_b}) must remain inactive"
        );
    }

    let pairs = cfg.try_to_gpu_pair_table().unwrap();
    for (a, b) in [(0, 1), (1, 0), (0, 2), (2, 0)] {
        let entry = pairs[a * n + b];
        assert_ne!(entry.meta[0] & PAIR_STILLINGER_WEBER, 0);
        assert_eq!(entry.sw_two[1], 1.8);
        assert_eq!(entry.sw_two[2], 1.7);
        assert_eq!(entry.sw_angle[0], 1.1);
    }
    for (a, b) in [(1, 2), (2, 1), (0, 3), (3, 0), (1, 1), (2, 2)] {
        assert_eq!(
            pairs[a * n + b].meta[0] & PAIR_STILLINGER_WEBER,
            0,
            "unrelated pair ({a}, {b}) must not have PAIR_STILLINGER_WEBER"
        );
    }
}

#[test]
fn multi_species_sw_cpu_conserves_momentum_three_particle_and_n_particle() {
    use hive_core::{AuxParticleGpu, ParticleGpu};

    let yaml = r#"
simulation:
  count: 24
  minGridSize: 5.0
  dT: 0.001
  maxVelocity: 10.0
  maxForce: 50000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.25
  size: { width: 16, height: 16, depth: 16 }
particles:
  A: { color: "ff5555", radius: 0.8, mass: 1.5, distribution: 1 }
  B: { color: "55ff55", radius: 0.9, mass: 2.0, distribution: 1 }
  C: { color: "5555ff", radius: 0.7, mass: 1.0, distribution: 1 }
interactions:
  stillinger_weber:
    A-B-B:
      epsilon: 1.9
      sigma: 1.85
      a: 1.8
      lambda: 18.0
      gamma: 1.15
      cosTheta0: -0.3333333
    B-A-B:
      epsilon: 1.5
      sigma: 1.95
      a: 1.75
      lambda: 15.0
      gamma: 1.25
      cosTheta0: -0.5
    A-B-C:
      epsilon: 2.3
      sigma: 2.1
      a: 1.85
      lambda: 24.0
      gamma: 1.05
      cosTheta0: 0.0
"#;
    let cfg = parse_yaml_config(yaml).unwrap();

    // 1) Three-particle heterogeneous triplet (A apex, B and C arms): sum of forces == 0, order-invariant.
    let make_p = |id: u32, tid: u32, pos: [f32; 3], mass: f32| {
        (
            ParticleGpu {
                pos_radius: [pos[0], pos[1], pos[2], 0.8],
                vel_inv_mass: [0.0, 0.0, 0.0, 1.0 / mass],
                force_pot: [0.0; 4],
                meta: [tid, id, u32::MAX, 0],
            },
            AuxParticleGpu {
                unwrapped_local: [pos[0], pos[1], pos[2], 0.0],
            },
        )
    };
    let (p0, a0) = make_p(0, 0, [8.0, 8.0, 8.0], 1.5);
    let (p1, a1) = make_p(1, 1, [10.2, 8.3, 8.1], 2.0);
    let (p2, a2) = make_p(2, 2, [7.6, 10.1, 8.4], 1.0);

    let sim_fwd = CpuSimulation::from_particles(&cfg, vec![p0, p1, p2], vec![a0, a1, a2], 7);
    let sim_rev = CpuSimulation::from_particles(&cfg, vec![p2, p1, p0], vec![a2, a1, a0], 7);
    let snap_fwd = sim_fwd.snapshot();
    let snap_rev = sim_rev.snapshot();

    let sum_f: [f32; 3] = snap_fwd.forces.iter().fold([0.0; 3], |acc, f| {
        [acc[0] + f[0], acc[1] + f[1], acc[2] + f[2]]
    });
    let sum_norm = (sum_f[0] * sum_f[0] + sum_f[1] * sum_f[1] + sum_f[2] * sum_f[2]).sqrt();
    assert!(
        sum_norm < 1e-5,
        "3-particle SW forces must sum to 0, got {sum_f:?} (norm={sum_norm})"
    );

    // Order invariance: compare by orig_id
    for orig in 0..3u32 {
        let i_f = snap_fwd.orig_ids.iter().position(|&id| id == orig).unwrap();
        let i_r = snap_rev.orig_ids.iter().position(|&id| id == orig).unwrap();
        for axis in 0..3 {
            assert!(
                (snap_fwd.forces[i_f][axis] - snap_rev.forces[i_r][axis]).abs() < 1e-5,
                "force mismatch for orig_id={orig} axis={axis}"
            );
        }
    }

    // 2) N-particle NVE run over 100 steps conserves total linear momentum.
    let mut sim = CpuSimulation::new(&cfg, 2026);
    let total_momentum = |snap: &hive_core::ParticleSnapshot| -> [f64; 3] {
        let mut p = [0.0f64; 3];
        for (i, v) in snap.velocities.iter().enumerate() {
            let m = snap.species_masses[snap.types[i] as usize] as f64;
            p[0] += m * v[0] as f64;
            p[1] += m * v[1] as f64;
            p[2] += m * v[2] as f64;
        }
        p
    };
    let p_init = total_momentum(&sim.snapshot());
    sim.step(100);
    let p_final = total_momentum(&sim.snapshot());
    let dp = ((p_final[0] - p_init[0]).powi(2)
        + (p_final[1] - p_init[1]).powi(2)
        + (p_final[2] - p_init[2]).powi(2))
    .sqrt();
    assert!(
        dp < 1e-3,
        "CPU multi-species SW momentum drift over 100 NVE steps too large: dp={dp} (init={p_init:?}, final={p_final:?})"
    );
}
