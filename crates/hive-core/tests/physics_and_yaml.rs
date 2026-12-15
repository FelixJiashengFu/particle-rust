#![allow(clippy::too_many_lines)]

use glam::Vec3;
use hive_core::potentials::{
    buckingham, gaussian, harmonic, lennard_jones, mie, morse, stillinger_weber_three_body,
    stillinger_weber_three_body_precomputed, stillinger_weber_two_body, tersoff_simple, wca,
    yukawa, StillingerWeberThreeBodyParams, StillingerWeberTwoBodyParams, SwPrecomputedPair,
    TersoffSimpleParams,
};
use hive_core::{
    builtin_presets, find_preset, parse_yaml_config, serialize_yaml_config, validate_config,
    BoundaryMode, CpuSimulation, ForceKind, IntegratorMode, RuntimeOverrides, SimulationConfig,
    ThermostatMode, ValidatedConfig, ValidationLevel,
};

fn central_fd(f: impl Fn(f32) -> f32, r: f32, h: f32) -> f32 {
    -(f(r + h) - f(r - h)) / (2.0 * h)
}

fn assert_force_matches_fd(name: &str, eval: impl Fn(f32) -> (f32, f32), rs: &[f32], tol: f32) {
    let h = 5e-4f32;
    for &r in rs {
        let (_, f_ana) = eval(r);
        let f_num = central_fd(|x| eval(x).0, r, h);
        let scale = f_ana.abs().max(f_num.abs()).max(1.0);
        let rel_err = (f_ana - f_num).abs() / scale;
        assert!(
            rel_err < tol,
            "{name} at r={r}: analytical={f_ana}, fd={f_num}, rel_err={rel_err}"
        );
    }
}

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
fn yaml_compatibility_layouts_tags_and_presets() {
    // 1. All built-in presets parse cleanly without validation errors
    let presets = builtin_presets();
    assert!(!presets.is_empty());
    for p in presets {
        let cfg = parse_yaml_config(p.yaml)
            .unwrap_or_else(|e| panic!("Preset `{}` failed to parse: {e:#}", p.id));
        let msgs = validate_config(&cfg);
        let errs: Vec<_> = msgs
            .iter()
            .filter(|m| m.level == ValidationLevel::Error)
            .collect();
        assert!(
            errs.is_empty(),
            "Preset `{}` had validation errors: {:?}",
            p.id,
            errs
        );
        // Round-trip serialization
        let rt = serialize_yaml_config(&cfg).unwrap();
        let cfg2 = parse_yaml_config(&rt).unwrap();
        assert_eq!(cfg.species_names(), cfg2.species_names());
    }

    // 2. Test BOTH interaction layouts + !param tags + coulomb alias + #hex colors
    let layout_b_yaml = r##"
simulation:
  count: 32
  minGridSize: 5.0
  dT: 0.002
  threeDimensions: false
  size:
    width: 40
    height: 40
particles:
  hydrogen:
    color: "#ffffff"
    radius: 1.0
    distribution: 2
    charge: 0.5
  oxygen:
    color: ff0000
    radius: 1.5
    distribution: 1
    charge: -1.0
    convertTo:
      type: hydrogen
      chance: 0.01
interactions:
  hydrogen-oxygen:
    lennardJones:
      sigma: !param;min=0.1;max=50 2.5
      epsilon: !param;max=500 5.0
    coulomb:
      k: 4.0
  gravity:
    oxygen: { force: -0.05 }
"##;
    let cfg = parse_yaml_config(layout_b_yaml).unwrap();
    assert_eq!(cfg.species_names(), vec!["hydrogen", "oxygen"]);
    assert_eq!(cfg.live_params.len(), 2);
    let sig_param = cfg
        .live_params
        .iter()
        .find(|p| p.path.ends_with(".sigma"))
        .unwrap();
    assert!((sig_param.min - 0.1).abs() < 1e-6);
    assert!((sig_param.max - 50.0).abs() < 1e-6);
    assert!((sig_param.default - 2.5).abs() < 1e-6);

    // Check coulomb -> Yukawa conversion
    let yuk = cfg
        .pairwise
        .iter()
        .find(|r| r.kind == ForceKind::Yukawa)
        .unwrap();
    assert_eq!(yuk.pair, ["hydrogen", "oxygen"]);
    let table = cfg.to_gpu_pair_table();
    let idx = cfg.pair_index(0, 1);
    // strength = 4.0 * 0.5 * (-1.0) = -2.0
    assert!((table[idx].yukawa_harm[0] - (-2.0)).abs() < 1e-5);

    // Check RuntimeOverrides via canonical live_param path
    let mut ov = RuntimeOverrides::default();
    ov.params.insert(sig_param.path.clone(), 4.25);
    let eff = cfg.apply_overrides(&ov);
    assert!((eff.get_param_by_path(&sig_param.path).unwrap() - 4.25).abs() < 1e-6);

    // Legacy inputs stay valid even after removal from the built-in catalog.
    for (id, yaml) in [
        (
            "ab_dimers",
            include_str!("../../../tests/fixtures/ab_dimers.yml"),
        ),
        (
            "water_hexagonal_ice",
            include_str!("../../../tests/fixtures/water_hexagonal_ice.yml"),
        ),
        (
            "rocksalt_striped",
            include_str!("../../../tests/fixtures/rocksalt_striped.yml"),
        ),
    ] {
        let mut cfg = parse_yaml_config(yaml).unwrap();
        cfg.simulation.count = cfg.simulation.count.min(120);
        let cfg = ValidatedConfig::try_from(cfg).unwrap();
        let mut sim = CpuSimulation::new(&cfg, 1);
        sim.step(10);
        let stats = sim.stats();
        assert!(stats.sum_ke.is_finite() && stats.sum_pe.is_finite(), "{id}");
    }
}

#[test]
fn small_particle_counts_and_grid_cap_never_panic_or_nan() {
    let base_yaml = find_preset("morse_liquids").unwrap().yaml;
    let mut cfg = parse_yaml_config(base_yaml).unwrap();

    for count in [0u32, 1, 2, 7, 31] {
        for &is_3d in &[false, true] {
            for &boundary in &[
                BoundaryMode::Periodic,
                BoundaryMode::SoftWall,
                BoundaryMode::Reflect,
            ] {
                cfg.simulation.count = count;
                cfg.simulation.three_dimensions = is_3d;
                cfg.simulation.boundary = boundary;
                let validated = ValidatedConfig::try_from(cfg.clone()).unwrap();
                let mut sim = CpuSimulation::new(&validated, 123);
                sim.step(30);
                let snap = sim.snapshot();
                assert_eq!(snap.len(), count as usize);
                for (p, v) in snap.positions.iter().zip(snap.velocities.iter()) {
                    assert!(p.iter().all(|x| x.is_finite()));
                    assert!(v.iter().all(|x| x.is_finite()));
                }
            }
        }
    }

    // Verify grid cap <= 262,144 on huge box
    let mut huge = SimulationConfig::default();
    huge.simulation.size.width = 5000.0;
    huge.simulation.size.height = 5000.0;
    huge.simulation.size.depth = 5000.0;
    huge.simulation.min_grid_size = 5.0;
    huge.simulation.three_dimensions = true;
    let (cell_size, cells) = huge.effective_grid();
    assert!(cell_size[0] > 5.0 && cell_size[1] > 5.0 && cell_size[2] > 5.0);
    assert!(cells[0] * cells[1] * cells[2] <= hive_core::MAX_GRID_CELLS);
}

#[test]
fn catalytic_reaction_and_langevin_work() {
    let mut cfg = parse_yaml_config(find_preset("catalytic_reaction").unwrap().yaml).unwrap();
    cfg.simulation.count = 180;
    cfg.simulation.size.width = 40.0;
    cfg.simulation.size.height = 40.0;
    cfg.simulation.conversion_rate = 2;
    let cfg = ValidatedConfig::try_from(cfg).unwrap();
    let mut sim = CpuSimulation::new(&cfg, 99);
    sim.step(120);
    let snap = sim.snapshot();
    // Species 1 is B (product)
    let b_count = snap.types.iter().filter(|&&t| t == 1).count();
    assert!(
        b_count > 0,
        "Expected catalytic A+C->B+C to produce B particles"
    );

    // Test Langevin thermostat convergence
    let mut lcfg = parse_yaml_config(find_preset("morse_liquids").unwrap().yaml).unwrap();
    lcfg.simulation.count = 160;
    lcfg.simulation.integrator = IntegratorMode::Langevin;
    lcfg.simulation.thermostat = ThermostatMode::Langevin;
    lcfg.simulation.target_velocity = 3.0;
    lcfg.simulation.langevin_gamma = 2.0;
    let lcfg = ValidatedConfig::try_from(lcfg).unwrap();
    let mut lsim = CpuSimulation::new(&lcfg, 55);
    lsim.step(400);
    let st = lsim.stats();
    let avg_v2 = st.sum_v2 / 160.0;
    assert!(
        avg_v2 > 1.5 && avg_v2 < 5.0,
        "Expected Langevin <v^2> near 3.0, got {avg_v2}"
    );
}

#[test]
fn individual_forces_minimize_nose_hoover_and_annealing() {
    // 1. Magnetic field preserves speed (Lorentz force is orthogonal to velocity)
    let mag_yaml = r#"
simulation:
  count: 16
  minGridSize: 10.0
  dT: 0.001
  maxVelocity: 100.0
  threeDimensions: true
  boundary: periodic
  thermostat: none
  initTemperature: 2.0
  size: { width: 50, height: 50, depth: 50 }
particles:
  ion:
    color: "38bdf8"
    radius: 1.0
    charge: 1.5
interactions:
  magnetic_field:
    ion: { bx: 0.0, by: 0.0, bz: 2.0 }
"#;
    let mag_cfg = ValidatedConfig::try_from(parse_yaml_config(mag_yaml).unwrap()).unwrap();
    let mut mag_sim = CpuSimulation::new(&mag_cfg, 11);
    let ke0 = mag_sim.stats().sum_ke;
    mag_sim.step(200);
    let ke1 = mag_sim.stats().sum_ke;
    assert!(
        ((ke1 - ke0) / ke0.max(1e-4)).abs() < 0.01,
        "Magnetic field changed KE: {ke0} -> {ke1}"
    );

    // 2. Gravity, ElectricField, Vortex, HarmonicTrap YAML parsing & non-zero forces
    let ext_yaml = r#"
simulation:
  count: 8
  minGridSize: 10.0
  dT: 0.002
  threeDimensions: false
  boundary: softWall
  thermostat: none
  size: { width: 40, height: 40 }
particles:
  q:
    color: "ffffff"
    radius: 1.0
    charge: 2.0
    mass: 1.5
interactions:
  gravity:
    q: { force: -1.0 }
  electric_field:
    global: { ex: 0.5, ey: 0.0 }
  vortex:
    global: { cx: 20.0, cy: 20.0, strength: 2.0, inward: 0.5 }
  harmonic_trap:
    q: { cx: 20.0, cy: 20.0, k: 1.5 }
"#;
    let ext_cfg = ValidatedConfig::try_from(parse_yaml_config(ext_yaml).unwrap()).unwrap();
    let mut ext_sim = CpuSimulation::new(&ext_cfg, 3);
    ext_sim.step(20);
    let snap = ext_sim.snapshot();
    assert!(snap
        .forces
        .iter()
        .any(|f| f[0].abs() > 0.1 || f[1].abs() > 0.1));

    // 3. Minimize strictly reduces potential energy on an LJ cluster
    let mut min_cfg = parse_yaml_config(find_preset("morse_liquids").unwrap().yaml).unwrap();
    min_cfg.simulation.count = 80;
    min_cfg.simulation.integrator = IntegratorMode::Minimize;
    min_cfg.simulation.size.width = 40.0;
    min_cfg.simulation.size.height = 40.0;
    let validated_min_cfg = ValidatedConfig::try_from(min_cfg.clone()).unwrap();
    let mut min_sim = CpuSimulation::new(&validated_min_cfg, 8);
    let pe0 = min_sim.stats().sum_pe;
    min_sim.step(80);
    let pe1 = min_sim.stats().sum_pe;
    assert!(pe1 < pe0, "Minimize did not lower PE: {pe0} -> {pe1}");

    // 4. Nose-Hoover + Annealing schedule check
    let ice_cfg = parse_yaml_config(include_str!(
        "../../../tests/fixtures/water_hexagonal_ice.yml"
    ))
    .unwrap();
    let (v2_start, _, s0, _) = ice_cfg.anneal_target_at_step(0).unwrap();
    let (v2_mid, _, s1, _) = ice_cfg.anneal_target_at_step(800).unwrap();
    assert_eq!(s0, 0);
    assert_eq!(s1, 1);
    assert!(v2_start > v2_mid);

    let mut nh_cfg = min_cfg;
    nh_cfg.simulation.integrator = IntegratorMode::VelocityVerlet;
    nh_cfg.simulation.thermostat = ThermostatMode::NoseHoover;
    nh_cfg.simulation.target_velocity = 2.5;
    let nh_cfg = ValidatedConfig::try_from(nh_cfg).unwrap();
    let mut nh_sim = CpuSimulation::new(&nh_cfg, 12);
    nh_sim.step(300);
    let nh_v2 = nh_sim.stats().sum_v2 / 80.0;
    assert!(nh_v2.is_finite() && nh_v2 > 0.2);

    // 5. All catalog models step cleanly on CPU without NaN at reduced particle count.
    for p in builtin_presets() {
        let mut c = parse_yaml_config(p.yaml).unwrap();
        // Structured presets require an integer number of complete unit cells.
        if c.simulation.initial_cell.is_none() {
            c.simulation.count = c.simulation.count.min(120);
        }
        let c = ValidatedConfig::try_from(c).unwrap();
        let mut s = CpuSimulation::new(&c, 1);
        s.step(10);
        let st = s.stats();
        assert!(
            st.sum_ke.is_finite() && st.sum_pe.is_finite(),
            "NaN in {}",
            p.id
        );
    }

    // 6. Verify 16-byte aligned GPU struct sizes match WGSL contracts
    use hive_core::{
        AuxParticleGpu, GpuStatsOut, PairInteractionGpu, ParticleGpu, ReactionRuleGpu,
        SimUniformsGpu, SpeciesGpu,
    };
    assert_eq!(std::mem::size_of::<ParticleGpu>(), 64);
    assert_eq!(std::mem::size_of::<AuxParticleGpu>(), 16);
    assert_eq!(std::mem::size_of::<SpeciesGpu>(), 144);
    assert_eq!(std::mem::size_of::<PairInteractionGpu>(), 240);
    assert_eq!(std::mem::size_of::<SimUniformsGpu>(), 160);
    assert_eq!(std::mem::size_of::<GpuStatsOut>(), 16);
    assert_eq!(std::mem::size_of::<ReactionRuleGpu>(), 32);
}

#[test]
fn utf8_bom_chinese_comments_and_extended_schema_roundtrip() {
    // a) UTF-8 BOM + b) Chinese comments, Chinese name/description, and !param;min=0.5;max=14.0
    let bom_chinese_yaml = format!(
        "\u{feff}{}",
        r##"# 中文顶行注释：测试 UTF-8 BOM 与多字节字符
name: "二元胶体退火仿真"
description: "包含中文注释与实时 !param 参数标签的扩展配置"
simulation:
  count: 64
  minGridSize: 8.0
  dT: 0.0025
  threeDimensions: false
  boundary: periodic # 周期性边界
  integrator: velocityVerlet
  thermostat: berendsen
  targetVelocity: !param;min=0.5;max=14.0 4.3
  targetVelocityStrength: 3.0
  size:
    width: 60
    height: 60
    depth: 60
particles:
  A:
    color: "#ff4444"
    radius: 1.2
    distribution: 1
  B:
    color: "4499ff"
    radius: 1.2
    distribution: 1
interactions:
  morse:
    A-B: { De: !param;min=0.5;max=14.0 8.5, a: 2.0, re: 2.6 } # 行内中文注释
  gravity:
    global: { force: -0.25 }
annealing:
  - name: "高温熔融 -> 退火"
    duration_steps: 200
    start_target_v2: 12.0
    end_target_v2: 4.3
    strength: 3.0
reactions:
  - reactants: ["A", "B"]
    products: ["B", "B"]
    cutoff: 2.8
    probability: 0.1
    energy_barrier: 0.2
bond_rules:
  - pair: "A-B"
    cutoff: 3.1
    style: dashed
    color: "#38bdf8"
    radius: 0.2
"##
    );

    let cfg = parse_yaml_config(&bom_chinese_yaml).unwrap();
    assert_eq!(cfg.name, "二元胶体退火仿真");
    assert_eq!(cfg.simulation.boundary, BoundaryMode::Periodic);
    assert_eq!(cfg.simulation.integrator, IntegratorMode::VelocityVerlet);
    assert_eq!(cfg.simulation.thermostat, ThermostatMode::Berendsen);
    assert_eq!(cfg.live_params.len(), 2);

    let tv_param = cfg
        .live_params
        .iter()
        .find(|p| p.path == "simulation.targetVelocity")
        .unwrap();
    assert!((tv_param.min - 0.5).abs() < 1e-6);
    assert!((tv_param.max - 14.0).abs() < 1e-6);
    assert!((tv_param.default - 4.3).abs() < 1e-6);

    let de_param = cfg
        .live_params
        .iter()
        .find(|p| p.path.ends_with(".De"))
        .unwrap();
    assert!((de_param.min - 0.5).abs() < 1e-6);
    assert!((de_param.max - 14.0).abs() < 1e-6);
    assert!((de_param.default - 8.5).abs() < 1e-6);

    // c) Extended schema round-trip preservation
    let yaml_out = serialize_yaml_config(&cfg).unwrap();
    let cfg_rt = parse_yaml_config(&yaml_out).unwrap();
    assert_eq!(cfg_rt.name, cfg.name);
    assert_eq!(cfg_rt.description, cfg.description);
    assert_eq!(cfg_rt.simulation.boundary, cfg.simulation.boundary);
    assert_eq!(cfg_rt.simulation.integrator, cfg.simulation.integrator);
    assert_eq!(cfg_rt.simulation.thermostat, cfg.simulation.thermostat);
    assert_eq!(cfg_rt.annealing, cfg.annealing);
    assert_eq!(cfg_rt.reactions, cfg.reactions);
    assert_eq!(cfg_rt.bond_rules, cfg.bond_rules);
    assert_eq!(cfg_rt.individual.len(), 1);
    assert_eq!(cfg_rt.individual[0].target, None);
    assert_eq!(cfg_rt.individual[0].kind, ForceKind::Gravity);
    assert!((cfg_rt.individual[0].params.get("force").copied().unwrap() - (-0.25)).abs() < 1e-6);
    assert_eq!(cfg_rt.live_params.len(), cfg.live_params.len());
}

#[test]
fn all_builtin_preset_live_params_resolve_mutate_and_roundtrip() {
    let mut total_params = 0usize;
    for preset in builtin_presets() {
        let cfg = parse_yaml_config(preset.yaml).expect("parse preset");
        total_params += cfg.live_params.len();

        // Every !param must resolve via get_param_by_path and mutate via set_param_by_path
        for spec in &cfg.live_params {
            let orig = cfg.get_param_by_path(&spec.path).unwrap_or_else(|| {
                panic!(
                    "preset `{}` live_param `{}` failed get_param_by_path",
                    preset.id, spec.path
                )
            });
            assert!(
                (orig - spec.default).abs() < 1e-4,
                "preset `{}` param `{}`: got {orig}, expected {}",
                preset.id,
                spec.path,
                spec.default
            );

            let mut mutated = cfg.clone();
            let target_val = (spec.min + spec.max) * 0.5;
            assert!(
                mutated.set_param_by_path(&spec.path, target_val),
                "preset `{}` live_param `{}` failed set_param_by_path",
                preset.id,
                spec.path
            );
            let after = mutated
                .get_param_by_path(&spec.path)
                .expect("get after set");
            assert!(
                (after - target_val).abs() < 1e-4,
                "preset `{}` param `{}`: after set got {after}, expected {target_val}",
                preset.id,
                spec.path
            );
        }

        // Round-trip YAML serialization must preserve all !param metadata
        let yaml_out = serialize_yaml_config(&cfg).expect("serialize preset");
        let rt = parse_yaml_config(&yaml_out).expect("re-parse serialized preset");
        assert_eq!(
            rt.live_params.len(),
            cfg.live_params.len(),
            "preset `{}` lost !param entries on round-trip:\n{yaml_out}",
            preset.id
        );
        for orig_spec in &cfg.live_params {
            let orig_val = cfg.get_param_by_path(&orig_spec.path).unwrap();
            let rt_spec = rt
                .live_params
                .iter()
                .find(|s| {
                    let rt_val = rt.get_param_by_path(&s.path);
                    rt_val.is_some_and(|v| (v - orig_val).abs() < 1e-4)
                        && (s.min - orig_spec.min).abs() < 1e-4
                        && (s.max - orig_spec.max).abs() < 1e-4
                })
                .unwrap_or_else(|| {
                    panic!(
                        "preset `{}` missing round-tripped !param `{}` (min={}, max={}, default={}) in {:?}",
                        preset.id, orig_spec.path, orig_spec.min, orig_spec.max, orig_spec.default, rt.live_params
                    )
                });
            assert!(rt.get_param_by_path(&rt_spec.path).is_some());
        }
    }
    let declared_params: usize = builtin_presets()
        .iter()
        .map(|preset| {
            preset
                .yaml
                .lines()
                .filter(|line| !line.trim_start().starts_with('#'))
                .map(|line| line.matches("!param").count())
                .sum::<usize>()
        })
        .sum();
    assert!(
        declared_params > 0,
        "live-parameter coverage must remain nonempty"
    );
    assert_eq!(
        total_params, declared_params,
        "every declared !param must be preserved"
    );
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
fn particle_and_species_limit_validation_and_allocation_guards() {
    use hive_core::{
        ensure_valid_config, try_init_particles, ParticleDef, SpeciesSpec, MAX_PARTICLE_COUNT,
        MAX_SPECIES_COUNT,
    };

    let make_cfg = |count: u32, species_count: usize| {
        let mut cfg = parse_yaml_config(
            "simulation:\n  count: 10\n  dT: 0.002\n  minGridSize: 5.0\n  size:\n    width: 100\n    height: 100\nparticles:\n  S0:\n    mass: 1.0\n",
        )
        .unwrap();
        cfg.simulation.count = count;
        cfg.particles = (0..species_count)
            .map(|i| SpeciesSpec {
                name: format!("S{i}"),
                def: ParticleDef::default(),
            })
            .collect();
        cfg
    };

    // Below and at MAX_PARTICLE_COUNT pass validation
    for count in [MAX_PARTICLE_COUNT - 1, MAX_PARTICLE_COUNT] {
        let cfg = make_cfg(count, 1);
        let msgs = validate_config(&cfg);
        assert!(
            !msgs.iter().any(|m| m.level == ValidationLevel::Error),
            "expected count={count} to be valid, got: {msgs:?}"
        );
        assert!(ensure_valid_config(&cfg).is_ok());
    }

    // Above MAX_PARTICLE_COUNT fails validation and try_init_particles without allocating
    for count in [MAX_PARTICLE_COUNT + 1, 2_000_000_000] {
        let cfg = make_cfg(count, 1);
        let msgs = validate_config(&cfg);
        let err = msgs
            .iter()
            .find(|m| m.level == ValidationLevel::Error)
            .expect("expected validation error for excessive particle count");
        assert!(err.message.contains(&count.to_string()));
        assert!(err.message.contains(&MAX_PARTICLE_COUNT.to_string()));
        assert!(ensure_valid_config(&cfg).is_err());

        let init_err = try_init_particles(&cfg, 42)
            .err()
            .expect("try_init_particles must reject excessive particle count");
        assert!(init_err
            .to_string()
            .contains(&MAX_PARTICLE_COUNT.to_string()));
        assert!(CpuSimulation::try_new(&cfg, 42).is_err());
    }

    // Below and at MAX_SPECIES_COUNT pass validation and pair table creation
    for species_count in [MAX_SPECIES_COUNT - 1, MAX_SPECIES_COUNT] {
        let cfg = make_cfg(10, species_count);
        let msgs = validate_config(&cfg);
        assert!(
            !msgs.iter().any(|m| m.level == ValidationLevel::Error),
            "expected species_count={species_count} to be valid, got: {msgs:?}"
        );
        assert!(ensure_valid_config(&cfg).is_ok());
        let table = cfg
            .try_to_gpu_pair_table()
            .expect("pair table within limit should succeed");
        assert_eq!(table.len(), species_count * species_count);
    }

    // Above MAX_SPECIES_COUNT fails validation, try_to_gpu_pair_table, and try_init_particles
    for species_count in [MAX_SPECIES_COUNT + 1, 5000] {
        let cfg = make_cfg(10, species_count);
        let msgs = validate_config(&cfg);
        let err = msgs
            .iter()
            .find(|m| m.level == ValidationLevel::Error)
            .expect("expected validation error for excessive species count");
        assert!(err.message.contains(&species_count.to_string()));
        assert!(err.message.contains(&MAX_SPECIES_COUNT.to_string()));
        assert!(ensure_valid_config(&cfg).is_err());

        let pair_err = cfg
            .try_to_gpu_pair_table()
            .expect_err("try_to_gpu_pair_table must reject excessive species count");
        assert!(pair_err
            .to_string()
            .contains(&MAX_SPECIES_COUNT.to_string()));
        assert!(try_init_particles(&cfg, 42).is_err());
        assert!(CpuSimulation::try_new(&cfg, 42).is_err());
    }
}

#[test]
fn validate_config_rejects_non_finite_floats_without_panicking() {
    for literal in [".inf", "-.inf", ".nan"] {
        let yaml = format!(
            r#"
simulation:
  count: 4
  dT: {literal}
  minGridSize: {literal}
  maxVelocity: {literal}
  maxForce: {literal}
  initTemperature: {literal}
  threeDimensions: true
  size:
    width: {literal}
    height: {literal}
    depth: {literal}
particles:
  A:
    color: "ffffff"
    radius: {literal}
    distribution: {literal}
    mass: {literal}
    charge: {literal}
    convertTo:
      type: A
      chance: {literal}
interactions:
  morse:
    A-A: {{ De: {literal}, a: 1.5, re: 2.5 }}
  gravity:
    global: {{ force: {literal} }}
annealing:
  - name: "bad"
    duration_steps: 10
    start_target_v2: {literal}
    end_target_v2: {literal}
    strength: {literal}
reactions:
  - reactants: ["A", "A"]
    products: ["A", "A"]
    cutoff: {literal}
    probability: {literal}
    energy_barrier: {literal}
bond_rules:
  - pair: "A-A"
    cutoff: {literal}
    radius: {literal}
"#
        );

        let cfg = parse_yaml_config(&yaml)
            .unwrap_or_else(|e| panic!("YAML with `{literal}` should parse: {e:#}"));
        let msgs = validate_config(&cfg);
        let error_msgs: Vec<&str> = msgs
            .iter()
            .filter(|m| m.level == ValidationLevel::Error)
            .map(|m| m.message.as_str())
            .collect();

        for expected in [
            "simulation.dT",
            "simulation.minGridSize",
            "simulation.size.width",
            "simulation.size.height",
            "simulation.size.depth",
            "simulation.maxVelocity",
            "simulation.maxForce",
            "simulation.initTemperature",
            "particles.A.mass",
            "particles.A.radius",
            "particles.A.distribution",
            "particles.A.charge",
            "particles.A.convertTo.chance",
            "interactions.morse.A-A.De",
            "interactions.gravity.global.force",
            "annealing[0].start_target_v2",
            "annealing[0].end_target_v2",
            "annealing[0].strength",
            "reactions[0].cutoff",
            "reactions[0].probability",
            "reactions[0].energy_barrier",
            "bond_rules[0].cutoff",
            "bond_rules[0].radius",
        ] {
            assert!(
                error_msgs.iter().any(|m| m.contains(expected)),
                "Missing validation error for `{expected}` with `{literal}`; got: {error_msgs:?}"
            );
        }

        // effective_grid must also never panic or loop forever on non-finite configs
        let (eff_g, cells) = cfg.effective_grid();
        assert!(eff_g.iter().all(|w| w.is_finite()));
        assert_eq!(cells, [1, 1, 1]);
    }
}

#[test]
fn init_particles_defensively_handles_non_finite_configs_without_panicking() {
    for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let mut cfg = parse_yaml_config(find_preset("morse_liquids").unwrap().yaml).unwrap();
        cfg.simulation.count = 8;
        cfg.simulation.three_dimensions = true;
        cfg.simulation.size.width = bad;
        cfg.simulation.size.height = bad;
        cfg.simulation.size.depth = bad;
        cfg.simulation.init_temperature = Some(bad);
        for sp in &mut cfg.particles {
            sp.def.mass = bad;
            sp.def.radius = bad;
            sp.def.distribution = bad;
        }
        let init = hive_core::init_particles(&cfg, 42);
        assert_eq!(init.particles.len(), 8);
        for p in &init.particles {
            assert!(p.pos_radius.iter().all(|v| v.is_finite()));
            assert!(p.vel_inv_mass.iter().all(|v| v.is_finite()));
        }
    }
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
fn gpu_uniforms_and_species_pack_global_forces_without_dead_uniform_fields() {
    use hive_core::{
        IndividualForceRule, ParticleDef, SimUniformsGpu, SimulationConfig, SpeciesSpec,
    };
    use std::collections::BTreeMap;

    assert_eq!(std::mem::size_of::<SimUniformsGpu>(), 160);

    let cfg = SimulationConfig {
        particles: vec![
            SpeciesSpec {
                name: "A".into(),
                def: ParticleDef::default(),
            },
            SpeciesSpec {
                name: "B".into(),
                def: ParticleDef::default(),
            },
        ],
        individual: vec![
            IndividualForceRule {
                target: None,
                kind: ForceKind::Gravity,
                params: BTreeMap::from([("gy".into(), -0.5)]),
            },
            IndividualForceRule {
                target: None,
                kind: ForceKind::Vortex,
                params: BTreeMap::from([("strength".into(), 2.5), ("inward".into(), 0.75)]),
            },
        ],
        ..Default::default()
    };

    let uniforms = cfg.to_gpu_uniforms(42, 7);
    assert_eq!(uniforms.modes[2], 42);
    assert_eq!(uniforms.modes[3], 7);
    assert_eq!(uniforms.counts[1], 2);

    // Global individual forces are packed per-species in SpeciesGpu.
    let species = cfg.to_gpu_species();
    assert_eq!(species.len(), 2);
    for sp in &species {
        assert!((sp.gravity_vec[1] - (-0.5)).abs() < 1e-6);
        assert!((sp.gravity_vec[3] - 0.75).abs() < 1e-6);
        assert!((sp.vortex_params[3] - 2.5).abs() < 1e-6);
    }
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
fn per_axis_uniform_grid_partitions_presets_and_non_cubic_boxes() {
    // 1. presets/01_morse_liquids.yml: 160x160, minGridSize=12.0 -> 13x13 uniform cells of width 160/13 (~12.31)
    let morse = parse_yaml_config(find_preset("morse_liquids").unwrap().yaml).unwrap();
    let (m_cell, m_counts) = morse.effective_grid();
    assert_eq!(m_counts, [13, 13, 1]);
    assert!((m_cell[0] - 160.0 / 13.0).abs() < 1e-5);
    assert!((m_cell[1] - 160.0 / 13.0).abs() < 1e-5);
    assert!(m_cell[0] >= 12.0 && m_cell[1] >= 12.0);
    assert!((m_cell[0] - 12.31).abs() < 0.01);

    // 2. presets/06_stillinger_weber_3d.yml: 24x24x24, minGridSize=4.5 -> 5x5x5 uniform cells of width 4.80
    let sw = parse_yaml_config(find_preset("stillinger_weber").unwrap().yaml).unwrap();
    let (sw_cell, sw_counts) = sw.effective_grid();
    assert_eq!(sw_counts, [5, 5, 5]);
    assert!((sw_cell[0] - 4.8).abs() < 1e-5);
    assert!((sw_cell[1] - 4.8).abs() < 1e-5);
    assert!((sw_cell[2] - 4.8).abs() < 1e-5);

    // 3. Non-cubic 3D box: 160 x 50 x 35, minGridSize=12.0 -> [13, 4, 2] with widths [160/13, 12.5, 17.5]
    let mut non_cubic = SimulationConfig::default();
    non_cubic.simulation.three_dimensions = true;
    non_cubic.simulation.size.width = 160.0;
    non_cubic.simulation.size.height = 50.0;
    non_cubic.simulation.size.depth = 35.0;
    non_cubic.simulation.min_grid_size = 12.0;
    let (nc_cell, nc_counts) = non_cubic.effective_grid();
    assert_eq!(nc_counts, [13, 4, 2]);
    assert!((nc_cell[0] - 160.0 / 13.0).abs() < 1e-5);
    assert!((nc_cell[1] - 12.5).abs() < 1e-5);
    assert!((nc_cell[2] - 17.5).abs() < 1e-5);
    assert!(nc_cell.iter().all(|&w| w >= 12.0));

    // 4. validate_config uses floor() for MAX_GRID_CELLS cap detection:
    // 64.5 x 64.5 x 64.5 with min_grid_size=1.0 -> floor gives 64^3 = 262,144 (fits),
    // whereas ceil would have given 65^3 = 274,625 (> MAX_GRID_CELLS).
    let mut border_cfg = SimulationConfig::default();
    border_cfg.simulation.three_dimensions = true;
    border_cfg.simulation.size.width = 64.5;
    border_cfg.simulation.size.height = 64.5;
    border_cfg.simulation.size.depth = 64.5;
    border_cfg.simulation.min_grid_size = 1.0;
    let border_msgs = validate_config(&border_cfg);
    assert!(
        !border_msgs
            .iter()
            .any(|m| m.message.contains("Spatial grid auto-scaled")),
        "64^3 = 262144 with floor() should not trigger auto-scale info message: {border_msgs:?}"
    );
    let (_, border_counts) = border_cfg.effective_grid();
    assert_eq!(border_counts, [64, 64, 64]);

    // 65.0 x 65.0 x 65.0 with min_grid_size=1.0 -> floor gives 65^3 > 262,144 -> auto-scales
    border_cfg.simulation.size.width = 65.0;
    border_cfg.simulation.size.height = 65.0;
    border_cfg.simulation.size.depth = 65.0;
    let over_msgs = validate_config(&border_cfg);
    assert!(
        over_msgs
            .iter()
            .any(|m| m.message.contains("Spatial grid auto-scaled")),
        "65^3 > 262144 should trigger auto-scale info message"
    );
    let (_, over_counts) = border_cfg.effective_grid();
    assert!(over_counts[0] * over_counts[1] * over_counts[2] <= hive_core::MAX_GRID_CELLS);
}

#[test]
fn periodic_boundary_straddling_forces_coordination_and_reactions_match_all_pairs() {
    use hive_core::{AuxParticleGpu, ParticleGpu};

    let make_particles = |coords: &[([f32; 3], u32)]| -> (Vec<ParticleGpu>, Vec<AuxParticleGpu>) {
        let mut ps = Vec::with_capacity(coords.len());
        let mut aux = Vec::with_capacity(coords.len());
        for (i, &(pos, species)) in coords.iter().enumerate() {
            ps.push(ParticleGpu {
                pos_radius: [pos[0], pos[1], pos[2], 1.0],
                vel_inv_mass: [0.0, 0.0, 0.0, 1.0],
                force_pot: [0.0; 4],
                meta: [species, i as u32, u32::MAX, 0],
            });
            aux.push(AuxParticleGpu {
                unwrapped_local: [pos[0], pos[1], pos[2], 0.0],
            });
        }
        (ps, aux)
    };

    // --- Part A: 2D non-divisible periodic box (160x160, minGridSize=12.0 -> 13x13 cells) ---
    // Place pairs straddling X and Y boundaries at positions that previously fell into cell 0 and
    // cell nx-2 (separated by narrow cell nx-1 under ceil()).
    let yaml_2d = r#"
simulation:
  count: 4
  minGridSize: 12.0
  dT: 0.001
  maxVelocity: 50.0
  maxForce: 100000.0
  threeDimensions: false
  boundary: periodic
  conversionRate: 1
  integrator: velocityVerlet
  thermostat: none
  cutoffR: 6.0
  cutoffD: 2.0
  size: { width: 160, height: 160, depth: 160 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 2 }
  B: { color: "f43f5e", radius: 1.0, mass: 1.0, distribution: 2 }
  C: { color: "22c55e", radius: 1.0, mass: 1.0, distribution: 0 }
interactions:
  morse:
    A-B: { De: 3.0, a: 0.7, re: 3.0 }
    A-A: { De: 2.0, a: 0.8, re: 2.5 }
    B-B: { De: 2.0, a: 0.8, re: 2.5 }
  tersoff_simple:
    A-B: { A: 20.0, B: 8.0, lambda1: 1.4, lambda2: 0.7, beta: 0.5, n: 1.0, R: 6.0, D: 2.0 }
reactions:
  - reactants: [A, B]
    products: [C, C]
    cutoff: 6.5
    probability: 1.0
"#;
    let cfg_2d = parse_yaml_config(yaml_2d).unwrap();
    let mut cfg_2d_ref = cfg_2d.clone();
    // Single 1x1 cell = exact brute-force all-pairs reference
    cfg_2d_ref.simulation.min_grid_size = 500.0;
    assert_eq!(cfg_2d.effective_grid_cells(), [13, 13, 1]);
    assert_eq!(cfg_2d_ref.effective_grid_cells(), [1, 1, 1]);

    // Particle 0 at x=0.5 and Particle 1 at x=155.5 -> wrapped dx = 5.0 (old ceil: cell 0 vs cell 12, narrow cell 13 in between!)
    // Particle 2 at y=0.4 and Particle 3 at y=155.2 -> wrapped dy = 5.2
    let coords_2d = [
        ([0.5, 80.0, 0.0], 0u32),
        ([155.5, 80.0, 0.0], 1u32),
        ([80.0, 0.4, 0.0], 0u32),
        ([80.0, 155.2, 0.0], 1u32),
    ];
    let (ps_2d, aux_2d) = make_particles(&coords_2d);
    let (ps_2d_ref, aux_2d_ref) = make_particles(&coords_2d);
    let mut sim_2d = CpuSimulation::from_particles(&cfg_2d, ps_2d, aux_2d, 42);
    let mut sim_2d_ref = CpuSimulation::from_particles(&cfg_2d_ref, ps_2d_ref, aux_2d_ref, 42);

    let snap_2d = sim_2d.snapshot();
    let snap_2d_ref = sim_2d_ref.snapshot();
    let by_orig = |s: &hive_core::ParticleSnapshot| -> Vec<usize> {
        let mut map = vec![0usize; s.len()];
        for (idx, &oid) in s.orig_ids.iter().enumerate() {
            map[oid as usize] = idx;
        }
        map
    };
    let map_2d = by_orig(&snap_2d);
    let map_2d_ref = by_orig(&snap_2d_ref);
    for oid in 0..coords_2d.len() {
        let i = map_2d[oid];
        let j = map_2d_ref[oid];
        // Verify non-zero interaction across periodic boundary
        let f_norm = (snap_2d.forces[i][0].powi(2) + snap_2d.forces[i][1].powi(2)).sqrt();
        assert!(
            f_norm > 1e-3,
            "Expected non-zero periodic force on particle {oid}, got {:?}",
            snap_2d.forces[i]
        );
        for d in 0..3 {
            assert!(
                (snap_2d.forces[i][d] - snap_2d_ref.forces[j][d]).abs() < 1e-4,
                "2D periodic force mismatch for particle {oid} axis {d}: grid={} ref={}",
                snap_2d.forces[i][d],
                snap_2d_ref.forces[j][d]
            );
        }
        assert!(
            (snap_2d.potential_energies[i] - snap_2d_ref.potential_energies[j]).abs() < 1e-4,
            "2D periodic PE mismatch for particle {oid}: grid={} ref={}",
            snap_2d.potential_energies[i],
            snap_2d_ref.potential_energies[j]
        );
        assert!(
            snap_2d.local_counts[i] > 0.5,
            "Expected non-zero periodic coordination count for particle {oid}, got {}",
            snap_2d.local_counts[i]
        );
        assert!(
            (snap_2d.local_counts[i] - snap_2d_ref.local_counts[j]).abs() < 1e-5,
            "2D periodic coordination count mismatch for particle {oid}: grid={} ref={}",
            snap_2d.local_counts[i],
            snap_2d_ref.local_counts[j]
        );
    }

    // Step once to trigger proximity reactions across the periodic boundaries
    sim_2d.step(1);
    sim_2d_ref.step(1);
    let rxn_snap = sim_2d.snapshot();
    let rxn_snap_ref = sim_2d_ref.snapshot();
    let c_count = rxn_snap.types.iter().filter(|&&t| t == 2).count();
    let c_count_ref = rxn_snap_ref.types.iter().filter(|&&t| t == 2).count();
    assert_eq!(c_count_ref, 4, "All 4 particles should react in reference");
    assert_eq!(
        c_count, c_count_ref,
        "Periodic boundary pair reactions must match all-pairs reference"
    );
    assert!(rxn_snap.forces.iter().all(|f| *f == [0.0; 3]));
    assert!(rxn_snap.potential_energies.iter().all(|&u| u == 0.0));
    assert_eq!(sim_2d.stats().sum_virial, 0.0);

    // --- Part B: 3D Stillinger-Weber triplet straddling periodic boundary in non-divisible boxes ---
    for &(dims, expected_cells) in &[
        ([24.0f32, 24.0, 24.0], [5u32, 5, 5]),
        ([24.0, 29.0, 33.0], [5, 6, 7]),
    ] {
        let mut cfg_sw = parse_yaml_config(find_preset("stillinger_weber").unwrap().yaml).unwrap();
        cfg_sw.simulation.count = 3;
        cfg_sw.simulation.size.width = dims[0];
        cfg_sw.simulation.size.height = dims[1];
        cfg_sw.simulation.size.depth = dims[2];
        cfg_sw.simulation.min_grid_size = 4.5;
        cfg_sw.simulation.thermostat = ThermostatMode::None;
        assert_eq!(cfg_sw.effective_grid_cells(), expected_cells);

        let mut cfg_sw_ref = cfg_sw.clone();
        cfg_sw_ref.simulation.min_grid_size = 500.0;
        assert_eq!(cfg_sw_ref.effective_grid_cells(), [1, 1, 1]);

        // Apex near (0.2, 0.2, 0.2), arm 1 at (dims[0] - 2.1, 0.2, 0.2) (dist=2.3 across X wrap;
        // under old ceil() on 24.0/4.5=6, 21.9 was in cell 4 separated from cell 0 by narrow cell 5!),
        // arm 2 at (0.2, dims[1] - 2.0, dims[2] - 0.5) (dist ~2.31 across Y and Z wraps).
        let coords_sw = [
            ([0.2, 0.2, 0.2], 0u32),
            ([dims[0] - 2.1, 0.2, 0.2], 0u32),
            ([0.2, dims[1] - 2.0, dims[2] - 0.5], 0u32),
        ];
        let (ps_sw, aux_sw) = make_particles(&coords_sw);
        let (ps_sw_ref, aux_sw_ref) = make_particles(&coords_sw);
        let sim_sw = CpuSimulation::from_particles(&cfg_sw, ps_sw, aux_sw, 7);
        let sim_sw_ref = CpuSimulation::from_particles(&cfg_sw_ref, ps_sw_ref, aux_sw_ref, 7);

        let snap_sw = sim_sw.snapshot();
        let snap_sw_ref = sim_sw_ref.snapshot();
        let m_sw = by_orig(&snap_sw);
        let m_sw_ref = by_orig(&snap_sw_ref);
        for oid in 0..3 {
            let i = m_sw[oid];
            let j = m_sw_ref[oid];
            let f_norm = (snap_sw.forces[i][0].powi(2)
                + snap_sw.forces[i][1].powi(2)
                + snap_sw.forces[i][2].powi(2))
            .sqrt();
            assert!(
                f_norm > 1e-2,
                "Expected non-zero SW 3-body periodic force on particle {oid} in box {dims:?}"
            );
            for d in 0..3 {
                assert!(
                    (snap_sw.forces[i][d] - snap_sw_ref.forces[j][d]).abs() < 1e-3,
                    "SW 3D periodic force mismatch in box {dims:?} particle {oid} axis {d}: grid={} ref={}",
                    snap_sw.forces[i][d],
                    snap_sw_ref.forces[j][d]
                );
            }
            assert!(
                (snap_sw.potential_energies[i] - snap_sw_ref.potential_energies[j]).abs() < 1e-3,
                "SW 3D periodic PE mismatch in box {dims:?} particle {oid}: grid={} ref={}",
                snap_sw.potential_energies[i],
                snap_sw_ref.potential_energies[j]
            );
        }
    }
}

#[test]
fn yaml_size_cap_and_anchor_alias_rejection() {
    // 1. Oversized YAML input (> MAX_YAML_BYTES) is rejected cleanly before deserialization
    let oversized = format!("name: \"{}\"\n", "a".repeat(hive_core::MAX_YAML_BYTES + 1));
    let err = parse_yaml_config(&oversized).expect_err("oversized YAML must fail");
    assert!(
        err.to_string().contains("exceeds maximum allowed size"),
        "unexpected error: {err:#}"
    );

    // 2. Anchor/alias fanout bomb payload is rejected cleanly
    let scalar = "A".repeat(16_384);
    let mut bomb = String::new();
    bomb.push_str(&format!("s: &s \"{scalar}\"\n"));
    bomb.push_str(&format!("a: &a [{}]\n", vec!["*s"; 50].join(", ")));
    bomb.push_str(&format!("b: [{}]\n", vec!["*a"; 50].join(", ")));
    let err = parse_yaml_config(&bomb).expect_err("anchor/alias bomb must fail");
    assert!(
        err.to_string().contains("YAML anchors"),
        "unexpected error: {err:#}"
    );

    // 3. Standalone alias, flow-context anchor/alias, JSON-like quoted key + anchor, and quote-spoofing attempts
    let rejected_cases = [
        ("alias_only", "simulation:\n  count: *missing\n"),
        ("flow_anchor", "simulation: {a: &x 1, b: *x}\n"),
        ("flow_compact", "simulation: {a:&x 1,b:*x}\n"),
        ("quoted_key_anchor", "\"s\":&s \"AAA\"\n"),
        (
            "plain_scalar_quote_spoof_same_line",
            "name: foo \"bar\ns: &s \"AAA\"\n",
        ),
        (
            "plain_scalar_quote_spoof_multiline",
            "name: foo\n  \"bar\ns: &s \"AAA\"\n",
        ),
        (
            "plain_scalar_apostrophe_spoof",
            "name: it's a test\ns: &s \"AAA\"\n",
        ),
        (
            "after_block_scalar_exit",
            "description: |\n  &safe_in_block\ns: &s \"AAA\"\n",
        ),
        (
            "nested_seq_block_scalar_exit",
            "items:\n  - - |\n      &safe_in_block\n    - &s \"AAA\"\n",
        ),
        ("tagged_anchor", "simulation:\n  count: !param &x 10\n"),
    ];
    for (case_name, payload) in rejected_cases {
        let err = parse_yaml_config(payload)
            .expect_err(&format!("case `{case_name}` should be rejected"));
        let msg = err.to_string();
        assert!(
            msg.contains("YAML anchors") || msg.contains("YAML aliases"),
            "case `{case_name}` had unexpected error: {msg}"
        );
    }

    // 4. Valid YAML containing `&` and `*` inside quotes, comments, block scalars, and plain text parses cleanly
    let valid_yaml = r##"
# Comment with &anchor and *alias should be ignored
name: "A &B and *C in double quotes with \"escaped &d *e\""
description: |
  Multiline literal block scalar:
  &not_an_anchor
  *not_an_alias
simulation:
  count: 16 # inline comment with &x *y
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: false
  size:
    width: 40
    height: 40
particles:
  A:
    color: 'ff0000' # single-quoted with '&not_anchor' and '*not_alias'
    radius: 1.0
    distribution: 1
interactions:
  gravity:
    "*": { force: -0.05 }
"##;
    let cfg = parse_yaml_config(valid_yaml).expect("valid YAML with quoted/block/comment &/*");
    assert_eq!(
        cfg.name,
        "A &B and *C in double quotes with \"escaped &d *e\""
    );
    assert!(cfg.description.contains("&not_an_anchor"));
    assert!(cfg.description.contains("*not_an_alias"));
    assert_eq!(cfg.individual.len(), 1);
    assert_eq!(cfg.individual[0].target, None);

    // 5. Single-quoted multiline and folded block scalar `>-`, plus plain `A & B` and `2 * 3`
    let valid_yaml_2 = r#"
name: 'single quoted with ''escaped'' &anchor and
  *alias across lines'
description: >-
  folded block with &foo and *bar
simulation:
  count: 8
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: false
  size: { width: 32, height: 32 }
particles:
  A & B:
    color: "ffffff"
    radius: 1.0
    distribution: 1
"#;
    let cfg2 = parse_yaml_config(valid_yaml_2).expect("valid single-quoted & folded block YAML");
    assert!(cfg2.name.contains("&anchor"));
    assert!(cfg2.name.contains("*alias"));
    assert!(cfg2.description.contains("&foo"));
    assert_eq!(cfg2.species_names(), vec!["A & B"]);
}

#[test]
fn passes_per_frame_validation_and_clamping() {
    use hive_core::{RuntimeOverrides, MAX_PASSES_PER_FRAME};

    let make_yaml = |passes: u32| {
        format!(
            r#"
simulation:
  count: 10
  passesPerFrame: {passes}
particles:
  A:
    mass: 1.0
"#
        )
    };

    // Out-of-range values produce ValidationLevel::Error.
    for bad in [0u32, MAX_PASSES_PER_FRAME + 1, u32::MAX] {
        let cfg = parse_yaml_config(&make_yaml(bad)).unwrap();
        let msgs = validate_config(&cfg);
        assert!(
            msgs.iter()
                .any(|m| m.level == ValidationLevel::Error && m.message.contains("passesPerFrame")),
            "expected passesPerFrame validation error for {bad}, got {msgs:?}"
        );
    }

    // Boundary values 1 and MAX_PASSES_PER_FRAME are valid.
    for good in [1u32, MAX_PASSES_PER_FRAME] {
        let cfg = parse_yaml_config(&make_yaml(good)).unwrap();
        let errs: Vec<_> = validate_config(&cfg)
            .into_iter()
            .filter(|m| m.level == ValidationLevel::Error)
            .collect();
        assert!(
            errs.is_empty(),
            "expected no errors for passesPerFrame={good}, got {errs:?}"
        );
    }

    // apply_overrides clamps both override values and out-of-range base values.
    let base_huge = parse_yaml_config(&make_yaml(u32::MAX)).unwrap();
    let eff_default = base_huge.apply_overrides(&RuntimeOverrides::default());
    assert_eq!(
        eff_default.simulation.passes_per_frame,
        MAX_PASSES_PER_FRAME
    );

    let mut ov = RuntimeOverrides::default();
    ov.sim.passes_per_frame = Some(0);
    assert_eq!(
        base_huge.apply_overrides(&ov).simulation.passes_per_frame,
        1
    );

    ov.sim.passes_per_frame = Some(u32::MAX);
    assert_eq!(
        base_huge.apply_overrides(&ov).simulation.passes_per_frame,
        MAX_PASSES_PER_FRAME
    );

    // set_param_by_path clamps finite, infinite, and NaN float values safely.
    let mut cfg = parse_yaml_config(&make_yaml(25)).unwrap();
    assert!(cfg.set_param_by_path("simulation.passesPerFrame", 0.0));
    assert_eq!(cfg.simulation.passes_per_frame, 1);
    assert!(cfg.set_param_by_path("simulation.passesPerFrame", -12.0));
    assert_eq!(cfg.simulation.passes_per_frame, 1);
    assert!(cfg.set_param_by_path("simulation.passesPerFrame", 4_294_967_295.0));
    assert_eq!(cfg.simulation.passes_per_frame, MAX_PASSES_PER_FRAME);
    assert!(cfg.set_param_by_path("simulation.passesPerFrame", f32::INFINITY));
    assert_eq!(cfg.simulation.passes_per_frame, MAX_PASSES_PER_FRAME);
    assert!(cfg.set_param_by_path("simulation.passesPerFrame", f32::NEG_INFINITY));
    assert_eq!(cfg.simulation.passes_per_frame, 1);

    assert!(cfg.set_param_by_path("simulation.passesPerFrame", 42.0));
    assert_eq!(cfg.simulation.passes_per_frame, 42);
    assert!(cfg.set_param_by_path("simulation.passesPerFrame", f32::NAN));
    assert_eq!(cfg.simulation.passes_per_frame, 42);
}

#[test]
fn extreme_3d_boxes_auto_scale_without_overflow_or_panic() {
    let overflow_yaml = r#"
simulation:
  count: 1
  threeDimensions: true
  minGridSize: 1.0
  size:
    width: 4194304.0
    height: 4194304.0
    depth: 1048576.0
particles:
  A:
    mass: 1.0
"#;
    let cfg = parse_yaml_config(overflow_yaml).unwrap();
    let msgs = validate_config(&cfg);
    assert!(
        msgs.iter().all(|m| m.level != ValidationLevel::Error),
        "unexpected validation errors: {msgs:?}"
    );
    assert!(
        msgs.iter()
            .any(|m| m.level == ValidationLevel::Info && m.message.contains("auto-scaled")),
        "expected auto-scale info message, got: {msgs:?}"
    );

    let (cell_size, cells) = cfg.effective_grid();
    let exact_cells = cells[0] as u128 * cells[1] as u128 * cells[2] as u128;
    assert!(
        cell_size.iter().all(|w| w.is_finite() && *w > 1.0),
        "expected finite scaled cell_size > 1.0, got {cell_size:?}"
    );
    assert!(
        exact_cells >= 1 && exact_cells <= hive_core::MAX_GRID_CELLS as u128,
        "cells {cells:?} (product {exact_cells}) exceeded MAX_GRID_CELLS"
    );

    let validated_cfg = ValidatedConfig::try_from(cfg.clone()).unwrap();
    let mut sim = CpuSimulation::new(&validated_cfg, 1);
    sim.step(1);

    // Also verify 1e20 and f32::MAX (isotropic and anisotropic) 3D boxes.
    for dims in [
        [1e20f32, 1e20, 1e20],
        [f32::MAX, f32::MAX, f32::MAX],
        [f32::MAX, 1.0, 1.0],
        [f32::MAX, f32::MAX, 1.0],
    ] {
        let mut extreme = cfg.clone();
        extreme.simulation.size.width = dims[0];
        extreme.simulation.size.height = dims[1];
        extreme.simulation.size.depth = dims[2];
        extreme.simulation.min_grid_size = 1.0;

        let msgs = validate_config(&extreme);
        assert!(
            msgs.iter()
                .any(|m| m.level == ValidationLevel::Info && m.message.contains("auto-scaled")),
            "expected auto-scale info message for dims {dims:?}, got: {msgs:?}"
        );

        let (ecell_size, ecells) = extreme.effective_grid();
        let prod = ecells[0] as u128 * ecells[1] as u128 * ecells[2] as u128;
        assert!(
            ecell_size.iter().all(|w| w.is_finite() && *w > 0.0),
            "expected finite positive cell_size for dims {dims:?}, got {ecell_size:?}"
        );
        assert!(
            prod >= 1 && prod <= hive_core::MAX_GRID_CELLS as u128,
            "cells {ecells:?} (product {prod}) exceeded MAX_GRID_CELLS for dims {dims:?}"
        );

        let validated_extreme = ValidatedConfig::try_from(extreme).unwrap();
        let mut esim = CpuSimulation::new(&validated_extreme, 1);
        esim.step(1);
    }
}

#[test]
fn reaction_barrier_uses_relative_kinetic_energy_for_unequal_masses() {
    use hive_core::{AuxParticleGpu, ParticleGpu};

    let mut cfg = parse_yaml_config(
        r#"
simulation:
  count: 2
  dT: 0.001
  minGridSize: 5
  size: { width: 20, height: 20 }
  conversionRate: 1
  thermostat: none
particles:
  A: { color: "ffffff", radius: 1, distribution: 1, mass: 2 }
  B: { color: "ffffff", radius: 1, distribution: 1, mass: 8 }
reactions:
  - reactants: [A, B]
    products: [B, B]
    cutoff: 4
    probability: 1
"#,
    )
    .unwrap();
    let mut particles = Vec::new();
    let mut aux = Vec::new();
    for (i, (x, vx, inv_mass)) in [(5.0, 1.0, 0.5), (7.0, -1.0, 0.125)]
        .into_iter()
        .enumerate()
    {
        particles.push(ParticleGpu {
            pos_radius: [x, 5.0, 0.0, 1.0],
            vel_inv_mass: [vx, 0.0, 0.0, inv_mass],
            force_pot: [0.0; 4],
            meta: [i as u32, i as u32, u32::MAX, 0],
        });
        aux.push(AuxParticleGpu {
            unwrapped_local: [x, 5.0, 0.0, 0.0],
        });
    }
    // Relative kinetic energy = 0.5 * 2² / (0.5 + 0.125) = 3.2.
    for (barrier, expected_products) in [(2.0, 2), (4.0, 1)] {
        cfg.reactions[0].energy_barrier = barrier;
        let mut sim = CpuSimulation::from_particles(&cfg, particles.clone(), aux.clone(), 13);
        sim.step(1);
        let product_count = sim.snapshot().types.iter().filter(|&&t| t == 1).count();
        assert_eq!(product_count, expected_products, "barrier {barrier}");
    }
}

#[test]
fn thermostat_resolver_handles_annealing_and_independent_overrides() {
    use hive_core::{AnnealStage, RuntimeOverrides};

    let mut cfg = parse_yaml_config(
        r#"
simulation:
  count: 4
  dT: 0.001
  minGridSize: 5
  size: { width: 20, height: 20 }
  targetVelocity: 1.0
  targetVelocityStrength: 0.5
particles:
  A: { color: "ffffff", radius: 1, distribution: 1 }
"#,
    )
    .unwrap();
    cfg.annealing = vec![AnnealStage {
        name: "cool".into(),
        duration_steps: 100,
        start_target_v2: 10.0,
        end_target_v2: 2.0,
        strength: 3.5,
        enabled: true,
    }];

    // No overrides: both target_velocity and strength follow the annealing stage at step 50.
    let empty = RuntimeOverrides::default();
    let (v2, strength) = cfg.resolve_thermostat_targets(50, &empty);
    assert!((v2 - 6.0).abs() < 1e-5, "expected 6.0, got {v2}");
    assert!(
        (strength - 3.5).abs() < 1e-5,
        "expected 3.5, got {strength}"
    );

    // `overrides.sim.target_velocity` fixes target_velocity while strength still anneals.
    let mut ov_sim_v2 = RuntimeOverrides::default();
    ov_sim_v2.sim.target_velocity = Some(2.25);
    let (v2, strength) = cfg.resolve_thermostat_targets(50, &ov_sim_v2);
    assert!((v2 - 2.25).abs() < 1e-5);
    assert!((strength - 3.5).abs() < 1e-5);

    // `overrides.sim.target_velocity_strength` fixes strength while target_velocity still anneals.
    let mut ov_sim_str = RuntimeOverrides::default();
    ov_sim_str.sim.target_velocity_strength = Some(0.75);
    let (v2, strength) = cfg.resolve_thermostat_targets(50, &ov_sim_str);
    assert!((v2 - 6.0).abs() < 1e-5);
    assert!((strength - 0.75).abs() < 1e-5);

    // `overrides.params` supports camelCase, snake_case, and kebab-case independently.
    for key in [
        "simulation.targetVelocity",
        "simulation.target_velocity",
        "simulation.target-velocity",
    ] {
        let mut ov = RuntimeOverrides::default();
        ov.params.insert(key.into(), 4.5);
        let (v2, strength) = cfg.resolve_thermostat_targets(50, &ov);
        assert!((v2 - 4.5).abs() < 1e-5, "key {key} gave v2={v2}");
        assert!(
            (strength - 3.5).abs() < 1e-5,
            "key {key} changed strength={strength}"
        );
    }

    for key in [
        "simulation.targetVelocityStrength",
        "simulation.target_velocity_strength",
    ] {
        let mut ov = RuntimeOverrides::default();
        ov.params.insert(key.into(), 1.25);
        let (v2, strength) = cfg.resolve_thermostat_targets(50, &ov);
        assert!((v2 - 6.0).abs() < 1e-5, "key {key} changed v2={v2}");
        assert!(
            (strength - 1.25).abs() < 1e-5,
            "key {key} gave strength={strength}"
        );
    }

    // `overrides.params` takes precedence over `overrides.sim`, matching `apply_overrides`.
    let mut ov_both = RuntimeOverrides::default();
    ov_both.sim.target_velocity = Some(1.5);
    ov_both
        .params
        .insert("simulation.target_velocity".into(), 7.5);
    let (v2, strength) = cfg.resolve_thermostat_targets(50, &ov_both);
    assert!((v2 - 7.5).abs() < 1e-5);
    assert!((strength - 3.5).abs() < 1e-5);
}

#[test]
fn conversion_rate_zero_disables_reactions_and_set_param_allows_zero() {
    use hive_core::should_run_reactions;

    assert!(!should_run_reactions(0, 0));
    assert!(!should_run_reactions(1, 0));
    assert!(!should_run_reactions(100, 0));
    assert!(!should_run_reactions(0, 1));
    assert!(should_run_reactions(1, 1));
    assert!(should_run_reactions(5, 5));
    assert!(!should_run_reactions(4, 5));

    let mut cfg = parse_yaml_config(
        r#"
simulation:
  count: 16
  dT: 0.001
  minGridSize: 5
  size: { width: 12, height: 12 }
  conversionRate: 1
  thermostat: none
particles:
  A:
    color: "ff0000"
    radius: 1
    distribution: 1
    convertTo: { type: B, chance: 1.0 }
  B:
    color: "00ff00"
    radius: 1
    distribution: 1
reactions:
  - reactants: [A, B]
    products: [B, B]
    cutoff: 10.0
    probability: 1.0
"#,
    )
    .unwrap();

    assert!(cfg.set_param_by_path("simulation.conversionRate", 0.0));
    assert_eq!(cfg.simulation.conversion_rate, 0);
    assert!(!cfg.should_run_reactions_at_step(1));

    assert!(cfg.set_param_by_path("simulation.conversion_rate", -3.0));
    assert_eq!(cfg.simulation.conversion_rate, 0);

    let validated = ValidatedConfig::try_from(cfg).unwrap();
    let mut sim = CpuSimulation::new(&validated, 42);
    let types_before = sim.snapshot().types;
    sim.step(10);
    let types_after = sim.snapshot().types;
    assert_eq!(
        types_before, types_after,
        "conversionRate: 0 must disable both reactions and convertTo"
    );
}

#[test]
fn zero_probability_pair_reaction_never_fires_even_when_rng_is_zero() {
    use hive_core::potentials::{derive_rng_seed, rand_f32};
    use hive_core::{AuxParticleGpu, ParticleGpu};

    // Invert pcg_hash(input) == 0:
    // state = input * 747_796_405 + 2_891_336_453 == 0 (mod 2^32).
    let mut inv_mult = 1u32;
    for _ in 0..5 {
        inv_mult = inv_mult.wrapping_mul(2u32.wrapping_sub(747_796_405u32.wrapping_mul(inv_mult)));
    }
    assert_eq!(747_796_405u32.wrapping_mul(inv_mult), 1);
    let zero_hash_input = 0u32.wrapping_sub(2_891_336_453).wrapping_mul(inv_mult);
    assert_eq!(rand_f32(zero_hash_input), 0.0);

    // Choose seed so that on step_idx = 1 with orig_ids (0, 1) and salt = 1,
    // the pair reaction RNG input equals `zero_hash_input` and `rand_f32` returns 0.0.
    let target_rng_seed = zero_hash_input ^ 1u32.wrapping_mul(1_664_525) ^ 747_796_405u32 ^ 1u32;
    let seed = u64::from(target_rng_seed ^ 0x9e37_79b9);
    assert_eq!(derive_rng_seed(seed), target_rng_seed);

    let cfg = ValidatedConfig::try_from(
        parse_yaml_config(
            r#"
simulation:
  count: 2
  dT: 0.001
  minGridSize: 5
  size: { width: 20, height: 20 }
  conversionRate: 1
  thermostat: none
particles:
  A: { color: "ffffff", radius: 1, distribution: 1, mass: 1 }
  B: { color: "00ff00", radius: 1, distribution: 1, mass: 1 }
reactions:
  - reactants: [A, B]
    products: [B, B]
    cutoff: 5.0
    probability: 0.0
"#,
        )
        .unwrap(),
    )
    .unwrap();

    let particles = vec![
        ParticleGpu {
            pos_radius: [5.0, 5.0, 0.0, 1.0],
            vel_inv_mass: [0.0, 0.0, 0.0, 1.0],
            force_pot: [0.0; 4],
            meta: [0, 0, u32::MAX, 0],
        },
        ParticleGpu {
            pos_radius: [6.0, 5.0, 0.0, 1.0],
            vel_inv_mass: [0.0, 0.0, 0.0, 1.0],
            force_pot: [0.0; 4],
            meta: [1, 1, u32::MAX, 0],
        },
    ];
    let aux = vec![
        AuxParticleGpu {
            unwrapped_local: [5.0, 5.0, 0.0, 0.0],
        },
        AuxParticleGpu {
            unwrapped_local: [6.0, 5.0, 0.0, 0.0],
        },
    ];

    let mut sim = CpuSimulation::from_particles(&cfg, particles, aux, seed);
    sim.step(1);
    let types = sim.snapshot().types;
    assert_eq!(
        types.iter().filter(|&&t| t == 0).count(),
        1,
        "probability: 0.0 must never fire even when rand_f32 returns 0.0"
    );
    assert_eq!(types.iter().filter(|&&t| t == 1).count(), 1);
}

#[test]
fn eval_soft_wall_forces_applies_distance_floor_and_per_wall_clamping() {
    use glam::Vec3;
    use hive_core::potentials::{eval_soft_wall_forces, wca};

    let box_size = [10.0, 10.0, 10.0];
    let max_force = 50.0;

    // Outside wall (< -0.09) floors distance to -0.09 + 0.1 = 0.01 and clamps each wall to max_force.
    let (pe_out, f_out) = eval_soft_wall_forces(
        Vec3::new(-1.0, 0.05, 5.0),
        box_size,
        false,
        2.0,
        1.0,
        max_force,
    );
    let (pe_floor, f_floor) = eval_soft_wall_forces(
        Vec3::new(-0.09, 0.05, 5.0),
        box_size,
        false,
        2.0,
        1.0,
        max_force,
    );
    assert!((pe_out - pe_floor).abs() < 1e-5);
    assert!((f_out - f_floor).length() < 1e-5);
    assert_eq!(f_out.x, max_force);
    assert_eq!(f_out.y, max_force);
    assert_eq!(f_out.z, 0.0);

    // 3D corner near (0, 0, 0): each wall contributes +max_force independently on X, Y, Z.
    let (pe_3d, f_3d) = eval_soft_wall_forces(
        Vec3::new(0.01, 0.01, 0.01),
        box_size,
        true,
        2.0,
        1.0,
        max_force,
    );
    let (w_pe, w_f) = wca(0.11, 2.0, 1.0);
    assert!(
        w_f > max_force,
        "test setup requires unclamped wca force > max_force"
    );
    assert_eq!(f_3d, Vec3::splat(max_force));
    assert!((pe_3d - 3.0 * w_pe).abs() < 1e-3);
}

#[test]
fn shifted_lj_is_conservative_inside_and_continuous_at_cutoff() {
    use hive_core::potentials::eval_pairwise_entry;
    let yaml = include_str!("../../../tools/examples/shifted-lj.yml");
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
fn lattice_start_has_even_spacing_and_seeded_velocities() {
    let text = include_str!("../../../tools/examples/shifted-lj.yml");
    for (dim, count) in [(true, 27), (false, 9)] {
        let mut cfg = parse_yaml_config(text).unwrap();
        cfg.simulation.count = count;
        cfg.simulation.three_dimensions = dim;
        let a = hive_core::try_init_particles(&cfg, 17).unwrap();
        let b = hive_core::try_init_particles(&cfg, 42).unwrap();
        assert_ne!(a.particles[0].vel_inv_mass, b.particles[0].vel_inv_mass);
        for (i, p) in a.particles.iter().enumerate() {
            assert_eq!(p.pos_radius, b.particles[i].pos_radius);
            for (axis, cell) in [i % 3, i / 3 % 3, i / 9].iter().enumerate() {
                let x = if axis == 2 && !dim {
                    0.0
                } else {
                    (*cell as f32 + 0.5) * 8.0 / 3.0
                };
                assert_eq!(p.pos_radius[axis], x);
            }
        }
        cfg.simulation.count += 1;
        assert!(ValidatedConfig::try_from(cfg).is_err());
    }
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

#[test]
fn canonical_param_path_and_three_body_scope_drift_regressions() {
    use hive_core::{canonicalize_param_path, ThreeBodyForceRule};

    let yaml = r#"
simulation:
  count: 16
  dt: !param;min=0.0005;max=0.01 0.002
  size:
    x: !param;min=20;max=100 50
    height: 50
    depth: 50
particles:
  Si:
    mass: 1.0
    radius: 1.0
    distribution: 1.0
interactions:
  stillinger_weber:
    Si:
      lambda: !param;min=1;max=50 21.0
"#;
    let cfg = parse_yaml_config(yaml).expect("parse valid config");

    assert_eq!(
        canonicalize_param_path("simulation.dT", &cfg),
        canonicalize_param_path("simulation.dt", &cfg)
    );
    assert_eq!(
        canonicalize_param_path("simulation.size.x", &cfg),
        canonicalize_param_path("simulation.size.width", &cfg)
    );
    assert_eq!(
        canonicalize_param_path("particles.Si.Mass", &cfg),
        canonicalize_param_path("particles.Si.mass", &cfg)
    );
    assert!(cfg.live_params.iter().any(|p| p.path == "simulation.dT"));
    assert!(cfg
        .live_params
        .iter()
        .any(|p| p.path == "simulation.size.width"));

    // Unrecognized single-token three-body scope must not silently become global.
    let bad_scope_yaml = yaml.replace("    Si:\n", "    Sii:\n");
    let err = parse_yaml_config(&bad_scope_yaml)
        .expect_err("unrecognized single-token stillinger_weber scope must fail");
    assert!(
        err.to_string().contains("Sii"),
        "expected error mentioning typo scope, got: {err}"
    );

    // Three-body triplet referencing an unknown species must fail validation.
    let mut bad_triplet_cfg = cfg.clone();
    bad_triplet_cfg.three_body.push(ThreeBodyForceRule {
        triplet: Some(["Si".into(), "Unknown".into(), "Si".into()]),
        kind: ForceKind::StillingerWeber,
        params: [("lambda".into(), 10.0)].into_iter().collect(),
    });
    let val_err = ValidatedConfig::try_new(bad_triplet_cfg)
        .expect_err("unknown species in three_body triplet must fail validation");
    assert!(
        val_err
            .errors()
            .any(|m| m.message.contains("Three-body") && m.message.contains("Unknown")),
        "unexpected validation error: {val_err}"
    );
}
