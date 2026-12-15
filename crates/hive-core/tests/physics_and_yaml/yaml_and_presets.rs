use hive_core::*;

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
            include_str!("../../../../tests/fixtures/ab_dimers.yml"),
        ),
        (
            "water_hexagonal_ice",
            include_str!("../../../../tests/fixtures/water_hexagonal_ice.yml"),
        ),
        (
            "rocksalt_striped",
            include_str!("../../../../tests/fixtures/rocksalt_striped.yml"),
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
