use std::path::PathBuf;

use crate::common::{parse_and_validate, shader_dir};
use crate::wgsl_preprocessor;
use hive_core::gpu_types::{
    INDIV_ELECTRIC, INDIV_GRAVITY, INDIV_HARMONIC_TRAP, INDIV_MAGNETIC, INDIV_VORTEX,
    PAIR_BUCKINGHAM, PAIR_GAUSSIAN, PAIR_HARMONIC, PAIR_LENNARD_JONES, PAIR_MIE, PAIR_MORSE,
    PAIR_STILLINGER_WEBER, PAIR_TERSOFF_SIMPLE, PAIR_WCA, PAIR_YUKAWA,
};
use hive_gpu::glass::MAX_GLASS_SHAPES;

#[test]
fn every_wgsl_shader_parses_and_validates() {
    let mut disk_names: Vec<String> = std::fs::read_dir(shader_dir())
        .expect("shader dir")
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_file() && e.path().extension().is_some_and(|ext| ext == "wgsl"))
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    disk_names.sort();

    let mut module_names: Vec<String> = hive_gpu::shaders::ALL
        .iter()
        .map(|(name, _)| (*name).to_string())
        .collect();
    module_names.sort();

    assert_eq!(
        disk_names.len(),
        23,
        "expected 23 shaders on disk (including trail_update.wgsl and trails.wgsl), found {}",
        disk_names.len()
    );
    assert_eq!(
        disk_names, module_names,
        "hive_gpu::shaders::ALL must match every top-level WGSL shader on disk"
    );

    let failures: Vec<String> = hive_gpu::shaders::ALL
        .iter()
        .filter_map(|(name, src)| {
            parse_and_validate(name, src)
                .err()
                .map(|e| format!("{name}:\n{e}"))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

#[test]
fn shared_rng_helpers_and_numeric_guards_exist_only_in_common_physics() {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(shader_dir())
        .expect("shader dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "wgsl"))
        .collect();
    paths.sort();

    for path in &paths {
        let file_name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let source = std::fs::read_to_string(path).expect("read shader");
        let is_common = file_name == "common_physics.wgsl";
        for needle in ["fn pcg_hash(", "fn rand_f32(", "fn rand_normal2("] {
            if is_common {
                assert!(
                    source.contains(needle),
                    "common_physics.wgsl must define `{needle}`"
                );
            } else {
                assert!(
                    !source.contains(needle),
                    "{file_name} must not duplicate `{needle}` (use common_physics.wgsl)"
                );
            }
        }
    }

    // Verify numeric guard constants in common_physics.wgsl stay aligned with hive_core::potentials
    let common = hive_gpu::compute::COMMON_PHYSICS_WGSL;
    assert!(common.contains("const R_SAFE_MIN: f32 = 1e-4;"));
    assert_eq!(hive_core::potentials::R_SAFE_MIN, 1e-4);
    assert!(common.contains("const SIGMA_RATIO_MAX: f32 = 20.0;"));
    assert_eq!(hive_core::potentials::SIGMA_RATIO_MAX, 20.0);
    assert!(common.contains("const MIE_RATIO_MIN: f32 = 1e-6;"));
    assert_eq!(hive_core::potentials::MIE_RATIO_MIN, 1e-6);
    assert!(common.contains("const EXP_CLAMP_MIN: f32 = -60.0;"));
    assert_eq!(hive_core::potentials::EXP_CLAMP_MIN, -60.0);
    assert!(common.contains("const EXP_CLAMP_MAX: f32 = 60.0;"));
    assert_eq!(hive_core::potentials::EXP_CLAMP_MAX, 60.0);
    assert!(common.contains("const EXP_REPULSIVE_MAX: f32 = 30.0;"));
    assert_eq!(hive_core::potentials::EXP_REPULSIVE_MAX, 30.0);
    assert!(common.contains("const TERSOFF_BZ_MIN: f32 = 1e-12;"));
    assert_eq!(hive_core::potentials::TERSOFF_BZ_MIN, 1e-12);
    assert!(common.contains("const SW_S_MIN: f32 = 1e-4;"));
    assert_eq!(hive_core::potentials::SW_S_MIN, 1e-4);
    assert!(common.contains("const SW_DENOM_EPS: f32 = -1e-3;"));
    assert_eq!(hive_core::potentials::SW_DENOM_EPS, -1e-3);
    assert!(common.contains("const SOFT_WALL_CLAMP_EPS: f32 = 1e-4;"));
    assert_eq!(hive_core::potentials::SOFT_WALL_CLAMP_EPS, 1e-4);
    assert!(common.contains("const BUCKINGHAM_R6_MIN: f32 = 1e-18;"));
    assert_eq!(hive_core::potentials::BUCKINGHAM_R6_MIN, 1e-18);
}

#[test]
fn glass_shader_declares_the_entry_points_the_compositor_uses() {
    let module = parse_and_validate("glass.wgsl", hive_gpu::shaders::GLASS).unwrap();
    let names: Vec<&str> = module
        .entry_points
        .iter()
        .map(|e| e.name.as_str())
        .collect();
    assert!(
        names.contains(&"vs_main") && names.contains(&"fs_main"),
        "{names:?}"
    );

    // Verify the `shapes` uniform array length in Naga matches Rust `MAX_GLASS_SHAPES`.
    let shapes_var = module
        .global_variables
        .iter()
        .map(|(_, gv)| gv)
        .find(|gv| gv.name.as_deref() == Some("shapes"))
        .expect("glass.wgsl must declare `shapes` global uniform");
    match module.types[shapes_var.ty].inner {
        naga::TypeInner::Array {
            size: naga::ArraySize::Constant(len),
            ..
        } => {
            assert_eq!(
                len.get() as usize,
                MAX_GLASS_SHAPES,
                "glass.wgsl `shapes` array length must match MAX_GLASS_SHAPES"
            );
        }
        ref other => panic!("expected fixed-size array for `shapes`, got {other:?}"),
    }
}

#[test]
fn generated_constants_match_rust_definitions() {
    let expected_constants: &[(&str, u32)] = &[
        ("PAIR_LENNARD_JONES", PAIR_LENNARD_JONES),
        ("PAIR_MORSE", PAIR_MORSE),
        ("PAIR_TERSOFF_SIMPLE", PAIR_TERSOFF_SIMPLE),
        ("PAIR_YUKAWA", PAIR_YUKAWA),
        ("PAIR_WCA", PAIR_WCA),
        ("PAIR_BUCKINGHAM", PAIR_BUCKINGHAM),
        ("PAIR_HARMONIC", PAIR_HARMONIC),
        ("PAIR_MIE", PAIR_MIE),
        ("PAIR_GAUSSIAN", PAIR_GAUSSIAN),
        ("PAIR_STILLINGER_WEBER", PAIR_STILLINGER_WEBER),
        ("INDIV_GRAVITY", INDIV_GRAVITY),
        ("INDIV_ELECTRIC", INDIV_ELECTRIC),
        ("INDIV_MAGNETIC", INDIV_MAGNETIC),
        ("INDIV_VORTEX", INDIV_VORTEX),
        ("INDIV_HARMONIC_TRAP", INDIV_HARMONIC_TRAP),
        ("MAX_GLASS_SHAPES", MAX_GLASS_SHAPES as u32),
    ];

    for (name, expected_val) in expected_constants {
        let needle = format!("const {name}: u32 = {expected_val}u;");
        assert!(
            hive_gpu::shaders::FORCES_AND_STEP.contains(&needle),
            "composed forces_and_step.wgsl missing expected constant `{needle}`"
        );
    }
}

#[test]
fn preprocessor_rejects_missing_cyclic_and_duplicate_symbols() {
    let tmp_dir = tempfile::tempdir().unwrap();
    let tmp = tmp_dir.path().to_path_buf();
    std::fs::create_dir_all(tmp.join("common")).unwrap();

    // 1. Missing include target
    std::fs::write(
        tmp.join("missing.wgsl"),
        "// #include \"common/does_not_exist.wgsl\"\n",
    )
    .unwrap();
    let err = wgsl_preprocessor::preprocess_shader("missing.wgsl", &[tmp.as_path()]).unwrap_err();
    assert!(
        err.contains("missing.wgsl:1") && err.contains("common/does_not_exist.wgsl"),
        "unexpected missing-include error: {err}"
    );

    // 2. Cyclic include
    std::fs::write(tmp.join("common/a.wgsl"), "// #include \"common/b.wgsl\"\n").unwrap();
    std::fs::write(tmp.join("common/b.wgsl"), "// #include \"common/a.wgsl\"\n").unwrap();
    std::fs::write(tmp.join("cycle.wgsl"), "// #include \"common/a.wgsl\"\n").unwrap();
    let err = wgsl_preprocessor::preprocess_shader("cycle.wgsl", &[tmp.as_path()]).unwrap_err();
    assert!(
        err.contains("cyclic") && err.contains("common/a.wgsl") && err.contains("common/b.wgsl"),
        "unexpected cycle error: {err}"
    );

    // 3. Duplicate top-level symbol redefinition
    std::fs::write(tmp.join("common/dup_hdr.wgsl"), "struct Dup { x: f32, };\n").unwrap();
    std::fs::write(
        tmp.join("dup.wgsl"),
        "// #include \"common/dup_hdr.wgsl\"\nstruct Dup { y: f32, };\n",
    )
    .unwrap();
    let err = wgsl_preprocessor::preprocess_shader("dup.wgsl", &[tmp.as_path()]).unwrap_err();
    assert!(
        err.contains("duplicate") && err.contains("Dup") && err.contains("dup.wgsl:2"),
        "unexpected duplicate-symbol error: {err}"
    );

    // 4. Diamond include deduplicates cleanly
    std::fs::write(
        tmp.join("common/leaf.wgsl"),
        "fn leaf_fn(x: f32) -> f32 { return x; }\n",
    )
    .unwrap();
    std::fs::write(
        tmp.join("common/left.wgsl"),
        "// #include \"common/leaf.wgsl\"\nfn left_fn(x: f32) -> f32 { return leaf_fn(x); }\n",
    )
    .unwrap();
    std::fs::write(
        tmp.join("common/right.wgsl"),
        "// #include \"common/leaf.wgsl\"\nfn right_fn(x: f32) -> f32 { return leaf_fn(x); }\n",
    )
    .unwrap();
    std::fs::write(
        tmp.join("diamond.wgsl"),
        "// #include \"common/left.wgsl\"\n// #include \"common/right.wgsl\"\n",
    )
    .unwrap();
    let composed = wgsl_preprocessor::preprocess_shader("diamond.wgsl", &[tmp.as_path()])
        .expect("diamond include should succeed");
    assert_eq!(composed.matches("fn leaf_fn").count(), 1);
}

#[test]
fn reactions_shader_clamps_rxn_count_to_storage_buffer_length() {
    let source = std::fs::read_to_string(shader_dir().join("reactions.wgsl")).unwrap();
    assert!(
        source.contains("min(uniforms.flags.w, arrayLength(&reactions))"),
        "reactions.wgsl must clamp rxn_count against arrayLength(&reactions)"
    );
}
