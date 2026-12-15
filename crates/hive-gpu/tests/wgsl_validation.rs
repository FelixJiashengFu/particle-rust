//! Parses and validates every composed WGSL shader with naga, the shader compiler inside wgpu,
//! and verifies that every shared WGSL struct layout (`span` and member `offset`) matches the
//! corresponding Rust `#[repr(C)]` `Pod` struct. Runs on CPU only, so CI catches broken shaders
//! and ABI drift without a GPU adapter.

#![allow(clippy::too_many_lines)]

use std::collections::{HashMap, HashSet};
use std::mem::{offset_of, size_of};
use std::path::{Path, PathBuf};

use hive_core::gpu_types::{
    AuxParticleGpu, PairInteractionGpu, ParticleGpu, ReactionRuleGpu, SimUniformsGpu, SpeciesGpu,
    SwTripletGpu, INDIV_ELECTRIC, INDIV_GRAVITY, INDIV_HARMONIC_TRAP, INDIV_MAGNETIC, INDIV_VORTEX,
    PAIR_BUCKINGHAM, PAIR_GAUSSIAN, PAIR_HARMONIC, PAIR_LENNARD_JONES, PAIR_MIE, PAIR_MORSE,
    PAIR_STILLINGER_WEBER, PAIR_TERSOFF_SIMPLE, PAIR_WCA, PAIR_YUKAWA,
};
use hive_gpu::compute::{
    BindingKind, BindingSpec, ComputeStageDescriptor, ALL_COMPUTE_STAGE_DESCRIPTORS, FORCES_STAGE,
    MAX_STORAGE_BUFFERS_PER_BIND_GROUP, PICK_STAGE,
};
use hive_gpu::glass::{GlassShapeGpu, MAX_GLASS_SHAPES};
use hive_gpu::types::{
    BackgroundUniformsGpu, BondInstanceGpu, CameraUniformsGpu, DrawIndirectArgsGpu, SwBondGpu,
    ThermoStateGpu, TrailMetaGpu, TrailUniformsGpu, VisualUniformsGpu,
};

#[allow(dead_code)]
#[path = "../wgsl_preprocessor.rs"]
mod wgsl_preprocessor;

fn shader_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders")
}

fn parse_and_validate_with_info(
    name: &str,
    source: &str,
) -> Result<(naga::Module, naga::valid::ModuleInfo), String> {
    let module = naga::front::wgsl::parse_str(source)
        .map_err(|e| e.emit_to_string_with_path(source, name))?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    );
    let info = validator
        .validate(&module)
        .map_err(|e| e.emit_to_string_with_path(source, name))?;
    Ok((module, info))
}

fn parse_and_validate(name: &str, source: &str) -> Result<naga::Module, String> {
    parse_and_validate_with_info(name, source).map(|(module, _)| module)
}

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
        21,
        "expected 21 shaders on disk (including trail_update.wgsl and trails.wgsl), found {}",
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

struct ExpectedStructLayout {
    wgsl_name: &'static str,
    rust_size: usize,
    fields: &'static [(&'static str, usize)],
}

fn expected_gpu_layouts() -> Vec<ExpectedStructLayout> {
    vec![
        ExpectedStructLayout {
            wgsl_name: "SimUniformsGpu",
            rust_size: size_of::<SimUniformsGpu>(),
            fields: &[
                ("grid_cells", offset_of!(SimUniformsGpu, grid_cells)),
                ("counts", offset_of!(SimUniformsGpu, counts)),
                ("modes", offset_of!(SimUniformsGpu, modes)),
                ("flags", offset_of!(SimUniformsGpu, flags)),
                ("box_size", offset_of!(SimUniformsGpu, box_size)),
                ("step_params", offset_of!(SimUniformsGpu, step_params)),
                ("thermo_params", offset_of!(SimUniformsGpu, thermo_params)),
                ("wall_cutoff", offset_of!(SimUniformsGpu, wall_cutoff)),
                ("brush_pos", offset_of!(SimUniformsGpu, brush_pos)),
                ("brush_dir", offset_of!(SimUniformsGpu, brush_dir)),
            ],
        },
        ExpectedStructLayout {
            wgsl_name: "ParticleGpu",
            rust_size: size_of::<ParticleGpu>(),
            fields: &[
                ("pos_radius", offset_of!(ParticleGpu, pos_radius)),
                ("vel_inv_mass", offset_of!(ParticleGpu, vel_inv_mass)),
                ("force_pot", offset_of!(ParticleGpu, force_pot)),
                ("p_meta", offset_of!(ParticleGpu, meta)),
            ],
        },
        ExpectedStructLayout {
            wgsl_name: "AuxParticleGpu",
            rust_size: size_of::<AuxParticleGpu>(),
            fields: &[(
                "unwrapped_local",
                offset_of!(AuxParticleGpu, unwrapped_local),
            )],
        },
        ExpectedStructLayout {
            wgsl_name: "SpeciesGpu",
            rust_size: size_of::<SpeciesGpu>(),
            fields: &[
                ("color", offset_of!(SpeciesGpu, color)),
                ("phys", offset_of!(SpeciesGpu, phys)),
                ("convert_meta", offset_of!(SpeciesGpu, convert_meta)),
                ("convert_params", offset_of!(SpeciesGpu, convert_params)),
                ("gravity_vec", offset_of!(SpeciesGpu, gravity_vec)),
                ("electric_vec", offset_of!(SpeciesGpu, electric_vec)),
                ("magnetic_vec", offset_of!(SpeciesGpu, magnetic_vec)),
                ("vortex_params", offset_of!(SpeciesGpu, vortex_params)),
                ("trap_params", offset_of!(SpeciesGpu, trap_params)),
            ],
        },
        ExpectedStructLayout {
            wgsl_name: "PairInteractionGpu",
            rust_size: size_of::<PairInteractionGpu>(),
            fields: &[
                ("p_meta", offset_of!(PairInteractionGpu, meta)),
                ("lj_wca", offset_of!(PairInteractionGpu, lj_wca)),
                ("morse", offset_of!(PairInteractionGpu, morse)),
                ("tersoff_a", offset_of!(PairInteractionGpu, tersoff_a)),
                ("tersoff_b", offset_of!(PairInteractionGpu, tersoff_b)),
                ("yukawa_harm", offset_of!(PairInteractionGpu, yukawa_harm)),
                ("harm_gauss", offset_of!(PairInteractionGpu, harm_gauss)),
                ("mie_gauss", offset_of!(PairInteractionGpu, mie_gauss)),
                ("buckingham", offset_of!(PairInteractionGpu, buckingham)),
                ("gaussian", offset_of!(PairInteractionGpu, gaussian)),
                ("sw_two", offset_of!(PairInteractionGpu, sw_two)),
                ("sw_three", offset_of!(PairInteractionGpu, sw_three)),
                ("sw_angle", offset_of!(PairInteractionGpu, sw_angle)),
                ("bond_params", offset_of!(PairInteractionGpu, bond_params)),
                ("bond_color", offset_of!(PairInteractionGpu, bond_color)),
            ],
        },
        ExpectedStructLayout {
            wgsl_name: "SwTripletGpu",
            rust_size: size_of::<SwTripletGpu>(),
            fields: &[("params", offset_of!(SwTripletGpu, params))],
        },
        ExpectedStructLayout {
            wgsl_name: "ThermoStateGpu",
            rust_size: size_of::<ThermoStateGpu>(),
            fields: &[
                ("state", offset_of!(ThermoStateGpu, state)),
                ("bounds", offset_of!(ThermoStateGpu, bounds)),
            ],
        },
        ExpectedStructLayout {
            wgsl_name: "CameraUniformsGpu",
            rust_size: size_of::<CameraUniformsGpu>(),
            fields: &[
                ("view", offset_of!(CameraUniformsGpu, view)),
                ("proj", offset_of!(CameraUniformsGpu, proj)),
                ("view_proj", offset_of!(CameraUniformsGpu, view_proj)),
                ("inv_proj", offset_of!(CameraUniformsGpu, inv_proj)),
                ("cam_pos", offset_of!(CameraUniformsGpu, cam_pos)),
                ("cam_right", offset_of!(CameraUniformsGpu, cam_right)),
                ("cam_up", offset_of!(CameraUniformsGpu, cam_up)),
                ("cam_forward", offset_of!(CameraUniformsGpu, cam_forward)),
                ("viewport", offset_of!(CameraUniformsGpu, viewport)),
            ],
        },
        ExpectedStructLayout {
            wgsl_name: "VisualUniformsGpu",
            rust_size: size_of::<VisualUniformsGpu>(),
            fields: &[
                ("modes", offset_of!(VisualUniformsGpu, modes)),
                ("select_meta", offset_of!(VisualUniformsGpu, select_meta)),
                ("range_params", offset_of!(VisualUniformsGpu, range_params)),
                ("lighting", offset_of!(VisualUniformsGpu, lighting)),
                ("bg_color", offset_of!(VisualUniformsGpu, bg_color)),
                ("filter_meta", offset_of!(VisualUniformsGpu, filter_meta)),
                (
                    "filter_bounds",
                    offset_of!(VisualUniformsGpu, filter_bounds),
                ),
                ("slab_min", offset_of!(VisualUniformsGpu, slab_min)),
                ("slab_max", offset_of!(VisualUniformsGpu, slab_max)),
            ],
        },
        ExpectedStructLayout {
            wgsl_name: "BondInstanceGpu",
            rust_size: size_of::<BondInstanceGpu>(),
            fields: &[
                ("pos_a_rad", offset_of!(BondInstanceGpu, pos_a_rad)),
                ("pos_b_style", offset_of!(BondInstanceGpu, pos_b_style)),
                ("color", offset_of!(BondInstanceGpu, color)),
            ],
        },
        ExpectedStructLayout {
            wgsl_name: "ReactionRuleGpu",
            rust_size: size_of::<ReactionRuleGpu>(),
            fields: &[
                ("types", offset_of!(ReactionRuleGpu, types)),
                ("params", offset_of!(ReactionRuleGpu, params)),
            ],
        },
        ExpectedStructLayout {
            wgsl_name: "BackgroundUniforms",
            rust_size: size_of::<BackgroundUniformsGpu>(),
            fields: &[
                ("top", offset_of!(BackgroundUniformsGpu, top)),
                ("mid", offset_of!(BackgroundUniformsGpu, mid)),
                ("bottom", offset_of!(BackgroundUniformsGpu, bottom)),
                ("glow", offset_of!(BackgroundUniformsGpu, glow)),
                ("params", offset_of!(BackgroundUniformsGpu, params)),
                ("pattern", offset_of!(BackgroundUniformsGpu, pattern)),
                (
                    "pattern_color",
                    offset_of!(BackgroundUniformsGpu, pattern_color),
                ),
            ],
        },
        ExpectedStructLayout {
            wgsl_name: "Shape",
            rust_size: size_of::<GlassShapeGpu>(),
            fields: &[
                ("rect", offset_of!(GlassShapeGpu, rect)),
                ("form", offset_of!(GlassShapeGpu, form)),
                ("optics", offset_of!(GlassShapeGpu, optics)),
                ("tint", offset_of!(GlassShapeGpu, tint)),
                ("look", offset_of!(GlassShapeGpu, look)),
                ("look2", offset_of!(GlassShapeGpu, look2)),
                ("shadow", offset_of!(GlassShapeGpu, shadow)),
                ("line", offset_of!(GlassShapeGpu, line)),
                ("press", offset_of!(GlassShapeGpu, press)),
                ("extra", offset_of!(GlassShapeGpu, extra)),
                ("misc", offset_of!(GlassShapeGpu, misc)),
            ],
        },
        ExpectedStructLayout {
            wgsl_name: "SwBondGpu",
            rust_size: size_of::<SwBondGpu>(),
            fields: &[
                ("u_hat_inv_r", offset_of!(SwBondGpu, u_hat_inv_r)),
                ("exp_term", offset_of!(SwBondGpu, exp_term)),
                ("alpha", offset_of!(SwBondGpu, alpha)),
                ("neighbor_idx", offset_of!(SwBondGpu, neighbor_idx)),
                ("type_j", offset_of!(SwBondGpu, type_j)),
            ],
        },
        ExpectedStructLayout {
            wgsl_name: "DrawIndirectArgsAtomic",
            rust_size: size_of::<DrawIndirectArgsGpu>(),
            fields: &[
                (
                    "vertex_count",
                    offset_of!(DrawIndirectArgsGpu, vertex_count),
                ),
                (
                    "instance_count",
                    offset_of!(DrawIndirectArgsGpu, instance_count),
                ),
                (
                    "first_vertex",
                    offset_of!(DrawIndirectArgsGpu, first_vertex),
                ),
                (
                    "first_instance",
                    offset_of!(DrawIndirectArgsGpu, first_instance),
                ),
            ],
        },
        ExpectedStructLayout {
            wgsl_name: "TrailMetaGpu",
            rust_size: size_of::<TrailMetaGpu>(),
            fields: &[
                ("head", offset_of!(TrailMetaGpu, head)),
                ("count", offset_of!(TrailMetaGpu, count)),
                ("_pad0", offset_of!(TrailMetaGpu, _pad0)),
                ("_pad1", offset_of!(TrailMetaGpu, _pad1)),
            ],
        },
        ExpectedStructLayout {
            wgsl_name: "TrailUniformsGpu",
            rust_size: size_of::<TrailUniformsGpu>(),
            fields: &[
                ("counts", offset_of!(TrailUniformsGpu, counts)),
                ("params", offset_of!(TrailUniformsGpu, params)),
            ],
        },
    ]
}

#[test]
fn shared_gpu_structs_match_rust_abi_layout() {
    let expected = expected_gpu_layouts();
    let mut verified_structs: HashSet<&str> = HashSet::new();

    for (shader_name, source) in hive_gpu::shaders::ALL {
        let module = parse_and_validate(shader_name, source)
            .unwrap_or_else(|e| panic!("failed to validate {shader_name}:\n{e}"));

        for (_, ty) in module.types.iter() {
            let Some(ty_name) = ty.name.as_deref() else {
                continue;
            };
            let Some(spec) = expected.iter().find(|s| s.wgsl_name == ty_name) else {
                continue;
            };
            let naga::TypeInner::Struct { members, span } = &ty.inner else {
                panic!("{shader_name}: expected `{ty_name}` to be a WGSL struct");
            };

            assert_eq!(
                *span as usize, spec.rust_size,
                "{shader_name}: WGSL struct `{ty_name}` span ({span}) != Rust size_of ({})",
                spec.rust_size
            );
            assert_eq!(
                members.len(),
                spec.fields.len(),
                "{shader_name}: WGSL struct `{ty_name}` member count ({}) != Rust field count ({})",
                members.len(),
                spec.fields.len()
            );

            for (member, (expected_field, expected_offset)) in
                members.iter().zip(spec.fields.iter())
            {
                assert_eq!(
                    member.name.as_deref(),
                    Some(*expected_field),
                    "{shader_name}: WGSL struct `{ty_name}` field name mismatch"
                );
                assert_eq!(
                    member.offset as usize, *expected_offset,
                    "{shader_name}: WGSL struct `{ty_name}.{expected_field}` offset ({}) != Rust offset_of ({expected_offset})",
                    member.offset
                );
            }

            verified_structs.insert(spec.wgsl_name);
        }
    }

    for spec in &expected {
        assert!(
            verified_structs.contains(spec.wgsl_name),
            "expected WGSL struct `{}` was not found in any composed shader",
            spec.wgsl_name
        );
    }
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
    let tmp = std::env::temp_dir().join(format!("hive_gpu_wgsl_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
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

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn reactions_shader_clamps_rxn_count_to_storage_buffer_length() {
    let source = std::fs::read_to_string(shader_dir().join("reactions.wgsl")).unwrap();
    assert!(
        source.contains("min(uniforms.flags.w, arrayLength(&reactions))"),
        "reactions.wgsl must clamp rxn_count against arrayLength(&reactions)"
    );
}

#[test]
fn visual_uniforms_gpu_layout_matches_all_wgsl_shaders() {
    use hive_gpu::VisualUniformsGpu;

    let rust_size = std::mem::size_of::<VisualUniformsGpu>();
    assert_eq!(
        rust_size, 144,
        "VisualUniformsGpu must be 9 * 16 = 144 bytes"
    );
    assert_eq!(
        rust_size % 16,
        0,
        "VisualUniformsGpu must be 16-byte aligned"
    );

    let expected_members: [(&str, u32); 9] = [
        (
            "modes",
            std::mem::offset_of!(VisualUniformsGpu, modes) as u32,
        ),
        (
            "select_meta",
            std::mem::offset_of!(VisualUniformsGpu, select_meta) as u32,
        ),
        (
            "range_params",
            std::mem::offset_of!(VisualUniformsGpu, range_params) as u32,
        ),
        (
            "lighting",
            std::mem::offset_of!(VisualUniformsGpu, lighting) as u32,
        ),
        (
            "bg_color",
            std::mem::offset_of!(VisualUniformsGpu, bg_color) as u32,
        ),
        (
            "filter_meta",
            std::mem::offset_of!(VisualUniformsGpu, filter_meta) as u32,
        ),
        (
            "filter_bounds",
            std::mem::offset_of!(VisualUniformsGpu, filter_bounds) as u32,
        ),
        (
            "slab_min",
            std::mem::offset_of!(VisualUniformsGpu, slab_min) as u32,
        ),
        (
            "slab_max",
            std::mem::offset_of!(VisualUniformsGpu, slab_max) as u32,
        ),
    ];

    for shader_name in [
        "impostor_sphere.wgsl",
        "color_and_bonds.wgsl",
        "extract_bonds.wgsl",
        "bonds.wgsl",
    ] {
        let source = hive_gpu::shaders::ALL
            .iter()
            .find(|(name, _)| name == &shader_name)
            .map(|(_, src)| *src)
            .unwrap_or_else(|| panic!("{shader_name} missing from composed shaders"));
        let module = parse_and_validate(shader_name, source)
            .unwrap_or_else(|e| panic!("failed to validate {shader_name}:\n{e}"));
        let (_, ty) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("VisualUniformsGpu"))
            .unwrap_or_else(|| panic!("{shader_name} missing VisualUniformsGpu"));
        match &ty.inner {
            naga::TypeInner::Struct { members, span } => {
                assert_eq!(
                    *span as usize, rust_size,
                    "{shader_name}: WGSL span ({span}) != Rust size ({rust_size})"
                );
                assert_eq!(
                    members.len(),
                    expected_members.len(),
                    "{shader_name}: member count mismatch"
                );
                for (m, (name, offset)) in members.iter().zip(expected_members.iter()) {
                    assert_eq!(
                        m.name.as_deref(),
                        Some(*name),
                        "{shader_name}: member name mismatch"
                    );
                    assert_eq!(
                        m.offset, *offset,
                        "{shader_name}: member {name} offset mismatch"
                    );
                }
            }
            other => panic!("{shader_name}: expected struct, got {other:?}"),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum WgslBindingKind {
    Uniform,
    Storage { read_only: bool },
}

fn classify_global_binding(gv: &naga::GlobalVariable) -> Result<(u32, WgslBindingKind), String> {
    let binding = gv
        .binding
        .as_ref()
        .ok_or_else(|| format!("global `{:?}` has no @group/@binding", gv.name))?;
    if binding.group != 0 {
        return Err(format!(
            "global `{:?}` uses @group({}), expected @group(0)",
            gv.name, binding.group
        ));
    }
    let kind = match gv.space {
        naga::AddressSpace::Uniform => WgslBindingKind::Uniform,
        naga::AddressSpace::Storage { access } => WgslBindingKind::Storage {
            read_only: !access.contains(naga::StorageAccess::STORE),
        },
        other => {
            return Err(format!(
                "global `{:?}` at @binding({}) has unsupported address space {other:?}",
                gv.name, binding.binding
            ));
        }
    };
    Ok((binding.binding, kind))
}

fn validate_compute_stage_descriptor(
    desc: &ComputeStageDescriptor,
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
) -> Result<(), String> {
    let storage_count = desc.storage_buffer_count();
    if storage_count > MAX_STORAGE_BUFFERS_PER_BIND_GROUP {
        return Err(format!(
            "stage `{}` declares {storage_count} storage buffers, exceeding WebGPU limit of {MAX_STORAGE_BUFFERS_PER_BIND_GROUP}",
            desc.name
        ));
    }

    let mut wgsl_bindings: HashMap<u32, (naga::Handle<naga::GlobalVariable>, WgslBindingKind)> =
        HashMap::new();
    for (handle, gv) in module.global_variables.iter() {
        if gv.binding.is_none() {
            continue;
        }
        let (slot, kind) = classify_global_binding(gv)?;
        wgsl_bindings.insert(slot, (handle, kind));
    }

    let mut seen_slots: HashSet<u32> = HashSet::new();
    for spec in desc.bindings {
        if !seen_slots.insert(spec.binding) {
            return Err(format!(
                "stage `{}` declares duplicate binding index {}",
                desc.name, spec.binding
            ));
        }
        let Some(&(_, wgsl_kind)) = wgsl_bindings.get(&spec.binding) else {
            return Err(format!(
                "stage `{}` (`{}`) declares binding {} (`{}`), which is missing in WGSL",
                desc.name, desc.shader_name, spec.binding, spec.name
            ));
        };
        let expected_kind = match spec.kind {
            BindingKind::Uniform { .. } => WgslBindingKind::Uniform,
            BindingKind::Storage { read_only } => WgslBindingKind::Storage { read_only },
        };
        if wgsl_kind != expected_kind {
            return Err(format!(
                "stage `{}` (`{}`) binding {} (`{}`): descriptor expects {expected_kind:?}, WGSL declares {wgsl_kind:?}",
                desc.name, desc.shader_name, spec.binding, spec.name
            ));
        }
    }

    if desc.entry_points.is_empty() {
        return Err(format!(
            "stage `{}` must declare at least one compute entry point",
            desc.name
        ));
    }

    for &ep_name in desc.entry_points {
        let Some((ep_idx, ep)) = module
            .entry_points
            .iter()
            .enumerate()
            .find(|(_, ep)| ep.name == ep_name)
        else {
            return Err(format!(
                "stage `{}` (`{}`) references missing entry point `{ep_name}`",
                desc.name, desc.shader_name
            ));
        };
        if ep.stage != naga::ShaderStage::Compute {
            return Err(format!(
                "stage `{}` (`{}`) entry point `{ep_name}` has stage {:?}, expected Compute",
                desc.name, desc.shader_name, ep.stage
            ));
        }
        let ep_info = info.get_entry_point(ep_idx);
        for (&slot, &(handle, _)) in &wgsl_bindings {
            if !ep_info[handle].is_empty() && !seen_slots.contains(&slot) {
                return Err(format!(
                    "stage `{}` (`{}`) entry point `{ep_name}` uses @binding({slot}), which is missing from descriptor",
                    desc.name, desc.shader_name
                ));
            }
        }
    }

    Ok(())
}

#[test]
fn compute_stage_descriptors_match_wgsl_bindings_and_entry_points() {
    let shader_map: HashMap<&str, &str> = hive_gpu::shaders::ALL.iter().copied().collect();
    let mut parsed_modules: HashMap<&str, (naga::Module, naga::valid::ModuleInfo)> = HashMap::new();
    for (&name, &source) in &shader_map {
        let parsed = parse_and_validate_with_info(name, source)
            .unwrap_or_else(|e| panic!("failed to validate {name}:\n{e}"));
        parsed_modules.insert(name, parsed);
    }

    let mut covered_entry_points: HashMap<&str, HashSet<&str>> = HashMap::new();
    let mut covered_bindings: HashMap<&str, HashSet<u32>> = HashMap::new();

    for &desc in ALL_COMPUTE_STAGE_DESCRIPTORS {
        let (module, info) = parsed_modules.get(desc.shader_name).unwrap_or_else(|| {
            panic!(
                "stage `{}` references unknown shader `{}`",
                desc.name, desc.shader_name
            )
        });
        validate_compute_stage_descriptor(desc, module, info)
            .unwrap_or_else(|e| panic!("descriptor validation failed: {e}"));

        // Verify layout_entries preserves exact binding indices from the descriptor.
        let entries = desc.layout_entries();
        assert_eq!(entries.len(), desc.bindings.len());
        for (entry, spec) in entries.iter().zip(desc.bindings.iter()) {
            assert_eq!(entry.binding, spec.binding);
        }

        let ep_set = covered_entry_points.entry(desc.shader_name).or_default();
        for &ep in desc.entry_points {
            assert!(
                ep_set.insert(ep),
                "compute entry point `{ep}` in `{}` is claimed by multiple descriptors",
                desc.shader_name
            );
        }
        let bind_set = covered_bindings.entry(desc.shader_name).or_default();
        for spec in desc.bindings {
            bind_set.insert(spec.binding);
        }
    }

    // Every compute shader on disk must have 100% of its compute entry points and @group(0)
    // global variables covered by `ALL_COMPUTE_STAGE_DESCRIPTORS`.
    for (&shader_name, (module, _)) in &parsed_modules {
        let compute_eps: HashSet<&str> = module
            .entry_points
            .iter()
            .filter(|ep| ep.stage == naga::ShaderStage::Compute)
            .map(|ep| ep.name.as_str())
            .collect();
        if compute_eps.is_empty() {
            continue;
        }
        let actual_eps = covered_entry_points.get(shader_name).unwrap_or_else(|| {
            panic!("compute shader `{shader_name}` has no ComputeStageDescriptor")
        });
        assert_eq!(
            actual_eps, &compute_eps,
            "compute entry points mismatch for `{shader_name}`"
        );

        let wgsl_slots: HashSet<u32> = module
            .global_variables
            .iter()
            .filter_map(|(_, gv)| gv.binding.as_ref().map(|b| b.binding))
            .collect();
        let actual_slots = covered_bindings
            .get(shader_name)
            .unwrap_or_else(|| panic!("compute shader `{shader_name}` has no binding coverage"));
        assert_eq!(
            actual_slots, &wgsl_slots,
            "compute bindings mismatch for `{shader_name}`"
        );
    }
}

#[test]
fn compute_stage_descriptor_validation_rejects_mismatches() {
    let (pick_mod, pick_info) =
        parse_and_validate_with_info("pick_particle.wgsl", hive_gpu::shaders::PICK_PARTICLE)
            .expect("pick_particle.wgsl validates");
    let (forces_mod, forces_info) =
        parse_and_validate_with_info("forces_and_step.wgsl", hive_gpu::shaders::FORCES_AND_STEP)
            .expect("forces_and_step.wgsl validates");

    // 1. Mutated binding index must fail.
    const BAD_INDEX_BINDINGS: &[BindingSpec] = &[
        PICK_STAGE.bindings[0],
        BindingSpec::storage(99, "particles", true),
        PICK_STAGE.bindings[2],
        PICK_STAGE.bindings[3],
    ];
    let bad_index = ComputeStageDescriptor {
        bindings: BAD_INDEX_BINDINGS,
        ..PICK_STAGE
    };
    let err = validate_compute_stage_descriptor(&bad_index, &pick_mod, &pick_info)
        .expect_err("mutated binding index must fail validation");
    assert!(err.contains("99"), "unexpected error: {err}");

    // 2. Mutated storage read_only flag must fail.
    const BAD_RO_BINDINGS: &[BindingSpec] = &[
        PICK_STAGE.bindings[0],
        BindingSpec::storage(1, "particles", false),
        PICK_STAGE.bindings[2],
        PICK_STAGE.bindings[3],
    ];
    let bad_ro = ComputeStageDescriptor {
        bindings: BAD_RO_BINDINGS,
        ..PICK_STAGE
    };
    let err = validate_compute_stage_descriptor(&bad_ro, &pick_mod, &pick_info)
        .expect_err("mutated storage read_only flag must fail validation");
    assert!(err.contains("read_only"), "unexpected error: {err}");

    // 3. Mutated uniform vs storage kind must fail.
    const BAD_KIND_BINDINGS: &[BindingSpec] = &[
        BindingSpec::storage(0, "params", true),
        PICK_STAGE.bindings[1],
        PICK_STAGE.bindings[2],
        PICK_STAGE.bindings[3],
    ];
    let bad_kind = ComputeStageDescriptor {
        bindings: BAD_KIND_BINDINGS,
        ..PICK_STAGE
    };
    let err = validate_compute_stage_descriptor(&bad_kind, &pick_mod, &pick_info)
        .expect_err("mutated uniform vs storage kind must fail validation");
    assert!(err.contains("Uniform"), "unexpected error: {err}");

    // 4. Exceeding 8 storage buffers per bind group must fail.
    const TOO_MANY_STORAGE: &[BindingSpec] = &[
        FORCES_STAGE.bindings[0],
        FORCES_STAGE.bindings[1],
        FORCES_STAGE.bindings[2],
        FORCES_STAGE.bindings[3],
        FORCES_STAGE.bindings[4],
        FORCES_STAGE.bindings[5],
        FORCES_STAGE.bindings[6],
        FORCES_STAGE.bindings[7],
        FORCES_STAGE.bindings[8],
        BindingSpec::storage(9, "extra_storage", true),
    ];
    let over_limit = ComputeStageDescriptor {
        bindings: TOO_MANY_STORAGE,
        ..FORCES_STAGE
    };
    let err = validate_compute_stage_descriptor(&over_limit, &forces_mod, &forces_info)
        .expect_err("9 storage buffers must exceed WebGPU limit of 8");
    assert!(
        err.contains("9 storage buffers") && err.contains("8"),
        "unexpected error: {err}"
    );

    // 5. Missing entry point name must fail.
    let bad_ep = ComputeStageDescriptor {
        entry_points: &["reset_picked", "nonexistent_entry"],
        ..PICK_STAGE
    };
    let err = validate_compute_stage_descriptor(&bad_ep, &pick_mod, &pick_info)
        .expect_err("unknown entry point must fail validation");
    assert!(err.contains("nonexistent_entry"), "unexpected error: {err}");
}

#[test]
fn top_level_shaders_do_not_duplicate_shared_helpers() {
    let forbidden_top_level_defs = [
        "fn species_visible(",
        "fn in_slab(",
        "fn cluster_visible(",
        "fn matches_plot_brush(",
        "fn is_finite_f32(",
        "fn is_finite_vec3(",
        "fn clamp_vec3_finite(",
        "fn sanitize_f32(",
        "fn sanitize_vec4(",
        "fn wrap_coord(",
        "fn wrap_periodic(",
        "fn min_image(",
        "fn tersoff_fc(",
        "fn tersoff_cutoff(",
    ];

    let mut paths: Vec<PathBuf> = std::fs::read_dir(shader_dir())
        .expect("shader dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "wgsl"))
        .collect();
    paths.sort();

    for path in &paths {
        let file_name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let source = std::fs::read_to_string(path).expect("read top-level shader");
        for needle in forbidden_top_level_defs {
            assert!(
                !source.contains(needle),
                "{file_name} must not define `{needle}` locally (share via src/shaders/common/)"
            );
        }
    }

    // Confirm canonical shared definitions exist in src/shaders/common/.
    let common_dir = shader_dir().join("common");
    let visibility = std::fs::read_to_string(common_dir.join("visibility.wgsl"))
        .expect("read common/visibility.wgsl");
    for needle in [
        "fn species_visible(",
        "fn in_slab(",
        "fn cluster_visible(",
        "fn matches_plot_brush(",
    ] {
        assert!(
            visibility.contains(needle),
            "common/visibility.wgsl must define `{needle}`"
        );
    }

    let numeric =
        std::fs::read_to_string(common_dir.join("numeric.wgsl")).expect("read common/numeric.wgsl");
    for needle in [
        "fn is_finite_f32(",
        "fn is_finite_vec3(",
        "fn sanitize_f32(",
        "fn sanitize_vec4(",
        "fn clamp_vec3_finite(",
    ] {
        assert!(
            numeric.contains(needle),
            "common/numeric.wgsl must define `{needle}`"
        );
    }

    let grid = std::fs::read_to_string(common_dir.join("grid_neighbors.wgsl"))
        .expect("read common/grid_neighbors.wgsl");
    assert!(grid.contains("fn grid_wrap_coord("));
    assert!(grid.contains("fn min_image_delta("));

    let tersoff =
        std::fs::read_to_string(common_dir.join("tersoff.wgsl")).expect("read common/tersoff.wgsl");
    assert!(tersoff.contains("fn tersoff_cutoff("));
    assert!(tersoff.contains("fn tersoff_fc("));
}
