use std::collections::HashSet;
use std::mem::{offset_of, size_of};

use crate::common::parse_and_validate;
use hive_core::gpu_types::{
    AuxParticleGpu, PairInteractionGpu, ParticleGpu, ReactionRuleGpu, SimUniformsGpu, SpeciesGpu,
    SwTripletGpu,
};
use hive_gpu::glass::{GlassGlobalsGpu, GlassShapeGpu};
use hive_gpu::prefix_sum::ScanParams;
use hive_gpu::readback::{PickParamsGpu, PickedParticleGpu};
use hive_gpu::types::{
    BackgroundUniformsGpu, BondInstanceGpu, CameraUniformsGpu, DrawIndirectArgsGpu, LineVertexGpu,
    SwBondGpu, ThermoStateGpu, TrailMetaGpu, TrailUniformsGpu, VisualUniformsGpu,
};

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
        ExpectedStructLayout {
            wgsl_name: "Globals",
            rust_size: size_of::<GlassGlobalsGpu>(),
            fields: &[
                ("screen", offset_of!(GlassGlobalsGpu, screen)),
                ("scene", offset_of!(GlassGlobalsGpu, scene)),
                ("params", offset_of!(GlassGlobalsGpu, params)),
                ("surface", offset_of!(GlassGlobalsGpu, surface)),
            ],
        },
        ExpectedStructLayout {
            wgsl_name: "ScanParams",
            rust_size: size_of::<ScanParams>(),
            fields: &[
                ("count", offset_of!(ScanParams, count)),
                ("_pad0", offset_of!(ScanParams, _pad0)),
                ("_pad1", offset_of!(ScanParams, _pad1)),
                ("_pad2", offset_of!(ScanParams, _pad2)),
            ],
        },
        ExpectedStructLayout {
            wgsl_name: "PickParamsGpu",
            rust_size: size_of::<PickParamsGpu>(),
            fields: &[
                ("target_orig_id", offset_of!(PickParamsGpu, target_orig_id)),
                ("particle_count", offset_of!(PickParamsGpu, particle_count)),
                ("_pad0", offset_of!(PickParamsGpu, _pad0)),
                ("_pad1", offset_of!(PickParamsGpu, _pad1)),
            ],
        },
        ExpectedStructLayout {
            wgsl_name: "PickedParticleGpu",
            rust_size: size_of::<PickedParticleGpu>(),
            fields: &[
                ("particle", offset_of!(PickedParticleGpu, particle)),
                ("aux", offset_of!(PickedParticleGpu, aux)),
                ("status", offset_of!(PickedParticleGpu, meta)),
            ],
        },
        ExpectedStructLayout {
            wgsl_name: "VsIn",
            rust_size: size_of::<LineVertexGpu>(),
            fields: &[
                ("pos", offset_of!(LineVertexGpu, pos)),
                ("color", offset_of!(LineVertexGpu, color)),
            ],
        },
    ]
}

#[test]
fn shared_gpu_structs_match_rust_abi_layout() {
    let expected = expected_gpu_layouts();
    assert_eq!(
        expected.len(),
        22,
        "expected_gpu_layouts() must cover all 22 shared GPU structs"
    );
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
