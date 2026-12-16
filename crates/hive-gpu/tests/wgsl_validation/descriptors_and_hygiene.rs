use std::collections::{HashMap, HashSet};
use std::mem::size_of;
use std::path::PathBuf;

use crate::common::{parse_and_validate_with_info, shader_dir};
use hive_gpu::compute::{
    BindingKind, BindingSpec, ComputeStageDescriptor, RenderBindingKind, RenderBindingSpec,
    RenderStageDescriptor, VertexAttributeSpec, VertexBufferLayoutSpec,
    ALL_COMPUTE_STAGE_DESCRIPTORS, ALL_RENDER_STAGE_DESCRIPTORS, FORCES_STAGE, GLASS_RENDER_STAGE,
    LINES_RENDER_STAGE, LINE_VERTEX_ATTRIBUTES, MAX_STORAGE_BUFFERS_PER_BIND_GROUP, PICK_STAGE,
};
use hive_gpu::types::LineVertexGpu;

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

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum WgslRenderBindingKind {
    Uniform,
    Storage { read_only: bool },
    Texture2DFloat,
    Sampler,
}

fn classify_render_global_binding(
    module: &naga::Module,
    gv: &naga::GlobalVariable,
) -> Result<(u32, WgslRenderBindingKind), String> {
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
        naga::AddressSpace::Uniform => WgslRenderBindingKind::Uniform,
        naga::AddressSpace::Storage { access } => WgslRenderBindingKind::Storage {
            read_only: !access.contains(naga::StorageAccess::STORE),
        },
        naga::AddressSpace::Handle => match &module.types[gv.ty].inner {
            naga::TypeInner::Image {
                dim: naga::ImageDimension::D2,
                arrayed: false,
                class:
                    naga::ImageClass::Sampled {
                        kind: naga::ScalarKind::Float,
                        multi: false,
                    },
            } => WgslRenderBindingKind::Texture2DFloat,
            naga::TypeInner::Sampler { comparison: false } => WgslRenderBindingKind::Sampler,
            other => {
                return Err(format!(
                    "global `{:?}` at @binding({}) has unsupported handle type {other:?}",
                    gv.name, binding.binding
                ));
            }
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

fn naga_type_to_vertex_format(ty: &naga::TypeInner) -> Option<wgpu::VertexFormat> {
    match ty {
        naga::TypeInner::Vector {
            size: naga::VectorSize::Quad,
            scalar:
                naga::Scalar {
                    kind: naga::ScalarKind::Float,
                    width: 4,
                },
        } => Some(wgpu::VertexFormat::Float32x4),
        naga::TypeInner::Vector {
            size: naga::VectorSize::Tri,
            scalar:
                naga::Scalar {
                    kind: naga::ScalarKind::Float,
                    width: 4,
                },
        } => Some(wgpu::VertexFormat::Float32x3),
        naga::TypeInner::Vector {
            size: naga::VectorSize::Bi,
            scalar:
                naga::Scalar {
                    kind: naga::ScalarKind::Float,
                    width: 4,
                },
        } => Some(wgpu::VertexFormat::Float32x2),
        naga::TypeInner::Scalar(naga::Scalar {
            kind: naga::ScalarKind::Float,
            width: 4,
        }) => Some(wgpu::VertexFormat::Float32),
        _ => None,
    }
}

fn collect_vertex_input_locations(
    module: &naga::Module,
    vs_ep: &naga::EntryPoint,
) -> Result<HashMap<u32, (Option<String>, wgpu::VertexFormat)>, String> {
    let mut locations = HashMap::new();
    for arg in &vs_ep.function.arguments {
        match &arg.binding {
            Some(naga::Binding::Location { location, .. }) => {
                let fmt =
                    naga_type_to_vertex_format(&module.types[arg.ty].inner).ok_or_else(|| {
                        format!("unsupported vertex input type at @location({location})")
                    })?;
                locations.insert(*location, (arg.name.clone(), fmt));
            }
            Some(naga::Binding::BuiltIn(_)) => {}
            None => {
                if let naga::TypeInner::Struct { members, .. } = &module.types[arg.ty].inner {
                    for member in members {
                        if let Some(naga::Binding::Location { location, .. }) = &member.binding {
                            let fmt = naga_type_to_vertex_format(&module.types[member.ty].inner)
                                .ok_or_else(|| {
                                    format!(
                                        "unsupported vertex struct member type at @location({location})"
                                    )
                                })?;
                            locations.insert(*location, (member.name.clone(), fmt));
                        }
                    }
                }
            }
        }
    }
    Ok(locations)
}

fn validate_render_stage_descriptor(
    desc: &RenderStageDescriptor,
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
) -> Result<(), String> {
    let mut wgsl_bindings: HashMap<
        u32,
        (naga::Handle<naga::GlobalVariable>, WgslRenderBindingKind),
    > = HashMap::new();
    for (handle, gv) in module.global_variables.iter() {
        if gv.binding.is_none() {
            continue;
        }
        let (slot, kind) = classify_render_global_binding(module, gv)?;
        wgsl_bindings.insert(slot, (handle, kind));
    }

    let mut spec_by_slot: HashMap<u32, &RenderBindingSpec> = HashMap::new();
    for spec in desc.bindings {
        if spec.visibility.is_empty() || spec.visibility.contains(wgpu::ShaderStages::COMPUTE) {
            return Err(format!(
                "render stage `{}` binding {} (`{}`) has invalid stage visibility {:?}",
                desc.name, spec.binding, spec.name, spec.visibility
            ));
        }
        if spec_by_slot.insert(spec.binding, spec).is_some() {
            return Err(format!(
                "render stage `{}` declares duplicate binding index {}",
                desc.name, spec.binding
            ));
        }
        let Some(&(_, wgsl_kind)) = wgsl_bindings.get(&spec.binding) else {
            return Err(format!(
                "render stage `{}` (`{}`) declares binding {} (`{}`), which is missing in WGSL",
                desc.name, desc.shader_name, spec.binding, spec.name
            ));
        };
        let expected_kind = match spec.kind {
            RenderBindingKind::Uniform { .. } => WgslRenderBindingKind::Uniform,
            RenderBindingKind::Storage { read_only } => {
                WgslRenderBindingKind::Storage { read_only }
            }
            RenderBindingKind::Texture2DFloat { .. } => WgslRenderBindingKind::Texture2DFloat,
            RenderBindingKind::SamplerFiltering => WgslRenderBindingKind::Sampler,
        };
        if wgsl_kind != expected_kind {
            return Err(format!(
                "render stage `{}` (`{}`) binding {} (`{}`): descriptor expects {expected_kind:?}, WGSL declares {wgsl_kind:?}",
                desc.name, desc.shader_name, spec.binding, spec.name
            ));
        }
    }

    let (vs_idx, vs_ep) = module
        .entry_points
        .iter()
        .enumerate()
        .find(|(_, ep)| ep.name == desc.vertex_entry && ep.stage == naga::ShaderStage::Vertex)
        .ok_or_else(|| {
            format!(
                "render stage `{}` (`{}`) missing vertex entry point `{}`",
                desc.name, desc.shader_name, desc.vertex_entry
            )
        })?;
    let (fs_idx, _) = module
        .entry_points
        .iter()
        .enumerate()
        .find(|(_, ep)| ep.name == desc.fragment_entry && ep.stage == naga::ShaderStage::Fragment)
        .ok_or_else(|| {
            format!(
                "render stage `{}` (`{}`) missing fragment entry point `{}`",
                desc.name, desc.shader_name, desc.fragment_entry
            )
        })?;

    for (ep_idx, stage_flag, stage_name) in [
        (vs_idx, wgpu::ShaderStages::VERTEX, "vertex"),
        (fs_idx, wgpu::ShaderStages::FRAGMENT, "fragment"),
    ] {
        let ep_info = info.get_entry_point(ep_idx);
        for (&slot, &(handle, _)) in &wgsl_bindings {
            if !ep_info[handle].is_empty() {
                let Some(spec) = spec_by_slot.get(&slot) else {
                    return Err(format!(
                        "render stage `{}` (`{}`) {stage_name} entry uses @binding({slot}), which is missing from descriptor",
                        desc.name, desc.shader_name
                    ));
                };
                if !spec.visibility.contains(stage_flag) {
                    return Err(format!(
                        "render stage `{}` (`{}`) binding {} (`{}`) is used in {stage_name} stage, but descriptor visibility is {:?}",
                        desc.name, desc.shader_name, slot, spec.name, spec.visibility
                    ));
                }
            }
        }
    }

    let wgsl_vertex_locs = collect_vertex_input_locations(module, vs_ep)?;
    let mut declared_locs: HashSet<u32> = HashSet::new();
    for vb in desc.vertex_buffers {
        for attr in vb.attributes {
            if !declared_locs.insert(attr.shader_location) {
                return Err(format!(
                    "render stage `{}` declares duplicate vertex attribute @location({})",
                    desc.name, attr.shader_location
                ));
            }
            let attr_end = attr.offset.saturating_add(attr.format.size());
            if attr_end > vb.array_stride {
                return Err(format!(
                    "render stage `{}` vertex attribute `{}` (@location({})) end ({attr_end}) exceeds stride ({})",
                    desc.name, attr.name, attr.shader_location, vb.array_stride
                ));
            }
            let Some((wgsl_name, wgsl_fmt)) = wgsl_vertex_locs.get(&attr.shader_location) else {
                return Err(format!(
                    "render stage `{}` (`{}`) declares vertex attribute @location({}) (`{}`), which is missing in WGSL",
                    desc.name, desc.shader_name, attr.shader_location, attr.name
                ));
            };
            if *wgsl_fmt != attr.format {
                return Err(format!(
                    "render stage `{}` (`{}`) vertex attribute @location({}) (`{}`): descriptor expects {:?}, WGSL declares {:?}",
                    desc.name, desc.shader_name, attr.shader_location, attr.name, attr.format, wgsl_fmt
                ));
            }
            if let Some(name) = wgsl_name {
                if name != attr.name {
                    return Err(format!(
                        "render stage `{}` (`{}`) vertex attribute @location({}): descriptor name `{}` != WGSL `{name}`",
                        desc.name, desc.shader_name, attr.shader_location, attr.name
                    ));
                }
            }
        }
    }
    for &loc in wgsl_vertex_locs.keys() {
        if !declared_locs.contains(&loc) {
            return Err(format!(
                "render stage `{}` (`{}`) WGSL vertex input @location({loc}) is missing from descriptor",
                desc.name, desc.shader_name
            ));
        }
    }

    Ok(())
}

#[test]
fn render_and_glass_stage_descriptors_match_wgsl_bindings_entry_points_and_vertices() {
    let shader_map: HashMap<&str, &str> = hive_gpu::shaders::ALL.iter().copied().collect();
    let mut parsed_modules: HashMap<&str, (naga::Module, naga::valid::ModuleInfo)> = HashMap::new();
    for (&name, &source) in &shader_map {
        let parsed = parse_and_validate_with_info(name, source)
            .unwrap_or_else(|e| panic!("failed to validate {name}:\n{e}"));
        parsed_modules.insert(name, parsed);
    }

    assert_eq!(
        ALL_RENDER_STAGE_DESCRIPTORS.len(),
        8,
        "expected all 8 render and glass stage descriptors"
    );
    let total_render_bindings: usize = ALL_RENDER_STAGE_DESCRIPTORS
        .iter()
        .map(|d| d.bindings.len())
        .sum();
    assert_eq!(
        total_render_bindings, 22,
        "expected all 22 render and glass bindings to be declared"
    );

    let mut covered_entry_points: HashMap<&str, HashSet<&str>> = HashMap::new();
    let mut covered_bindings: HashMap<&str, HashSet<u32>> = HashMap::new();

    for &desc in ALL_RENDER_STAGE_DESCRIPTORS {
        let (module, info) = parsed_modules.get(desc.shader_name).unwrap_or_else(|| {
            panic!(
                "render stage `{}` references unknown shader `{}`",
                desc.name, desc.shader_name
            )
        });
        validate_render_stage_descriptor(desc, module, info)
            .unwrap_or_else(|e| panic!("render descriptor validation failed: {e}"));

        let entries = desc.layout_entries();
        assert_eq!(entries.len(), desc.bindings.len());
        for (entry, spec) in entries.iter().zip(desc.bindings.iter()) {
            assert_eq!(entry.binding, spec.binding);
            assert_eq!(entry.visibility, spec.visibility);
        }

        let ep_set = covered_entry_points.entry(desc.shader_name).or_default();
        assert!(ep_set.insert(desc.vertex_entry));
        assert!(ep_set.insert(desc.fragment_entry));

        let bind_set = covered_bindings.entry(desc.shader_name).or_default();
        for spec in desc.bindings {
            bind_set.insert(spec.binding);
        }
    }

    // Every non-compute shader with entry points must have 100% of its entry points and
    // @group(0) bindings covered by `ALL_RENDER_STAGE_DESCRIPTORS`.
    let mut render_shader_count = 0usize;
    let mut compute_shader_count = 0usize;
    for (&shader_name, (module, _)) in &parsed_modules {
        let has_compute = module
            .entry_points
            .iter()
            .any(|ep| ep.stage == naga::ShaderStage::Compute);
        let render_eps: HashSet<&str> = module
            .entry_points
            .iter()
            .filter(|ep| ep.stage != naga::ShaderStage::Compute)
            .map(|ep| ep.name.as_str())
            .collect();
        if has_compute {
            compute_shader_count += 1;
            continue;
        }
        if render_eps.is_empty() {
            assert_eq!(
                shader_name, "common_physics.wgsl",
                "unexpected shader `{shader_name}` with zero entry points"
            );
            continue;
        }
        render_shader_count += 1;
        let actual_eps = covered_entry_points.get(shader_name).unwrap_or_else(|| {
            panic!("render shader `{shader_name}` has no RenderStageDescriptor")
        });
        assert_eq!(
            actual_eps, &render_eps,
            "render entry points mismatch for `{shader_name}`"
        );

        let wgsl_slots: HashSet<u32> = module
            .global_variables
            .iter()
            .filter_map(|(_, gv)| gv.binding.as_ref().map(|b| b.binding))
            .collect();
        let actual_slots = covered_bindings
            .get(shader_name)
            .unwrap_or_else(|| panic!("render shader `{shader_name}` has no binding coverage"));
        assert_eq!(
            actual_slots, &wgsl_slots,
            "render bindings mismatch for `{shader_name}`"
        );
    }
    assert_eq!(compute_shader_count, 12, "expected 12 compute shaders");
    assert_eq!(
        render_shader_count, 8,
        "expected 8 render and glass shaders"
    );
}

#[test]
fn render_stage_descriptor_validation_rejects_mismatches() {
    let (glass_mod, glass_info) =
        parse_and_validate_with_info("glass.wgsl", hive_gpu::shaders::GLASS)
            .expect("glass.wgsl validates");
    let (lines_mod, lines_info) =
        parse_and_validate_with_info("lines.wgsl", hive_gpu::shaders::LINES)
            .expect("lines.wgsl validates");

    // 1. Mutated binding index must fail.
    const BAD_INDEX: &[RenderBindingSpec] = &[
        GLASS_RENDER_STAGE.bindings[0],
        GLASS_RENDER_STAGE.bindings[1],
        RenderBindingSpec::texture_2d_float(9, "backdrop_tex", wgpu::ShaderStages::FRAGMENT, true),
        GLASS_RENDER_STAGE.bindings[3],
    ];
    let bad_index = RenderStageDescriptor {
        bindings: BAD_INDEX,
        ..GLASS_RENDER_STAGE
    };
    let err = validate_render_stage_descriptor(&bad_index, &glass_mod, &glass_info)
        .expect_err("mutated binding index must fail");
    assert!(err.contains("9"), "unexpected error: {err}");

    // 2. Mutated resource kind (sampler vs texture) must fail.
    const BAD_KIND: &[RenderBindingSpec] = &[
        GLASS_RENDER_STAGE.bindings[0],
        GLASS_RENDER_STAGE.bindings[1],
        RenderBindingSpec::sampler_filtering(2, "backdrop_tex", wgpu::ShaderStages::FRAGMENT),
        GLASS_RENDER_STAGE.bindings[3],
    ];
    let bad_kind = RenderStageDescriptor {
        bindings: BAD_KIND,
        ..GLASS_RENDER_STAGE
    };
    let err = validate_render_stage_descriptor(&bad_kind, &glass_mod, &glass_info)
        .expect_err("mutated binding kind must fail");
    assert!(err.contains("Texture2DFloat"), "unexpected error: {err}");

    // 3. Mutated stage visibility (omitting FRAGMENT on fragment-used texture) must fail.
    const BAD_VIS: &[RenderBindingSpec] = &[
        GLASS_RENDER_STAGE.bindings[0],
        GLASS_RENDER_STAGE.bindings[1],
        RenderBindingSpec::texture_2d_float(2, "backdrop_tex", wgpu::ShaderStages::VERTEX, true),
        GLASS_RENDER_STAGE.bindings[3],
    ];
    let bad_vis = RenderStageDescriptor {
        bindings: BAD_VIS,
        ..GLASS_RENDER_STAGE
    };
    let err = validate_render_stage_descriptor(&bad_vis, &glass_mod, &glass_info)
        .expect_err("missing FRAGMENT visibility must fail");
    assert!(err.contains("fragment stage"), "unexpected error: {err}");

    // 4. Missing fragment entry point must fail.
    let bad_ep = RenderStageDescriptor {
        fragment_entry: "fs_missing",
        ..GLASS_RENDER_STAGE
    };
    let err = validate_render_stage_descriptor(&bad_ep, &glass_mod, &glass_info)
        .expect_err("missing fragment entry point must fail");
    assert!(err.contains("fs_missing"), "unexpected error: {err}");

    // 5. Mutated vertex attribute format must fail.
    const BAD_VERTEX_ATTRS: &[VertexAttributeSpec] = &[
        LINE_VERTEX_ATTRIBUTES[0],
        VertexAttributeSpec::new(1, "color", 16, wgpu::VertexFormat::Float32x3),
    ];
    const BAD_VERTEX_LAYOUTS: &[VertexBufferLayoutSpec] = &[VertexBufferLayoutSpec {
        array_stride: size_of::<LineVertexGpu>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: BAD_VERTEX_ATTRS,
    }];
    let bad_vattr = RenderStageDescriptor {
        vertex_buffers: BAD_VERTEX_LAYOUTS,
        ..LINES_RENDER_STAGE
    };
    let err = validate_render_stage_descriptor(&bad_vattr, &lines_mod, &lines_info)
        .expect_err("mutated vertex attribute format must fail");
    assert!(err.contains("Float32x3"), "unexpected error: {err}");

    // 6. Vertex attribute exceeding stride must fail.
    const BAD_STRIDE_LAYOUTS: &[VertexBufferLayoutSpec] = &[VertexBufferLayoutSpec {
        array_stride: 24,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: LINE_VERTEX_ATTRIBUTES,
    }];
    let bad_stride = RenderStageDescriptor {
        vertex_buffers: BAD_STRIDE_LAYOUTS,
        ..LINES_RENDER_STAGE
    };
    let err = validate_render_stage_descriptor(&bad_stride, &lines_mod, &lines_info)
        .expect_err("vertex attribute exceeding stride must fail");
    assert!(err.contains("exceeds stride"), "unexpected error: {err}");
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
