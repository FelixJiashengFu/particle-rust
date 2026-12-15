use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use crate::common::{parse_and_validate_with_info, shader_dir};
use hive_gpu::compute::{
    BindingKind, BindingSpec, ComputeStageDescriptor, ALL_COMPUTE_STAGE_DESCRIPTORS, FORCES_STAGE,
    MAX_STORAGE_BUFFERS_PER_BIND_GROUP, PICK_STAGE,
};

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
