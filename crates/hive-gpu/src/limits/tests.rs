use super::*;
use hive_core::{sw_triplet_count, MAX_GRID_CELLS, MAX_PARTICLE_COUNT};

fn default_validator() -> GpuLimitsValidator {
    GpuLimitsValidator::new(wgpu::Limits::default())
}

#[test]
fn valid_simulation_workload_passes() {
    let v = default_validator();
    v.validate_simulation_workload(10_000, 4, 8, 4096)
        .expect("standard workload should pass");
}

#[test]
fn oversized_particle_count_returns_structured_error() {
    let v = default_validator();
    // Default max_compute_workgroups_per_dimension is 65535 -> 65535 * 64 = 4_194_240 particles.
    let err = v
        .validate_simulation_workload(5_000_000, 2, 1, 1024)
        .expect_err("oversized particle count must fail");
    assert!(matches!(
        err,
        GpuLimitError::WorkgroupsExceeded { .. }
            | GpuLimitError::StorageBindingSizeExceeded { .. }
            | GpuLimitError::BufferSizeExceeded { .. }
    ));
}

#[test]
fn oversized_species_pair_table_returns_structured_error() {
    let v = default_validator();
    // 4096^2 * size_of::<PairInteractionGpu>() far exceeds 128 MiB storage binding limit.
    let err = v
        .validate_simulation_workload(100, 4096, 1, 1024)
        .expect_err("oversized species pair table must fail");
    assert!(matches!(
        err,
        GpuLimitError::StorageBindingSizeExceeded {
            label: "pair_table_buf",
            ..
        } | GpuLimitError::BufferSizeExceeded {
            label: "pair_table_buf",
            ..
        }
    ));
}

#[test]
fn oversized_reaction_table_returns_structured_error() {
    let limits = wgpu::Limits {
        max_storage_buffer_binding_size: 128 * 1024 * 1024,
        ..Default::default()
    };
    let v = GpuLimitsValidator::new(limits);
    let err = v
        .validate_simulation_workload(100, 2, 10_000_000, 1024)
        .expect_err("oversized reaction table must fail");
    assert!(matches!(
        err,
        GpuLimitError::StorageBindingSizeExceeded {
            label: "reactions_buf",
            ..
        } | GpuLimitError::BufferSizeExceeded {
            label: "reactions_buf",
            ..
        }
    ));
}

#[test]
fn oversized_grid_cells_returns_structured_error() {
    let v = default_validator();
    let err = v
        .validate_simulation_workload(100, 2, 1, MAX_GRID_CELLS + 1)
        .expect_err("grid cells beyond MAX_GRID_CELLS must fail");
    assert_eq!(
        err,
        GpuLimitError::GridCellsExceeded {
            requested: MAX_GRID_CELLS + 1,
            max_supported: MAX_GRID_CELLS,
        }
    );
}

#[test]
fn oversized_prefix_sum_returns_structured_error() {
    let v = default_validator();
    let err = v
        .validate_prefix_sum(MAX_PREFIX_SUM_ELEMENTS + 1, u32::MAX)
        .expect_err("prefix sum above 512^3 must fail");
    assert_eq!(
        err,
        GpuLimitError::PrefixSumElementsExceeded {
            requested: MAX_PREFIX_SUM_ELEMENTS + 1,
            max_supported: MAX_PREFIX_SUM_ELEMENTS,
        }
    );

    let err2 = v
        .validate_prefix_sum(1025, 1024)
        .expect_err("prefix sum above max_elements must fail");
    assert_eq!(
        err2,
        GpuLimitError::PrefixSumElementsExceeded {
            requested: 1025,
            max_supported: 1024,
        }
    );
}

#[test]
fn prefix_sum_checks_workgroup_limit() {
    let limits = wgpu::Limits {
        max_compute_workgroups_per_dimension: 16,
        ..Default::default()
    };
    let v = GpuLimitsValidator::new(limits);
    // 17 * 512 = 8704 elements requires 17 L1 workgroups > 16.
    let err = v
        .validate_prefix_sum(17 * 512, 65536)
        .expect_err("must reject workgroups above device limit");
    assert_eq!(
        err,
        GpuLimitError::WorkgroupsExceeded {
            label: "prefix_sum_l0",
            requested_workgroups: 17,
            limit_workgroups: 16,
        }
    );
}

#[test]
fn texture_export_rejects_zero_oversized_and_buffer_limit() {
    let limits = wgpu::Limits {
        max_texture_dimension_2d: 4096,
        max_buffer_size: 16 * 1024 * 1024,
        ..Default::default()
    };
    let v = GpuLimitsValidator::new(limits);

    assert_eq!(
        v.validate_texture_export(0, 100),
        Err(GpuLimitError::InvalidTextureDimension {
            width: 0,
            height: 100,
        })
    );
    assert_eq!(
        v.validate_texture_export(4097, 100),
        Err(GpuLimitError::TextureDimensionExceeded {
            width: 4097,
            height: 100,
            max_dimension: 4096,
        })
    );
    // 4096 * 4096 * 4 = 64 MiB > 16 MiB max_buffer_size
    let err = v
        .validate_texture_export(4096, 4096)
        .expect_err("staging buffer exceeding max_buffer_size must fail");
    assert!(matches!(
        err,
        GpuLimitError::BufferSizeExceeded {
            label: "png_readback_buffer",
            ..
        }
    ));
}

#[test]
fn clamp_offscreen_dimensions_respects_device_limit() {
    let limits = wgpu::Limits {
        max_texture_dimension_2d: 2048,
        ..Default::default()
    };
    let v = GpuLimitsValidator::new(limits);
    assert_eq!(v.clamp_offscreen_dimensions(0, 5000), (1, 2048));
    assert_eq!(v.clamp_offscreen_dimensions(1920, 1080), (1920, 1080));
}

#[test]
fn sw_neighbor_buffers_validated_against_storage_binding_limit() {
    let limits = wgpu::Limits {
        max_buffer_size: 256 * 1024 * 1024,
        max_storage_buffer_binding_size: 16 * 1024 * 1024,
        ..Default::default()
    };
    let v = GpuLimitsValidator::new(limits);

    // 4096 particles -> sw_bonds = 4096 * 32 * 32 = 4 MiB <= 16 MiB.
    v.validate_sw_buffers(4096, 2)
        .expect("4096-particle SW buffers should fit within 16 MiB");
    v.validate_simulation_workload_with_sw(4096, 2, 1, 1024, true)
        .expect("4096-particle SW workload should fit within 16 MiB");

    // 20_000 particles -> sw_bonds = 20_000 * 1024 = 20.48 MB > 16 MiB storage binding limit,
    // while pairwise-only (sw_enabled = false) still passes (particles_a = 1.28 MB).
    v.validate_simulation_workload_with_sw(20_000, 2, 1, 1024, false)
        .expect("non-SW workload should not allocate or check sw_bonds");
    let err = v
        .validate_simulation_workload_with_sw(20_000, 2, 1, 1024, true)
        .expect_err("oversized sw_bonds must be rejected");
    assert!(matches!(
        err,
        GpuLimitError::StorageBindingSizeExceeded {
            label: "sw_bonds",
            ..
        }
    ));
}

#[test]
fn max_particle_cap_computes_sw_and_pairwise_limits() {
    let default_limits = wgpu::Limits {
        max_buffer_size: 256 * 1024 * 1024,
        max_storage_buffer_binding_size: 128 * 1024 * 1024,
        ..Default::default()
    };
    let v = GpuLimitsValidator::new(default_limits);
    assert_eq!(v.max_particle_cap(true), 131_072);
    assert_eq!(v.max_particle_cap(false), MAX_PARTICLE_COUNT as usize);
    v.validate_sw_buffers(131_072, 1)
        .expect("131_072 SW particles must fit in 128 MiB binding limit");
    assert!(v.validate_sw_buffers(131_073, 1).is_err());

    let small_limits = wgpu::Limits {
        max_buffer_size: 256 * 1024 * 1024,
        max_storage_buffer_binding_size: 16 * 1024 * 1024,
        ..Default::default()
    };
    let v_small = GpuLimitsValidator::new(small_limits);
    assert_eq!(v_small.max_particle_cap(true), 16_384);
    assert_eq!(v_small.max_particle_cap(false), 262_144);
    v_small
        .validate_sw_buffers(16_384, 1)
        .expect("16_384 SW particles must fit in 16 MiB binding limit");
    assert!(v_small.validate_sw_buffers(16_385, 1).is_err());

    let tiny_wg_limits = wgpu::Limits {
        max_compute_workgroups_per_dimension: 128,
        ..Default::default()
    };
    let v_wg = GpuLimitsValidator::new(tiny_wg_limits);
    assert_eq!(v_wg.max_particle_cap(false), 128 * 64);
    assert_eq!(v_wg.max_particle_cap(true), 128 * 64);
}

#[test]
fn sw_triplet_table_validated_against_storage_binding_limit() {
    let limits = wgpu::Limits {
        max_buffer_size: 256 * 1024 * 1024,
        max_storage_buffer_binding_size: 16 * 1024 * 1024,
        ..Default::default()
    };
    let v = GpuLimitsValidator::new(limits);

    // 128 species -> pair_table_buf = 128^2 * 240 = 3.93 MB <= 16 MiB,
    // sw_triplets_buf = 128 * 128 * 129 / 2 * 16 = 16.91 MB > 16 MiB.
    v.validate_simulation_workload_with_sw(64, 128, 1, 1024, false)
        .expect("non-SW workload should not check sw_triplets_buf");
    let err = v
        .validate_simulation_workload_with_sw(64, 128, 1, 1024, true)
        .expect_err("oversized sw_triplets_buf must be rejected");
    assert!(matches!(
        err,
        GpuLimitError::StorageBindingSizeExceeded {
            label: "sw_triplets_buf",
            ..
        }
    ));

    // 64 species -> sw_triplets_buf = 64 * 64 * 65 / 2 * 16 = 2.13 MB <= 16 MiB.
    v.validate_simulation_workload_with_sw(64, 64, 1, 1024, true)
        .expect("64-species SW triplet table should fit within 16 MiB");
}

#[test]
fn overlay_resize_and_partial_stats_enforce_device_limits() {
    let v = GpuLimitsValidator::new(wgpu::Limits {
        max_buffer_size: 4096,
        max_storage_buffer_binding_size: 2048,
        ..Default::default()
    });
    let eb = |label, requested_bytes, limit_bytes| GpuLimitError::StorageBindingSizeExceeded {
        label,
        requested_bytes,
        limit_bytes,
    };
    let em = |label, requested_bytes, limit_bytes| GpuLimitError::BufferSizeExceeded {
        label,
        requested_bytes,
        limit_bytes,
    };
    let c = |l, n| v.validate_storage_buffer_bytes(l, n, 4);
    assert_eq!(c("cluster_upload", 512), Ok(2048));
    assert_eq!(c("order_params", 513), Err(eb("order_params", 2052, 2048)));
    assert_eq!(
        c("cluster_upload", 1025),
        Err(em("cluster_upload", 4100, 4096))
    );
    let ovf = GpuLimitError::Overflow {
        context: "order_params",
    };
    assert_eq!(c("order_params", usize::MAX), Err(ovf));
    v.validate_stats_buffers(128).expect("128 * 16 fits");
    assert_eq!(
        v.validate_stats_buffers(129),
        Err(eb("partial_stats", 2064, 2048))
    );
    let v2 = GpuLimitsValidator::new(wgpu::Limits {
        max_buffer_size: 512,
        ..Default::default()
    });
    assert_eq!(
        v2.validate_stats_buffers(33),
        Err(em("partial_stats", 528, 512))
    );
}

#[test]
fn all_31_planned_buffers_including_six_fixed_size_are_validated() {
    let sim = SimulationBufferPlan::new(64, 2, 1, 64, 256).expect("valid sim plan");
    let sw = SwBufferPlan::new(64, 2).expect("valid sw plan");

    let all: Vec<BufferPlanEntry> = sim
        .all_buffers()
        .into_iter()
        .chain(sw.all_buffers())
        .collect();
    assert_eq!(all.len(), 31);

    // Unified canonical reaction claims label.
    assert_eq!(sim.reaction_claims.label, "reaction_claims_and_dispatch");
    assert!(all
        .iter()
        .any(|e| e.label == "reaction_claims_and_dispatch"));

    // All six previously omitted fixed-size buffers are present with the right validation kind.
    for (label, expected_kind) in [
        ("pick_params", BufferValidationKind::Buffer),
        ("picked_out", BufferValidationKind::Storage),
        ("sim_uniform_static", BufferValidationKind::Buffer),
        ("visual_uniforms", BufferValidationKind::Buffer),
        ("thermo_state", BufferValidationKind::Storage),
        ("bond_indirect", BufferValidationKind::Storage),
    ] {
        let entry = all
            .iter()
            .find(|e| e.label == label)
            .unwrap_or_else(|| panic!("missing fixed-size buffer `{label}`"));
        assert_eq!(entry.validation, expected_kind, "buffer `{label}`");
    }

    // Every entry enforces max_buffer_size, and Storage entries also enforce max_storage_buffer_binding_size.
    for entry in all {
        let exact = GpuLimitsValidator::new(wgpu::Limits {
            max_buffer_size: entry.size_bytes,
            max_storage_buffer_binding_size: entry.size_bytes,
            ..Default::default()
        });
        exact
            .validate_plan_entry(entry)
            .unwrap_or_else(|e| panic!("exact limit should pass for `{}`: {e}", entry.label));

        let tight_buf = GpuLimitsValidator::new(wgpu::Limits {
            max_buffer_size: entry.size_bytes - 1,
            max_storage_buffer_binding_size: entry.size_bytes,
            ..Default::default()
        });
        assert_eq!(
            tight_buf.validate_plan_entry(entry),
            Err(GpuLimitError::BufferSizeExceeded {
                label: entry.label,
                requested_bytes: entry.size_bytes,
                limit_bytes: entry.size_bytes - 1,
            })
        );

        let tight_storage = GpuLimitsValidator::new(wgpu::Limits {
            max_buffer_size: entry.size_bytes,
            max_storage_buffer_binding_size: entry.size_bytes - 1,
            ..Default::default()
        });
        match entry.validation {
            BufferValidationKind::Storage => assert_eq!(
                tight_storage.validate_plan_entry(entry),
                Err(GpuLimitError::StorageBindingSizeExceeded {
                    label: entry.label,
                    requested_bytes: entry.size_bytes,
                    limit_bytes: entry.size_bytes - 1,
                })
            ),
            BufferValidationKind::Buffer => tight_storage
                .validate_plan_entry(entry)
                .unwrap_or_else(|e| {
                    panic!(
                        "non-storage `{}` should ignore storage limit: {e}",
                        entry.label
                    )
                }),
        }
    }
}

#[test]
fn checked_sw_triplet_count_matches_hive_core_and_reports_overflow() {
    for species in 0..=512usize {
        assert_eq!(
            checked_sw_triplet_count(species),
            Ok(sw_triplet_count(species) as u64),
            "mismatch at species={species}"
        );
    }

    let v = default_validator();
    assert_eq!(
        checked_sw_triplet_count(usize::MAX),
        Err(GpuLimitError::Overflow {
            context: "sw_triplets_entries",
        })
    );
    assert_eq!(
        v.validate_sw_buffers(64, usize::MAX),
        Err(GpuLimitError::Overflow {
            context: "sw_triplets_entries",
        })
    );
    assert_eq!(
        v.validate_sw_buffers(usize::MAX, 2),
        Err(GpuLimitError::Overflow {
            context: "sw_bonds_slots",
        })
    );
}
