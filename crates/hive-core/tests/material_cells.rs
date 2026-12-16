#![allow(clippy::too_many_lines)]

use hive_core::{
    find_preset, parse_yaml_config, serialize_yaml_config, try_init_particles, SimulationConfig,
    ValidatedConfig,
};

fn model(id: &str) -> SimulationConfig {
    parse_yaml_config(find_preset(id).unwrap().yaml).unwrap()
}

#[test]
fn malformed_cells_fail_validation_and_direct_initialization() {
    let valid = model("22");
    let reject = |cfg: SimulationConfig| {
        assert!(try_init_particles(&cfg, 42).is_err());
        assert!(ValidatedConfig::try_from(cfg).is_err());
    };
    let mut cfg = valid.clone();
    cfg.simulation.initial_lattice = true;
    reject(cfg);
    let mut cfg = valid.clone();
    cfg.simulation.count += 1;
    reject(cfg);
    for repeats in [[0, 1, 1], [u32::MAX; 3], [1, 2, 3]] {
        let mut cfg = valid.clone();
        cfg.simulation.initial_cell.as_mut().unwrap().repeat = repeats;
        reject(cfg);
    }
    for x in [-0.1, 1.0, f32::NAN, f32::INFINITY] {
        let mut cfg = valid.clone();
        cfg.simulation.initial_cell.as_mut().unwrap().sites[0].at[0] = x;
        reject(cfg);
    }
    for name in [Some("missing".to_string()), None] {
        let mut cfg = valid.clone();
        cfg.simulation.initial_cell.as_mut().unwrap().sites[0].species = name;
        reject(cfg);
    }
    let mut cfg = valid.clone();
    let cell = cfg.simulation.initial_cell.as_mut().unwrap();
    cell.sites[0].at = cell.sites[1].at;
    reject(cfg);
    let mut cfg = valid;
    cfg.simulation.initial_cell.as_mut().unwrap().sites.clear();
    reject(cfg);
    let mut cfg = model("21");
    cfg.simulation.initial_cell.as_mut().unwrap().sites[0].at[2] = 0.5;
    reject(cfg);
    let mut cfg = model("21");
    cfg.simulation.initial_cell.as_mut().unwrap().repeat = [7, 7, 2];
    reject(cfg);
}

#[test]
fn material_cells_preserve_composition_and_seeded_occupancy_through_yaml() {
    for (id, counts) in [
        ("21", vec![("C", 392)]),
        ("22", vec![("Mo", 100), ("S", 200)]),
        ("23", vec![("Cs", 64), ("Pb", 64), ("Br", 192)]),
        (
            "24",
            vec![
                ("Cr", 100),
                ("Mn", 100),
                ("Fe", 100),
                ("Co", 100),
                ("Ni", 100),
            ],
        ),
        ("25", vec![("Node", 64), ("Link", 128), ("Guest", 64)]),
        ("26", vec![("Joint", 300)]),
        ("27", vec![("B", 168), ("N", 168)]),
        ("28", vec![("C", 512)]),
        ("29", vec![("Ca", 108), ("F", 216)]),
        ("30", vec![("Ni", 216), ("Al", 216)]),
    ] {
        let cfg = model(id);
        assert!(!cfg.live_params.is_empty());
        let rt = parse_yaml_config(&serialize_yaml_config(&cfg).unwrap()).unwrap();
        assert_eq!(cfg.simulation.initial_cell, rt.simulation.initial_cell);
        let a = try_init_particles(&cfg, 17).unwrap().particles;
        let b = try_init_particles(&rt, 17).unwrap().particles;
        let c = try_init_particles(&cfg, 42).unwrap().particles;
        assert_eq!(a.len(), cfg.simulation.count as usize);
        let kind = |p: &hive_core::ParticleGpu| p.type_id();
        for (name, count) in counts {
            let index = cfg.species_index(name).unwrap() as u32;
            assert_eq!(a.iter().filter(|p| kind(p) == index).count(), count);
        }
        for ((p, q), r) in a.iter().zip(&b).zip(&c) {
            assert_eq!(p.pos_radius, q.pos_radius);
            assert_eq!(p.vel_inv_mass, q.vel_inv_mass);
            assert_eq!(kind(p), kind(q));
            assert_eq!(p.pos_radius[..3], r.pos_radius[..3]);
        }
        assert_ne!(a[0].vel_inv_mass, c[0].vel_inv_mass);
        assert_eq!(a.iter().map(kind).eq(c.iter().map(kind)), id != "24");
    }
}

#[test]
fn periodic_first_shells_have_the_intended_coordination() {
    // Test every site, including the corners where the first shell crosses box faces.
    for (id, center, neighbor, cutoff, expected) in [
        ("21", "C", "C", 1.85, 3),
        ("22", "Mo", "S", 2.22, 6),
        ("22", "S", "Mo", 2.22, 3),
        ("23", "Pb", "Br", 2.08, 6),
        ("23", "Br", "Pb", 2.08, 2),
        ("23", "Cs", "Br", 2.85, 12),
        ("24", "*", "*", 2.04, 12),
        ("25", "Node", "Link", 2.45, 4),
        ("25", "Link", "Node", 2.45, 2),
        ("26", "Joint", "Joint", 2.42, 4),
        ("27", "B", "N", 1.85, 3),
        ("27", "N", "B", 1.85, 3),
        ("28", "C", "C", 1.85, 4),
        ("29", "Ca", "F", 1.85, 8),
        ("29", "F", "Ca", 1.85, 4),
        ("30", "Ni", "Al", 1.87, 8),
        ("30", "Al", "Ni", 1.87, 8),
    ] {
        let cfg = model(id);
        let particles = try_init_particles(&cfg, 17).unwrap().particles;
        let position = |p: &hive_core::ParticleGpu| {
            let [x, y, z, _] = p.pos_radius;
            [x, y, z]
        };
        let matches = |p: &hive_core::ParticleGpu, name: &str| {
            name == "*" || cfg.particles[p.type_id() as usize].name == name
        };
        for p in particles.iter().filter(|p| matches(p, center)) {
            let count = particles
                .iter()
                .filter(|q| {
                    if q.orig_id() == p.orig_id() || !matches(q, neighbor) {
                        return false;
                    }
                    let delta = cfg.min_image_delta(position(p), position(q));
                    let d2: f32 = delta.into_iter().map(|d| d * d).sum();
                    d2 < cutoff * cutoff
                })
                .count();
            assert_eq!(count, expected, "{id} {center} site {}", p.orig_id());
        }
    }
}

#[test]
fn repeat_strain_and_seeded_edits_survive_saving_and_reloading() {
    use hive_core::crystal::CrystalEdit;
    let input = model("22");
    let mut edit = CrystalEdit {
        tiles: [2, 1, 1],
        strain_percent: [2., -1., 0.],
        edits: 10,
        from: Some("S".into()),
        ..Default::default()
    };
    for replacement in [None, Some("Mo".to_string())] {
        edit.to = replacement;
        let edited = edit.apply(&input).unwrap();
        let loaded = parse_yaml_config(&serialize_yaml_config(&edited).unwrap()).unwrap();
        assert_eq!(
            loaded.simulation.initial_cell,
            edited.simulation.initial_cell
        );
        assert_eq!(
            loaded.simulation.count,
            if edit.to.is_some() { 600 } else { 590 }
        );
        assert!((loaded.simulation.size.width - 48.96).abs() < 1e-4);
        assert_eq!(
            loaded.simulation.initial_cell,
            edit.apply(&input).unwrap().simulation.initial_cell
        );
        let sites = try_init_particles(&loaded, 7).unwrap().particles;
        assert_eq!(
            sites
                .iter()
                .filter(|p| p.type_id() == loaded.species_index("S").unwrap() as u32)
                .count(),
            390
        );
        let second = CrystalEdit {
            seed: 44,
            ..edit.clone()
        }
        .apply(&input)
        .unwrap();
        assert_ne!(
            second.simulation.initial_cell,
            loaded.simulation.initial_cell
        );
    }
    assert_eq!(input, model("22"));
}

#[test]
fn invalid_cell_edits_are_rejected_without_rewriting_the_input() {
    use hive_core::crystal::CrystalEdit;
    let sheet = model("21");
    let edit = CrystalEdit::default();
    assert_eq!(edit.apply(&sheet).unwrap(), sheet);
    assert!(edit.apply(&model("01")).is_err());
    for bad in [
        CrystalEdit {
            tiles: [1, 1, 2],
            ..Default::default()
        },
        CrystalEdit {
            tiles: [0, 1, 1],
            ..Default::default()
        },
        CrystalEdit {
            strain_percent: [f32::NAN, 0., 0.],
            ..Default::default()
        },
        CrystalEdit {
            edits: 392,
            from: Some("C".into()),
            ..Default::default()
        },
        CrystalEdit {
            edits: 1,
            from: Some("C".into()),
            to: Some("Z".into()),
            ..Default::default()
        },
    ] {
        assert!(bad.apply(&sheet).is_err());
    }
}

#[test]
fn near_one_fractional_sites_stay_strictly_inside_box_and_survive_crystal_edits() {
    use hive_core::crystal::CrystalEdit;
    use hive_core::{CellSite, InitialCell};

    // Case 1: 0.99999994 (1.0f32.next_down()) with repeat = 2 in both 2D and 3D.
    // In 2D, box_arr[2] == 0.0 must stay +0.0 rather than becoming 0.0f32.next_down().
    for (preset_id, three_d, site_at, repeat, species) in [
        (
            "21",
            false,
            [0.99999994_f32, 0.99999994_f32, 0.0],
            [2, 2, 1],
            "C",
        ),
        (
            "22",
            true,
            [0.99999994_f32, 0.99999994_f32, 0.99999994_f32],
            [2, 2, 2],
            "Mo",
        ),
    ] {
        let mut cfg = model(preset_id);
        assert_eq!(cfg.simulation.three_dimensions, three_d);
        cfg.simulation.initial_cell = Some(InitialCell {
            repeat,
            sites: vec![CellSite {
                at: site_at,
                species: Some(species.to_string()),
            }],
        });
        cfg.simulation.count = repeat[0] * repeat[1] * repeat[2];

        let box_dims = [
            cfg.simulation.size.width,
            cfg.simulation.size.height,
            if three_d {
                cfg.simulation.size.depth
            } else {
                0.0
            },
        ];
        let init = try_init_particles(&cfg, 7).unwrap();
        assert_eq!(init.particles.len(), cfg.simulation.count as usize);
        for p in &init.particles {
            for axis in 0..3 {
                let coord = p.pos_radius[axis];
                if box_dims[axis] > 0.0 {
                    assert!(
                        (0.0..box_dims[axis]).contains(&coord),
                        "preset {preset_id} axis {axis}: {coord} not in [0, {})",
                        box_dims[axis]
                    );
                } else {
                    assert_eq!(coord, 0.0);
                    assert!(coord.is_sign_positive());
                }
            }
        }

        let edit = CrystalEdit {
            edits: 1,
            from: Some(species.to_string()),
            ..Default::default()
        };
        let edited = edit.apply(&cfg).unwrap();
        ValidatedConfig::try_from(edited.clone()).unwrap();
        let edited_cell = edited.simulation.initial_cell.as_ref().unwrap();
        assert_eq!(edited_cell.sites.len(), (cfg.simulation.count - 1) as usize);
        for site in &edited_cell.sites {
            for (axis, &coord) in site.at.iter().enumerate() {
                assert!(
                    (0.0..1.0).contains(&coord),
                    "edited site axis {axis}: {coord} not in [0, 1)"
                );
            }
            if !three_d {
                assert_eq!(site.at[2], 0.0);
                assert!(site.at[2].is_sign_positive());
            }
        }
        let edited_init = try_init_particles(&edited, 7).unwrap();
        for p in &edited_init.particles {
            for axis in 0..3 {
                let coord = p.pos_radius[axis];
                if box_dims[axis] > 0.0 {
                    assert!((0.0..box_dims[axis]).contains(&coord));
                } else {
                    assert_eq!(coord, 0.0);
                    assert!(coord.is_sign_positive());
                }
            }
        }
    }

    // Case 2: 0.999999523 with repeat = 11 in a 29.0 box (previously exceeded 29.0 in f32).
    let mut cfg = model("22");
    cfg.simulation.size.width = 29.0;
    cfg.simulation.initial_cell = Some(InitialCell {
        repeat: [11, 1, 1],
        sites: vec![CellSite {
            at: [0.999_999_5_f32, 0.25, 0.5],
            species: Some("Mo".to_string()),
        }],
    });
    cfg.simulation.count = 11;

    let init = try_init_particles(&cfg, 11).unwrap();
    assert_eq!(init.particles.len(), 11);
    for p in &init.particles {
        assert!(
            (0.0..29.0).contains(&p.pos_radius[0]),
            "x={} must be strictly inside [0, 29.0)",
            p.pos_radius[0]
        );
        assert!((0.0..cfg.simulation.size.height).contains(&p.pos_radius[1]));
        assert!((0.0..cfg.simulation.size.depth).contains(&p.pos_radius[2]));
    }

    let edit = CrystalEdit {
        edits: 1,
        from: Some("Mo".to_string()),
        ..Default::default()
    };
    let edited = edit.apply(&cfg).unwrap();
    ValidatedConfig::try_from(edited.clone()).unwrap();
    let edited_cell = edited.simulation.initial_cell.as_ref().unwrap();
    assert_eq!(edited_cell.sites.len(), 10);
    for site in &edited_cell.sites {
        assert!(site.at.iter().all(|x| (0.0..1.0).contains(x)));
    }
    let edited_init = try_init_particles(&edited, 11).unwrap();
    for p in &edited_init.particles {
        assert!((0.0..29.0).contains(&p.pos_radius[0]));
    }
}
