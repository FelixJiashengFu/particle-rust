use hive_core::*;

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
fn lattice_start_has_even_spacing_and_seeded_velocities() {
    let text = include_str!("../../../../tools/examples/shifted-lj.yml");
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
