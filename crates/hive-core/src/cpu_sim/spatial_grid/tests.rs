use super::*;
use crate::init::init_particles;
use crate::yaml_compat::parse_yaml_config;

fn assert_parallel_matches_serial(
    particles: &[ParticleGpu],
    aux: &[AuxParticleGpu],
    cfg: &SimulationConfig,
    num_threads: usize,
) {
    let mut p_serial = particles.to_vec();
    let mut a_serial = aux.to_vec();
    let mut grid_serial = SpatialGrid::new();
    grid_serial.rebuild_with_threshold(&mut p_serial, &mut a_serial, cfg, usize::MAX);

    let mut p_par = particles.to_vec();
    let mut a_par = aux.to_vec();
    let mut grid_par = SpatialGrid::new();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .expect("rayon pool");
    pool.install(|| {
        grid_par.rebuild_with_threshold(&mut p_par, &mut a_par, cfg, 0);
    });

    assert_eq!(
        grid_serial.cell_starts, grid_par.cell_starts,
        "cell_starts mismatch (threads={num_threads})"
    );
    assert_eq!(
        grid_serial.cell_ends, grid_par.cell_ends,
        "cell_ends mismatch (threads={num_threads})"
    );
    assert_eq!(
        grid_serial.sorted_cell_coords, grid_par.sorted_cell_coords,
        "sorted_cell_coords mismatch (threads={num_threads})"
    );
    assert_eq!(p_serial.len(), p_par.len());
    for (ps, pp) in p_serial.iter().zip(p_par.iter()) {
        assert_eq!(
            bytemuck::bytes_of(ps),
            bytemuck::bytes_of(pp),
            "particle mismatch (threads={num_threads})"
        );
    }
    for (as_, ap) in a_serial.iter().zip(a_par.iter()) {
        assert_eq!(
            bytemuck::bytes_of(as_),
            bytemuck::bytes_of(ap),
            "aux mismatch (threads={num_threads})"
        );
    }
}

#[test]
fn parallel_spatial_grid_matches_serial_order_exactly() {
    // Cover both 1-pass (total_cells <= 512) and 2-pass (total_cells near MAX_GRID_CELLS) grids
    // across 2D/3D, all boundary modes, and thread counts 1..=16.
    for (is_3d, boundary, min_grid_size, expected_cells) in [
        (false, "periodic", 8.0, 64usize),
        (false, "reflect", 8.0, 64),
        (false, "softWall", 8.0, 64),
        (true, "periodic", 8.0, 512),
        (true, "reflect", 8.0, 512),
        (true, "softWall", 8.0, 512),
        (true, "periodic", 1.0, MAX_GRID_CELLS as usize),
        (true, "softWall", 1.0, MAX_GRID_CELLS as usize),
    ] {
        let yaml = format!(
            r#"
simulation:
  count: 513
  minGridSize: {min_grid_size}
  dT: 0.005
  threeDimensions: {is_3d}
  boundary: {boundary}
  size: {{ width: 64, height: 64, depth: 64 }}
particles:
  A: {{ color: "ff0000", radius: 1.0, distribution: 1 }}
interactions: {{}}
"#
        );
        let cfg = parse_yaml_config(&yaml).expect("valid config");
        let (_, cells) = cfg.effective_grid();
        let total_cells = cells[0] as usize * cells[1] as usize * cells[2] as usize;
        assert_eq!(total_cells, expected_cells);

        let init = init_particles(&cfg, 12345);
        for num_threads in [1, 2, 3, 4, 8, 16] {
            assert_parallel_matches_serial(&init.particles, &init.aux, &cfg, num_threads);
        }
    }
}

/// Reference neighbor visitor using `pos_to_cell_coords` and `rem_euclid`.
fn reference_for_each_neighbor(
    grid: &SpatialGrid,
    particles: &[ParticleGpu],
    i: usize,
    is_3d: bool,
    is_pbc: bool,
    order: VisitOrder,
) -> Vec<usize> {
    let c = pos_to_cell_coords(
        particles[i].pos_radius,
        grid.box_size,
        grid.cell_size,
        grid.cells,
        is_3d,
        is_pbc,
    );
    let offsets = |axis: usize| -> Vec<i32> {
        let nc = grid.cells[axis] as i32;
        if is_pbc {
            if nc == 1 {
                vec![0]
            } else if nc == 2 {
                vec![0, 1]
            } else {
                vec![-1, 0, 1]
            }
        } else {
            vec![-1, 0, 1]
        }
    };
    let ox = offsets(0);
    let oy = offsets(1);
    let oz = if is_3d { offsets(2) } else { vec![0] };
    let nx = grid.cells[0] as usize;
    let ny = grid.cells[1] as usize;
    let center = (c[0] as usize) + (c[1] as usize) * nx + (c[2] as usize) * nx * ny;
    let reaction_order = matches!(order, VisitOrder::Reactions);
    let (outer, inner) = if reaction_order {
        (&oz, &ox)
    } else {
        (&ox, &oz)
    };
    let mut visited = Vec::new();
    for &a in outer {
        for &dy in &oy {
            for &b in inner {
                let (dx, dz) = if reaction_order { (b, a) } else { (a, b) };
                let mut cx = c[0] + dx;
                let mut cy = c[1] + dy;
                let mut cz = if is_3d { c[2] + dz } else { 0 };
                if is_pbc {
                    cx = cx.rem_euclid(grid.cells[0] as i32);
                    cy = cy.rem_euclid(grid.cells[1] as i32);
                    if is_3d {
                        cz = cz.rem_euclid(grid.cells[2] as i32);
                    }
                } else {
                    if cx < 0 || cx >= grid.cells[0] as i32 || cy < 0 || cy >= grid.cells[1] as i32
                    {
                        continue;
                    }
                    if is_3d && (cz < 0 || cz >= grid.cells[2] as i32) {
                        continue;
                    }
                }
                let nc = (cx as usize) + (cy as usize) * nx + (cz as usize) * nx * ny;
                let start = match order {
                    VisitOrder::Half(_) if nc < center => continue,
                    VisitOrder::Half(idx) if nc == center => idx + 1,
                    _ => grid.cell_starts[nc] as usize,
                };
                let end = grid.cell_ends[nc] as usize;
                visited.extend(start..end);
            }
        }
    }
    visited
}

#[test]
fn for_each_neighbor_matches_reference_order_for_small_and_large_grids() {
    for is_3d in [false, true] {
        for boundary in ["periodic", "reflect"] {
            let is_pbc = boundary == "periodic";
            for cell_count in [1u32, 2, 3, 5] {
                let min_grid = 8.0f32;
                let box_len = min_grid * cell_count as f32;
                let yaml = format!(
                    r#"
simulation:
  count: 40
  minGridSize: {min_grid}
  dT: 0.005
  threeDimensions: {is_3d}
  boundary: {boundary}
  size: {{ width: {box_len}, height: {box_len}, depth: {box_len} }}
particles:
  A: {{ color: "ff0000", radius: 1.0, distribution: 1 }}
interactions: {{}}
"#
                );
                let cfg = parse_yaml_config(&yaml).expect("valid config");
                let init = init_particles(&cfg, 99);
                let mut particles = init.particles;
                let mut aux = init.aux;
                let mut grid = SpatialGrid::new();
                grid.rebuild(&mut particles, &mut aux, &cfg);
                assert_eq!(grid.cells()[0], cell_count);
                assert_eq!(grid.cells()[1], cell_count);
                if is_3d {
                    assert_eq!(grid.cells()[2], cell_count);
                }

                for i in 0..particles.len() {
                    let expected_c = pos_to_cell_coords(
                        particles[i].pos_radius,
                        grid.box_size,
                        grid.cell_size,
                        grid.cells,
                        is_3d,
                        is_pbc,
                    );
                    assert_eq!(grid.sorted_cell_coords[i], expected_c);

                    for order in [VisitOrder::Full, VisitOrder::Half(i), VisitOrder::Reactions] {
                        let expected =
                            reference_for_each_neighbor(&grid, &particles, i, is_3d, is_pbc, order);
                        let mut got = Vec::new();
                        grid.for_each_neighbor(i, is_3d, is_pbc, order, |j| {
                            got.push(j);
                            ControlFlow::Continue(())
                        });
                        assert_eq!(
                            got, expected,
                            "mismatch for is_3d={is_3d} boundary={boundary} nc={cell_count} i={i}"
                        );
                        // Ensure no duplicate particle visits
                        let mut sorted = got.clone();
                        sorted.sort_unstable();
                        sorted.dedup();
                        assert_eq!(sorted.len(), got.len(), "duplicate neighbor visit detected");
                    }
                }
            }
        }
    }
}

#[test]
fn min_image_vec_with_inv_box_matches_periodic_and_non_periodic() {
    let box_arr = [24.0f32, 30.0, 18.0];
    let inv_box = [1.0 / box_arr[0], 1.0 / box_arr[1], 1.0 / box_arr[2]];
    let a = Vec3::new(1.0, 29.0, 0.5);
    let b = Vec3::new(23.0, 1.0, 17.5);

    let pbc_3d = min_image_vec(a, b, box_arr, inv_box, true, true);
    assert!((pbc_3d - Vec3::new(2.0, -2.0, 1.0)).length() < 1e-5);

    let pbc_2d = min_image_vec(a, b, box_arr, inv_box, false, true);
    assert!((pbc_2d - Vec3::new(2.0, -2.0, 0.0)).length() < 1e-5);

    let non_pbc_3d = min_image_vec(a, b, box_arr, inv_box, true, false);
    assert!((non_pbc_3d - (a - b)).length() < 1e-6);
}

#[test]
fn parallel_spatial_grid_edge_cases_match_serial() {
    // Test both 1-pass (512 cells) and 2-pass (262,144 cells) grids on degenerate distributions.
    for min_grid_size in [8.0f32, 1.0f32] {
        let yaml = format!(
            r#"
simulation:
  count: 16
  minGridSize: {min_grid_size}
  dT: 0.005
  threeDimensions: true
  boundary: softWall
  size: {{ width: 64, height: 64, depth: 64 }}
particles:
  A: {{ color: "ff0000", radius: 1.0, distribution: 1 }}
interactions: {{}}
"#
        );
        let cfg = parse_yaml_config(&yaml).expect("valid config");

        // 1. Empty particle list (n == 0)
        assert_parallel_matches_serial(&[], &[], &cfg, 4);

        // 2. Single particle (n == 1) in first, middle, and last cells
        for pos in [
            [0.5, 0.5, 0.5, 1.0],
            [32.5, 32.5, 32.5, 1.0],
            [63.5, 63.5, 63.5, 1.0],
        ] {
            let p = vec![ParticleGpu {
                pos_radius: pos,
                vel_inv_mass: [0.1, 0.2, 0.3, 1.0],
                ..ParticleGpu::default()
            }];
            let a = vec![AuxParticleGpu::default()];
            assert_parallel_matches_serial(&p, &a, &cfg, 4);
        }

        // 3. All particles in a single cell (first, middle, last) with distinct velocities to verify stability
        for pos in [
            [0.5, 0.5, 0.5, 1.0],
            [32.5, 32.5, 32.5, 1.0],
            [63.5, 63.5, 63.5, 1.0],
        ] {
            let p: Vec<ParticleGpu> = (0..64)
                .map(|i| ParticleGpu {
                    pos_radius: pos,
                    vel_inv_mass: [i as f32, -(i as f32), 0.0, 1.0],
                    ..ParticleGpu::default()
                })
                .collect();
            let a = vec![AuxParticleGpu::default(); p.len()];
            for num_threads in [1, 2, 4, 8] {
                assert_parallel_matches_serial(&p, &a, &cfg, num_threads);
            }
        }

        // 4. Leading, gap, and trailing empty cells (particles only in a few sparse interior cells)
        let sparse_positions = [
            [8.5, 8.5, 8.5, 1.0],
            [24.5, 24.5, 24.5, 1.0],
            [48.5, 48.5, 48.5, 1.0],
        ];
        let p: Vec<ParticleGpu> = (0..96)
            .map(|i| ParticleGpu {
                pos_radius: sparse_positions[i % sparse_positions.len()],
                vel_inv_mass: [i as f32, 0.0, 0.0, 1.0],
                ..ParticleGpu::default()
            })
            .collect();
        let a = vec![AuxParticleGpu::default(); p.len()];
        for num_threads in [1, 2, 4, 16] {
            assert_parallel_matches_serial(&p, &a, &cfg, num_threads);
        }
    }
}

#[test]
#[ignore]
fn bench_rebuild_parallel_262k_cells() {
    use std::time::Instant;

    for count in [10_000usize, 50_000, 100_000] {
        let yaml = format!(
            r#"
simulation:
  count: {count}
  minGridSize: 1.0
  dT: 0.005
  threeDimensions: true
  boundary: periodic
  size: {{ width: 64, height: 64, depth: 64 }}
particles:
  A: {{ color: "ff0000", radius: 1.0, distribution: 1 }}
interactions: {{}}
"#
        );
        let cfg = parse_yaml_config(&yaml).expect("valid config");
        let (_, cells) = cfg.effective_grid();
        let total_cells = cells[0] as usize * cells[1] as usize * cells[2] as usize;
        assert_eq!(total_cells, MAX_GRID_CELLS as usize);

        let init = init_particles(&cfg, 42);
        let mut particles = init.particles;
        let mut aux = init.aux;
        let mut grid = SpatialGrid::new();

        for _ in 0..5 {
            grid.rebuild_with_threshold(&mut particles, &mut aux, &cfg, 0);
        }

        let iters = 50;
        let start = Instant::now();
        for _ in 0..iters {
            grid.rebuild_with_threshold(&mut particles, &mut aux, &cfg, 0);
        }
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "rebuild_parallel (cells={total_cells}, N={count}): {:.3} ms/rebuild ({iters} iters, total {:.1} ms)",
            elapsed_ms / iters as f64,
            elapsed_ms
        );
    }
}
