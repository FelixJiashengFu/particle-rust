use super::*;
use crate::init::init_particles;
use crate::yaml_compat::parse_yaml_config;

#[test]
fn parallel_spatial_grid_matches_serial_order_exactly() {
    for (is_3d, boundary) in [
        (false, "periodic"),
        (false, "reflect"),
        (false, "softWall"),
        (true, "periodic"),
        (true, "reflect"),
        (true, "softWall"),
    ] {
        let yaml = format!(
            r#"
simulation:
  count: 513
  minGridSize: 8.0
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
        let init = init_particles(&cfg, 12345);

        let mut p_serial = init.particles.clone();
        let mut a_serial = init.aux.clone();
        let mut grid_serial = SpatialGrid::new();
        grid_serial.rebuild_with_threshold(&mut p_serial, &mut a_serial, &cfg, usize::MAX);

        let mut p_par = init.particles.clone();
        let mut a_par = init.aux.clone();
        let mut grid_par = SpatialGrid::new();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("rayon pool");
        pool.install(|| {
            grid_par.rebuild_with_threshold(&mut p_par, &mut a_par, &cfg, 0);
        });

        assert_eq!(grid_serial.cell_starts, grid_par.cell_starts);
        assert_eq!(grid_serial.cell_ends, grid_par.cell_ends);
        assert_eq!(grid_serial.sorted_cell_coords, grid_par.sorted_cell_coords);
        assert_eq!(p_serial.len(), p_par.len());
        for (ps, pp) in p_serial.iter().zip(p_par.iter()) {
            assert_eq!(bytemuck::bytes_of(ps), bytemuck::bytes_of(pp));
        }
        for (as_, ap) in a_serial.iter().zip(a_par.iter()) {
            assert_eq!(bytemuck::bytes_of(as_), bytemuck::bytes_of(ap));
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
