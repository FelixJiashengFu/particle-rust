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
