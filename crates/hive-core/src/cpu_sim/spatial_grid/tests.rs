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
        assert_eq!(p_serial.len(), p_par.len());
        for (ps, pp) in p_serial.iter().zip(p_par.iter()) {
            assert_eq!(bytemuck::bytes_of(ps), bytemuck::bytes_of(pp));
        }
        for (as_, ap) in a_serial.iter().zip(a_par.iter()) {
            assert_eq!(bytemuck::bytes_of(as_), bytemuck::bytes_of(ap));
        }
    }
}
