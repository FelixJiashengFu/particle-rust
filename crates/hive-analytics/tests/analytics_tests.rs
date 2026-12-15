#![allow(clippy::too_many_lines)]

use std::f32::consts::SQRT_2;

use hive_analytics::{
    compute_order_metrics, compute_order_metrics_with_options, compute_rdf, compute_thermo,
    compute_velocity_histogram, dbscan_clusters, density_profile, detect_bonds, write_clusters_csv,
    write_density_profile_csv, write_extended_xyz, write_msd_csv, write_order_history_csv,
    write_rdf_csv, write_structure_factor_csv, write_summary_json, write_thermo_csv,
    write_velocity_csv, ClusterOptions, DensityProfile, MsdPoint, MsdTracker, OrderKind,
    OrderMetrics, OrderOptions, RdfResult, StructureFactor, ThermoHistory, ThermoPoint,
    VelocityHistogram,
};
use hive_core::{
    BondRule, BondStyle, BoundaryMode, BoxSize, ParticleDef, ParticleSnapshot, SimulationConfig,
    SpeciesSpec,
};

struct TestRng(u64);

impl TestRng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn gen_range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }

    fn normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

fn make_empty_snapshot(
    is_3d: bool,
    boundary: BoundaryMode,
    box_size: [f32; 3],
) -> ParticleSnapshot {
    ParticleSnapshot {
        positions: Vec::new(),
        velocities: Vec::new(),
        forces: Vec::new(),
        potential_energies: Vec::new(),
        unwrapped_positions: Vec::new(),
        types: Vec::new(),
        orig_ids: Vec::new(),
        local_counts: Vec::new(),
        cluster_ids: None,
        step: 0,
        sim_time: 0.0,
        box_size,
        is_3d,
        boundary,
        species_names: vec!["A".to_string()].into(),
        species_masses: vec![1.0].into(),
        species_radii: vec![0.5].into(),
    }
}

fn make_snapshot_from_positions(
    positions: Vec<[f32; 3]>,
    is_3d: bool,
    boundary: BoundaryMode,
    box_size: [f32; 3],
) -> ParticleSnapshot {
    let n = positions.len();
    let mut snap = make_empty_snapshot(is_3d, boundary, box_size);
    snap.unwrapped_positions = positions.clone();
    snap.positions = positions;
    snap.velocities = vec![[0.0; 3]; n];
    snap.forces = vec![[0.0; 3]; n];
    snap.potential_energies = vec![0.0; n];
    snap.types = vec![0; n];
    snap.orig_ids = (0..n as u32).collect();
    snap.local_counts = vec![0.0; n];
    snap
}

fn default_test_config(
    is_3d: bool,
    boundary: BoundaryMode,
    box_size: [f32; 3],
) -> SimulationConfig {
    let mut cfg = SimulationConfig::default();
    cfg.simulation.three_dimensions = is_3d;
    cfg.simulation.boundary = boundary;
    cfg.simulation.size = BoxSize {
        width: box_size[0],
        height: box_size[1],
        depth: box_size[2],
    };
    cfg.particles = vec![SpeciesSpec {
        name: "Alpha".to_string(),
        def: ParticleDef::default(),
    }];
    cfg
}

#[test]
fn test_order_2d_square_and_hex_lattices() {
    // 1) 2D ideal square lattice (10x10, spacing = 2.0, PBC)
    let a = 2.0f32;
    let nx = 10usize;
    let ny = 10usize;
    let mut sq_pos = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        for ix in 0..nx {
            sq_pos.push([ix as f32 * a + 1.0, iy as f32 * a + 1.0, 0.0]);
        }
    }
    let sq_snap = make_snapshot_from_positions(
        sq_pos,
        false,
        BoundaryMode::Periodic,
        [nx as f32 * a, ny as f32 * a, 0.0],
    );
    let sq_order = compute_order_metrics(&sq_snap, None);
    assert!(
        sq_order.psi4_global > 0.99,
        "expected psi4_global > 0.99 for square lattice, got {}",
        sq_order.psi4_global
    );
    assert!(
        sq_order.psi6_global < 0.05,
        "expected psi6_global < 0.05 for square lattice, got {}",
        sq_order.psi6_global
    );

    // 2) 2D ideal hexagonal (triangular) lattice (10x10, even ny for PBC!)
    let mut hex_pos = Vec::with_capacity(nx * ny);
    let row_h = a * (3.0f32).sqrt() * 0.5;
    for iy in 0..ny {
        let x_off = if iy % 2 == 1 { 0.5 * a } else { 0.0 };
        for ix in 0..nx {
            hex_pos.push([ix as f32 * a + x_off + 0.5, iy as f32 * row_h + 0.5, 0.0]);
        }
    }
    let hex_snap = make_snapshot_from_positions(
        hex_pos,
        false,
        BoundaryMode::Periodic,
        [nx as f32 * a, ny as f32 * row_h, 0.0],
    );
    let hex_order = compute_order_metrics(&hex_snap, None);
    assert!(
        hex_order.psi6_global > 0.99,
        "expected psi6_global > 0.99 for hex lattice, got {}",
        hex_order.psi6_global
    );
    assert!(
        hex_order.psi4_global < 0.05,
        "expected psi4_global < 0.05 for hex lattice, got {}",
        hex_order.psi4_global
    );
}

#[test]
fn test_order_3d_tetrahedral_and_fcc_and_orig_id_remap() {
    // 1) Isolated 5-atom regular tetrahedral cluster (center + 4 vertices)
    let r_bond = 2.0f32;
    let s = r_bond / (3.0f32).sqrt();
    let c = [50.0, 50.0, 50.0];
    let tet_pos = vec![
        c,
        [c[0] + s, c[1] + s, c[2] + s],
        [c[0] + s, c[1] - s, c[2] - s],
        [c[0] - s, c[1] + s, c[2] - s],
        [c[0] - s, c[1] - s, c[2] + s],
    ];
    let mut tet_snap =
        make_snapshot_from_positions(tet_pos, true, BoundaryMode::SoftWall, [100.0, 100.0, 100.0]);
    // Permute orig_ids to test by_orig_id remapping
    tet_snap.orig_ids = vec![4, 1, 3, 0, 2];
    let tet_order = compute_order_metrics(&tet_snap, Some(2.5));
    let expected_tet_q4 = (21.0f32).sqrt() / 9.0; // ~0.509175
    let expected_tet_q6 = 0.628_539_4f32;
    assert!(
        (tet_order.per_particle_q4[0] - expected_tet_q4).abs() < 1e-4,
        "tetrahedral center q4: got {}, expected {}",
        tet_order.per_particle_q4[0],
        expected_tet_q4
    );
    assert!(
        (tet_order.per_particle_q6[0] - expected_tet_q6).abs() < 1e-4,
        "tetrahedral center q6: got {}, expected {}",
        tet_order.per_particle_q6[0],
        expected_tet_q6
    );
    let q6_remapped = tet_order.by_orig_id(&tet_snap, OrderKind::Q6);
    assert!((q6_remapped[4] - tet_order.per_particle_q6[0]).abs() < 1e-6);

    // 2) Periodic 3D diamond lattice (2x2x2 unit cells = 64 atoms, every atom has 4 tet bonds)
    let a_dia = 4.0f32;
    let basis = [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
        [0.25, 0.25, 0.25],
        [0.25, 0.75, 0.75],
        [0.75, 0.25, 0.75],
        [0.75, 0.75, 0.25],
    ];
    let mut dia_pos = Vec::new();
    for iz in 0..2 {
        for iy in 0..2 {
            for ix in 0..2 {
                for b in &basis {
                    dia_pos.push([
                        (ix as f32 + b[0]) * a_dia,
                        (iy as f32 + b[1]) * a_dia,
                        (iz as f32 + b[2]) * a_dia,
                    ]);
                }
            }
        }
    }
    let dia_snap = make_snapshot_from_positions(
        dia_pos,
        true,
        BoundaryMode::Periodic,
        [2.0 * a_dia, 2.0 * a_dia, 2.0 * a_dia],
    );
    let dia_order = compute_order_metrics(&dia_snap, None);
    assert!(
        (dia_order.q4_global - expected_tet_q4).abs() < 1e-4,
        "diamond q4_global: got {}, expected {}",
        dia_order.q4_global,
        expected_tet_q4
    );
    assert!(
        (dia_order.q6_global - expected_tet_q6).abs() < 1e-4,
        "diamond q6_global: got {}, expected {}",
        dia_order.q6_global,
        expected_tet_q6
    );

    // 3) 3D FCC 13-atom cluster + periodic 4x4x4 FCC crystal (256 atoms)
    let fcc_nn = SQRT_2; // for conventional cell a = 2.0
    let mut fcc_cluster = vec![[50.0, 50.0, 50.0]];
    for (dx, dy, dz) in [
        (1.0, 1.0, 0.0),
        (1.0, -1.0, 0.0),
        (-1.0, 1.0, 0.0),
        (-1.0, -1.0, 0.0),
        (1.0, 0.0, 1.0),
        (1.0, 0.0, -1.0),
        (-1.0, 0.0, 1.0),
        (-1.0, 0.0, -1.0),
        (0.0, 1.0, 1.0),
        (0.0, 1.0, -1.0),
        (0.0, -1.0, 1.0),
        (0.0, -1.0, -1.0),
    ] {
        fcc_cluster.push([50.0 + dx, 50.0 + dy, 50.0 + dz]);
    }
    let fcc_cluster_snap = make_snapshot_from_positions(
        fcc_cluster,
        true,
        BoundaryMode::SoftWall,
        [100.0, 100.0, 100.0],
    );
    let fcc_c_order = compute_order_metrics(&fcc_cluster_snap, Some(fcc_nn * 1.2));
    assert!((fcc_c_order.per_particle_q4[0] - 0.190_941).abs() < 1e-4);
    assert!((fcc_c_order.per_particle_q6[0] - 0.574_524).abs() < 1e-4);

    let a_fcc = 2.0f32;
    let fcc_basis = [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
    ];
    let mut fcc_pos = Vec::new();
    for iz in 0..4 {
        for iy in 0..4 {
            for ix in 0..4 {
                for b in &fcc_basis {
                    fcc_pos.push([
                        (ix as f32 + b[0]) * a_fcc,
                        (iy as f32 + b[1]) * a_fcc,
                        (iz as f32 + b[2]) * a_fcc,
                    ]);
                }
            }
        }
    }
    let fcc_snap = make_snapshot_from_positions(
        fcc_pos,
        true,
        BoundaryMode::Periodic,
        [4.0 * a_fcc, 4.0 * a_fcc, 4.0 * a_fcc],
    );
    let fcc_order = compute_order_metrics(&fcc_snap, None);
    assert!(
        (fcc_order.q4_global - 0.190_941).abs() < 1e-4,
        "FCC q4_global: got {}",
        fcc_order.q4_global
    );
    assert!(
        (fcc_order.q6_global - 0.574_524).abs() < 1e-4,
        "FCC q6_global: got {}",
        fcc_order.q6_global
    );

    // Species filter excludes all unmatched species cleanly
    let filtered = compute_order_metrics_with_options(
        &fcc_snap,
        &OrderOptions {
            cutoff: None,
            species_filter: Some(vec![99]),
            ..Default::default()
        },
    );
    assert_eq!(filtered.q6_global, 0.0);
}

#[test]
fn test_order_dimer_gases_2d_and_3d() {
    let mut rng = TestRng::new(12345);

    // 1) 2D dimer gas: 100 well-separated dimers on a 10x10 coarse grid (cell = 20, bond = 2.0)
    let mut pos_2d = Vec::with_capacity(200);
    for iy in 0..10 {
        for ix in 0..10 {
            let cx = ix as f32 * 20.0 + 10.0;
            let cy = iy as f32 * 20.0 + 10.0;
            let theta = rng.gen_range(0.0, std::f32::consts::TAU);
            let dx = 1.0 * theta.cos();
            let dy = 1.0 * theta.sin();
            pos_2d.push([cx - dx, cy - dy, 0.0]);
            pos_2d.push([cx + dx, cy + dy, 0.0]);
        }
    }
    let snap_2d =
        make_snapshot_from_positions(pos_2d, false, BoundaryMode::Periodic, [200.0, 200.0, 0.0]);
    let ord_2d = compute_order_metrics(&snap_2d, None);
    assert!(
        ord_2d.psi4_global < 1e-6 && ord_2d.psi6_global < 1e-6,
        "2D dimer gas should have ~0 global order, got psi4={}, psi6={}",
        ord_2d.psi4_global,
        ord_2d.psi6_global
    );
    assert!(
        ord_2d.psi4_local_mean < 1e-6 && ord_2d.psi6_local_mean < 1e-6,
        "2D dimer gas should have ~0 local mean with default min_neighbors=3"
    );
    assert_eq!(ord_2d.qualified_fraction, 0.0);
    assert!((ord_2d.mean_neighbors - 1.0).abs() < 1e-4);
    assert!(ord_2d.cutoff_used > 2.0);
    assert!(ord_2d.per_particle_psi6.iter().all(|&v| v == 0.0));

    // Configurable min_neighbors = 1 allows single-neighbor dimers to contribute locally,
    // while phase-coherent global aggregation still suppresses random orientations.
    let ord_2d_min1 = compute_order_metrics_with_options(
        &snap_2d,
        &OrderOptions {
            cutoff: Some(3.0),
            species_filter: None,
            min_neighbors: 1,
        },
    );
    assert!((ord_2d_min1.qualified_fraction - 1.0).abs() < 1e-6);
    assert!((ord_2d_min1.psi6_local_mean - 1.0).abs() < 1e-4);
    assert!(
        ord_2d_min1.psi6_global < 0.20,
        "random-orientation dimers should cancel coherently even at min_neighbors=1, got {}",
        ord_2d_min1.psi6_global
    );

    // 2) 3D dimer gas: 64 well-separated dimers on a 4x4x4 coarse grid (cell = 20, bond = 2.0)
    let mut pos_3d = Vec::with_capacity(128);
    for iz in 0..4 {
        for iy in 0..4 {
            for ix in 0..4 {
                let cx = ix as f32 * 20.0 + 10.0;
                let cy = iy as f32 * 20.0 + 10.0;
                let cz = iz as f32 * 20.0 + 10.0;
                let z = rng.gen_range(-1.0, 1.0);
                let phi = rng.gen_range(0.0, std::f32::consts::TAU);
                let r_xy = (1.0 - z * z).max(0.0).sqrt();
                let dx = r_xy * phi.cos();
                let dy = r_xy * phi.sin();
                let dz = z;
                pos_3d.push([cx - dx, cy - dy, cz - dz]);
                pos_3d.push([cx + dx, cy + dy, cz + dz]);
            }
        }
    }
    let snap_3d =
        make_snapshot_from_positions(pos_3d, true, BoundaryMode::Periodic, [80.0, 80.0, 80.0]);
    let ord_3d = compute_order_metrics(&snap_3d, None);
    assert!(
        ord_3d.q4_global < 1e-6 && ord_3d.q6_global < 1e-6,
        "3D dimer gas should have ~0 global order, got q4={}, q6={}",
        ord_3d.q4_global,
        ord_3d.q6_global
    );
    assert!(ord_3d.q4_local_mean < 1e-6 && ord_3d.q6_local_mean < 1e-6);
    assert_eq!(ord_3d.qualified_fraction, 0.0);
    assert!((ord_3d.mean_neighbors - 1.0).abs() < 1e-4);
}

#[test]
fn test_order_random_liquids_2d_and_3d() {
    let mut rng = TestRng::new(2026);

    // 2D dense random liquid
    let n = 1000;
    let pos_2d: Vec<[f32; 3]> = (0..n)
        .map(|_| [rng.gen_range(0.0, 35.0), rng.gen_range(0.0, 35.0), 0.0])
        .collect();
    let snap_2d =
        make_snapshot_from_positions(pos_2d, false, BoundaryMode::Periodic, [35.0, 35.0, 0.0]);
    let ord_2d = compute_order_metrics(&snap_2d, Some(2.5));
    assert!(
        ord_2d.psi4_global < 0.10 && ord_2d.psi6_global < 0.10,
        "2D random liquid should have near-zero global order, got psi4={}, psi6={}",
        ord_2d.psi4_global,
        ord_2d.psi6_global
    );
    assert!(ord_2d.cutoff_used > 0.0 && ord_2d.mean_neighbors > 3.0);
    assert!(ord_2d.qualified_fraction > 0.5);

    // 3D dense random liquid
    let pos_3d: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.gen_range(0.0, 15.0),
                rng.gen_range(0.0, 15.0),
                rng.gen_range(0.0, 15.0),
            ]
        })
        .collect();
    let snap_3d =
        make_snapshot_from_positions(pos_3d, true, BoundaryMode::Periodic, [15.0, 15.0, 15.0]);
    let ord_3d = compute_order_metrics(&snap_3d, Some(2.5));
    assert!(
        ord_3d.q4_global < 0.10 && ord_3d.q6_global < 0.10,
        "3D random liquid should have near-zero global order, got q4={}, q6={}",
        ord_3d.q4_global,
        ord_3d.q6_global
    );
    assert!(ord_3d.cutoff_used > 0.0 && ord_3d.mean_neighbors > 3.0);
    assert!(ord_3d.qualified_fraction > 0.5);
}

#[test]
fn test_order_misaligned_2d_polycrystal() {
    // Two equal hexagonal domains rotated by 30 deg (pi/6) so their psi6 phases are opposite (+1 vs -1).
    let a = 2.0f32;
    let row_h = a * (3.0f32).sqrt() * 0.5;
    let nx = 8usize;
    let ny = 8usize;

    let mut base_grain = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        let x_off = if iy % 2 == 1 { 0.5 * a } else { 0.0 };
        for ix in 0..nx {
            base_grain.push([
                ix as f32 * a + x_off - (nx as f32 * a * 0.5),
                iy as f32 * row_h - (ny as f32 * row_h * 0.5),
            ]);
        }
    }

    let angle = std::f32::consts::FRAC_PI_6; // 30 degrees => 6 * angle = pi => e^(i*6*angle) = -1
    let (s, c) = angle.sin_cos();

    let mut positions = Vec::with_capacity(2 * base_grain.len());
    // Grain 1 centered at (30, 50)
    for &[x, y] in &base_grain {
        positions.push([30.0 + x, 50.0 + y, 0.0]);
    }
    // Grain 2 centered at (70, 50), rotated by 30 deg
    for &[x, y] in &base_grain {
        let rx = c * x - s * y;
        let ry = s * x + c * y;
        positions.push([70.0 + rx, 50.0 + ry, 0.0]);
    }

    let snap = make_snapshot_from_positions(
        positions,
        false,
        BoundaryMode::SoftWall,
        [100.0, 100.0, 0.0],
    );
    let ord = compute_order_metrics(&snap, Some(2.4));
    assert!(
        ord.psi6_global < 0.05,
        "misaligned 2D polycrystal should have low psi6_global, got {}",
        ord.psi6_global
    );
    assert!(
        ord.psi6_local_mean > 0.85,
        "misaligned 2D polycrystal should have high psi6_local_mean, got {}",
        ord.psi6_local_mean
    );
    assert!(ord.qualified_fraction > 0.90);
}

#[test]
fn test_order_serde_backward_compatibility() {
    let legacy_opts_json = r#"{"cutoff": 2.5, "species_filter": null}"#;
    let opts: OrderOptions =
        serde_json::from_str(legacy_opts_json).expect("deserialize legacy OrderOptions");
    assert_eq!(opts.cutoff, Some(2.5));
    assert_eq!(opts.species_filter, None);
    assert_eq!(opts.min_neighbors, 3);

    let legacy_metrics_json = r#"{
        "psi4_global": 0.1,
        "psi6_global": 0.2,
        "q4_global": 0.3,
        "q6_global": 0.4,
        "per_particle_psi4": [0.1],
        "per_particle_psi6": [0.2],
        "per_particle_q4": [0.3],
        "per_particle_q6": [0.4]
    }"#;
    let metrics: hive_analytics::OrderMetrics =
        serde_json::from_str(legacy_metrics_json).expect("deserialize legacy OrderMetrics");
    assert!((metrics.psi6_global - 0.2).abs() < 1e-6);
    assert_eq!(metrics.psi4_local_mean, 0.0);
    assert_eq!(metrics.psi6_local_mean, 0.0);
    assert_eq!(metrics.q4_local_mean, 0.0);
    assert_eq!(metrics.q6_local_mean, 0.0);
    assert_eq!(metrics.cutoff_used, 0.0);
    assert_eq!(metrics.qualified_fraction, 0.0);
    assert_eq!(metrics.mean_neighbors, 0.0);
}

#[test]
fn test_rdf_uniform_random_gas_2d_and_3d_and_sampled() {
    let mut rng = TestRng::new(42);

    // 2D uniform gas (4000 particles in 100x100 PBC)
    let n_2d = 4000;
    let pos_2d: Vec<[f32; 3]> = (0..n_2d)
        .map(|_| [rng.gen_range(0.0, 100.0), rng.gen_range(0.0, 100.0), 0.0])
        .collect();
    let mut snap_2d =
        make_snapshot_from_positions(pos_2d, false, BoundaryMode::Periodic, [100.0, 100.0, 0.0]);
    snap_2d.species_names = vec!["GasA".to_string(), "GasB".to_string()].into();
    snap_2d.species_masses = vec![1.0, 1.0].into();
    snap_2d.species_radii = vec![0.5, 0.5].into();
    snap_2d.types = (0..n_2d).map(|i| (i % 2) as u32).collect();
    let cfg_2d = default_test_config(false, BoundaryMode::Periodic, [100.0, 100.0, 0.0]);
    let rdf_2d = compute_rdf(&snap_2d, &cfg_2d, 12.0, 24);
    assert_eq!(rdf_2d.r_bins.len(), 24);
    assert_eq!(rdf_2d.pair_gr.len(), 3); // GasA-GasA, GasA-GasB, GasB-GasB
    for &g in &rdf_2d.total_gr[4..] {
        assert!(
            (g - 1.0).abs() < 0.08,
            "2D uniform gas g(r) expected near 1.0, got {g}"
        );
    }
    for (_, pair_vals) in &rdf_2d.pair_gr {
        for &g in &pair_vals[6..] {
            assert!(
                (g - 1.0).abs() < 0.12,
                "2D uniform gas pair g(r) expected near 1.0, got {g}"
            );
        }
    }

    // 3D uniform gas with N > 8000 (tests center sampling cap and 3D shell normalization)
    let n_3d = 9500;
    let pos_3d: Vec<[f32; 3]> = (0..n_3d)
        .map(|_| {
            [
                rng.gen_range(0.0, 50.0),
                rng.gen_range(0.0, 50.0),
                rng.gen_range(0.0, 50.0),
            ]
        })
        .collect();
    let snap_3d =
        make_snapshot_from_positions(pos_3d, true, BoundaryMode::Periodic, [50.0, 50.0, 50.0]);
    let cfg_3d = default_test_config(true, BoundaryMode::Periodic, [50.0, 50.0, 50.0]);
    let rdf_3d = compute_rdf(&snap_3d, &cfg_3d, 10.0, 20);
    assert_eq!(rdf_3d.r_bins.len(), 20);
    for &g in &rdf_3d.total_gr[5..] {
        assert!(
            (g - 1.0).abs() < 0.08,
            "3D uniform gas g(r) expected near 1.0, got {g}"
        );
    }
}

fn brute_force_rdf(
    snapshot: &ParticleSnapshot,
    config: &SimulationConfig,
    r_max: f32,
    bins: usize,
) -> hive_analytics::RdfResult {
    use std::f64::consts::PI;

    let n = snapshot.len();
    if n < 2 || bins == 0 || r_max <= 0.0 || !r_max.is_finite() {
        return hive_analytics::RdfResult {
            r_bins: Vec::new(),
            total_gr: Vec::new(),
            pair_gr: Vec::new(),
        };
    }

    let is_finite_pos = |pos: [f32; 3]| -> bool {
        pos[0].is_finite() && pos[1].is_finite() && (!snapshot.is_3d || pos[2].is_finite())
    };

    let max_type = snapshot
        .types
        .iter()
        .copied()
        .max()
        .map_or(0, |t| t as usize + 1);
    let num_species = snapshot
        .species_names
        .len()
        .max(config.species_count())
        .max(max_type)
        .max(1);

    let species_names: Vec<String> = (0..num_species)
        .map(|i| {
            snapshot
                .species_names
                .get(i)
                .or_else(|| config.particles.get(i).map(|s| &s.name))
                .cloned()
                .unwrap_or_else(|| format!("S{i}"))
        })
        .collect();

    let mut total_species_counts = vec![0usize; num_species];
    for &t in &snapshot.types {
        if (t as usize) < num_species {
            total_species_counts[t as usize] += 1;
        }
    }

    const MAX_CENTERS: usize = 8000;
    let centers: Vec<usize> = if n <= MAX_CENTERS {
        (0..n).collect()
    } else {
        (0..MAX_CENTERS).map(|k| (k * n) / MAX_CENTERS).collect()
    };

    let mut sampled_species_counts = vec![0usize; num_species];
    let mut valid_centers = 0usize;
    for &idx in &centers {
        if is_finite_pos(snapshot.positions[idx]) {
            valid_centers += 1;
            let sp = snapshot.types.get(idx).copied().unwrap_or(0) as usize;
            if sp < num_species {
                sampled_species_counts[sp] += 1;
            }
        }
    }

    let num_pairs = num_species * (num_species + 1) / 2;
    let pair_slot = |a: usize, b: usize| -> usize {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        lo * num_species - (lo * (lo.saturating_sub(1))) / 2 + (hi - lo)
    };

    let dr = r_max as f64 / bins as f64;
    let r_max_sq = (r_max as f64) * (r_max as f64);

    let mut total_hist = vec![0u64; bins];
    let mut pair_hists = vec![vec![0u64; bins]; num_pairs];

    for &i in &centers {
        let pos_i = snapshot.positions[i];
        if !is_finite_pos(pos_i) {
            continue;
        }
        let type_i = snapshot.types.get(i).copied().unwrap_or(0) as usize;
        for (j, &pos_j) in snapshot.positions.iter().enumerate() {
            if j == i || !is_finite_pos(pos_j) {
                continue;
            }
            let delta = snapshot.min_image_delta(pos_j, pos_i);
            let d2 = (delta[0] as f64) * (delta[0] as f64)
                + (delta[1] as f64) * (delta[1] as f64)
                + if snapshot.is_3d {
                    (delta[2] as f64) * (delta[2] as f64)
                } else {
                    0.0
                };
            if d2 >= r_max_sq || !d2.is_finite() {
                continue;
            }
            let r = d2.sqrt();
            let bin = ((r / dr).floor() as usize).min(bins - 1);
            total_hist[bin] += 1;
            let type_j = snapshot.types.get(j).copied().unwrap_or(0) as usize;
            if type_i < num_species && type_j < num_species {
                let slot = pair_slot(type_i, type_j);
                pair_hists[slot][bin] += 1;
            }
        }
    }

    let w = snapshot.box_size[0];
    let h = snapshot.box_size[1];
    let d = snapshot.box_size[2];
    let vol = if w > 0.0 && h > 0.0 && (!snapshot.is_3d || d > 0.0) {
        if snapshot.is_3d {
            (w * h * d) as f64
        } else {
            (w * h) as f64
        }
    } else {
        config.simulation.size.volume(snapshot.is_3d).max(1e-6) as f64
    };
    let rho_total = n as f64 / vol.max(1e-9);
    let m_total = valid_centers as f64;

    let mut r_bins = Vec::with_capacity(bins);
    let mut shell_vols = Vec::with_capacity(bins);
    for b in 0..bins {
        let r_lo = b as f64 * dr;
        let r_hi = (b + 1) as f64 * dr;
        let r_mid = 0.5 * (r_lo + r_hi);
        r_bins.push(r_mid as f32);
        let shell = if snapshot.is_3d {
            (4.0 / 3.0) * PI * (r_hi.powi(3) - r_lo.powi(3))
        } else {
            2.0 * PI * r_mid * dr
        };
        shell_vols.push(shell);
    }

    let total_gr: Vec<f32> = (0..bins)
        .map(|b| {
            let expected = m_total * rho_total * shell_vols[b];
            if expected > 1e-12 {
                (total_hist[b] as f64 / expected) as f32
            } else {
                0.0
            }
        })
        .collect();

    let mut pair_gr = Vec::with_capacity(num_pairs);
    for a in 0..num_species {
        for b in a..num_species {
            let slot = pair_slot(a, b);
            let hist = &pair_hists[slot];
            let pair_factor = if a == b {
                (sampled_species_counts[a] as f64) * (total_species_counts[a] as f64)
                    / vol.max(1e-9)
            } else {
                ((sampled_species_counts[a] as f64) * (total_species_counts[b] as f64)
                    + (sampled_species_counts[b] as f64) * (total_species_counts[a] as f64))
                    / vol.max(1e-9)
            };
            let gr: Vec<f32> = (0..bins)
                .map(|bin| {
                    let expected = pair_factor * shell_vols[bin];
                    if expected > 1e-12 {
                        (hist[bin] as f64 / expected) as f32
                    } else {
                        0.0
                    }
                })
                .collect();
            let label = format!("{}-{}", species_names[a], species_names[b]);
            pair_gr.push((label, gr));
        }
    }

    hive_analytics::RdfResult {
        r_bins,
        total_gr,
        pair_gr,
    }
}

fn assert_rdf_eq(
    actual: &hive_analytics::RdfResult,
    expected: &hive_analytics::RdfResult,
    label: &str,
) {
    assert_eq!(actual.r_bins, expected.r_bins, "{label}: r_bins mismatch");
    assert_eq!(
        actual.total_gr.len(),
        expected.total_gr.len(),
        "{label}: total_gr len mismatch"
    );
    for (idx, (a, e)) in actual
        .total_gr
        .iter()
        .zip(expected.total_gr.iter())
        .enumerate()
    {
        assert!(
            (a - e).abs() <= 1e-6,
            "{label}: total_gr[{idx}] mismatch: got {a}, expected {e}"
        );
    }
    assert_eq!(
        actual.pair_gr.len(),
        expected.pair_gr.len(),
        "{label}: pair_gr len mismatch"
    );
    for ((name_a, vals_a), (name_e, vals_e)) in actual.pair_gr.iter().zip(expected.pair_gr.iter()) {
        assert_eq!(name_a, name_e, "{label}: pair name mismatch");
        for (idx, (a, e)) in vals_a.iter().zip(vals_e.iter()).enumerate() {
            assert!(
                (a - e).abs() <= 1e-6,
                "{label}: pair_gr[{name_a}][{idx}] mismatch: got {a}, expected {e}"
            );
        }
    }
}

#[test]
fn test_rdf_matches_brute_force_reference() {
    let mut rng = TestRng::new(2026);

    // 1) 2D Periodic multi-species (n <= 8000, default 0.45 * box_min cutoff)
    let box_2d = [40.0, 35.0, 0.0];
    let n_2d = 700;
    let pos_2d: Vec<[f32; 3]> = (0..n_2d)
        .map(|_| {
            [
                rng.gen_range(0.0, box_2d[0]),
                rng.gen_range(0.0, box_2d[1]),
                0.0,
            ]
        })
        .collect();
    let mut snap_2d = make_snapshot_from_positions(pos_2d, false, BoundaryMode::Periodic, box_2d);
    snap_2d.species_names = vec!["A".into(), "B".into(), "C".into()].into();
    snap_2d.types = (0..n_2d).map(|i| (i % 3) as u32).collect();
    let cfg_2d = default_test_config(false, BoundaryMode::Periodic, box_2d);
    let r_max_2d = 0.45 * box_2d[0].min(box_2d[1]);
    assert_rdf_eq(
        &compute_rdf(&snap_2d, &cfg_2d, r_max_2d, 40),
        &brute_force_rdf(&snap_2d, &cfg_2d, r_max_2d, 40),
        "2D Periodic multi-species",
    );

    // 2) 3D Periodic multi-species (n <= 8000, default 0.45 * box_min cutoff)
    let box_3d = [25.0, 22.0, 20.0];
    let n_3d = 750;
    let pos_3d: Vec<[f32; 3]> = (0..n_3d)
        .map(|_| {
            [
                rng.gen_range(0.0, box_3d[0]),
                rng.gen_range(0.0, box_3d[1]),
                rng.gen_range(0.0, box_3d[2]),
            ]
        })
        .collect();
    let mut snap_3d = make_snapshot_from_positions(pos_3d, true, BoundaryMode::Periodic, box_3d);
    snap_3d.species_names = vec!["O".into(), "H".into()].into();
    snap_3d.types = (0..n_3d).map(|i| (i % 2) as u32).collect();
    let cfg_3d = default_test_config(true, BoundaryMode::Periodic, box_3d);
    let r_max_3d = 0.45 * box_3d[0].min(box_3d[1]).min(box_3d[2]);
    assert_rdf_eq(
        &compute_rdf(&snap_3d, &cfg_3d, r_max_3d, 30),
        &brute_force_rdf(&snap_3d, &cfg_3d, r_max_3d, 30),
        "3D Periodic multi-species",
    );

    // 3) 2D SoftWall multi-species (including slightly out-of-box coords)
    let pos_sw2: Vec<[f32; 3]> = (0..600)
        .map(|_| [rng.gen_range(-2.0, 32.0), rng.gen_range(-2.0, 32.0), 0.0])
        .collect();
    let mut snap_sw2 =
        make_snapshot_from_positions(pos_sw2, false, BoundaryMode::SoftWall, [30.0, 30.0, 0.0]);
    snap_sw2.species_names = vec!["X".into(), "Y".into()].into();
    snap_sw2.types = (0..600).map(|i| (i % 2) as u32).collect();
    let cfg_sw2 = default_test_config(false, BoundaryMode::SoftWall, [30.0, 30.0, 0.0]);
    assert_rdf_eq(
        &compute_rdf(&snap_sw2, &cfg_sw2, 13.5, 25),
        &brute_force_rdf(&snap_sw2, &cfg_sw2, 13.5, 25),
        "2D SoftWall multi-species",
    );

    // 4) 3D SoftWall multi-species
    let pos_sw3: Vec<[f32; 3]> = (0..650)
        .map(|_| {
            [
                rng.gen_range(-1.0, 21.0),
                rng.gen_range(-1.0, 21.0),
                rng.gen_range(-1.0, 21.0),
            ]
        })
        .collect();
    let mut snap_sw3 =
        make_snapshot_from_positions(pos_sw3, true, BoundaryMode::SoftWall, [20.0, 20.0, 20.0]);
    snap_sw3.species_names = vec!["P".into(), "Q".into()].into();
    snap_sw3.types = (0..650).map(|i| (i % 2) as u32).collect();
    let cfg_sw3 = default_test_config(true, BoundaryMode::SoftWall, [20.0, 20.0, 20.0]);
    assert_rdf_eq(
        &compute_rdf(&snap_sw3, &cfg_sw3, 9.0, 25),
        &brute_force_rdf(&snap_sw3, &cfg_sw3, 9.0, 25),
        "3D SoftWall multi-species",
    );

    // 5) Small snapshot (n < 256) with non-finite positions mixed in
    let mut pos_nf: Vec<[f32; 3]> = (0..120)
        .map(|_| {
            [
                rng.gen_range(0.0, 15.0),
                rng.gen_range(0.0, 15.0),
                rng.gen_range(0.0, 15.0),
            ]
        })
        .collect();
    pos_nf[10] = [f32::NAN, 5.0, 5.0];
    pos_nf[50] = [3.0, f32::INFINITY, 2.0];
    pos_nf[99] = [1.0, 2.0, f32::NEG_INFINITY];
    let mut snap_nf =
        make_snapshot_from_positions(pos_nf, true, BoundaryMode::Periodic, [15.0, 15.0, 15.0]);
    snap_nf.species_names = vec!["A".into(), "B".into()].into();
    snap_nf.types = (0..120).map(|i| (i % 2) as u32).collect();
    let cfg_nf = default_test_config(true, BoundaryMode::Periodic, [15.0, 15.0, 15.0]);
    assert_rdf_eq(
        &compute_rdf(&snap_nf, &cfg_nf, 6.75, 20),
        &brute_force_rdf(&snap_nf, &cfg_nf, 6.75, 20),
        "3D Periodic small with non-finite positions",
    );

    // 6) Large snapshot (n > 8000, sampled centers path) with multi-species
    let n_large = 8200;
    let pos_large: Vec<[f32; 3]> = (0..n_large)
        .map(|_| {
            [
                rng.gen_range(0.0, 40.0),
                rng.gen_range(0.0, 40.0),
                rng.gen_range(0.0, 40.0),
            ]
        })
        .collect();
    let mut snap_large =
        make_snapshot_from_positions(pos_large, true, BoundaryMode::Periodic, [40.0, 40.0, 40.0]);
    snap_large.species_names = vec!["A".into(), "B".into()].into();
    snap_large.types = (0..n_large).map(|i| (i % 2) as u32).collect();
    let cfg_large = default_test_config(true, BoundaryMode::Periodic, [40.0, 40.0, 40.0]);
    assert_rdf_eq(
        &compute_rdf(&snap_large, &cfg_large, 8.0, 20),
        &brute_force_rdf(&snap_large, &cfg_large, 8.0, 20),
        "3D Periodic n > 8000 sampled centers",
    );
}

#[test]
fn test_rdf_default_cutoff_runtime() {
    let mut rng = TestRng::new(777);

    let n = 5000;
    let box_3d = [40.0, 40.0, 40.0];
    let pos_3d: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.gen_range(0.0, box_3d[0]),
                rng.gen_range(0.0, box_3d[1]),
                rng.gen_range(0.0, box_3d[2]),
            ]
        })
        .collect();
    let snap_3d = make_snapshot_from_positions(pos_3d, true, BoundaryMode::Periodic, box_3d);
    let cfg_3d = default_test_config(true, BoundaryMode::Periodic, box_3d);
    let r_max_3d = 0.45 * box_3d[0];

    let t0 = std::time::Instant::now();
    let rdf_3d = compute_rdf(&snap_3d, &cfg_3d, r_max_3d, 50);
    let elapsed_3d = t0.elapsed();
    eprintln!(
        "compute_rdf 3D Periodic (N={n}, r_max={r_max_3d}): {:.2} ms",
        elapsed_3d.as_secs_f64() * 1000.0
    );
    assert_eq!(rdf_3d.total_gr.len(), 50);
    assert!(rdf_3d.total_gr.iter().all(|v| v.is_finite()));

    let box_2d = [100.0, 100.0, 0.0];
    let pos_2d: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.gen_range(0.0, box_2d[0]),
                rng.gen_range(0.0, box_2d[1]),
                0.0,
            ]
        })
        .collect();
    let snap_2d = make_snapshot_from_positions(pos_2d, false, BoundaryMode::Periodic, box_2d);
    let cfg_2d = default_test_config(false, BoundaryMode::Periodic, box_2d);
    let r_max_2d = 0.45 * box_2d[0];

    let t1 = std::time::Instant::now();
    let rdf_2d = compute_rdf(&snap_2d, &cfg_2d, r_max_2d, 50);
    let elapsed_2d = t1.elapsed();
    eprintln!(
        "compute_rdf 2D Periodic (N={n}, r_max={r_max_2d}): {:.2} ms",
        elapsed_2d.as_secs_f64() * 1000.0
    );
    assert_eq!(rdf_2d.total_gr.len(), 50);
    assert!(rdf_2d.total_gr.iter().all(|v| v.is_finite()));
}

#[test]
fn test_dbscan_clustering_universal_and_pbc() {
    // Non-monomer species ("Silica", "Oxygen", "Water") + cluster wrapping across PBC!
    let positions = vec![
        // Cluster A (size 4) wrapping across x=0 / x=100 Periodic boundary!
        [0.5, 50.0, 0.0],
        [99.5, 50.0, 0.0],
        [0.5, 51.0, 0.0],
        [99.5, 51.0, 0.0],
        // Cluster B (size 3) inside box
        [40.0, 40.0, 0.0],
        [41.0, 40.0, 0.0],
        [40.5, 41.0, 0.0],
        // Noise (2 isolated points too far apart)
        [75.0, 75.0, 0.0],
        [20.0, 80.0, 0.0],
    ];
    let mut snap = make_snapshot_from_positions(
        positions,
        false,
        BoundaryMode::Periodic,
        [100.0, 100.0, 0.0],
    );
    snap.species_names = vec![
        "Silica".to_string(),
        "Oxygen".to_string(),
        "Water".to_string(),
    ]
    .into();
    snap.types = vec![0, 1, 0, 2, 1, 1, 2, 0, 2];
    snap.orig_ids = vec![8, 3, 5, 1, 7, 2, 6, 4, 0];

    // 1) species_filter: None on non-monomer species works without error
    let res_all = dbscan_clusters(
        &snap,
        &ClusterOptions {
            species_filter: None,
            radius: 1.6,
            min_points: 3,
        },
    );
    assert_eq!(res_all.num_clusters, 2);
    assert_eq!(res_all.sizes, vec![4, 3]);
    assert_eq!(res_all.largest_cluster, 4);
    assert_eq!(res_all.noise_count, 2);
    assert!((res_all.mean_size - 3.5).abs() < 1e-6);
    assert_eq!(res_all.size_histogram, vec![(3, 1), (4, 1)]);
    // Verify PBC cluster A members all share cluster 0 by orig_id
    assert_eq!(res_all.assignments_by_orig_id[8], 0);
    assert_eq!(res_all.assignments_by_orig_id[3], 0);
    assert_eq!(res_all.assignments_by_orig_id[5], 0);
    assert_eq!(res_all.assignments_by_orig_id[1], 0);
    // Noise points are -1
    assert_eq!(res_all.assignments_by_orig_id[4], -1);
    assert_eq!(res_all.assignments_by_orig_id[0], -1);

    // 2) Filter to species 1 ("Oxygen") only: indices 1, 4, 5 -> 2 near 40,40 (too small for min_points=3)
    let res_sp1 = dbscan_clusters(
        &snap,
        &ClusterOptions {
            species_filter: Some(vec![1]),
            radius: 1.6,
            min_points: 3,
        },
    );
    assert_eq!(res_sp1.num_clusters, 0);
    assert_eq!(res_sp1.noise_count, 3);
}

#[test]
fn test_thermo_velocity_and_msd() {
    // 1) Thermo 2D vs 3D DOF and virial pressure + ThermoHistory bounding
    let mut snap2 = make_snapshot_from_positions(
        vec![[10.0, 10.0, 0.0], [20.0, 20.0, 0.0]],
        false,
        BoundaryMode::Periodic,
        [100.0, 100.0, 0.0],
    );
    snap2.species_names = vec!["A".to_string(), "B".to_string()].into();
    snap2.species_masses = vec![1.0, 2.0].into();
    snap2.types = vec![0, 1];
    snap2.velocities = vec![[2.0, 0.0, 99.0], [0.0, 1.0, 99.0]]; // z must be ignored in 2D
    snap2.potential_energies = vec![-1.5, -2.5];
    snap2.step = 10;
    snap2.sim_time = 0.5;

    let mut cfg = default_test_config(false, BoundaryMode::Periodic, [100.0, 100.0, 0.0]);
    cfg.particles = vec![
        SpeciesSpec {
            name: "A".into(),
            def: ParticleDef {
                mass: 1.0,
                ..Default::default()
            },
        },
        SpeciesSpec {
            name: "B".into(),
            def: ParticleDef {
                mass: 2.0,
                ..Default::default()
            },
        },
    ];

    let tp = compute_thermo(&snap2, &cfg, 100.0);
    // KE = 0.5*1*4 + 0.5*2*1 = 3.0; dof = 2*2 = 4 => T = 2*3/4 = 1.5
    assert!((tp.kinetic_energy - 3.0).abs() < 1e-5);
    assert!((tp.potential_energy - (-4.0)).abs() < 1e-5);
    assert!((tp.total_energy - (-1.0)).abs() < 1e-5);
    assert!((tp.temperature - 1.5).abs() < 1e-5);
    assert!((tp.msqv - 2.5).abs() < 1e-5);
    assert!((tp.per_species_msqv[0] - 4.0).abs() < 1e-5);
    assert!((tp.per_species_msqv[1] - 1.0).abs() < 1e-5);
    // P = (2*3 + 100) / (2 * 10000) = 106 / 20000 = 0.0053
    assert!((tp.pressure - 0.0053).abs() < 1e-6);

    let mut hist = ThermoHistory::new(2);
    let mut tp1 = tp.clone();
    tp1.step = 11;
    tp1.time = 0.6;
    let mut tp2 = tp.clone();
    tp2.step = 12;
    tp2.time = 0.7;
    hist.push(tp.clone());
    hist.push(tp1);
    hist.push(tp2);
    assert_eq!(hist.points().len(), 2);
    assert_eq!(hist.points()[0].step, 11);
    assert_eq!(hist.points()[1].step, 12);
    assert!(hist.latest().is_some());
    hist.clear();
    assert!(hist.points().is_empty());

    // 2) Velocity histogram + Maxwell-Boltzmann 2D & 3D normalization & match
    let mut rng = TestRng::new(7);
    let temp = 2.0f32;
    let n_vel = 8000;
    let sigma = temp.sqrt();

    let mut snap2_vel = make_snapshot_from_positions(
        vec![[0.0; 3]; n_vel],
        false,
        BoundaryMode::Periodic,
        [100.0, 100.0, 0.0],
    );
    snap2_vel.velocities = (0..n_vel)
        .map(|_| [rng.normal() * sigma, rng.normal() * sigma, 0.0])
        .collect();
    let vhist2 = compute_velocity_histogram(&snap2_vel, 40);
    let dv2 = vhist2.bin_centers[1] - vhist2.bin_centers[0];
    let int_hist2: f32 = vhist2.densities.iter().map(|&d| d * dv2).sum();
    let int_mb2: f32 = vhist2.maxwell_boltzmann.iter().map(|&d| d * dv2).sum();
    assert!((int_hist2 - 1.0).abs() < 1e-3);
    assert!((int_mb2 - 1.0).abs() < 0.02);
    let max_diff2 = vhist2
        .densities
        .iter()
        .zip(vhist2.maxwell_boltzmann.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff2 < 0.05, "2D MB mismatch max_diff={max_diff2}");

    let mut snap3 = make_snapshot_from_positions(
        vec![[0.0; 3]; n_vel],
        true,
        BoundaryMode::Periodic,
        [50.0, 50.0, 50.0],
    );
    snap3.velocities = (0..n_vel)
        .map(|_| {
            [
                rng.normal() * sigma,
                rng.normal() * sigma,
                rng.normal() * sigma,
            ]
        })
        .collect();
    let vhist = compute_velocity_histogram(&snap3, 40);
    let dv = vhist.bin_centers[1] - vhist.bin_centers[0];
    let integral_hist: f32 = vhist.densities.iter().map(|&d| d * dv).sum();
    let integral_mb: f32 = vhist.maxwell_boltzmann.iter().map(|&d| d * dv).sum();
    assert!((integral_hist - 1.0).abs() < 1e-3);
    assert!((integral_mb - 1.0).abs() < 0.02);
    let max_diff = vhist
        .densities
        .iter()
        .zip(vhist.maxwell_boltzmann.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 0.04, "MB mismatch max_diff={max_diff}");

    // 3) MSD tracker with shuffled orig_ids
    let mut msd_snap0 = make_snapshot_from_positions(
        vec![[0.0, 0.0, 0.0], [10.0, 10.0, 0.0]],
        false,
        BoundaryMode::Periodic,
        [100.0, 100.0, 0.0],
    );
    msd_snap0.orig_ids = vec![10, 20];
    msd_snap0.sim_time = 1.0;

    let mut tracker = MsdTracker::new();
    tracker.reset(&msd_snap0);

    // Shuffle snapshot order in step 1 and move particle 10 by (3, 4) and particle 20 by (0, 0)
    let mut msd_snap1 = make_snapshot_from_positions(
        vec![[10.0, 10.0, 0.0], [3.0, 4.0, 0.0]],
        false,
        BoundaryMode::Periodic,
        [100.0, 100.0, 0.0],
    );
    msd_snap1.orig_ids = vec![20, 10];
    msd_snap1.sim_time = 3.0; // dt_elapsed = 2.0

    let pt = tracker.sample(&msd_snap1);
    // MSD = (0 + 25) / 2 = 12.5; D = 12.5 / (2 * 2 * 2.0) = 1.5625
    assert!((pt.msd - 12.5).abs() < 1e-5);
    assert!((pt.diffusion_coeff - 1.5625).abs() < 1e-5);
    assert_eq!(tracker.history().len(), 1);

    // Repeated sample at the same or earlier sim_time must not append a duplicate.
    let pt_dup = tracker.sample(&msd_snap1);
    assert_eq!(pt_dup, pt);
    assert_eq!(tracker.history().len(), 1);

    let mut msd_snap_earlier = msd_snap1.clone();
    msd_snap_earlier.sim_time = 2.0;
    let pt_earlier = tracker.sample(&msd_snap_earlier);
    assert_eq!(pt_earlier, pt);
    assert_eq!(tracker.history().len(), 1);
}

#[test]
fn test_thermo_history_deduplication_and_backward_reset() {
    let make_pt = |step: u64, time: f64, temp: f32| ThermoPoint {
        step,
        time,
        kinetic_energy: temp,
        potential_energy: 0.0,
        total_energy: temp,
        temperature: temp,
        msqv: temp,
        pressure: 0.0,
        per_species_msqv: vec![temp],
        per_species_counts: vec![1],
    };

    let mut hist = ThermoHistory::new(8);
    hist.push(make_pt(10, 0.5, 1.0));
    // Exact duplicate (same step and time) must be skipped.
    hist.push(make_pt(10, 0.5, 99.0));
    assert_eq!(hist.len(), 1);
    assert!((hist.latest().unwrap().temperature - 1.0).abs() < 1e-6);

    // Monotonic increase appends normally.
    hist.push(make_pt(20, 1.0, 2.0));
    hist.push(make_pt(30, 1.5, 3.0));
    assert_eq!(hist.len(), 3);

    // Backward step resets history and records the new point.
    hist.push(make_pt(5, 2.0, 4.0));
    assert_eq!(hist.len(), 1);
    assert_eq!(hist.latest().unwrap().step, 5);

    // Backward time resets history and records the new point.
    hist.push(make_pt(6, 0.1, 5.0));
    assert_eq!(hist.len(), 1);
    assert_eq!(hist.latest().unwrap().step, 6);
    assert!((hist.latest().unwrap().time - 0.1).abs() < 1e-9);
}

#[test]
fn test_bonds_detection_skips_pbc_wrapped_edges() {
    let mut cfg = default_test_config(false, BoundaryMode::Periodic, [10.0, 10.0, 0.0]);
    cfg.bond_rules.push(BondRule {
        pair: "Alpha-Alpha".into(),
        cutoff: 2.0,
        style: BondStyle::Solid,
        color: None,
        radius: None,
    });
    let snap = make_snapshot_from_positions(
        vec![
            [1.0, 5.0, 0.0],
            [2.2, 5.0, 0.0], // intra-box bond length 1.2
            [9.5, 5.0, 0.0], // MIC distance 1.5 to particle 0, but wraps across x=0/10!
        ],
        false,
        BoundaryMode::Periodic,
        [10.0, 10.0, 0.0],
    );
    let bonds = detect_bonds(&snap, &cfg);
    assert_eq!(bonds.len(), 1);
    assert_eq!((bonds[0].a, bonds[0].b), (0, 1));
    assert!((bonds[0].length - 1.2).abs() < 1e-5);
}

#[test]
fn test_exports_xyz_csv_json_roundtrip_and_cleanup() {
    let dir =
        std::env::temp_dir().join(format!("hive_analytics_test_{}_{}", std::process::id(), 42));
    let xyz_path = dir.join("traj.xyz");
    let thermo_path = dir.join("thermo.csv");
    let clusters_path = dir.join("clusters.csv");
    let json_path = dir.join("summary.json");

    let mut snap = make_snapshot_from_positions(
        vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        true,
        BoundaryMode::Periodic,
        [20.0, 20.0, 20.0],
    );
    snap.species_names = vec!["O".into(), "H".into()].into();
    snap.types = vec![0, 1];
    snap.velocities = vec![[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]];
    snap.forces = vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
    snap.step = 5;
    snap.sim_time = 0.25;

    let cfg = default_test_config(true, BoundaryMode::Periodic, [20.0, 20.0, 20.0]);
    write_extended_xyz(&xyz_path, &snap, &cfg, None, None, false).unwrap();
    snap.step = 10;
    snap.sim_time = 0.50;
    write_extended_xyz(&xyz_path, &snap, &cfg, None, None, true).unwrap();

    let xyz_text = std::fs::read_to_string(&xyz_path).unwrap();
    let lines: Vec<&str> = xyz_text.lines().collect();
    assert_eq!(lines.len(), 8); // 2 frames * (1 count + 1 comment + 2 atoms)
    assert_eq!(lines[0], "2");
    assert!(lines[1].contains("Lattice=\"20.000000"));
    assert!(lines[1].contains("Properties=species:S:1:pos:R:3:velo:R:3:force:R:3:id:I:1"));
    assert!(lines[2].starts_with("O 1.000000 2.000000 3.000000"));
    assert_eq!(lines[4], "2");

    let mut hist = ThermoHistory::new(16);
    hist.push(compute_thermo(&snap, &cfg, 1.0));
    write_thermo_csv(&thermo_path, &hist, &snap.species_names).unwrap();
    let thermo_text = std::fs::read_to_string(&thermo_path).unwrap();
    assert!(thermo_text.starts_with(
        "step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure"
    ));
    assert_eq!(thermo_text.lines().count(), 2);

    let cres = dbscan_clusters(
        &snap,
        &ClusterOptions {
            species_filter: None,
            radius: 1.0,
            min_points: 2,
        },
    );
    write_clusters_csv(&clusters_path, &cres).unwrap();
    let cl_text = std::fs::read_to_string(&clusters_path).unwrap();
    assert!(cl_text.starts_with("orig_id,cluster_id,cluster_size"));
    assert_eq!(cl_text.lines().count(), 3);

    let summary = serde_json::json!({
        "particles": snap.len(),
        "step": snap.step,
        "species": &*snap.species_names,
    });
    write_summary_json(&json_path, &summary).unwrap();
    let parsed: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json_path).unwrap()).unwrap();
    assert_eq!(parsed["particles"], 2);
    assert_eq!(parsed["step"], 10);

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn test_edge_cases_empty_and_small_counts() {
    let mut rng = TestRng::new(99);
    for count in [0usize, 1, 7, 31] {
        let positions: Vec<[f32; 3]> = (0..count)
            .map(|_| [rng.gen_range(0.0, 20.0), rng.gen_range(0.0, 20.0), 0.0])
            .collect();
        let snap = make_snapshot_from_positions(
            positions,
            false,
            BoundaryMode::SoftWall,
            [20.0, 20.0, 0.0],
        );
        let cfg = default_test_config(false, BoundaryMode::SoftWall, [20.0, 20.0, 0.0]);
        let tp = compute_thermo(&snap, &cfg, 0.0);
        assert!(tp.temperature.is_finite() && tp.pressure.is_finite());

        let vh = compute_velocity_histogram(&snap, 16);
        assert!(vh.mean_speed.is_finite() && vh.rms_speed.is_finite());

        let rdf = compute_rdf(&snap, &cfg, 5.0, 10);
        assert!(rdf.total_gr.iter().all(|v| v.is_finite()));

        let ord = compute_order_metrics(&snap, None);
        assert_eq!(ord.per_particle_psi6.len(), count);
        assert!(ord.psi6_global.is_finite());

        let cl = dbscan_clusters(&snap, &ClusterOptions::default());
        assert_eq!(cl.assignments_by_orig_id.len(), count);

        let bonds = detect_bonds(&snap, &cfg);
        assert!(bonds.is_empty());

        let mut msd = MsdTracker::new();
        let pt = msd.sample(&snap);
        assert!(pt.msd.is_finite() && pt.diffusion_coeff.is_finite());
    }
}

#[test]
fn test_spatial_grid_hardening_extreme_domains_and_hash_keys() {
    // 1) Extreme periodic box (would overflow unchecked dims[0] * dims[1] * dims[2] in cap_dims)
    let periodic_snap = make_snapshot_from_positions(
        vec![[1.0, 1.0, 1.0], [1.5, 1.0, 1.0], [2.0, 1.0, 1.0]],
        true,
        BoundaryMode::Periodic,
        [1e38, 1e38, 1e38],
    );
    let cl_p = dbscan_clusters(
        &periodic_snap,
        &ClusterOptions {
            species_filter: None,
            radius: 1.0,
            min_points: 2,
        },
    );
    assert_eq!(cl_p.num_clusters, 1);
    assert_eq!(cl_p.largest_cluster, 3);

    // 2) Non-periodic saturated span (max - min = inf) and i32::MAX / i32::MIN hash coordinates
    let non_periodic_snap = make_snapshot_from_positions(
        vec![
            [-1e38, -1e38, -1e38],
            [1e38, 1e38, 1e38],
            [1e38, 1e38, 1e38],
        ],
        true,
        BoundaryMode::SoftWall,
        [100.0, 100.0, 100.0],
    );
    let cl_np = dbscan_clusters(
        &non_periodic_snap,
        &ClusterOptions {
            species_filter: None,
            radius: 1.0,
            min_points: 2,
        },
    );
    assert_eq!(cl_np.num_clusters, 1);
    assert_eq!(cl_np.largest_cluster, 2);
    assert_eq!(cl_np.noise_count, 1);

    let cfg = default_test_config(true, BoundaryMode::SoftWall, [100.0, 100.0, 100.0]);
    let rdf = compute_rdf(&non_periodic_snap, &cfg, 5.0, 10);
    assert_eq!(rdf.total_gr.len(), 10);
    assert!(rdf.total_gr.iter().all(|v| v.is_finite()));
}

#[test]
fn test_position_only_and_corrupt_velocities_in_thermo_and_histogram() {
    // Position-only snapshot: velocities is empty while positions has 3 particles
    let mut snap = make_empty_snapshot(false, BoundaryMode::Periodic, [10.0, 10.0, 0.0]);
    snap.positions = vec![[1.0, 1.0, 0.0], [2.0, 2.0, 0.0], [3.0, 3.0, 0.0]];
    snap.types = vec![0, 0, 0];
    let cfg = default_test_config(false, BoundaryMode::Periodic, [10.0, 10.0, 0.0]);

    let tp = compute_thermo(&snap, &cfg, 0.0);
    assert_eq!(tp.kinetic_energy, 0.0);
    assert_eq!(tp.temperature, 0.0);
    assert_eq!(tp.msqv, 0.0);
    assert!(tp.pressure.is_finite());

    let vh = compute_velocity_histogram(&snap, 8);
    assert_eq!(vh.bin_centers.len(), 8);
    assert_eq!(vh.mean_speed, 0.0);
    assert_eq!(vh.rms_speed, 0.0);
    assert!(vh.densities.iter().all(|v| v.is_finite()));
    assert!(vh.maxwell_boltzmann.iter().all(|v| v.is_finite()));

    // Non-finite velocities must not poison aggregates
    snap.velocities = vec![
        [2.0, 0.0, 0.0],
        [f32::NAN, 1.0, 0.0],
        [f32::INFINITY, 0.0, 0.0],
    ];
    let tp_bad = compute_thermo(&snap, &cfg, 0.0);
    assert!(tp_bad.kinetic_energy.is_finite());
    assert!(tp_bad.temperature.is_finite());
    assert!(tp_bad.msqv.is_finite());
    assert!(tp_bad.per_species_msqv.iter().all(|v| v.is_finite()));
    assert!((tp_bad.kinetic_energy - 2.0).abs() < 1e-5);
    assert!((tp_bad.per_species_msqv[0] - 4.0).abs() < 1e-5);

    let vh_bad = compute_velocity_histogram(&snap, 8);
    assert!(vh_bad.mean_speed.is_finite());
    assert!(vh_bad.rms_speed.is_finite());
    assert!(vh_bad.densities.iter().all(|v| v.is_finite()));
    assert!(vh_bad.maxwell_boltzmann.iter().all(|v| v.is_finite()));
}

#[test]
fn test_sparse_u32_max_ids_and_many_species_caps() {
    // 1) Sparse u32::MAX orig_ids and types across dbscan, order remap, rdf, thermo, density_profile
    let mut snap = make_snapshot_from_positions(
        vec![
            [1.0, 1.0, 0.0],
            [1.5, 1.0, 0.0],
            [2.0, 1.0, 0.0],
            [8.0, 8.0, 0.0],
        ],
        false,
        BoundaryMode::Periodic,
        [10.0, 10.0, 0.0],
    );
    snap.orig_ids = vec![0, 1, u32::MAX, 2];
    snap.types = vec![0, u32::MAX, 0, u32::MAX];
    snap.velocities = vec![
        [2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
    ];
    let cfg = default_test_config(false, BoundaryMode::Periodic, [10.0, 10.0, 0.0]);

    let cl = dbscan_clusters(
        &snap,
        &ClusterOptions {
            species_filter: None,
            radius: 1.0,
            min_points: 2,
        },
    );
    assert_eq!(cl.num_clusters, 1);
    assert_eq!(cl.largest_cluster, 3);
    assert_eq!(cl.noise_count, 1);
    assert_eq!(cl.assignments_by_orig_id[0], 0);
    assert_eq!(cl.assignments_by_orig_id[1], 0);
    assert_eq!(cl.assignments_by_orig_id[2], -1);

    let remapped = OrderMetrics::values_by_orig_id(&snap, &[0.1, 0.2, 0.3, 0.4]);
    assert!((remapped[0] - 0.1).abs() < 1e-6);
    assert!((remapped[1] - 0.2).abs() < 1e-6);
    assert!((remapped[2] - 0.4).abs() < 1e-6);

    let tp = compute_thermo(&snap, &cfg, 0.0);
    // All 4 particles have v^2 = 4, mass = 1 -> KE = 4 * 0.5 * 4 = 8.0, msqv = 4.0
    assert!((tp.kinetic_energy - 8.0).abs() < 1e-5);
    assert!((tp.msqv - 4.0).abs() < 1e-5);
    assert!(tp.per_species_msqv.len() <= 256);

    let rdf = compute_rdf(&snap, &cfg, 3.0, 10);
    assert_eq!(rdf.total_gr.len(), 10);
    assert_eq!(rdf.pair_gr.len(), 3); // 2 compacted species: 0 and u32::MAX -> 3 pairs
    assert!(rdf.total_gr.iter().any(|&g| g > 0.0));

    let dp = density_profile(&snap, 0, 5).unwrap();
    assert_eq!(dp.per_species.len(), 2);
    let slab_vol = (10.0 / 5.0) * 10.0;
    let total_particles: f64 = dp.total.iter().sum::<f64>() * slab_vol;
    assert!((total_particles - 4.0).abs() < 1e-6);

    // 2) Many distinct species (> caps) still preserve exact total_gr, total density, and global thermo
    let many_n = 300usize;
    let many_pos: Vec<[f32; 3]> = (0..many_n)
        .map(|i| {
            [
                (i as f32 * 0.03) % 10.0,
                ((i * 7) as f32 * 0.05) % 10.0,
                0.0,
            ]
        })
        .collect();
    let mut many_snap =
        make_snapshot_from_positions(many_pos, false, BoundaryMode::Periodic, [10.0, 10.0, 0.0]);
    many_snap.types = (0..many_n as u32).map(|i| i * 1000).collect();
    many_snap.velocities = vec![[1.0, 0.0, 0.0]; many_n];

    let many_tp = compute_thermo(&many_snap, &cfg, 0.0);
    assert!((many_tp.kinetic_energy - 0.5 * many_n as f32).abs() < 1e-3);
    assert!((many_tp.msqv - 1.0).abs() < 1e-5);
    assert!(many_tp.per_species_msqv.len() <= 256);

    let many_rdf = compute_rdf(&many_snap, &cfg, 2.0, 10);
    assert!(many_rdf.pair_gr.len() <= 32 * 33 / 2);
    // Compare total_gr against identical geometry with a single species ID
    let mut single_sp_snap = many_snap.clone();
    single_sp_snap.types = vec![0; many_n];
    let single_rdf = compute_rdf(&single_sp_snap, &cfg, 2.0, 10);
    assert_eq!(many_rdf.total_gr, single_rdf.total_gr);

    let many_dp = density_profile(&many_snap, 0, 10).unwrap();
    assert!(many_dp.per_species.len() <= 256);
    let many_total: f64 = many_dp.total.iter().sum::<f64>() * (10.0 / 10.0) * 10.0;
    assert!((many_total - many_n as f64).abs() < 1e-6);
}

#[test]
fn test_compute_rdf_enforces_species_limit() {
    // #27 compacts RDF species to at most 32 observed/configured IDs, so huge species counts
    // (#26's concern) stay bounded in memory while the total g(r) is still computed.
    use hive_core::{ParticleDef, SpeciesSpec, MAX_SPECIES_COUNT};
    const MAX_RDF_PAIRS: usize = 32 * 33 / 2;

    let base_positions = vec![[2.0, 2.0, 0.0], [4.0, 2.0, 0.0], [6.0, 2.0, 0.0]];

    // At MAX_SPECIES_COUNT: succeeds with a bounded pair table
    let mut cfg_at = default_test_config(false, BoundaryMode::Periodic, [20.0, 20.0, 0.0]);
    cfg_at.particles = (0..MAX_SPECIES_COUNT)
        .map(|i| SpeciesSpec {
            name: format!("S{i}"),
            def: ParticleDef::default(),
        })
        .collect();
    let snap_at = make_snapshot_from_positions(
        base_positions.clone(),
        false,
        BoundaryMode::Periodic,
        [20.0, 20.0, 0.0],
    );
    let rdf_at = compute_rdf(&snap_at, &cfg_at, 6.0, 12);
    assert_eq!(rdf_at.r_bins.len(), 12);
    assert_eq!(rdf_at.total_gr.len(), 12);
    assert!(!rdf_at.pair_gr.is_empty() && rdf_at.pair_gr.len() <= MAX_RDF_PAIRS);

    // Above MAX_SPECIES_COUNT via config: bounded, no OOM
    let mut cfg_over = cfg_at.clone();
    cfg_over.particles.push(SpeciesSpec {
        name: "Overflow".into(),
        def: ParticleDef::default(),
    });
    let rdf_over = compute_rdf(&snap_at, &cfg_over, 6.0, 12);
    assert_eq!(rdf_over.total_gr.len(), 12);
    assert!(rdf_over.pair_gr.len() <= MAX_RDF_PAIRS);

    // Adversarial snapshot.types: bounded, no OOM
    let mut snap_bad_types = make_snapshot_from_positions(
        base_positions,
        false,
        BoundaryMode::Periodic,
        [20.0, 20.0, 0.0],
    );
    snap_bad_types.types[0] = 5000;
    let cfg_small = default_test_config(false, BoundaryMode::Periodic, [20.0, 20.0, 0.0]);
    let rdf_bad = compute_rdf(&snap_bad_types, &cfg_small, 6.0, 12);
    assert_eq!(rdf_bad.total_gr.len(), 12);
    assert!(rdf_bad.pair_gr.len() <= MAX_RDF_PAIRS);
}

#[test]
fn test_order_grid_reuse_periodic_nonperiodic_and_clustered() {
    // 1) Periodic 2D hexagonal lattice with m > 256 (20x20 = 400 particles) -> reuses estimation grid
    let a = 2.0f32;
    let nx = 20usize;
    let ny = 20usize;
    let row_h = a * (3.0f32).sqrt() * 0.5;
    let mut hex_pos = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        let x_off = if iy % 2 == 1 { 0.5 * a } else { 0.0 };
        for ix in 0..nx {
            hex_pos.push([ix as f32 * a + x_off + 0.5, iy as f32 * row_h + 0.5, 0.0]);
        }
    }
    let hex_snap = make_snapshot_from_positions(
        hex_pos,
        false,
        BoundaryMode::Periodic,
        [nx as f32 * a, ny as f32 * row_h, 0.0],
    );
    let hex_auto = compute_order_metrics(&hex_snap, None);
    let hex_explicit = compute_order_metrics(&hex_snap, Some(1.30 * a));
    assert!(
        hex_auto.psi6_global > 0.99,
        "expected psi6_global > 0.99 for 400-particle periodic hex, got {}",
        hex_auto.psi6_global
    );
    assert!((hex_auto.psi4_global - hex_explicit.psi4_global).abs() < 1e-5);
    assert!((hex_auto.psi6_global - hex_explicit.psi6_global).abs() < 1e-5);
    for (u, v) in hex_auto
        .per_particle_psi6
        .iter()
        .zip(&hex_explicit.per_particle_psi6)
    {
        assert!((u - v).abs() < 1e-5);
    }

    // 2) Non-periodic 3D FCC lattice with m > 256 (5x5x5 unit cells = 500 atoms) -> reuses estimation grid
    let a_fcc = 2.0f32;
    let fcc_nn = SQRT_2;
    let fcc_basis = [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
    ];
    let mut fcc_pos = Vec::with_capacity(5 * 5 * 5 * 4);
    for iz in 0..5 {
        for iy in 0..5 {
            for ix in 0..5 {
                for b in &fcc_basis {
                    fcc_pos.push([
                        (ix as f32 + b[0]) * a_fcc + 1.0,
                        (iy as f32 + b[1]) * a_fcc + 1.0,
                        (iz as f32 + b[2]) * a_fcc + 1.0,
                    ]);
                }
            }
        }
    }
    let fcc_snap = make_snapshot_from_positions(
        fcc_pos.clone(),
        true,
        BoundaryMode::SoftWall,
        [12.0, 12.0, 12.0],
    );
    let fcc_auto = compute_order_metrics(&fcc_snap, None);
    let fcc_explicit = compute_order_metrics(&fcc_snap, Some(1.30 * fcc_nn));
    assert!((fcc_auto.q4_global - fcc_explicit.q4_global).abs() < 1e-5);
    assert!((fcc_auto.q6_global - fcc_explicit.q6_global).abs() < 1e-5);
    for (u, v) in fcc_auto
        .per_particle_q6
        .iter()
        .zip(&fcc_explicit.per_particle_q6)
    {
        assert!((u - v).abs() < 1e-5);
    }

    // 3) Clustered snapshot with m > 256 inside a huge bounding box:
    //    mean_spacing >> cutoff so r_search > cutoff * 2.5 triggers tight grid rebuild.
    let clustered_snap =
        make_snapshot_from_positions(fcc_pos, true, BoundaryMode::SoftWall, [200.0, 200.0, 200.0]);
    let clustered_auto = compute_order_metrics(&clustered_snap, None);
    assert!(
        (clustered_auto.q4_global - fcc_explicit.q4_global).abs() < 1e-5,
        "clustered q4 mismatch: auto={}, explicit={}",
        clustered_auto.q4_global,
        fcc_explicit.q4_global
    );
    assert!(
        (clustered_auto.q6_global - fcc_explicit.q6_global).abs() < 1e-5,
        "clustered q6 mismatch: auto={}, explicit={}",
        clustered_auto.q6_global,
        fcc_explicit.q6_global
    );
}

#[test]
#[ignore]
fn bench_order_metrics_2d_3d() {
    use std::time::Instant;

    let make_2d_gas = |n: usize, box_l: f32, boundary: BoundaryMode| {
        let mut rng = TestRng::new(1001 + n as u64);
        let pos: Vec<[f32; 3]> = (0..n)
            .map(|_| [rng.gen_range(0.0, box_l), rng.gen_range(0.0, box_l), 0.0])
            .collect();
        make_snapshot_from_positions(pos, false, boundary, [box_l, box_l, 0.0])
    };
    let make_3d_gas = |n: usize, box_l: f32, boundary: BoundaryMode| {
        let mut rng = TestRng::new(2002 + n as u64);
        let pos: Vec<[f32; 3]> = (0..n)
            .map(|_| {
                [
                    rng.gen_range(0.0, box_l),
                    rng.gen_range(0.0, box_l),
                    rng.gen_range(0.0, box_l),
                ]
            })
            .collect();
        make_snapshot_from_positions(pos, true, boundary, [box_l, box_l, box_l])
    };

    let make_2d_hex = |nx: usize, ny: usize, boundary: BoundaryMode| {
        let mut rng = TestRng::new(3003 + (nx * ny) as u64);
        let a = 2.0f32;
        let row_h = a * (3.0f32).sqrt() * 0.5;
        let box_x = nx as f32 * a;
        let box_y = ny as f32 * row_h;
        let mut pos = Vec::with_capacity(nx * ny);
        for iy in 0..ny {
            let x_off = if iy % 2 == 1 { 0.5 * a } else { 0.0 };
            for ix in 0..nx {
                let x = (ix as f32 * a + x_off + 0.5 + rng.gen_range(-0.1, 0.1)).rem_euclid(box_x);
                let y = (iy as f32 * row_h + 0.5 + rng.gen_range(-0.1, 0.1)).rem_euclid(box_y);
                pos.push([x, y, 0.0]);
            }
        }
        make_snapshot_from_positions(pos, false, boundary, [box_x, box_y, 0.0])
    };
    let make_3d_fcc = |nc: usize, boundary: BoundaryMode| {
        let mut rng = TestRng::new(4004 + nc as u64);
        let a = 2.0f32;
        let box_l = nc as f32 * a;
        let basis = [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ];
        let mut pos = Vec::with_capacity(nc * nc * nc * 4);
        for iz in 0..nc {
            for iy in 0..nc {
                for ix in 0..nc {
                    for b in &basis {
                        let x =
                            ((ix as f32 + b[0]) * a + rng.gen_range(-0.08, 0.08)).rem_euclid(box_l);
                        let y =
                            ((iy as f32 + b[1]) * a + rng.gen_range(-0.08, 0.08)).rem_euclid(box_l);
                        let z =
                            ((iz as f32 + b[2]) * a + rng.gen_range(-0.08, 0.08)).rem_euclid(box_l);
                        pos.push([x, y, z]);
                    }
                }
            }
        }
        make_snapshot_from_positions(pos, true, boundary, [box_l, box_l, box_l])
    };

    let cases: Vec<(&str, ParticleSnapshot, usize)> = vec![
        (
            "2D dense periodic N=4000",
            make_2d_hex(64, 62, BoundaryMode::Periodic),
            15,
        ),
        (
            "2D dense periodic N=12000",
            make_2d_hex(120, 100, BoundaryMode::Periodic),
            15,
        ),
        (
            "2D dense non-per N=12000",
            make_2d_hex(120, 100, BoundaryMode::SoftWall),
            15,
        ),
        (
            "3D dense periodic N=4000",
            make_3d_fcc(10, BoundaryMode::Periodic),
            15,
        ),
        (
            "3D dense periodic N=10976",
            make_3d_fcc(14, BoundaryMode::Periodic),
            15,
        ),
        (
            "3D dense non-per N=10976",
            make_3d_fcc(14, BoundaryMode::SoftWall),
            15,
        ),
        (
            "2D gas periodic N=12000",
            make_2d_gas(12_000, 173.2, BoundaryMode::Periodic),
            15,
        ),
        (
            "3D gas periodic N=12000",
            make_3d_gas(12_000, 43.3, BoundaryMode::Periodic),
            15,
        ),
    ];

    for (label, snap, iters) in &cases {
        // Warmup
        let warm = compute_order_metrics(snap, None);
        let mut times_ms = Vec::with_capacity(*iters);
        let mut last = warm;
        for _ in 0..*iters {
            let t0 = Instant::now();
            last = compute_order_metrics(snap, None);
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times_ms.sort_by(|a, b| a.total_cmp(b));
        let median_ms = times_ms[times_ms.len() / 2];
        let min_ms = times_ms[0];
        println!(
            "{label:<25} median={median_ms:7.3} ms  min={min_ms:7.3} ms  (psi4={:.6}, psi6={:.6}, q4={:.6}, q6={:.6})",
            last.psi4_global, last.psi6_global, last.q4_global, last.q6_global
        );
    }
}

#[test]
fn test_curve_csv_writers_headers_rows_and_sanitization() {
    let dir = std::env::temp_dir().join(format!(
        "hive_analytics_curves_{}_{}",
        std::process::id(),
        101
    ));

    // 1. Velocity histogram CSV
    let speeds_path = dir.join("speeds.csv");
    let vh = VelocityHistogram {
        bin_centers: vec![0.5, 1.5, 2.5],
        densities: vec![0.2, 0.5, 0.3],
        maxwell_boltzmann: vec![0.18, 0.49, 0.31],
        mean_speed: 1.5,
        rms_speed: 1.7,
    };
    write_velocity_csv(&speeds_path, &vh).unwrap();
    let speeds_text = std::fs::read_to_string(&speeds_path).unwrap();
    let lines: Vec<&str> = speeds_text.lines().collect();
    assert_eq!(lines[0], "speed_bin,density,maxwell_boltzmann");
    assert_eq!(lines.len(), 4);
    assert_eq!(lines[1], "0.500000,0.200000,0.180000");

    // 2. RDF CSV with pair name sanitization
    let rdf_path = dir.join("rdf.csv");
    let rdf = RdfResult {
        r_bins: vec![0.5, 1.0],
        total_gr: vec![0.1, 2.4],
        pair_gr: vec![
            ("Water O-Water O".into(), vec![0.2, 2.5]),
            ("\"Na+\", 'Cl-'".into(), vec![0.0, 1.8]),
            ("   ".into(), vec![0.3, 0.4]),
        ],
    };
    write_rdf_csv(&rdf_path, &rdf).unwrap();
    let rdf_text = std::fs::read_to_string(&rdf_path).unwrap();
    let lines: Vec<&str> = rdf_text.lines().collect();
    assert_eq!(lines[0], "r,total_gr,Water_O-Water_O,Na+_Cl-,pair_2");
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[2].split(',').count(), 5);

    // 3. MSD CSV
    let msd_path = dir.join("msd.csv");
    let msd_pts = vec![
        MsdPoint {
            time: 0.0,
            msd: 0.0,
            diffusion_coeff: 0.0,
            per_species_msd: vec![],
            per_species_diffusion: vec![],
        },
        MsdPoint {
            time: 1.25,
            msd: 4.5,
            diffusion_coeff: 0.9,
            per_species_msd: vec![],
            per_species_diffusion: vec![],
        },
    ];
    write_msd_csv(&msd_path, &msd_pts, &[]).unwrap();
    let msd_text = std::fs::read_to_string(&msd_path).unwrap();
    let lines: Vec<&str> = msd_text.lines().collect();
    assert_eq!(lines[0], "time,msd,diffusion_coeff");
    assert_eq!(lines.len(), 3);

    // 4. Order history CSV (2D -> psi6, 3D -> q6)
    let ord_2d_path = dir.join("order_2d.csv");
    let ord_3d_path = dir.join("order_3d.csv");
    let ord_hist = vec![[0.0, 0.42], [1.0, 0.78]];
    write_order_history_csv(&ord_2d_path, &ord_hist, false).unwrap();
    write_order_history_csv(&ord_3d_path, &ord_hist, true).unwrap();
    let ord_2d = std::fs::read_to_string(&ord_2d_path).unwrap();
    let ord_3d = std::fs::read_to_string(&ord_3d_path).unwrap();
    assert_eq!(ord_2d.lines().next().unwrap(), "time,psi6");
    assert_eq!(ord_2d.lines().count(), 3);
    assert_eq!(ord_3d.lines().next().unwrap(), "time,q6");
    assert_eq!(ord_3d.lines().count(), 3);

    // 5. Structure factor CSV
    let sq_path = dir.join("sq.csv");
    let sq = StructureFactor {
        q: vec![1.0, 2.0, 3.0],
        s: vec![0.8, 2.7, 1.1],
        peak: Some((2.0, 2.7)),
    };
    write_structure_factor_csv(&sq_path, &sq).unwrap();
    let sq_text = std::fs::read_to_string(&sq_path).unwrap();
    let lines: Vec<&str> = sq_text.lines().collect();
    assert_eq!(lines[0], "q,s_q");
    assert_eq!(lines.len(), 4);

    // 6. Density profile CSV with species sanitization
    let density_path = dir.join("density.csv");
    let prof = DensityProfile {
        axis: 0,
        centers: vec![2.5, 7.5],
        total: vec![0.5, 0.7],
        per_species: vec![
            ("Heavy \"A\", 1".into(), vec![0.2, 0.5]),
            ("".into(), vec![0.3, 0.2]),
        ],
        segregation: 0.25,
    };
    write_density_profile_csv(&density_path, &prof).unwrap();
    let density_text = std::fs::read_to_string(&density_path).unwrap();
    let lines: Vec<&str> = density_text.lines().collect();
    assert_eq!(lines[0], "position,total_density,Heavy_A_1,species_1");
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[1].split(',').count(), 4);

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn test_thermo_csv_species_name_sanitization_and_fallback() {
    let dir = std::env::temp_dir().join(format!(
        "hive_analytics_thermo_names_{}_{}",
        std::process::id(),
        102
    ));
    let path = dir.join("thermo_named.csv");

    let mut snap = make_snapshot_from_positions(
        vec![[1.0, 1.0, 0.0], [2.0, 2.0, 0.0], [3.0, 3.0, 0.0]],
        false,
        BoundaryMode::Periodic,
        [10.0, 10.0, 0.0],
    );
    snap.types = vec![0, 1, 2];
    snap.species_names = vec!["Alpha, \"1\"".into(), "   ".into(), "Gamma".into()].into();
    snap.species_masses = vec![1.0, 1.0, 1.0].into();
    let cfg = default_test_config(false, BoundaryMode::Periodic, [10.0, 10.0, 0.0]);
    let mut hist = ThermoHistory::new(8);
    hist.push(compute_thermo(&snap, &cfg, 0.0));

    // Pass only 2 species names (one with comma/quotes, one blank) so index 2 tests missing fallback.
    let names = vec!["Alpha, \"1\"".to_string(), "   ".to_string()];
    write_thermo_csv(&path, &hist, &names).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let header = text.lines().next().unwrap();
    assert_eq!(
        header,
        "step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure,Alpha_1_msqv,species_1_msqv,species_2_msqv,Alpha_1_count,species_1_count,species_2_count"
    );

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn test_extended_xyz_2d_and_3d_with_and_without_optional_properties() {
    let dir = std::env::temp_dir().join(format!(
        "hive_analytics_xyz_enriched_{}_{}",
        std::process::id(),
        103
    ));

    // --- 2D snapshot with order and clusters ---
    let mut snap2d = make_snapshot_from_positions(
        vec![[1.0, 2.0, 0.0], [2.0, 2.0, 0.0], [1.5, 2.866, 0.0]],
        false,
        BoundaryMode::Periodic,
        [20.0, 20.0, 0.0],
    );
    snap2d.species_names = vec!["Atom \"A\", 1".into()].into();
    snap2d.potential_energies = vec![-1.5, -1.2, -1.3];
    snap2d.unwrapped_positions = vec![[21.0, 2.0, 0.0], [22.0, 2.0, 0.0], [21.5, 2.866, 0.0]];
    snap2d.local_counts = vec![2.0, 2.0, 2.0];
    let cfg2d = default_test_config(false, BoundaryMode::Periodic, [20.0, 20.0, 0.0]);
    let ord2d = compute_order_metrics(&snap2d, Some(1.5));
    let cl2d = dbscan_clusters(
        &snap2d,
        &ClusterOptions {
            species_filter: None,
            radius: 1.5,
            min_points: 2,
        },
    );

    let xyz2d_full = dir.join("full_2d.xyz");
    write_extended_xyz(
        &xyz2d_full,
        &snap2d,
        &cfg2d,
        Some(&ord2d),
        Some(&cl2d),
        false,
    )
    .unwrap();
    let text = std::fs::read_to_string(&xyz2d_full).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 5);
    assert!(lines[1].contains(
        "Properties=species:S:1:pos:R:3:velo:R:3:force:R:3:id:I:1:potential_energy:R:1:unwrapped_pos:R:3:local_count:R:1:cluster_id:I:1:psi4:R:1:psi6:R:1"
    ));
    assert!(!lines[1].contains(":q4:"));
    assert!(!lines[1].contains(":q6:"));
    // 1 + 3 + 3 + 3 + 1 + 1 + 3 + 1 + 1 + 1 + 1 = 19 whitespace-separated columns
    let cols: Vec<&str> = lines[2].split_whitespace().collect();
    assert_eq!(cols.len(), 19);
    assert_eq!(cols[0], "Atom_A_1");

    // --- 2D snapshot without order/clusters and without optional snapshot vectors ---
    let mut snap2d_min = snap2d.clone();
    snap2d_min.potential_energies.clear();
    snap2d_min.unwrapped_positions.clear();
    snap2d_min.local_counts.clear();
    snap2d_min.cluster_ids = None;
    let xyz2d_min = dir.join("min_2d.xyz");
    write_extended_xyz(&xyz2d_min, &snap2d_min, &cfg2d, None, None, false).unwrap();
    let text_min = std::fs::read_to_string(&xyz2d_min).unwrap();
    let lines_min: Vec<&str> = text_min.lines().collect();
    assert!(lines_min[1].contains("Properties=species:S:1:pos:R:3:velo:R:3:force:R:3:id:I:1 Step="));
    // 1 + 3 + 3 + 3 + 1 = 11 columns
    assert_eq!(lines_min[2].split_whitespace().count(), 11);

    // --- 3D snapshot with order and snapshot.cluster_ids fallback (including u32::MAX -> -1) ---
    let mut snap3d = make_snapshot_from_positions(
        vec![[1.0, 2.0, 3.0], [2.0, 2.0, 3.0], [1.5, 2.8, 3.5]],
        true,
        BoundaryMode::Periodic,
        [20.0, 20.0, 20.0],
    );
    snap3d.potential_energies = vec![-2.0, -2.1, -1.9];
    snap3d.unwrapped_positions = vec![[1.0, 2.0, 23.0], [2.0, 2.0, 23.0], [1.5, 2.8, 23.5]];
    snap3d.local_counts = vec![3.0, 3.0, 2.0];
    snap3d.cluster_ids = Some(vec![0, 0, u32::MAX]);
    let cfg3d = default_test_config(true, BoundaryMode::Periodic, [20.0, 20.0, 20.0]);
    let ord3d = compute_order_metrics(&snap3d, Some(2.0));

    let xyz3d_full = dir.join("full_3d.xyz");
    write_extended_xyz(&xyz3d_full, &snap3d, &cfg3d, Some(&ord3d), None, false).unwrap();
    let text3d = std::fs::read_to_string(&xyz3d_full).unwrap();
    let lines3d: Vec<&str> = text3d.lines().collect();
    assert!(lines3d[1].contains(
        "Properties=species:S:1:pos:R:3:velo:R:3:force:R:3:id:I:1:potential_energy:R:1:unwrapped_pos:R:3:local_count:R:1:cluster_id:I:1:q4:R:1:q6:R:1"
    ));
    assert!(!lines3d[1].contains(":psi4:"));
    assert!(!lines3d[1].contains(":psi6:"));
    let row0: Vec<&str> = lines3d[2].split_whitespace().collect();
    let row2: Vec<&str> = lines3d[4].split_whitespace().collect();
    assert_eq!(row0.len(), 19);
    assert_eq!(row0[16], "0");
    assert_eq!(row2[16], "-1");

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn test_analytics_functions_stay_finite_on_corrupted_inputs() {
    let mut snap = make_snapshot_from_positions(
        vec![[2.0, 2.0, 0.0], [5.0, 5.0, 0.0], [8.0, 8.0, 0.0]],
        false,
        BoundaryMode::Periodic,
        [20.0, 20.0, 0.0],
    );
    snap.velocities = vec![
        [1.0, 0.5, 0.0],
        [f32::NAN, 2.0, 0.0],
        [f32::INFINITY, -1.0, 0.0],
    ];
    snap.potential_energies = vec![-1.0, f32::NAN, f32::NEG_INFINITY];

    let cfg = default_test_config(false, BoundaryMode::Periodic, [20.0, 20.0, 0.0]);
    let tp = compute_thermo(&snap, &cfg, f32::NAN);
    assert!(tp.kinetic_energy.is_finite());
    assert!(tp.potential_energy.is_finite());
    assert!(tp.total_energy.is_finite());
    assert!(tp.temperature.is_finite());
    assert!(tp.msqv.is_finite());
    assert!(tp.pressure.is_finite());
    assert!(tp.per_species_msqv.iter().all(|v| v.is_finite()));

    let vh = compute_velocity_histogram(&snap, 16);
    assert!(vh.mean_speed.is_finite() && vh.rms_speed.is_finite());
    assert!(vh.bin_centers.iter().all(|v| v.is_finite()));
    assert!(vh.densities.iter().all(|v| v.is_finite()));
    assert!(vh.maxwell_boltzmann.iter().all(|v| v.is_finite()));

    // Zero time span must yield drift_err = None rather than f64::INFINITY.
    let t_const = vec![1.0; 10];
    let y_vals: Vec<f64> = (0..10).map(|i| i as f64).collect();
    let st = hive_analytics::series_stats(&t_const, &y_vals, 0.0).unwrap();
    assert!(st.drift_err.is_none());
    assert!(st.mean.is_finite() && st.std.is_finite() && st.sem.is_finite());

    // rdf_shells and structure_factor with non-finite rho, r, and g.
    let mut r: Vec<f32> = (0..64).map(|i| 0.05 + i as f32 * 0.1).collect();
    let mut g: Vec<f32> = r
        .iter()
        .map(|&x| {
            if x < 0.9 {
                0.0
            } else {
                1.0 + 2.0 * (-((x - 1.2) as f64).powi(2) / 0.02).exp() as f32
            }
        })
        .collect();
    assert!(hive_analytics::rdf_shells(&r, &g, f64::INFINITY, true).is_none());
    assert!(hive_analytics::structure_factor(&r, &g, f64::INFINITY, true, 32).is_none());

    r[3] = f32::NAN;
    g[5] = f32::INFINITY;
    if let Some(sh) = hive_analytics::rdf_shells(&r, &g, 0.8, true) {
        assert!(sh.first_peak_r.is_finite() && sh.first_peak_g.is_finite());
        assert!(sh.first_min_r.is_none_or(f64::is_finite));
        assert!(sh.coordination.is_none_or(f64::is_finite));
    }
    if let Some(sq) = hive_analytics::structure_factor(&r, &g, 0.8, true, 32) {
        assert!(sq.q.iter().all(|v| v.is_finite()));
        assert!(sq.s.iter().all(|v| v.is_finite()));
        assert!(sq.peak.is_none_or(|(q, s)| q.is_finite() && s.is_finite()));
    }
}

#[test]
fn test_exports_reject_non_finite_data() {
    let dir = std::env::temp_dir().join(format!("hive_export_reject_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let cfg = default_test_config(true, BoundaryMode::Periodic, [20.0, 20.0, 20.0]);
    let mut snap = make_snapshot_from_positions(
        vec![[1.0, 2.0, 3.0]],
        true,
        BoundaryMode::Periodic,
        [20.0, 20.0, 20.0],
    );
    snap.velocities = vec![[f32::NAN, 0.0, 0.0]];

    let bad_xyz = dir.join("bad.xyz");
    assert!(write_extended_xyz(&bad_xyz, &snap, &cfg, None, None, false).is_err());
    assert!(
        !bad_xyz.exists(),
        "invalid XYZ export should fail before creating file"
    );

    let mut hist = ThermoHistory::new(8);
    hist.push(hive_analytics::ThermoPoint {
        step: 1,
        time: 0.1,
        kinetic_energy: 1.0,
        potential_energy: f32::INFINITY,
        total_energy: f32::INFINITY,
        temperature: 1.0,
        msqv: 1.0,
        pressure: 1.0,
        per_species_msqv: vec![1.0],
        per_species_counts: vec![1],
    });
    let bad_csv = dir.join("bad.csv");
    assert!(write_thermo_csv(&bad_csv, &hist, &[]).is_err());
    assert!(
        !bad_csv.exists(),
        "invalid CSV export should fail before creating file"
    );

    #[derive(serde::Serialize)]
    struct BadThermo {
        temperature: f64,
    }
    #[derive(serde::Serialize)]
    struct BadThermoWrap {
        thermodynamics: BadThermo,
    }
    #[derive(serde::Serialize)]
    struct BadBox {
        box_size: [f32; 3],
    }
    #[derive(serde::Serialize)]
    struct BadShells {
        first_peak_g: f64,
    }
    #[derive(serde::Serialize)]
    struct BadRdf {
        shells: BadShells,
    }
    #[derive(serde::Serialize)]
    struct BadRdfWrap {
        rdf: BadRdf,
    }
    #[derive(serde::Serialize)]
    struct BadPeak {
        q: f64,
    }
    #[derive(serde::Serialize)]
    struct BadSq {
        peak: BadPeak,
    }
    #[derive(serde::Serialize)]
    struct BadSqWrap {
        structure_factor: BadSq,
    }
    #[derive(serde::Serialize)]
    struct BadCurvesSq {
        peak: [f64; 2],
    }
    #[derive(serde::Serialize)]
    struct BadCurves {
        structure_factor: BadCurvesSq,
    }
    #[derive(serde::Serialize)]
    struct BadCurvesWrap {
        curves: BadCurves,
    }
    #[derive(serde::Serialize)]
    struct BadOptional {
        peak: Option<f64>,
    }
    #[derive(serde::Serialize)]
    struct BadOptionalWrap {
        thermodynamics: BadOptional,
    }

    let bad_json = dir.join("bad.json");
    let bad_thermo = BadThermoWrap {
        thermodynamics: BadThermo {
            temperature: f64::NAN,
        },
    };
    assert!(write_summary_json(&bad_json, &bad_thermo).is_err());
    assert!(
        !bad_json.exists(),
        "invalid JSON export should fail before creating file"
    );

    let bad_array_json = BadBox {
        box_size: [10.0, f32::INFINITY, 10.0],
    };
    let err = write_summary_json(&bad_json, &bad_array_json).unwrap_err();
    assert!(err.to_string().contains("box_size[1]"), "{err}");

    // A first shell or peak may be absent. If present its coordinates must be finite.
    let err = write_summary_json(
        &bad_json,
        &BadRdfWrap {
            rdf: BadRdf {
                shells: BadShells {
                    first_peak_g: f64::NAN,
                },
            },
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("rdf.shells.first_peak_g"), "{err}");
    assert!(!bad_json.exists());

    let err = write_summary_json(
        &bad_json,
        &BadSqWrap {
            structure_factor: BadSq {
                peak: BadPeak { q: f64::INFINITY },
            },
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("structure_factor.peak.q"), "{err}");
    assert!(!bad_json.exists());

    let err = write_summary_json(
        &bad_json,
        &BadCurvesWrap {
            curves: BadCurves {
                structure_factor: BadCurvesSq {
                    peak: [1.0, f64::NEG_INFINITY],
                },
            },
        },
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("curves.structure_factor.peak[1]"),
        "{err}"
    );
    assert!(!bad_json.exists());

    let err = write_summary_json(
        &bad_json,
        &BadOptionalWrap {
            thermodynamics: BadOptional {
                peak: Some(f64::NAN),
            },
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("thermodynamics.peak"), "{err}");
    assert!(!bad_json.exists());

    // Optional None fields (e.g. wall_seconds, drift_err) remain valid as JSON null.
    #[derive(serde::Serialize)]
    struct ValidOptionalPayload {
        wall_seconds: Option<f64>,
        temperature: f64,
        drift_err: Option<f64>,
    }
    let valid_json = dir.join("valid.json");
    let valid_payload = ValidOptionalPayload {
        wall_seconds: None,
        temperature: 1.25,
        drift_err: None,
    };
    write_summary_json(&valid_json, &valid_payload).unwrap();
    assert!(valid_json.exists());
    let parsed: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&valid_json).unwrap()).unwrap();
    assert!(parsed["wall_seconds"].is_null());
    assert!(parsed["drift_err"].is_null());
    assert_eq!(parsed["temperature"], 1.25);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_unified_pipeline_bundle_csv_roundtrip_and_particle_guard() {
    use hive_analytics::{
        AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline, CachedObservables,
        RunProvenance, ANALYTICS_SCHEMA_VERSION,
    };
    use hive_core::{builtin_presets, parse_yaml_config, CpuSimulation, RuntimeOverrides};

    let preset = &builtin_presets()[0];
    let cfg = parse_yaml_config(preset.yaml).expect("parse preset");
    let mut sim = CpuSimulation::new(&cfg, 42);
    let mut history = ThermoHistory::new(256);
    let mut msd = MsdTracker::new();
    let mut order_history = Vec::new();

    for i in 0..12 {
        if i > 0 {
            sim.step(5);
        }
        let snap = sim.snapshot();
        history.push(compute_thermo(&snap, &cfg, sim.stats().sum_virial));
        msd.sample(&snap);
        let ord = compute_order_metrics(&snap, None);
        order_history.push([snap.sim_time, ord.psi6_global as f64]);
    }
    let final_snap = sim.snapshot();
    let final_virial = sim.stats().sum_virial;

    let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
    export_cfg.include_curves = true;
    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: "0.3.0".to_string(),
        seed: 42,
        preset_id: Some(preset.id.to_string()),
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });

    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: &history,
        virial: final_virial,
        msd_history: Some(msd.history()),
        msd_origin_time: None,
        order_history: Some(&order_history),
        wall_secs: Some(0.5),
        export_config: export_cfg.clone(),
        provenance: provenance.clone(),
        cached: CachedObservables::default(),
        force_recompute: false,
    });

    assert_eq!(
        bundle.summary_json["schema_version"],
        ANALYTICS_SCHEMA_VERSION
    );
    assert!(bundle.summary_json["statistics"]["diffusion"]["d"].is_number());
    assert!(bundle.summary_json["curves"]["rdf"]["r_bins"].is_array());
    assert!(bundle.summary_json["curves"]["structure_factor"]["q"].is_array());
    assert!(bundle.summary_json["curves"]["velocity_histogram"]["bin_centers"].is_array());
    assert!(bundle.summary_json["curves"]["density_profile"]["centers"].is_array());
    assert!(bundle.summary_json["curves"]["msd"].is_array());
    assert!(bundle.summary_json["curves"]["order_history"].is_array());
    assert!(bundle.caveats.omitted_reason.is_none());

    let dir = std::env::temp_dir().join("hive_analytics_bundle_roundtrip_test");
    let _ = std::fs::remove_dir_all(&dir);
    let manifest = bundle.write_bundle_dir(&dir).expect("write bundle dir");
    assert_eq!(manifest.schema_version, ANALYTICS_SCHEMA_VERSION);

    // Verify all 8 CSV files exist and round-trip parse cleanly as pure tabular numeric CSVs
    let expected_csvs = [
        ("thermodynamics.csv", history.len()),
        (
            "velocity_histogram.csv",
            bundle.velocity_hist.bin_centers.len(),
        ),
        ("rdf.csv", bundle.rdf.as_ref().unwrap().r_bins.len()),
        (
            "structure_factor.csv",
            bundle.structure_factor.as_ref().unwrap().q.len(),
        ),
        ("msd.csv", bundle.msd_history.len()),
        ("order_history.csv", bundle.order_history.len()),
        (
            "density_profile.csv",
            bundle.density_profile.as_ref().unwrap().centers.len(),
        ),
        (
            "clusters.csv",
            bundle
                .clusters
                .as_ref()
                .unwrap()
                .assignments_by_orig_id
                .len(),
        ),
    ];

    for (fname, expected_rows) in expected_csvs {
        let text = std::fs::read_to_string(dir.join(fname))
            .unwrap_or_else(|e| panic!("missing {fname}: {e}"));
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines.len(),
            expected_rows + 1,
            "{fname} expected {} data rows + 1 header",
            expected_rows
        );
        assert!(
            !lines[0].starts_with('#'),
            "{fname} should not have # comments by default"
        );
        let ncols = lines[0].split(',').count();
        for (row_idx, line) in lines.iter().skip(1).enumerate() {
            let fields: Vec<&str> = line.split(',').collect();
            assert_eq!(
                fields.len(),
                ncols,
                "{fname} row {row_idx} column count mismatch"
            );
            for f in fields {
                assert!(
                    f.parse::<f64>().is_ok(),
                    "{fname} row {row_idx} field `{f}` is not numeric"
                );
            }
        }
    }

    // Verify materials.csv exists and has expected slab rows + header with no # comments by default
    let materials_text =
        std::fs::read_to_string(dir.join("materials.csv")).expect("missing materials.csv");
    let materials_lines: Vec<&str> = materials_text.lines().collect();
    assert_eq!(
        materials_lines.len(),
        bundle.materials.as_ref().unwrap().bins_a.len() + 1,
        "materials.csv expected slab rows + 1 header"
    );
    assert!(
        !materials_lines[0].starts_with('#'),
        "materials.csv should not have # comments by default"
    );

    // Verify manifest.json and summary.json parse cleanly
    let manifest_val: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest_val["schema_version"], ANALYTICS_SCHEMA_VERSION);
    assert_eq!(manifest_val["files"].as_array().unwrap().len(), 11); // summary.json + 10 CSVs (incl. bonds.csv)
    assert!(dir.join("bonds.csv").exists());
    assert!(bundle.summary_json["materials"]["count_a"].is_number());
    assert!(bundle.summary_json["curves"]["materials"]["bins_a"].is_array());

    // Test particle-count guard omits heavy observables with explicit omitted_reason
    let mut guarded_cfg = export_cfg;
    guarded_cfg.params.max_heavy_particles = 10; // smaller than snapshot.len()
    let guarded = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: &history,
        virial: final_virial,
        msd_history: Some(msd.history()),
        msd_origin_time: None,
        order_history: Some(&order_history),
        wall_secs: None,
        export_config: guarded_cfg,
        provenance,
        cached: CachedObservables::default(),
        force_recompute: false,
    });
    assert!(guarded.rdf.is_none());
    assert!(guarded.structure_factor.is_none());
    assert!(guarded.order.is_none());
    assert!(guarded.clusters.is_none());
    assert!(guarded.materials.is_none());
    assert!(guarded.density_profile.is_some()); // O(N) still computed
    assert!(guarded.caveats.omitted_reason.is_some());
    assert!(guarded
        .caveats
        .omitted_observables
        .contains(&"materials_morphology".to_string()));
    assert!(guarded.summary_json["caveats"]["omitted_reason"]
        .as_str()
        .unwrap()
        .contains("max_heavy_particles"));

    guarded
        .write_summary_json(&dir.join("guarded.json"))
        .expect("skipped observables are valid summary and raw-curve nulls");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_markdown_table_preserves_caveats_drift_err_and_provenance() {
    use hive_analytics::{
        format_thermo_markdown_table, non_canonical_reason, thermo_summary, AnalyticsParams,
        DriftSignificance, Ensemble, ExportCaveats, RunProvenance, ThermoPoint,
    };
    use hive_core::{builtin_presets, parse_yaml_config, RuntimeOverrides, ThermostatMode};

    let mut cfg = parse_yaml_config(builtin_presets()[0].yaml).expect("parse preset");
    cfg.simulation.thermostat = ThermostatMode::Berendsen;

    // Build a synthetic history with a strong linear temperature drift
    let mut pts = Vec::new();
    for i in 0..40 {
        let t = i as f64 * 0.5;
        pts.push(ThermoPoint {
            step: i as u64,
            time: t,
            kinetic_energy: 100.0 + 5.0 * t as f32,
            potential_energy: -50.0,
            total_energy: 50.0 + 5.0 * t as f32,
            temperature: 1.0 + 0.5 * t as f32,
            msqv: 2.0,
            pressure: 1.0,
            per_species_msqv: vec![2.0],
            per_species_counts: vec![100],
        });
    }

    let sum = thermo_summary(&pts, 100, false, Ensemble::Nvt, 0.25).expect("thermo summary");
    let mut params = AnalyticsParams::for_config(&cfg);
    params.stats_discard = 0.25;
    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: "0.3.0".to_string(),
        seed: 123,
        preset_id: Some("01_morse_liquids".to_string()),
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "gpu".to_string(),
        annealing: true,
        overrides: RuntimeOverrides::default(),
        analytics_params: params,
    });
    let caveats = ExportCaveats {
        canonical_fluctuations: false,
        non_canonical_reason: non_canonical_reason(&cfg, true),
        drift_significant: Some(DriftSignificance::from_thermo_summary(&sum)),
        omitted_reason: None,
        omitted_observables: Vec::new(),
    };

    let md = format_thermo_markdown_table(&sum, &provenance, &caveats);
    assert!(md.contains("drift_err"), "must include drift_err column");
    assert!(md.contains("drift_sig"), "must include drift_sig column");
    assert!(md.contains("⚠ yes"), "must flag significant drift");
    assert!(
        md.contains("not canonical"),
        "must include non-canonical C_V warning"
    );
    assert!(
        md.contains("Berendsen"),
        "must mention Berendsen reason in warning"
    );
    assert!(
        md.contains("stats_discard=0.25"),
        "must include stats_discard"
    );
    assert!(md.contains("seed=123"), "must include seed provenance");
    assert!(
        md.contains("preset=01_morse_liquids"),
        "must include preset provenance"
    );
}

#[test]
fn fluctuation_classification_uses_the_integrators_active_thermostat() {
    use hive_analytics::pipeline::{ensemble_of, non_canonical_reason};
    use hive_core::{IntegratorMode, ThermostatMode};

    let mut cfg = SimulationConfig::default();
    cfg.simulation.integrator = IntegratorMode::Minimize;
    cfg.simulation.thermostat = ThermostatMode::NoseHoover;
    assert!(!ensemble_of(&cfg, false).1);
    assert!(non_canonical_reason(&cfg, false)
        .unwrap()
        .contains("minimization"));

    cfg.simulation.integrator = IntegratorMode::Langevin;
    cfg.simulation.langevin_gamma = 0.0;
    assert!(!ensemble_of(&cfg, false).1);
    cfg.simulation.langevin_gamma = 0.5;
    assert!(ensemble_of(&cfg, false).1);
    assert!(!ensemble_of(&cfg, true).1);
}

#[test]
fn materials_counts_cross_contacts_once_and_normalizes_the_axis_profiles() {
    use hive_analytics::{materials_morphology, MaterialsOptions};
    let mut snapshot = make_snapshot_from_positions(
        vec![
            [0.25, 1., 0.],
            [5., 1., 0.],
            [9.75, 1., 0.],
            [0.75, 1., 0.],
            [2.25, 1., 0.],
        ],
        false,
        BoundaryMode::Periodic,
        [10.; 3],
    );
    snapshot.types = vec![0, 0, 1, 1, 1];
    snapshot.species_names = vec!["A".into(), "B".into()].into();
    let options = MaterialsOptions {
        axis: 0,
        bins: 2,
        cutoff: 1.,
        ..Default::default()
    };
    let m = materials_morphology(&snapshot, options).unwrap();
    assert_eq!(m.pair_count, 2);
    assert_eq!(
        (m.coordination_a, m.coordination_b),
        (Some(1.), Some(2. / 3.))
    );
    assert_eq!(m.bins_a, [1, 1]);
    assert_eq!(m.bins_b, [2, 1]);
    assert!((m.overlap.unwrap() - 5. / 6.).abs() < 1e-12);
    assert_eq!(m.aggregate_count, None);
    let all = materials_morphology(
        &snapshot,
        MaterialsOptions {
            cutoff: 11.,
            ..options
        },
    )
    .unwrap();
    assert_eq!(all.pair_count, 6);

    snapshot.boundary = BoundaryMode::Reflect;
    let m = materials_morphology(&snapshot, options).unwrap();
    assert_eq!(m.pair_count, 1);
    let stacked = materials_morphology(&snapshot, MaterialsOptions { axis: 1, ..options }).unwrap();
    assert_eq!(stacked.overlap, Some(1.));
    snapshot.positions[0][0] = -1.;
    let outside = materials_morphology(&snapshot, options).unwrap();
    assert_eq!((outside.axis_min, outside.axis_length), (-1., 11.));
    assert_eq!(outside.bins_a.iter().sum::<usize>(), 2);
}

#[test]
fn materials_same_species_components_include_isolates_and_exclude_cutoff_equality() {
    use hive_analytics::{materials_morphology, MaterialsOptions};
    let mut s = make_snapshot_from_positions(
        vec![
            [0., 0., 0.],
            [0.75, 0., 0.],
            [1.5, 0., 0.],
            [5., 5., 0.],
            [6., 5., 0.],
        ],
        false,
        BoundaryMode::Reflect,
        [10.; 3],
    );
    s.species_names = vec!["A".into(), "B".into()].into();
    let options = MaterialsOptions {
        species_b: 0,
        cutoff: 1.,
        ..Default::default()
    };
    let m = materials_morphology(&s, options).unwrap();
    assert_eq!(m.pair_count, 2);
    assert_eq!(m.coordination_a, Some(4. / 5.));
    assert_eq!(m.coordination_b, m.coordination_a);
    assert_eq!((m.aggregate_count, m.largest_aggregate), (Some(3), Some(3)));
    assert_eq!(m.overlap, None);
    let missing = materials_morphology(
        &s,
        MaterialsOptions {
            species_b: 1,
            ..options
        },
    )
    .unwrap();
    assert_eq!(
        (missing.coordination_a, missing.coordination_b),
        (Some(0.), None)
    );
    assert_eq!(missing.overlap, None);
    assert!(materials_morphology(&s, MaterialsOptions { axis: 2, ..options }).is_err());
    assert!(materials_morphology(
        &s,
        MaterialsOptions {
            species_b: 2,
            ..options
        }
    )
    .is_err());
    assert!(materials_morphology(
        &s,
        MaterialsOptions {
            cutoff: f32::NAN,
            ..options
        }
    )
    .is_err());
    s.positions[1][0] = f32::NAN;
    assert!(materials_morphology(&s, options).is_err());
}

#[test]
fn materials_csv_identifies_original_snapshot_and_has_a_rectangular_slab_table() {
    use hive_analytics::export::write_materials_csv;
    use hive_analytics::{materials_morphology, MaterialsOptions};
    let mut s = make_snapshot_from_positions(
        vec![[1., 1., 1.], [1., 1., 4.]],
        true,
        BoundaryMode::Reflect,
        [8.; 3],
    );
    s.step = 125;
    s.types = vec![0, 1];
    s.species_names = vec!["HTL".into(), "ETL".into()].into();
    let m = materials_morphology(
        &s,
        MaterialsOptions {
            axis: 2,
            bins: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!((m.pair_count, m.overlap), (0, Some(0.)));
    let dir = std::env::temp_dir().join(format!("hive-materials-{}", std::process::id()));
    let path = dir.join("materials.csv");
    write_materials_csv(&path, &m).unwrap();
    let csv = std::fs::read_to_string(path).unwrap();
    let rows: Vec<_> = csv
        .lines()
        .map(|line| line.split(',').collect::<Vec<_>>())
        .collect();
    assert_eq!(rows.len(), 3);
    assert!(rows.iter().all(|r| r.len() == rows[0].len()));
    assert_eq!(rows[1][0], "125");
    assert_eq!(rows[1][5], "HTL");
    assert_eq!(rows[1][7], "ETL");
    assert_eq!(&rows[1][17..], &["z", "2", "0", "0", "4", "1", "0"]);
    assert_eq!(&rows[2][17..], &["z", "2", "1", "4", "8", "0", "1"]);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn csv_writers_neutralize_formula_prefixes_and_delimiters() {
    use hive_analytics::export::{
        write_density_profile_csv, write_materials_csv, write_rdf_csv, write_thermo_csv,
    };
    use hive_analytics::{materials_morphology, MaterialsOptions, RdfResult};

    let dir = std::env::temp_dir().join(format!(
        "hive_analytics_csv_injection_{}_{}",
        std::process::id(),
        line!()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Thermo CSV: leading formula chars, quotes, commas, newlines, tabs, CRs in species names.
    let mut snap = make_snapshot_from_positions(
        vec![
            [1.0, 1.0, 0.0],
            [2.0, 2.0, 0.0],
            [3.0, 3.0, 0.0],
            [4.0, 4.0, 0.0],
            [5.0, 5.0, 0.0],
            [6.0, 6.0, 0.0],
        ],
        false,
        BoundaryMode::Periodic,
        [10.0, 10.0, 0.0],
    );
    snap.types = vec![0, 1, 2, 3, 4, 5];
    snap.species_names = vec![
        "=1+1".into(),
        "+2+2".into(),
        "-3+3".into(),
        "@SUM(A1)".into(),
        "\t=cmd".into(),
        "\r=evil,\n\"q\"".into(),
    ]
    .into();
    snap.species_masses = vec![1.0; 6].into();
    let cfg = default_test_config(false, BoundaryMode::Periodic, [10.0, 10.0, 0.0]);
    let mut hist = ThermoHistory::new(8);
    let mut pt = compute_thermo(&snap, &cfg, 0.0);
    pt.potential_energy = -1.25;
    hist.push(pt);

    let thermo_path = dir.join("thermo.csv");
    write_thermo_csv(&thermo_path, &hist, &snap.species_names).unwrap();
    let thermo_text = std::fs::read_to_string(&thermo_path).unwrap();
    let thermo_lines: Vec<&str> = thermo_text.lines().collect();
    assert_eq!(thermo_lines.len(), 2);
    assert!(!thermo_lines[0].contains(",=1+1_msqv"));
    assert_eq!(
        thermo_lines[0],
        "step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure,col_=1+1_msqv,col_+2+2_msqv,col_-3+3_msqv,col_@SUM(A1)_msqv,col_=cmd_msqv,col_=evil_q_msqv,col_=1+1_count,col_+2+2_count,col_-3+3_count,col_@SUM(A1)_count,col_=cmd_count,col_=evil_q_count"
    );
    // Negative numeric cells must NOT be prefixed with single quote.
    let data_cols: Vec<&str> = thermo_lines[1].split(',').collect();
    assert_eq!(data_cols[3], "-1.250000");
    assert_eq!(data_cols.len(), thermo_lines[0].split(',').count());
    assert_eq!(&data_cols[14..], &["1"; 6]);

    // 2. RDF CSV: formula-prefixed pair headers are neutralized.
    let rdf = RdfResult {
        r_bins: vec![0.5],
        total_gr: vec![1.0],
        pair_gr: vec![
            ("=1+1-=1+1".into(), vec![0.5]),
            ("+A-B".into(), vec![0.6]),
            ("-C-D".into(), vec![0.7]),
            ("@E-F".into(), vec![0.8]),
        ],
    };
    let rdf_path = dir.join("rdf.csv");
    write_rdf_csv(&rdf_path, &rdf).unwrap();
    let rdf_text = std::fs::read_to_string(&rdf_path).unwrap();
    let rdf_header = rdf_text.lines().next().unwrap();
    assert!(!rdf_header.contains(",=1+1-"));
    assert_eq!(
        rdf_header,
        "r,total_gr,col_=1+1-=1+1,col_+A-B,col_-C-D,col_@E-F"
    );

    // 3. Density profile CSV: formula-prefixed species headers are neutralized.
    let prof = DensityProfile {
        axis: 0,
        centers: vec![2.5],
        total: vec![0.5],
        per_species: vec![
            ("=1+1".into(), vec![0.2]),
            ("+ion".into(), vec![0.1]),
            ("-ion".into(), vec![0.1]),
            ("@site".into(), vec![0.1]),
        ],
        segregation: 0.0,
    };
    let density_path = dir.join("density.csv");
    write_density_profile_csv(&density_path, &prof).unwrap();
    let density_text = std::fs::read_to_string(&density_path).unwrap();
    let density_header = density_text.lines().next().unwrap();
    assert!(!density_header.contains(",=1+1"));
    assert_eq!(
        density_header,
        "position,total_density,col_=1+1,col_+ion,col_-ion,col_@site"
    );

    // 4. Materials CSV: species names with formula prefixes, commas, quotes, and newlines.
    let mut ms = make_snapshot_from_positions(
        vec![[1., 1., 1.], [1., 1., 4.]],
        true,
        BoundaryMode::Reflect,
        [8.; 3],
    );
    ms.types = vec![0, 1];
    ms.species_names = vec!["=1+1".into(), "+a,\"b\"\nc".into()].into();
    let m = materials_morphology(
        &ms,
        MaterialsOptions {
            axis: 2,
            bins: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let mat_path = dir.join("materials.csv");
    write_materials_csv(&mat_path, &m).unwrap();
    let mat_text = std::fs::read_to_string(&mat_path).unwrap();
    assert!(mat_text.contains(",'=1+1,1,\"'+a,\"\"b\"\"\nc\","));

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn all_nine_csv_writers_with_header_stream_comment_lines() {
    use hive_analytics::{
        write_clusters_csv_with_header, write_density_profile_csv_with_header,
        write_materials_csv_with_header, write_msd_csv_with_header,
        write_order_history_csv_with_header, write_rdf_csv_with_header,
        write_structure_factor_csv_with_header, write_thermo_csv_with_header,
        write_velocity_histogram_csv_with_header, AnalyticsExportConfig, AnalyticsExportInput,
        AnalyticsExportPipeline, CachedObservables, RunProvenance,
    };
    use hive_core::{builtin_presets, parse_yaml_config, CpuSimulation, RuntimeOverrides};

    let preset = &builtin_presets()[0];
    let mut cfg = parse_yaml_config(preset.yaml).expect("parse preset");
    cfg.simulation.count = 24;
    let mut sim = CpuSimulation::new(&cfg, 9);
    let mut history = ThermoHistory::new(32);
    let mut msd = MsdTracker::new();
    for i in 0..5 {
        if i > 0 {
            sim.step(3);
        }
        let s = sim.snapshot();
        history.push(compute_thermo(&s, &cfg, sim.stats().sum_virial));
        msd.sample(&s);
    }
    let snap = sim.snapshot();
    let export_cfg = AnalyticsExportConfig::for_config(&cfg);
    let prov = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: "0.6.0".to_string(),
        seed: 9,
        preset_id: Some(preset.id.to_string()),
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });
    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &snap,
        thermo_history: &history,
        virial: sim.stats().sum_virial,
        msd_history: Some(msd.history()),
        msd_origin_time: None,
        order_history: None,
        wall_secs: None,
        export_config: export_cfg,
        provenance: prov,
        cached: CachedObservables::default(),
        force_recompute: false,
    });

    let dir =
        std::env::temp_dir().join(format!("hive_all_nine_csv_headers_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let header = "provenance line 1\n# already prefixed";

    write_thermo_csv_with_header(
        &dir.join("thermo.csv"),
        &bundle.thermo_history,
        &bundle.species_names,
        Some(header),
    )
    .unwrap();
    write_velocity_histogram_csv_with_header(
        &dir.join("vel.csv"),
        &bundle.velocity_hist,
        Some(header),
    )
    .unwrap();
    write_rdf_csv_with_header(
        &dir.join("rdf.csv"),
        bundle.rdf.as_ref().unwrap(),
        Some(header),
    )
    .unwrap();
    write_structure_factor_csv_with_header(
        &dir.join("sq.csv"),
        bundle.structure_factor.as_ref().unwrap(),
        Some(header),
    )
    .unwrap();
    write_msd_csv_with_header(
        &dir.join("msd.csv"),
        &bundle.msd_history,
        &bundle.species_names,
        Some(header),
    )
    .unwrap();
    write_order_history_csv_with_header(
        &dir.join("order.csv"),
        &bundle.order_history,
        bundle.is_3d,
        Some(header),
    )
    .unwrap();
    write_density_profile_csv_with_header(
        &dir.join("density.csv"),
        bundle.density_profile.as_ref().unwrap(),
        Some(header),
    )
    .unwrap();
    write_clusters_csv_with_header(
        &dir.join("clusters.csv"),
        bundle.clusters.as_ref().unwrap(),
        Some(header),
    )
    .unwrap();
    write_materials_csv_with_header(
        &dir.join("materials.csv"),
        bundle.materials.as_ref().unwrap(),
        Some(header),
    )
    .unwrap();

    for fname in [
        "thermo.csv",
        "vel.csv",
        "rdf.csv",
        "sq.csv",
        "msd.csv",
        "order.csv",
        "density.csv",
        "clusters.csv",
        "materials.csv",
    ] {
        let text = std::fs::read_to_string(dir.join(fname)).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "# provenance line 1", "{fname} line 0");
        assert_eq!(lines[1], "# already prefixed", "{fname} line 1");
        assert!(
            !lines[2].starts_with('#'),
            "{fname} line 2 should be CSV header"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_pipeline_serializes_all_order_diagnostics_and_reconciles_final_history() {
    use hive_analytics::{
        AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline, CachedObservables,
        RunProvenance,
    };
    use hive_core::{builtin_presets, parse_yaml_config, CpuSimulation, RuntimeOverrides};

    let preset = &builtin_presets()[0];
    let mut cfg = parse_yaml_config(preset.yaml).expect("parse preset");
    cfg.simulation.count = 64;
    let mut sim = CpuSimulation::new(&cfg, 42);
    let mut history = ThermoHistory::new(64);
    let mut order_history = Vec::new();

    for i in 0..4 {
        if i > 0 {
            sim.step(5);
        }
        let snap = sim.snapshot();
        history.push(compute_thermo(&snap, &cfg, sim.stats().sum_virial));
        // Deliberately store a stale value on the final timestamp to verify reconciliation.
        let val = if i == 3 { 0.123_456 } else { 0.5 };
        order_history.push([snap.sim_time, val]);
    }
    let final_snap = sim.snapshot();
    let final_virial = sim.stats().sum_virial;

    let export_cfg = AnalyticsExportConfig::for_config(&cfg);
    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: "0.3.0".to_string(),
        seed: 42,
        preset_id: Some(preset.id.to_string()),
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });

    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: &history,
        virial: final_virial,
        msd_history: None,
        msd_origin_time: None,
        order_history: Some(&order_history),
        wall_secs: None,
        export_config: export_cfg.clone(),
        provenance: provenance.clone(),
        cached: CachedObservables::default(),
        force_recompute: false,
    });

    let ord = bundle.order.as_ref().expect("order metrics computed");
    let ord_json = &bundle.summary_json["order_parameters"];
    let expected_keys = [
        "psi4_global",
        "psi6_global",
        "q4_global",
        "q6_global",
        "psi4_local_mean",
        "psi6_local_mean",
        "q4_local_mean",
        "q6_local_mean",
        "cutoff_used",
        "qualified_fraction",
        "mean_neighbors",
    ];
    assert_eq!(
        ord_json.as_object().expect("order_parameters object").len(),
        expected_keys.len()
    );
    for key in expected_keys {
        let v = ord_json[key]
            .as_f64()
            .unwrap_or_else(|| panic!("missing or non-numeric order_parameters.{key}"));
        assert!(v.is_finite(), "order_parameters.{key} must be finite");
    }
    assert!((ord_json["psi6_global"].as_f64().unwrap() - ord.psi6_global as f64).abs() < 1e-6);
    assert!((ord_json["cutoff_used"].as_f64().unwrap() - ord.cutoff_used as f64).abs() < 1e-6);
    assert!(
        (ord_json["mean_neighbors"].as_f64().unwrap() - ord.mean_neighbors as f64).abs() < 1e-6
    );

    // Final order_history point at matching timestamp must be overwritten, not duplicated.
    assert_eq!(bundle.order_history.len(), order_history.len());
    let latest = &bundle.summary_json["order_history"]["latest"];
    assert!((latest["time"].as_f64().unwrap() - final_snap.sim_time).abs() <= 1e-12);
    assert!((latest["value"].as_f64().unwrap() - ord.psi6_global as f64).abs() < 1e-12);

    // Empty order_history appends the final point cleanly without panicking.
    let empty_bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: &history,
        virial: final_virial,
        msd_history: None,
        msd_origin_time: None,
        order_history: Some(&[]),
        wall_secs: None,
        export_config: export_cfg,
        provenance,
        cached: CachedObservables::default(),
        force_recompute: false,
    });
    assert_eq!(empty_bundle.order_history.len(), 1);
    let empty_latest = &empty_bundle.summary_json["order_history"]["latest"];
    assert!((empty_latest["time"].as_f64().unwrap() - final_snap.sim_time).abs() <= 1e-12);
    assert!((empty_latest["value"].as_f64().unwrap() - ord.psi6_global as f64).abs() < 1e-12);
}

fn reference_dbscan_clusters(
    snapshot: &ParticleSnapshot,
    options: &ClusterOptions,
) -> hive_analytics::ClusterResult {
    use std::collections::{BTreeMap, HashSet, VecDeque};

    let n = snapshot.len();
    let max_oid = snapshot
        .orig_ids
        .iter()
        .copied()
        .max()
        .map_or(0, |id| id as usize + 1);
    let out_len = n.max(max_oid);
    let mut assignments_by_orig_id = vec![-1i32; out_len];

    if n == 0 || options.radius <= 0.0 || !options.radius.is_finite() {
        return hive_analytics::ClusterResult {
            assignments_by_orig_id,
            sizes: Vec::new(),
            num_clusters: 0,
            noise_count: 0,
            size_histogram: Vec::new(),
            mean_size: 0.0,
            largest_cluster: 0,
        };
    }

    let is_finite_pos = |pos: [f32; 3]| -> bool {
        pos[0].is_finite() && pos[1].is_finite() && (!snapshot.is_3d || pos[2].is_finite())
    };
    let filter_set: Option<HashSet<u32>> = options
        .species_filter
        .as_ref()
        .map(|v| v.iter().copied().collect());

    let mut selected: Vec<usize> = (0..n)
        .filter(|&i| {
            is_finite_pos(snapshot.positions[i])
                && filter_set
                    .as_ref()
                    .is_none_or(|set| snapshot.types.get(i).is_some_and(|t| set.contains(t)))
        })
        .collect();
    selected.sort_by_key(|&i| snapshot.orig_ids.get(i).copied().unwrap_or(i as u32));

    let m = selected.len();
    if m == 0 {
        return hive_analytics::ClusterResult {
            assignments_by_orig_id,
            sizes: Vec::new(),
            num_clusters: 0,
            noise_count: 0,
            size_histogram: Vec::new(),
            mean_size: 0.0,
            largest_cluster: 0,
        };
    }

    let min_pts = options.min_points.max(1);
    let radius_sq = (options.radius as f64) * (options.radius as f64);

    let brute_neighbors = |sel_i: usize| -> Vec<usize> {
        let snap_i = selected[sel_i];
        let pos_i = snapshot.positions[snap_i];
        let mut out = Vec::new();
        for (sel_j, &snap_j) in selected.iter().enumerate() {
            if snap_j == snap_i {
                out.push(sel_j);
                continue;
            }
            let d = snapshot.min_image_delta(snapshot.positions[snap_j], pos_i);
            let d2 = (d[0] as f64) * (d[0] as f64)
                + (d[1] as f64) * (d[1] as f64)
                + if snapshot.is_3d {
                    (d[2] as f64) * (d[2] as f64)
                } else {
                    0.0
                };
            if d2 <= radius_sq && d2.is_finite() {
                out.push(sel_j);
            }
        }
        out
    };

    const UNVISITED: i32 = -2;
    const NOISE: i32 = -1;
    let mut labels = vec![UNVISITED; m];
    let mut queued = vec![false; m];
    let mut queue = VecDeque::new();
    let mut raw_sizes: Vec<(usize, u32)> = Vec::new();

    for start in 0..m {
        if labels[start] != UNVISITED {
            continue;
        }
        let nbs = brute_neighbors(start);
        if nbs.len() < min_pts {
            labels[start] = NOISE;
            continue;
        }
        let cid = raw_sizes.len() as i32;
        labels[start] = cid;
        let mut count = 1usize;
        let mut min_oid = snapshot
            .orig_ids
            .get(selected[start])
            .copied()
            .unwrap_or(selected[start] as u32);
        queue.clear();
        for &nb in &nbs {
            if nb != start && !queued[nb] && (labels[nb] == UNVISITED || labels[nb] == NOISE) {
                queued[nb] = true;
                queue.push_back(nb);
            }
        }
        while let Some(q) = queue.pop_front() {
            if labels[q] == NOISE {
                labels[q] = cid;
                count += 1;
                let oid = snapshot
                    .orig_ids
                    .get(selected[q])
                    .copied()
                    .unwrap_or(selected[q] as u32);
                min_oid = min_oid.min(oid);
                continue;
            }
            if labels[q] != UNVISITED {
                continue;
            }
            labels[q] = cid;
            count += 1;
            let oid = snapshot
                .orig_ids
                .get(selected[q])
                .copied()
                .unwrap_or(selected[q] as u32);
            min_oid = min_oid.min(oid);

            let q_nbs = brute_neighbors(q);
            if q_nbs.len() >= min_pts {
                for &nb in &q_nbs {
                    if !queued[nb] && (labels[nb] == UNVISITED || labels[nb] == NOISE) {
                        queued[nb] = true;
                        queue.push_back(nb);
                    }
                }
            }
        }
        raw_sizes.push((count, min_oid));
    }

    let mut order: Vec<usize> = (0..raw_sizes.len()).collect();
    order.sort_by(|&a, &b| {
        raw_sizes[b]
            .0
            .cmp(&raw_sizes[a].0)
            .then_with(|| raw_sizes[a].1.cmp(&raw_sizes[b].1))
    });
    let mut remap = vec![0i32; raw_sizes.len()];
    for (new_id, &old_id) in order.iter().enumerate() {
        remap[old_id] = new_id as i32;
    }

    let sizes: Vec<usize> = order.iter().map(|&old_id| raw_sizes[old_id].0).collect();
    let mut noise_count = 0usize;
    for (sel_idx, &snap_idx) in selected.iter().enumerate() {
        let oid = snapshot
            .orig_ids
            .get(snap_idx)
            .copied()
            .unwrap_or(snap_idx as u32) as usize;
        let lbl = labels[sel_idx];
        if lbl >= 0 {
            if oid < assignments_by_orig_id.len() {
                assignments_by_orig_id[oid] = remap[lbl as usize];
            }
        } else {
            noise_count += 1;
        }
    }

    let num_clusters = sizes.len();
    let largest_cluster = sizes.first().copied().unwrap_or(0);
    let mean_size = if num_clusters > 0 {
        sizes.iter().sum::<usize>() as f32 / num_clusters as f32
    } else {
        0.0
    };
    let mut hist_map: BTreeMap<usize, usize> = BTreeMap::new();
    for &sz in &sizes {
        *hist_map.entry(sz).or_insert(0) += 1;
    }
    let size_histogram = hist_map.into_iter().collect();

    hive_analytics::ClusterResult {
        assignments_by_orig_id,
        sizes,
        num_clusters,
        noise_count,
        size_histogram,
        mean_size,
        largest_cluster,
    }
}

#[test]
fn test_dbscan_dense_streaming_fallback_matches_reference() {
    // More than 256 neighbors per core forces the bounded cache's streaming path.
    let mut snap = make_snapshot_from_positions(
        (0..384)
            .map(|i| [(i % 24) as f32 * 0.01, (i / 24) as f32 * 0.01, 0.0])
            .collect(),
        false,
        BoundaryMode::Periodic,
        [10.0, 10.0, 0.0],
    );
    snap.orig_ids.reverse();
    for min_points in [1, 384, 385] {
        let opts = ClusterOptions {
            species_filter: None,
            radius: 1.0,
            min_points,
        };
        assert_eq!(
            dbscan_clusters(&snap, &opts),
            reference_dbscan_clusters(&snap, &opts)
        );
    }
}

#[test]
fn test_dbscan_parallel_equivalence_reference() {
    let mut rng = TestRng::new(0xDB5C_A110);

    // 1) 2D periodic random snapshot (m = 400 >= 256, shuffled orig_ids)
    {
        let n = 400usize;
        let positions: Vec<[f32; 3]> = (0..n)
            .map(|_| [rng.gen_range(0.0, 40.0), rng.gen_range(0.0, 40.0), 0.0])
            .collect();
        let mut snap = make_snapshot_from_positions(
            positions,
            false,
            BoundaryMode::Periodic,
            [40.0, 40.0, 0.0],
        );
        snap.orig_ids = (0..n as u32).rev().collect();
        let opts = ClusterOptions {
            species_filter: None,
            radius: 2.6,
            min_points: 4,
        };
        assert_eq!(
            dbscan_clusters(&snap, &opts),
            reference_dbscan_clusters(&snap, &opts),
            "2D periodic DBSCAN mismatch"
        );
    }

    // 2) 2D non-periodic snapshot with species filter and non-finite positions
    {
        let n = 450usize;
        let mut positions: Vec<[f32; 3]> = (0..n)
            .map(|_| [rng.gen_range(0.0, 45.0), rng.gen_range(0.0, 45.0), 0.0])
            .collect();
        positions[17] = [f32::NAN, 10.0, 0.0];
        positions[99] = [5.0, f32::INFINITY, 0.0];
        let mut snap = make_snapshot_from_positions(
            positions,
            false,
            BoundaryMode::SoftWall,
            [45.0, 45.0, 0.0],
        );
        snap.species_names = vec!["A".into(), "B".into(), "C".into()].into();
        snap.types = (0..n).map(|i| (i % 3) as u32).collect();
        // Fisher-Yates shuffle orig_ids
        for i in (1..n).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            snap.orig_ids.swap(i, j);
        }
        let opts = ClusterOptions {
            species_filter: Some(vec![0, 2]),
            radius: 3.1,
            min_points: 3,
        };
        assert_eq!(
            dbscan_clusters(&snap, &opts),
            reference_dbscan_clusters(&snap, &opts),
            "2D non-periodic species-filtered DBSCAN mismatch"
        );
    }

    // 3) 3D periodic random snapshot (m = 500 >= 256, radius = 4.0, min_points = 3)
    {
        let n = 500usize;
        let positions: Vec<[f32; 3]> = (0..n)
            .map(|_| {
                [
                    rng.gen_range(0.0, 28.0),
                    rng.gen_range(0.0, 28.0),
                    rng.gen_range(0.0, 28.0),
                ]
            })
            .collect();
        let mut snap = make_snapshot_from_positions(
            positions,
            true,
            BoundaryMode::Periodic,
            [28.0, 28.0, 28.0],
        );
        for i in (1..n).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            snap.orig_ids.swap(i, j);
        }
        let opts = ClusterOptions {
            species_filter: None,
            radius: 4.0,
            min_points: 3,
        };
        assert_eq!(
            dbscan_clusters(&snap, &opts),
            reference_dbscan_clusters(&snap, &opts),
            "3D periodic DBSCAN mismatch"
        );
    }

    // 4) 3D non-periodic snapshot (m = 350 >= 256)
    {
        let n = 350usize;
        let positions: Vec<[f32; 3]> = (0..n)
            .map(|_| {
                [
                    rng.gen_range(0.0, 25.0),
                    rng.gen_range(0.0, 25.0),
                    rng.gen_range(0.0, 25.0),
                ]
            })
            .collect();
        let snap = make_snapshot_from_positions(
            positions,
            true,
            BoundaryMode::SoftWall,
            [25.0, 25.0, 25.0],
        );
        let opts = ClusterOptions {
            species_filter: None,
            radius: 3.5,
            min_points: 4,
        };
        assert_eq!(
            dbscan_clusters(&snap, &opts),
            reference_dbscan_clusters(&snap, &opts),
            "3D non-periodic DBSCAN mismatch"
        );
    }

    // 5) Shared border point + tie-breaking across orig_id permutations
    {
        // Two core triads (each 3 points within radius=1.5) sharing a single border point
        // at x=2.3 (distance 1.3 from right core of left triad at x=1.0, and distance 1.3
        // from left core of right triad at x=3.6; border point has only 2 neighbors + self = 3
        // when min_points=4 so it is non-core).
        let positions = vec![
            // Left triad (core at x=1.0 has 4 neighbors incl. self & border)
            [0.0, 5.0, 0.0],
            [0.5, 5.0, 0.0],
            [1.0, 5.0, 0.0],
            [0.5, 5.5, 0.0],
            // Shared non-core border point (only within 1.5 of [1.0,5.0] and [3.6,5.0] -> 3 < 4)
            [2.3, 5.0, 0.0],
            // Right triad (core at x=3.6 has 4 neighbors incl. self & border)
            [3.6, 5.0, 0.0],
            [4.1, 5.0, 0.0],
            [4.6, 5.0, 0.0],
            [4.1, 5.5, 0.0],
        ];
        for orig_ids in [
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8],
            vec![8, 7, 6, 5, 4, 3, 2, 1, 0],
            vec![5, 6, 7, 8, 0, 1, 2, 3, 4],
        ] {
            let mut snap = make_snapshot_from_positions(
                positions.clone(),
                false,
                BoundaryMode::SoftWall,
                [20.0, 20.0, 0.0],
            );
            snap.orig_ids = orig_ids;
            let opts = ClusterOptions {
                species_filter: None,
                radius: 1.5,
                min_points: 4,
            };
            let actual = dbscan_clusters(&snap, &opts);
            let expected = reference_dbscan_clusters(&snap, &opts);
            assert_eq!(actual, expected, "shared-border-point DBSCAN mismatch");
            assert_eq!(actual.num_clusters, 2);
            assert_eq!(actual.sizes, vec![5, 4]);
        }
    }
}

#[test]
#[ignore = "manual release benchmark for dbscan_clusters on 12k and 20k 3D periodic particles"]
fn bench_dbscan_12k_and_20k_3d_periodic() {
    use std::time::Instant;

    let opts = ClusterOptions {
        species_filter: None,
        radius: 4.0,
        min_points: 3,
    };

    for &n in &[12_000usize, 20_000usize] {
        let mut rng = TestRng::new(0xBEEF_0000 + n as u64);
        let box_len = 60.0f32;
        let positions: Vec<[f32; 3]> = (0..n)
            .map(|_| {
                [
                    rng.gen_range(0.0, box_len),
                    rng.gen_range(0.0, box_len),
                    rng.gen_range(0.0, box_len),
                ]
            })
            .collect();
        let snap = make_snapshot_from_positions(
            positions,
            true,
            BoundaryMode::Periodic,
            [box_len, box_len, box_len],
        );

        // Warmup
        let warm = dbscan_clusters(&snap, &opts);
        let iters = 5;
        let start = Instant::now();
        let mut last = warm;
        for _ in 0..iters {
            last = dbscan_clusters(&snap, &opts);
        }
        let avg_ms = start.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        println!(
            "DBSCAN n={n} (3D periodic, box={box_len}, r={}, min_pts={}): avg={avg_ms:.2} ms (clusters={}, noise={}, largest={})",
            opts.radius, opts.min_points, last.num_clusters, last.noise_count, last.largest_cluster
        );
    }
}

#[test]
fn test_order_history_stats_population_and_null_handling() {
    use hive_analytics::{
        series_stats, AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline,
        CachedObservables, RunProvenance, SeriesStats,
    };
    use hive_core::{builtin_presets, parse_yaml_config, CpuSimulation, RuntimeOverrides};

    let preset = &builtin_presets()[0];
    let mut cfg = parse_yaml_config(preset.yaml).expect("parse preset");
    cfg.simulation.count = 48;
    let mut sim = CpuSimulation::new(&cfg, 7);
    let mut history = ThermoHistory::new(64);
    let mut order_history = Vec::new();

    for i in 0..16 {
        if i > 0 {
            sim.step(2);
        }
        let snap = sim.snapshot();
        history.push(compute_thermo(&snap, &cfg, sim.stats().sum_virial));
        order_history.push([snap.sim_time, 0.2 + 0.01 * (i as f64)]);
    }
    let final_snap = sim.snapshot();
    let final_virial = sim.stats().sum_virial;

    let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
    export_cfg.params.stats_discard = 0.25;
    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: "0.3.0".to_string(),
        seed: 7,
        preset_id: Some(preset.id.to_string()),
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });

    let dir = std::env::temp_dir().join(format!(
        "hive_analytics_order_history_stats_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Sufficient samples -> order_history.stats is populated and matches series_stats.
    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: &history,
        virial: final_virial,
        msd_history: None,
        msd_origin_time: None,
        order_history: Some(&order_history),
        wall_secs: Some(0.1),
        export_config: export_cfg.clone(),
        provenance: provenance.clone(),
        cached: CachedObservables::default(),
        force_recompute: false,
    });
    let times: Vec<f64> = bundle.order_history.iter().map(|p| p[0]).collect();
    let values: Vec<f64> = bundle.order_history.iter().map(|p| p[1]).collect();
    let expected = series_stats(&times, &values, export_cfg.params.stats_discard)
        .expect("expected order SeriesStats for 16 samples");
    let got: SeriesStats =
        serde_json::from_value(bundle.summary_json["order_history"]["stats"].clone())
            .expect("deserialize order_history.stats");
    assert_eq!(got.n, expected.n);
    assert!((got.mean - expected.mean).abs() < 1e-12);
    assert!((got.std - expected.std).abs() < 1e-12);
    assert!((got.sem - expected.sem).abs() < 1e-12);
    assert!((got.inefficiency - expected.inefficiency).abs() < 1e-12);
    assert!((got.drift - expected.drift).abs() < 1e-12);
    assert_eq!(got.drift_err.is_some(), expected.drift_err.is_some());
    bundle
        .write_summary_json(&dir.join("populated.json"))
        .expect("write populated summary JSON");

    // 2. Fewer than 4 post-equilibration samples -> order_history.stats is null and valid.
    let short_bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: &history,
        virial: final_virial,
        msd_history: None,
        msd_origin_time: None,
        order_history: Some(&order_history[..2]),
        wall_secs: Some(0.1),
        export_config: export_cfg.clone(),
        provenance: provenance.clone(),
        cached: CachedObservables::default(),
        force_recompute: false,
    });
    assert!(short_bundle.summary_json["order_history"]["stats"].is_null());
    short_bundle
        .write_summary_json(&dir.join("short.json"))
        .expect("write short summary JSON with null order_history.stats");

    // 3. Particle guard triggered -> order_history.stats and latest are null and valid.
    let mut guarded_cfg = export_cfg;
    guarded_cfg.params.max_heavy_particles = 10;
    let guarded_bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: &history,
        virial: final_virial,
        msd_history: None,
        msd_origin_time: None,
        order_history: Some(&[]),
        wall_secs: Some(0.1),
        export_config: guarded_cfg,
        provenance,
        cached: CachedObservables::default(),
        force_recompute: false,
    });
    assert!(guarded_bundle.summary_json["order_history"]["latest"].is_null());
    assert!(guarded_bundle.summary_json["order_history"]["stats"].is_null());
    guarded_bundle
        .write_summary_json(&dir.join("guarded.json"))
        .expect("write guarded summary JSON with null order_history.stats");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn default_cluster_radius_matches_analytics_params_for_config() {
    let nacl = hive_core::find_preset("07_ionic_nacl_crystal").expect("nacl preset");
    let nacl_cfg = hive_core::parse_yaml_config(nacl.yaml).expect("parse nacl preset");
    let nacl_radius = hive_analytics::default_cluster_radius(&nacl_cfg);
    assert!(
        (nacl_radius - 3.25).abs() < 1e-6,
        "expected NaCl default cluster radius 3.25 from bond_rules, got {nacl_radius}"
    );
    let nacl_params = hive_analytics::AnalyticsParams::for_config(&nacl_cfg);
    assert_eq!(nacl_params.dbscan_radius, nacl_radius);

    let mut no_bonds_cfg = nacl_cfg.clone();
    no_bonds_cfg.bond_rules.clear();
    no_bonds_cfg.simulation.min_grid_size = 12.5;
    let fallback_radius = hive_analytics::default_cluster_radius(&no_bonds_cfg);
    assert!(
        (fallback_radius - 5.0).abs() < 1e-6,
        "expected grid-spacing fallback 5.0, got {fallback_radius}"
    );
    assert_eq!(
        hive_analytics::AnalyticsParams::for_config(&no_bonds_cfg).dbscan_radius,
        fallback_radius
    );
}

#[test]
fn test_default_cluster_radius_and_gravity_density_axis_inference() {
    use hive_analytics::{default_cluster_radius, AnalyticsParams};
    use hive_core::{find_preset, parse_yaml_config, ForceKind, IndividualForceRule};
    use std::collections::BTreeMap;

    // 1. Without bond rules, radius is (min_grid_size * 0.4).clamp(2.0, 8.0)
    let mut cfg = default_test_config(false, BoundaryMode::Periodic, [40.0, 40.0, 40.0]);
    cfg.simulation.min_grid_size = 3.0;
    assert_eq!(default_cluster_radius(&cfg), 2.0);
    assert_eq!(AnalyticsParams::for_config(&cfg).dbscan_radius, 2.0);

    cfg.simulation.min_grid_size = 10.0;
    assert_eq!(default_cluster_radius(&cfg), 4.0);
    assert_eq!(AnalyticsParams::for_config(&cfg).dbscan_radius, 4.0);

    cfg.simulation.min_grid_size = 30.0;
    assert_eq!(default_cluster_radius(&cfg), 8.0);
    assert_eq!(AnalyticsParams::for_config(&cfg).dbscan_radius, 8.0);

    // 2. With bond rules, radius is bond_rules[0].cutoff.max(1.0)
    cfg.bond_rules.push(BondRule {
        pair: "Alpha-Alpha".into(),
        cutoff: 2.75,
        style: BondStyle::Solid,
        color: None,
        radius: None,
    });
    assert_eq!(default_cluster_radius(&cfg), 2.75);
    assert_eq!(AnalyticsParams::for_config(&cfg).dbscan_radius, 2.75);

    cfg.bond_rules[0].cutoff = 0.4;
    assert_eq!(default_cluster_radius(&cfg), 1.0);
    assert_eq!(AnalyticsParams::for_config(&cfg).dbscan_radius, 1.0);

    // 3. Density axis defaults to 0 (x) when there is no gravity
    assert_eq!(AnalyticsParams::for_config(&cfg).density_axis, 0);

    // 4. Explicit zero gravity keeps density_axis == 0
    cfg.individual.push(IndividualForceRule {
        target: None,
        kind: ForceKind::Gravity,
        params: BTreeMap::from([("force".to_string(), 0.0)]),
    });
    assert_eq!(AnalyticsParams::for_config(&cfg).density_axis, 0);

    // 5. Non-zero gravity infers density_axis == 1 (y)
    cfg.individual[0].params.insert("force".to_string(), -1.25);
    assert_eq!(AnalyticsParams::for_config(&cfg).density_axis, 1);

    // 6. Gravity with empty params uses default -0.05 -> density_axis == 1
    cfg.individual[0].params.clear();
    assert_eq!(AnalyticsParams::for_config(&cfg).density_axis, 1);

    // 7. Preset 19 (OLED bilayer) and Preset 08 (Gravity sedimentation) infer density_axis == 1
    let oled = parse_yaml_config(find_preset("19_oled_bilayer_interface").unwrap().yaml)
        .expect("parse preset 19");
    let oled_params = AnalyticsParams::for_config(&oled);
    assert_eq!(oled_params.density_axis, 1);
    assert_eq!(oled_params.dbscan_radius, default_cluster_radius(&oled));

    let grav = parse_yaml_config(find_preset("08_gravity_sedimentation").unwrap().yaml)
        .expect("parse preset 08");
    let grav_params = AnalyticsParams::for_config(&grav);
    assert_eq!(grav_params.density_axis, 1);
    assert_eq!(grav_params.dbscan_radius, default_cluster_radius(&grav));
}

#[test]
fn catalytic_reaction_exports_species_counts_and_conversion_deltas() {
    use hive_analytics::{
        AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline, CachedObservables,
        RunProvenance,
    };
    use hive_core::{builtin_presets, parse_yaml_config, CpuSimulation, RuntimeOverrides};

    let preset = builtin_presets()
        .iter()
        .find(|p| p.id == "09_catalytic_reaction")
        .expect("09_catalytic_reaction preset");
    let cfg = parse_yaml_config(preset.yaml).expect("parse preset");
    let mut sim = CpuSimulation::new(&cfg, 42);

    let mut history = ThermoHistory::new(64);
    let snap0 = sim.snapshot();
    history.push(compute_thermo(&snap0, &cfg, sim.stats().sum_virial));

    for _ in 0..30 {
        sim.step(10);
        let snap = sim.snapshot();
        history.push(compute_thermo(&snap, &cfg, sim.stats().sum_virial));
    }

    let final_snap = sim.snapshot();
    let final_virial = sim.stats().sum_virial;
    let latest = history.latest().expect("latest thermo");
    assert_eq!(latest.per_species_counts.len(), 3);

    // Verify counts match final snapshot directly.
    let mut snap_counts = [0usize; 3];
    for &t in &final_snap.types {
        snap_counts[t as usize] += 1;
    }
    assert_eq!(latest.per_species_counts, snap_counts);
    assert!(
        latest.per_species_counts[1] > 0,
        "expected non-zero B product count after 300 CPU steps with seed 42"
    );

    let export_cfg = AnalyticsExportConfig::for_config(&cfg);
    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: "0.10.0".to_string(),
        seed: 42,
        preset_id: Some("09_catalytic_reaction".to_string()),
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });
    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: &history,
        virial: final_virial,
        msd_history: None,
        msd_origin_time: None,
        order_history: None,
        wall_secs: Some(0.1),
        export_config: export_cfg,
        provenance,
        cached: CachedObservables::default(),
        force_recompute: false,
    });

    let thermo_json = &bundle.summary_json["thermodynamics"];
    assert_eq!(
        thermo_json["species_counts"]["B"].as_u64(),
        Some(snap_counts[1] as u64)
    );
    assert_eq!(
        thermo_json["species_count_deltas"]["B"].as_i64(),
        Some(snap_counts[1] as i64 - history.points()[0].per_species_counts[1] as i64)
    );
    assert!(thermo_json["species_count_deltas"]["B"].as_i64().unwrap() > 0);
    assert!(thermo_json["species_count_deltas"]["A"].as_i64().unwrap() < 0);

    let dir = std::env::temp_dir().join(format!(
        "hive_analytics_catalytic_counts_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    bundle.write_bundle_dir(&dir).expect("write bundle");
    let csv = std::fs::read_to_string(dir.join("thermodynamics.csv")).expect("thermo csv");
    let header = csv.lines().next().expect("header");
    assert_eq!(
        header,
        "step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure,A_msqv,B_msqv,C_msqv,A_count,B_count,C_count"
    );
    let last_row: Vec<&str> = csv.lines().last().expect("last row").split(',').collect();
    assert_eq!(last_row[11], snap_counts[0].to_string());
    assert_eq!(last_row[12], snap_counts[1].to_string());
    assert_eq!(last_row[13], snap_counts[2].to_string());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn electrolyte_exports_species_msd_pair_shells_bonds_and_multi_pair_materials() {
    use hive_analytics::{
        AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline, CachedObservables,
        RunProvenance,
    };
    use hive_core::{builtin_presets, parse_yaml_config, CpuSimulation, RuntimeOverrides};

    let preset = builtin_presets()
        .iter()
        .find(|p| p.id == "15_electrolyte_dilute")
        .expect("15_electrolyte_dilute preset");
    let cfg = parse_yaml_config(preset.yaml).expect("parse preset");
    let mut sim = CpuSimulation::new(&cfg, 42);

    let mut history = ThermoHistory::new(64);
    let mut msd = MsdTracker::new();
    let snap0 = sim.snapshot();
    history.push(compute_thermo(&snap0, &cfg, sim.stats().sum_virial));
    msd.sample(&snap0);

    for _ in 0..12 {
        sim.step(10);
        let snap = sim.snapshot();
        history.push(compute_thermo(&snap, &cfg, sim.stats().sum_virial));
        msd.sample(&snap);
    }

    let final_snap = sim.snapshot();
    let export_cfg = AnalyticsExportConfig::for_config(&cfg);
    assert_eq!(export_cfg.params.materials_pairs.len(), 3);

    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: "0.10.0".to_string(),
        seed: 42,
        preset_id: Some("15_electrolyte_dilute".to_string()),
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });
    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: &history,
        virial: sim.stats().sum_virial,
        msd_history: Some(msd.history()),
        msd_origin_time: Some(msd.origin_time()),
        order_history: None,
        wall_secs: Some(0.1),
        export_config: export_cfg,
        provenance,
        cached: CachedObservables::default(),
        force_recompute: false,
    });

    // 1. Per-species MSD and DiffusionFit for Cation, Anion, Solvent.
    let latest_msd = bundle.msd_history.last().expect("latest msd");
    assert_eq!(latest_msd.per_species_msd.len(), 3);
    assert_eq!(latest_msd.per_species_diffusion.len(), 3);
    for sp in ["Cation", "Anion", "Solvent"] {
        assert!(
            bundle.summary_json["msd"]["per_species_diffusion"][sp]["d"].is_number(),
            "missing msd.per_species_diffusion.{sp}"
        );
        assert!(
            bundle.summary_json["statistics"]["per_species_diffusion"][sp]["d"].is_number(),
            "missing statistics.per_species_diffusion.{sp}"
        );
    }

    // 2. Partial-RDF shells in rdf.pair_shells and statistics.pair_rdf_shells.
    let pair_shells = bundle.summary_json["rdf"]["pair_shells"]
        .as_object()
        .expect("rdf.pair_shells object");
    assert!(!pair_shells.is_empty());
    assert!(pair_shells.contains_key("Solvent-Solvent"));
    assert!(pair_shells["Solvent-Solvent"]["first_peak_r"].is_number());
    assert_eq!(
        bundle.summary_json["rdf"]["pair_shells"],
        bundle.summary_json["statistics"]["pair_rdf_shells"]
    );

    // 3. Bonds present in summary.json and bonds.csv.
    assert!(bundle.bonds.is_some());
    assert!(bundle.summary_json["bonds"]["total_bonds"].is_number());

    // 4. Multi-pair morphology covers Cation-Anion, Cation-Solvent, Anion-Solvent while preserving `materials`.
    assert!(bundle.summary_json["materials"]["species_a_name"].is_string());
    let mp = bundle.summary_json["materials_pairs"]
        .as_array()
        .expect("materials_pairs array");
    assert_eq!(mp.len(), 3);
    let pair_labels: Vec<String> = mp
        .iter()
        .map(|entry| {
            format!(
                "{}-{}",
                entry["species_a_name"].as_str().unwrap(),
                entry["species_b_name"].as_str().unwrap()
            )
        })
        .collect();
    assert_eq!(
        pair_labels,
        vec!["Cation-Anion", "Cation-Solvent", "Anion-Solvent"]
    );

    let dir = std::env::temp_dir().join(format!(
        "hive_analytics_electrolyte_bundle_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let manifest = bundle.write_bundle_dir(&dir).expect("write bundle");
    assert!(manifest
        .files
        .iter()
        .any(|f| f.dataset == "bonds" && f.path == "bonds.csv"));

    let msd_csv = std::fs::read_to_string(dir.join("msd.csv")).expect("msd.csv");
    let msd_header = msd_csv.lines().next().expect("msd header");
    assert_eq!(
        msd_header,
        "time,msd,diffusion_coeff,Cation_msd,Cation_diffusion_coeff,Anion_msd,Anion_diffusion_coeff,Solvent_msd,Solvent_diffusion_coeff"
    );

    let mat_csv = std::fs::read_to_string(dir.join("materials.csv")).expect("materials.csv");
    // All three pairs use simple identifiers. Escaping with embedded delimiters
    // and newlines is covered separately by the formula-neutralization fixture.
    let mut rows = mat_csv.lines();
    let header: Vec<&str> = rows.next().expect("materials header").split(',').collect();
    assert_eq!(
        &header[4..8],
        &["species_a_id", "species_a", "species_b_id", "species_b"]
    );
    assert_eq!(&header[18..20], &["slabs", "slab_index"]);
    assert_eq!(&header[22..], &["slab_count_a", "slab_count_b"]);
    assert_eq!(bundle.materials_pairs.len(), 3);
    for pair in &bundle.materials_pairs {
        assert_eq!(pair.options.bins, 24);
        for i in 0..pair.options.bins {
            let fields: Vec<&str> = rows.next().expect("one row per slab").split(',').collect();
            assert_eq!(fields.len(), header.len());
            assert_eq!(fields[4], pair.options.species_a.to_string());
            assert_eq!(fields[5], pair.species_a_name);
            assert_eq!(fields[6], pair.options.species_b.to_string());
            assert_eq!(fields[7], pair.species_b_name);
            assert_eq!(fields[9], pair.count_a.to_string());
            assert_eq!(fields[10], pair.count_b.to_string());
            assert_eq!(fields[11], pair.pair_count.to_string());
            assert_eq!(fields[18], "24");
            assert_eq!(fields[19], i.to_string());
            assert_eq!(fields[22], pair.bins_a[i].to_string());
            assert_eq!(fields[23], pair.bins_b[i].to_string());
        }
    }
    assert!(rows.next().is_none(), "unexpected extra material rows");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mic_bond_summary_includes_periodic_wrapping_bonds_while_render_detect_bonds_filters_them() {
    use hive_analytics::{detect_bonds_mic, summarize_bonds};
    use hive_core::parse_yaml_config;

    let yaml = r##"
simulation:
  count: 3
  minGridSize: 4.0
  dT: 0.002
  maxVelocity: 10.0
  maxForce: 1000.0
  threeDimensions: false
  boundary: periodic
  size: { width: 20, height: 20, depth: 20 }
particles:
  silicon: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
bond_rules:
  - { pair: "silicon-silicon", cutoff: 2.75, style: solid, color: "#7dd3fc", radius: 0.24 }
"##;
    let cfg = parse_yaml_config(yaml).expect("parse yaml");
    // Particles 0 and 1 are bonded across the periodic x=0/20 boundary (MIC distance = 2.0).
    // Particles 1 and 2 are bonded in the interior (distance = 2.0).
    let mut snap = make_snapshot_from_positions(
        vec![[0.5, 10.0, 0.0], [18.5, 10.0, 0.0], [16.5, 10.0, 0.0]],
        false,
        BoundaryMode::Periodic,
        [20.0, 20.0, 20.0],
    );
    snap.species_names = vec!["silicon".to_string()].into();

    let render_bonds = detect_bonds(&snap, &cfg);
    assert_eq!(
        render_bonds.len(),
        1,
        "render detect_bonds must skip periodic wrap"
    );

    let mic_bonds = detect_bonds_mic(&snap, &cfg);
    assert_eq!(
        mic_bonds.len(),
        2,
        "detect_bonds_mic must include periodic wrap"
    );

    let summary = summarize_bonds(&snap, &cfg);
    assert_eq!(summary.total_bonds, 2);
    assert_eq!(summary.periodic_wrapping_bonds, 1);
    assert!((summary.mean_length.unwrap() - 2.0).abs() < 1e-5);
    assert_eq!(summary.per_pair.len(), 1);
    assert_eq!(summary.per_pair[0].pair, "silicon-silicon");
    assert_eq!(summary.per_pair[0].count, 2);
}

#[test]
fn non_finite_per_species_msd_rejected_by_summary_and_csv() {
    use hive_analytics::{
        AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline, CachedObservables,
        RunProvenance,
    };
    use hive_core::{builtin_presets, parse_yaml_config, CpuSimulation, RuntimeOverrides};

    let preset = &builtin_presets()[0];
    let mut cfg = parse_yaml_config(preset.yaml).expect("parse preset");
    cfg.simulation.count = 16;
    let sim = CpuSimulation::new(&cfg, 7);
    let snap = sim.snapshot();
    let mut history = ThermoHistory::new(8);
    history.push(compute_thermo(&snap, &cfg, 0.0));

    let bad_msd = vec![MsdPoint {
        time: 0.1,
        msd: 1.0,
        diffusion_coeff: 0.1,
        per_species_msd: vec![1.0, f32::NAN],
        per_species_diffusion: vec![0.1, 0.1],
    }];

    let dir = std::env::temp_dir().join(format!(
        "hive_analytics_bad_species_msd_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    assert!(write_msd_csv(&dir.join("msd.csv"), &bad_msd, &cfg.species_names()).is_err());

    let export_cfg = AnalyticsExportConfig::for_config(&cfg);
    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: "0.10.0".to_string(),
        seed: 7,
        preset_id: None,
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });
    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &snap,
        thermo_history: &history,
        virial: 0.0,
        msd_history: Some(&bad_msd),
        msd_origin_time: Some(0.0),
        order_history: None,
        wall_secs: None,
        export_config: export_cfg,
        provenance,
        cached: CachedObservables::default(),
        force_recompute: false,
    });
    let err = bundle
        .write_summary_json(&dir.join("summary.json"))
        .expect_err("NaN per_species_msd must fail summary validation");
    assert!(err.to_string().contains("per_species_msd"));
    let _ = std::fs::remove_dir_all(&dir);
}
