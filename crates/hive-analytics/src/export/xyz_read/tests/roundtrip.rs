use std::fs;
use std::io::Cursor;

use hive_core::{BoundaryMode, ParticleSnapshot, SimulationConfig};

use super::sample_snapshot;
use crate::export::xyz_read::*;
use crate::export::{write_extended_xyz, write_extended_xyz_trajectory};
use crate::order::OrderMetrics;

#[test]
fn round_trip_gzipped_members() {
    let cfg = SimulationConfig::default();
    let frames = [
        sample_snapshot(0, 0.0, false, BoundaryMode::Periodic),
        sample_snapshot(50, 0.125, false, BoundaryMode::Periodic),
    ];
    let _tmp_dir_1 = tempfile::tempdir().expect("create temp dir");
    let path = _tmp_dir_1
        .path()
        .join(format!("hive_multiframe_{}.xyz.gz", std::process::id()));
    write_extended_xyz_trajectory(&path, &frames, &cfg).unwrap();
    assert!(fs::read(&path).unwrap().starts_with(&[0x1f, 0x8b]));
    let data = read_extended_xyz(&path).unwrap();
    fs::remove_file(path).unwrap();
    assert_eq!(data.len(), 2);
    assert_eq!(data[1].step, 50);
}

#[test]
fn round_trip_multiframe_3d_periodic_trajectory() {
    let cfg = SimulationConfig::default();
    let f0 = sample_snapshot(0, 0.0, true, BoundaryMode::Periodic);
    let f1 = sample_snapshot(50, 0.125, true, BoundaryMode::Periodic);
    let _tmp_dir_2 = tempfile::tempdir().expect("create temp dir");
    let tmp = _tmp_dir_2.path().join("hive_analytics_extxyz_rt_3d.xyz");
    write_extended_xyz_trajectory(&tmp, &[f0.clone(), f1.clone()], &cfg).expect("write trajectory");

    let parsed = read_extended_xyz(&tmp).expect("read trajectory");

    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].step, 0);
    assert!((parsed[0].sim_time - 0.0).abs() < 1e-6);
    assert_eq!(parsed[1].step, 50);
    assert!((parsed[1].sim_time - 0.125).abs() < 1e-6);
    assert!(parsed[0].is_3d);
    assert_eq!(parsed[0].boundary, BoundaryMode::Periodic);
    assert_eq!(parsed[0].box_size, [20.0, 25.0, 30.0]);
    assert_eq!(parsed[0].species_names.as_ref(), &["Ar", "Ne"]);
    assert_eq!(parsed[0].types, vec![0, 1]);
    assert_eq!(parsed[0].orig_ids, vec![10, 20]);
    for i in 0..2 {
        for k in 0..3 {
            assert!((parsed[0].positions[i][k] - f0.positions[i][k]).abs() < 1e-5);
            assert!((parsed[0].velocities[i][k] - f0.velocities[i][k]).abs() < 1e-5);
            assert!((parsed[0].forces[i][k] - f0.forces[i][k]).abs() < 1e-5);
        }
    }
}

#[test]
fn round_trip_2d_softwall_trajectory() {
    let cfg = SimulationConfig::default();
    let f0 = sample_snapshot(10, 0.02, false, BoundaryMode::SoftWall);
    let _tmp_dir_3 = tempfile::tempdir().expect("create temp dir");
    let tmp = _tmp_dir_3.path().join("hive_analytics_extxyz_rt_2d.xyz");
    write_extended_xyz(&tmp, &f0, &cfg, None, None, false).expect("write 2d frame");

    let parsed = read_extended_xyz(&tmp).expect("read 2d frame");

    assert_eq!(parsed.len(), 1);
    assert!(!parsed[0].is_3d);
    assert_eq!(parsed[0].boundary, BoundaryMode::SoftWall);
    assert_eq!(parsed[0].box_size, [20.0, 25.0, 0.0]);
}

#[test]
fn missing_velocity_and_force_columns_default_to_zero() {
    let data = "\
2
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3 Step=5 Time=0.5
O 1.0 2.0 3.0
H 4.0 5.0 6.0
";
    let frames = read_extended_xyz_from_reader(Cursor::new(data)).expect("parse minimal xyz");
    assert_eq!(frames.len(), 1);
    let f = &frames[0];
    assert_eq!(f.len(), 2);
    assert_eq!(f.step, 5);
    assert_eq!(f.velocities, vec![[0.0; 3], [0.0; 3]]);
    assert_eq!(f.forces, vec![[0.0; 3], [0.0; 3]]);
    assert_eq!(f.orig_ids, vec![0, 1]);
    assert_eq!(f.species_names.as_ref(), &["O", "H"]);
}

#[test]
fn missing_velocities_and_explicit_rest_remain_distinct_in_xyz() {
    let cfg = SimulationConfig::default();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("frames.xyz.gz");
    let mut rest = sample_snapshot(0, 0.0, true, BoundaryMode::Periodic);
    rest.velocities.fill([0.0; 3]);
    let mut missing = sample_snapshot(10, 0.1, true, BoundaryMode::Periodic);
    missing.velocities.clear();
    write_extended_xyz_trajectory(&path, &[&rest, &missing], &cfg).unwrap();
    let frames = read_extended_xyz_frames(&path).unwrap();
    assert!(frames[0].has_velocities);
    assert!(!frames[1].has_velocities);
    for frame in &frames {
        assert_eq!(frame.snapshot.velocities, rest.velocities);
        assert_eq!(frame.snapshot.forces, rest.forces);
        assert_eq!(frame.snapshot.orig_ids, rest.orig_ids);
    }
    // Never pad just part of a frame with invented zero velocities.
    rest.velocities.pop();
    let before = fs::read(&path).unwrap();
    assert!(write_extended_xyz(&path, &rest, &cfg, None, None, false).is_err());
    assert_eq!(fs::read(&path).unwrap(), before);
}

#[test]
fn round_trip_oled_host_guest_preserves_unwrapped_counts_clusters_and_temperature() {
    let yaml = include_str!("../../../../../../presets/18_oled_host_guest.yml");
    let cfg = hive_core::parse_yaml_config(yaml).expect("parse 18_oled_host_guest.yml");
    assert_eq!(cfg.particles.len(), 2);
    assert_eq!(cfg.particles[0].name, "Host");
    assert!((cfg.particles[0].def.mass - 1.0).abs() < 1e-6);
    assert_eq!(cfg.particles[1].name, "Guest");
    assert!((cfg.particles[1].def.mass - 1.2).abs() < 1e-6);

    let make_frame = |step: u64, sim_time: f64, shift: f32| ParticleSnapshot {
        positions: vec![
            [0.5, 1.0, 2.0],
            [9.5, 8.5, 7.5],
            [3.0, 4.0, 5.0],
            [6.0, 7.0, 8.0],
        ],
        velocities: vec![
            [0.8, -0.4, 0.2],
            [-1.1, 0.9, -0.6],
            [0.3, 0.7, -0.5],
            [-0.6, -0.3, 1.2],
        ],
        forces: vec![[0.1, 0.0, -0.1]; 4],
        potential_energies: vec![-1.2, -0.8, -1.5, -0.9],
        // Deliberately cross periodic boundaries (box = 10x10x10).
        unwrapped_positions: vec![
            [10.5 + shift, -9.0, 22.0],
            [-10.5, 18.5 + shift, -2.5],
            [3.0, 14.0 + shift, 5.0],
            [16.0, 7.0, 18.0 + shift],
        ],
        // Put Guest (type 1) first to verify name-based metadata mapping is order-independent.
        types: vec![1, 0, 1, 0],
        orig_ids: vec![0, 1, 2, 3],
        local_counts: vec![5.0, 8.0, 4.0, 7.0],
        cluster_ids: Some(vec![0, 1, 0, u32::MAX]),
        step,
        sim_time,
        box_size: [10.0, 10.0, 10.0],
        is_3d: true,
        boundary: BoundaryMode::Periodic,
        species_names: vec!["Host".to_string(), "Guest".to_string()].into(),
        species_masses: vec![1.0, 1.2].into(),
        species_radii: vec![0.53, 0.60].into(),
    };

    let frames = vec![make_frame(0, 0.0, 0.0), make_frame(50, 0.2, 1.5)];
    let _tmp_dir_4 = tempfile::tempdir().expect("create temp dir");
    let tmp = _tmp_dir_4.path().join(format!(
        "hive_analytics_oled_rt_{}_{}.xyz",
        std::process::id(),
        line!()
    ));
    write_extended_xyz_trajectory(&tmp, &frames, &cfg).expect("write oled trajectory");
    let parsed = read_extended_xyz(&tmp).expect("read oled trajectory");

    assert_eq!(parsed.len(), 2);
    let fallback_cfg = SimulationConfig::default();
    for (orig, rt) in frames.iter().zip(&parsed) {
        for i in 0..orig.len() {
            for k in 0..3 {
                assert!(
                    (rt.unwrapped_positions[i][k] - orig.unwrapped_positions[i][k]).abs() < 1e-4,
                    "unwrapped_pos mismatch at particle {i} axis {k}"
                );
            }
            assert!(
                (rt.local_counts[i] - orig.local_counts[i]).abs() < 1e-4,
                "local_count mismatch at particle {i}"
            );
        }
        assert_eq!(rt.cluster_ids, orig.cluster_ids);

        // Verify species masses & radii are mapped by species name accurately.
        let guest_idx = rt
            .species_names
            .iter()
            .position(|n| n == "Guest")
            .expect("Guest species");
        let host_idx = rt
            .species_names
            .iter()
            .position(|n| n == "Host")
            .expect("Host species");
        assert!((rt.species_masses[guest_idx] - 1.2).abs() < 1e-5);
        assert!((rt.species_masses[host_idx] - 1.0).abs() < 1e-5);
        assert!((rt.species_radii[guest_idx] - 0.60).abs() < 1e-5);
        assert!((rt.species_radii[host_idx] - 0.53).abs() < 1e-5);

        // Per-frame temperature must match without needing the original YAML config.
        let orig_t = crate::thermo::compute_thermo(orig, &cfg, 0.0).temperature;
        let rt_t = crate::thermo::compute_thermo(rt, &fallback_cfg, 0.0).temperature;
        assert!(
            (rt_t - orig_t).abs() < 1e-4,
            "temperature mismatch: orig={orig_t}, rt={rt_t}"
        );
    }
}

#[test]
fn global_order_roundtrips_independently_of_local_magnitudes_and_row_order() {
    let mut snap = sample_snapshot(0, 0.0, true, BoundaryMode::Periodic);
    let cfg = SimulationConfig::default();
    snap.orig_ids = vec![20, 10];
    let ord = OrderMetrics {
        cutoff_used: 1.7,
        qualified_fraction: 0.8,
        mean_neighbors: 5.5,
        q4_local_mean: 0.75,
        q6_local_mean: 0.95,
        q4_global: 0.12,
        q6_global: 0.23,
        per_particle_q4: vec![0.7, 0.8],
        per_particle_q6: vec![0.9, 1.0],
        ..Default::default()
    };
    let _tmp_dir_5 = tempfile::tempdir().expect("create temp dir");
    let path = _tmp_dir_5
        .path()
        .join(format!("hive_global_order_{}.xyz", std::process::id()));
    write_extended_xyz(&path, &snap, &cfg, Some(&ord), None, false).unwrap();
    let parsed = read_extended_xyz_frames(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let got = parsed[0].order.as_ref().unwrap();
    assert_eq!(parsed[0].snapshot.orig_ids, vec![10, 20]);
    assert_eq!(got.per_particle_q6, vec![1.0, 0.9]);
    assert!(parsed[0].order_complete);
    assert_eq!(got.cutoff_used, ord.cutoff_used);
    assert_eq!(got.qualified_fraction, ord.qualified_fraction);
    assert_eq!(got.mean_neighbors, ord.mean_neighbors);
    assert_eq!(got.q6_local_mean, ord.q6_local_mean);
    assert_eq!(got.q4_global, ord.q4_global);
    assert_eq!(got.q6_global, ord.q6_global);
}

#[test]
fn parses_order_mass_and_radius_columns() {
    let data = "\
2
Lattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"T T F\" Properties=species:S:1:pos:R:3:mass:R:1:radius:R:1:psi4:R:1:psi6:R:1 Step=10 Time=0.25
A 1.0 2.0 0.0 2.5 0.75 0.40 0.80
B 4.0 5.0 0.0 3.5 1.25 0.60 0.90
";
    let frames =
        read_extended_xyz_frames_from_reader(Cursor::new(data)).expect("parse order/mass xyz");
    assert_eq!(frames.len(), 1);
    let f = &frames[0];
    assert_eq!(f.snapshot.species_names.as_ref(), &["A", "B"]);
    assert!((f.snapshot.species_masses[0] - 2.5).abs() < 1e-5);
    assert!((f.snapshot.species_masses[1] - 3.5).abs() < 1e-5);
    assert!((f.snapshot.species_radii[0] - 0.75).abs() < 1e-5);
    assert!((f.snapshot.species_radii[1] - 1.25).abs() < 1e-5);
    let ord = f.order.as_ref().expect("parsed order metrics");
    assert_eq!(ord.per_particle_psi4, vec![0.40, 0.60]);
    assert_eq!(ord.per_particle_psi6, vec![0.80, 0.90]);
    assert!(!f.order_complete);
    assert_eq!(ord.psi4_global, 0.0);

    assert_eq!(ord.psi6_global, 0.0);
}

#[test]
fn parses_large_multiframe_extended_xyz_fixture_with_mass_and_radius() {
    use std::fmt::Write as _;
    use std::time::Instant;

    let n_frames = 20usize;
    let n_particles = 1000usize;
    let mut buf = String::with_capacity(n_frames * n_particles * 96);
    for f in 0..n_frames {
        writeln!(buf, "{n_particles}").unwrap();
        writeln!(
            buf,
            "Lattice=\"40 0 0 0 40 0 0 0 40\" pbc=\"T T T\" Properties=species:S:1:pos:R:3:velo:R:3:mass:R:1:radius:R:1 Step={} Time={:.3}",
            f * 10,
            f as f64 * 0.1
        )
        .unwrap();
        for i in 0..n_particles {
            let sp = if i % 2 == 0 { "A" } else { "B" };
            let mass = if i % 2 == 0 { 1.5 } else { 2.5 };
            let radius = if i % 2 == 0 { 0.8 } else { 1.2 };
            writeln!(
                buf,
                "{sp} {:.3} {:.3} {:.3} {:.3} {:.3} {:.3} {mass} {radius}",
                (i % 40) as f32 + 0.1 * f as f32,
                ((i / 40) % 40) as f32,
                (i / 1600) as f32 + 0.5,
                0.5,
                -0.25,
                0.125,
            )
            .unwrap();
        }
    }

    let start = Instant::now();
    let frames = read_extended_xyz_frames_from_reader(Cursor::new(buf.as_bytes()))
        .expect("parse multi-frame fixture");
    let elapsed = start.elapsed();

    assert_eq!(frames.len(), n_frames);
    assert_eq!(frames[0].snapshot.len(), n_particles);
    assert_eq!(frames[0].snapshot.species_names.as_ref(), &["A", "B"]);
    assert!((frames[0].snapshot.species_masses[0] - 1.5).abs() < 1e-5);
    assert!((frames[0].snapshot.species_masses[1] - 2.5).abs() < 1e-5);
    assert!((frames[0].snapshot.species_radii[0] - 0.8).abs() < 1e-5);
    assert!((frames[0].snapshot.species_radii[1] - 1.2).abs() < 1e-5);
    assert!(
        elapsed.as_secs() < 10,
        "multi-frame parse took unexpectedly long: {elapsed:?}"
    );
}

#[test]
fn parses_valid_extxyz_with_extra_other_columns() {
    let data = "\
2
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:custom_tag:S:1:pos:R:3:dipole:R:4:id:I:1 Step=7 Time=1.5
Ar tagA 1.0 2.0 3.0 0.1 0.2 0.3 0.4 42
Ne tagB 4.0 5.0 6.0 0.5 0.6 0.7 0.8 99
";
    let frames = read_extended_xyz_frames_from_reader(Cursor::new(data))
        .expect("valid Extended XYZ with extra Other columns should parse");
    assert_eq!(frames.len(), 1);
    let snap = &frames[0].snapshot;
    assert_eq!(snap.step, 7);
    assert_eq!(snap.species_names.as_ref(), &["Ar", "Ne"]);
    assert_eq!(snap.positions, vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
    assert_eq!(snap.orig_ids, vec![42, 99]);
}

#[test]
fn missing_time_headers_synthesize_monotonic_timestamps_and_record_provenance() {
    // 1. Omitted time= and step= -> falls back to 0.0, 1.0, 2.0.
    let no_time_or_step = "\
1
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3
Ar 1.0 2.0 3.0
1
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3
Ar 1.5 2.0 3.0
1
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3
Ar 2.0 2.0 3.0
";
    let frames =
        read_extended_xyz_frames_from_reader(Cursor::new(no_time_or_step)).expect("parse no time");
    assert_eq!(frames.len(), 3);
    assert_eq!(
        frames
            .iter()
            .map(|f| f.snapshot.sim_time)
            .collect::<Vec<_>>(),
        vec![0.0, 1.0, 2.0]
    );
    assert!(frames.iter().all(|f| !f.has_explicit_time));
    assert!(frames.iter().all(|f| !f.has_unwrapped_positions));

    // 2. Omitted time= with explicit step= (including non-increasing duplicate step).
    let with_steps = "\
1
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3 Step=5
Ar 1.0 2.0 3.0
1
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3 Step=5
Ar 1.5 2.0 3.0
1
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3 Step=20
Ar 2.0 2.0 3.0
";
    let frames =
        read_extended_xyz_frames_from_reader(Cursor::new(with_steps)).expect("parse steps");
    assert_eq!(
        frames
            .iter()
            .map(|f| f.snapshot.sim_time)
            .collect::<Vec<_>>(),
        vec![5.0, 6.0, 20.0]
    );
    assert!(frames.iter().all(|f| !f.has_explicit_time));

    // 3. Mixed headers: frame 0 has explicit Time=10.0, frame 1 omits time= (Step=1), frame 2 has explicit Time=12.5.
    let mixed = "\
1
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3 Step=0 Time=10.0
Ar 1.0 2.0 3.0
1
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3 Step=1
Ar 1.5 2.0 3.0
1
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3 Step=2 Time=12.5
Ar 2.0 2.0 3.0
";
    let frames = read_extended_xyz_frames_from_reader(Cursor::new(mixed)).expect("parse mixed");
    assert_eq!(
        frames
            .iter()
            .map(|f| f.snapshot.sim_time)
            .collect::<Vec<_>>(),
        vec![10.0, 11.0, 12.5]
    );
    assert_eq!(
        frames
            .iter()
            .map(|f| f.has_explicit_time)
            .collect::<Vec<_>>(),
        vec![true, false, true]
    );
}

#[test]
fn explicit_time_and_unwrapped_pos_record_true_provenance_and_preserve_duplicates() {
    let explicit = "\
1
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3:unwrapped_pos:R:3 Step=0 Time=0.25
Ar 9.5 0.0 0.0 9.5 0.0 0.0
1
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3:unwrapped_pos:R:3 Step=1 Time=0.25
Ar 0.5 0.0 0.0 10.5 0.0 0.0
";
    let frames =
        read_extended_xyz_frames_from_reader(Cursor::new(explicit)).expect("parse explicit");
    assert_eq!(frames.len(), 2);
    assert!(frames.iter().all(|f| f.has_explicit_time));
    assert!(frames.iter().all(|f| f.has_unwrapped_positions));
    // Intentional duplicate explicit timestamps are preserved verbatim.
    assert_eq!(frames[0].snapshot.sim_time, 0.25);
    assert_eq!(frames[1].snapshot.sim_time, 0.25);
    assert_eq!(frames[1].snapshot.unwrapped_positions[0], [10.5, 0.0, 0.0]);
}
