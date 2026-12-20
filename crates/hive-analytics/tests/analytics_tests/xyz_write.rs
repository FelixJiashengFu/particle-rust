use std::io::{Cursor, Read};

use flate2::bufread::GzDecoder;
use hive_analytics::export::{
    read_extended_xyz_frames, write_extended_xyz, write_extended_xyz_trajectory,
};
use hive_analytics::trajectory;
use hive_core::{BoundaryMode, ParticleDef, SpeciesSpec};

use crate::common::{default_test_config, make_snapshot_from_positions};

fn count_gzip_members_and_decode(gz_bytes: &[u8]) -> (usize, String) {
    let mut cursor = Cursor::new(gz_bytes);
    let mut members = 0usize;
    let mut decoded = String::new();
    while (cursor.position() as usize) < gz_bytes.len() {
        let mut decoder = GzDecoder::new(&mut cursor);
        decoder.read_to_string(&mut decoded).unwrap();
        members += 1;
    }
    (members, decoded)
}

#[test]
fn test_extended_xyz_species_table_exact_formatting() {
    let tmp_dir = tempfile::tempdir().unwrap();
    let mut cfg = default_test_config(true, BoundaryMode::Periodic, [20.0, 20.0, 20.0]);
    cfg.particles = vec![
        SpeciesSpec {
            name: "Ignored0".to_string(),
            def: ParticleDef {
                mass: 1.0,
                radius: 0.5,
                ..ParticleDef::default()
            },
        },
        SpeciesSpec {
            name: "Ignored1".to_string(),
            def: ParticleDef {
                mass: 2.0,
                radius: 0.6,
                ..ParticleDef::default()
            },
        },
        SpeciesSpec {
            name: "Guest B".to_string(),
            def: ParticleDef {
                mass: 3.0,
                radius: 0.7,
                ..ParticleDef::default()
            },
        },
    ];

    let mut snap = make_snapshot_from_positions(
        vec![
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
            [10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0],
        ],
        true,
        BoundaryMode::Periodic,
        [20.0, 20.0, 20.0],
    );
    snap.step = 42;
    snap.sim_time = 1.25;
    snap.potential_energies.clear();
    snap.unwrapped_positions.clear();
    snap.local_counts.clear();
    // Deliberately unsorted orig_ids to verify sorting + species lookup together.
    snap.orig_ids = vec![50, 10, 40, 20, 30];
    // type 0: sanitized, type 1: empty after sanitization -> S1,
    // type 2: from config ("Guest B" -> Guest_B),
    // type 3: out of name table but has mass/radius -> X,
    // type 99: far out of range -> X.
    snap.types = vec![99, 0, 3, 1, 2];
    snap.species_names = vec!["  'Host, A:1=2'  ".to_string(), "\"' : , =\"".to_string()].into();
    snap.species_masses = vec![1.5, 2.5, 3.5, 4.5].into();
    snap.species_radii = vec![0.4, 0.5, 0.6, 0.8].into();

    let path = tmp_dir.path().join("species_exact.xyz");
    write_extended_xyz(&path, &snap, &cfg, None, None, false).unwrap();

    let actual = std::fs::read_to_string(&path).unwrap();
    let expected = concat!(
        "5\n",
        "Lattice=\"20.000000 0.0 0.0 0.0 20.000000 0.0 0.0 0.0 20.000000\" ",
        "pbc=\"T T T\" ",
        "Properties=species:S:1:pos:R:3:velo:R:3:force:R:3:id:I:1 ",
        "Step=42 Time=1.25000000 ",
        "SpeciesMasses=\"Host_A_1_2:1.500000 S1:2.500000 Guest_B:3.500000 X:4.500000\" ",
        "SpeciesRadii=\"Host_A_1_2:0.400000 S1:0.500000 Guest_B:0.600000 X:0.800000\"\n",
        "Host_A_1_2 4.000000 5.000000 6.000000 0.000000 0.000000 0.000000 0.000000 0.000000 0.000000 10\n",
        "S1 10.000000 11.000000 12.000000 0.000000 0.000000 0.000000 0.000000 0.000000 0.000000 20\n",
        "Guest_B 13.000000 14.000000 15.000000 0.000000 0.000000 0.000000 0.000000 0.000000 0.000000 30\n",
        "X 7.000000 8.000000 9.000000 0.000000 0.000000 0.000000 0.000000 0.000000 0.000000 40\n",
        "X 1.000000 2.000000 3.000000 0.000000 0.000000 0.000000 0.000000 0.000000 0.000000 50\n",
    );
    assert_eq!(actual, expected);
}

#[test]
fn test_extended_xyz_trajectory_single_gzip_member_and_roundtrip() {
    let tmp_dir = tempfile::tempdir().unwrap();
    let cfg = default_test_config(true, BoundaryMode::Periodic, [20.0, 20.0, 20.0]);

    let frames: Vec<_> = (0..5)
        .map(|f| {
            let offset = f as f32 * 0.5;
            let mut snap = make_snapshot_from_positions(
                vec![
                    [1.0 + offset, 2.0, 3.0],
                    [4.0, 5.0 + offset, 6.0],
                    [7.0, 8.0, 9.0 + offset],
                ],
                true,
                BoundaryMode::Periodic,
                [20.0, 20.0, 20.0],
            );
            snap.step = f as u64 * 10;
            snap.sim_time = f as f64 * 0.25;
            snap.types = vec![0, 1, 7];
            snap.species_names = vec!["Host A".to_string(), "".to_string()].into();
            snap.species_masses = vec![1.0, 2.0].into();
            snap.species_radii = vec![0.5, 0.6].into();
            snap
        })
        .collect();

    let xyz_path = tmp_dir.path().join("traj.xyz");
    let gz_path = tmp_dir.path().join("traj.xyz.gz");
    write_extended_xyz_trajectory(&xyz_path, &frames, &cfg).unwrap();
    write_extended_xyz_trajectory(&gz_path, &frames, &cfg).unwrap();

    let expected_plain = std::fs::read_to_string(&xyz_path).unwrap();
    let gz_bytes = std::fs::read(&gz_path).unwrap();

    let (member_count, decoded) = count_gzip_members_and_decode(&gz_bytes);
    assert_eq!(
        member_count, 1,
        "expected a single gzip member covering the entire trajectory archive"
    );
    assert_eq!(decoded, expected_plain);

    // Round-trip through both read_extended_xyz_frames and Trajectory::read.
    let loaded = read_extended_xyz_frames(&gz_path).unwrap();
    assert_eq!(loaded.len(), frames.len());
    for (idx, (got, want)) in loaded.iter().zip(&frames).enumerate() {
        assert_eq!(got.snapshot.step, want.step, "frame {idx} step");
        assert!(
            (got.snapshot.sim_time - want.sim_time).abs() < 1e-7,
            "frame {idx} sim_time"
        );
        assert_eq!(got.snapshot.len(), want.len(), "frame {idx} len");
        assert_eq!(
            got.snapshot.species_names.as_ref(),
            &["Host_A".to_string(), "S1".to_string(), "X".to_string()]
        );
    }

    let traj =
        trajectory::Trajectory::read(&gz_path, trajectory::Fields::Positions, 0, None).unwrap();
    assert_eq!(traj.frames.len(), frames.len());
}

#[test]
fn test_extended_xyz_append_gzip_writes_one_member_per_call() {
    let tmp_dir = tempfile::tempdir().unwrap();
    let cfg = default_test_config(true, BoundaryMode::Periodic, [20.0, 20.0, 20.0]);
    let gz_path = tmp_dir.path().join("appended.xyz.gz");

    for f in 0..3 {
        let mut snap = make_snapshot_from_positions(
            vec![[1.0 + f as f32, 2.0, 3.0]],
            true,
            BoundaryMode::Periodic,
            [20.0, 20.0, 20.0],
        );
        snap.step = f as u64 * 5;
        snap.sim_time = f as f64 * 0.5;
        write_extended_xyz(&gz_path, &snap, &cfg, None, None, f > 0).unwrap();
    }

    let gz_bytes = std::fs::read(&gz_path).unwrap();
    let (member_count, _) = count_gzip_members_and_decode(&gz_bytes);
    assert_eq!(
        member_count, 3,
        "append-mode gzip writes should emit one gzip member per call"
    );

    let loaded = read_extended_xyz_frames(&gz_path).unwrap();
    assert_eq!(loaded.len(), 3);
    assert_eq!(loaded[0].snapshot.step, 0);
    assert_eq!(loaded[1].snapshot.step, 5);
    assert_eq!(loaded[2].snapshot.step, 10);
}
