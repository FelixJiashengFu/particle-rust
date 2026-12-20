use std::io::Cursor;

use glam::DVec3;

use crate::export::xyz_read::*;
use crate::trajectory::{Fields, Trajectory};

fn read_strict_trajectory(xyz: &str) -> anyhow::Result<Trajectory> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("traj.xyz");
    std::fs::write(&path, xyz)?;
    Trajectory::read(&path, Fields::Positions, 0, None)
}

fn expect_strict_err(xyz: &str, context: &str) -> anyhow::Error {
    read_strict_trajectory(xyz)
        .err()
        .unwrap_or_else(|| panic!("trajectory.rs must reject {context}"))
}

fn single_frame_xyz(lattice: &str, pbc: &str, pos: &str) -> String {
    format!(
        "1\nLattice=\"{lattice}\" pbc=\"{pbc}\" Properties=id:I:1:species:S:1:pos:R:3 Step=0 Time=0.0\n1 A {pos}\n"
    )
}

#[test]
fn rejects_non_orthogonal_lattices_in_both_readers() {
    let cases = [
        ("60-degree hexagonal", "10 0 0 5 8.6602540378 0 0 0 10"),
        ("sheared triclinic", "10 0 0 1.5 10 0 0 0 10"),
        (
            "45-degree rotated orthogonal",
            "7.0710678 7.0710678 0 -7.0710678 7.0710678 0 0 0 10",
        ),
        ("90-degree rotated orthogonal", "0 10 0 -10 0 0 0 0 10"),
        ("collinear repeated rows", "10 0 0 10 0 0 0 0 10"),
        (
            "off-diagonal slightly above tolerance",
            "10 2e-5 0 0 10 0 0 0 10",
        ),
    ];

    for (label, lattice) in cases {
        let xyz = single_frame_xyz(lattice, "T T T", "1.0 2.0 3.0");

        let err_xyz = read_extended_xyz_frames_from_reader(Cursor::new(&xyz))
            .expect_err(&format!("xyz_read must reject {label}"));
        let msg_xyz = format!("{err_xyz:#}");
        assert!(
            msg_xyz.contains("frame 1") && msg_xyz.contains("line 2"),
            "{label} (xyz_read) missing frame/line context: {msg_xyz}"
        );
        assert!(
            msg_xyz.contains("non-orthogonal"),
            "{label} (xyz_read) missing non-orthogonal reason: {msg_xyz}"
        );
        assert!(
            msg_xyz.contains("axis-aligned orthorhombic cell"),
            "{label} (xyz_read) missing orthorhombic hint: {msg_xyz}"
        );

        let err_traj = expect_strict_err(&xyz, label);
        let msg_traj = format!("{err_traj:#}");
        assert!(
            msg_traj.contains("frame 1") && msg_traj.contains("line 2"),
            "{label} (trajectory.rs) missing frame/line context: {msg_traj}"
        );
        assert!(
            msg_traj.contains("non-orthogonal"),
            "{label} (trajectory.rs) missing non-orthogonal reason: {msg_traj}"
        );
        assert!(
            msg_traj.contains("axis-aligned orthorhombic cell"),
            "{label} (trajectory.rs) missing orthorhombic hint: {msg_traj}"
        );
    }
}

#[test]
fn rejects_negative_diagonal_and_zero_length_lattices_in_both_readers() {
    let negative_cases = [
        ("negative Lx", "-10 0 0 0 10 0 0 0 10", "T T T", "1 2 3"),
        ("negative Ly", "10 0 0 0 -10 0 0 0 10", "T T T", "1 2 3"),
        (
            "negative Lz in 3D",
            "10 0 0 0 10 0 0 0 -10",
            "T T T",
            "1 2 3",
        ),
        (
            "negative Lz in 2D",
            "10 0 0 0 10 0 0 0 -1",
            "T T F",
            "1 2 0",
        ),
    ];

    for (label, lattice, pbc, pos) in negative_cases {
        let xyz = single_frame_xyz(lattice, pbc, pos);
        for (reader_name, err) in [
            (
                "xyz_read",
                read_extended_xyz_frames_from_reader(Cursor::new(&xyz))
                    .expect_err(&format!("xyz_read must reject {label}")),
            ),
            ("trajectory.rs", expect_strict_err(&xyz, label)),
        ] {
            let msg = format!("{err:#}");
            assert!(
                msg.contains("frame 1") && msg.contains("line 2"),
                "{label} ({reader_name}) missing frame/line context: {msg}"
            );
            assert!(
                msg.contains("negative diagonal"),
                "{label} ({reader_name}) missing negative diagonal reason: {msg}"
            );
            assert!(
                msg.contains("axis-aligned orthorhombic cell"),
                "{label} ({reader_name}) missing orthorhombic hint: {msg}"
            );
        }
    }

    let zero_cases = [
        ("zero Lx in 3D", "0 0 0 0 10 0 0 0 10", "T T T", "1 2 3"),
        ("zero Ly in 2D", "10 0 0 0 0 0 0 0 1", "T T F", "1 2 0"),
        ("zero Lz in 3D", "10 0 0 0 10 0 0 0 0", "T T T", "1 2 3"),
        ("all-zero collinear", "0 0 0 0 0 0 0 0 0", "T T T", "0 0 0"),
    ];

    for (label, lattice, pbc, pos) in zero_cases {
        let xyz = single_frame_xyz(lattice, pbc, pos);
        for (reader_name, err) in [
            (
                "xyz_read",
                read_extended_xyz_frames_from_reader(Cursor::new(&xyz))
                    .expect_err(&format!("xyz_read must reject {label}")),
            ),
            ("trajectory.rs", expect_strict_err(&xyz, label)),
        ] {
            let msg = format!("{err:#}");
            assert!(
                msg.contains("frame 1") && msg.contains("line 2"),
                "{label} ({reader_name}) missing frame/line context: {msg}"
            );
            assert!(
                msg.contains("degenerate zero-length"),
                "{label} ({reader_name}) missing degenerate zero-length reason: {msg}"
            );
            assert!(
                msg.contains("axis-aligned orthorhombic cell"),
                "{label} ({reader_name}) missing orthorhombic hint: {msg}"
            );
        }
    }
}

#[test]
fn rejects_non_finite_and_wrong_length_lattices_in_both_readers() {
    for (label, lattice) in [
        ("NaN entry", "10 0 0 0 NaN 0 0 0 10"),
        ("Inf entry", "10 0 0 0 inf 0 0 0 10"),
        ("too few entries", "10 10 10"),
        ("unparseable token", "10 0 0 0 bad 0 0 0 10"),
    ] {
        let xyz = single_frame_xyz(lattice, "T T T", "1 2 3");
        for (reader_name, err) in [
            (
                "xyz_read",
                read_extended_xyz_frames_from_reader(Cursor::new(&xyz))
                    .expect_err(&format!("xyz_read must reject {label}")),
            ),
            ("trajectory.rs", expect_strict_err(&xyz, label)),
        ] {
            let msg = format!("{err:#}");
            assert!(
                msg.contains("frame 1") && msg.contains("line 2"),
                "{label} ({reader_name}) missing frame/line context: {msg}"
            );
            assert!(
                msg.contains("axis-aligned orthorhombic cell"),
                "{label} ({reader_name}) missing orthorhombic hint: {msg}"
            );
        }
    }
}

#[test]
fn rejects_zero_lz_when_3d_is_inferred_without_pbc_and_reports_exact_frame_line() {
    // No pbc key, Lz = 0, but particle has nonzero z -> 3D frame must reject zero Lz.
    let inferred_3d = "\
1
Lattice=\"10 0 0 0 10 0 0 0 0\" Properties=species:S:1:pos:R:3
A 1.0 2.0 3.0
";
    let err = read_extended_xyz_frames_from_reader(Cursor::new(inferred_3d))
        .expect_err("inferred 3D frame with Lz = 0 must be rejected");
    let msg = format!("{err:#}");
    assert!(msg.contains("frame 1") && msg.contains("line 2"), "{msg}");
    assert!(msg.contains("degenerate zero-length"), "{msg}");

    // Second frame invalid -> must report frame 2 and line 5 (not frame 1).
    let second_frame_bad = "\
1
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=id:I:1:species:S:1:pos:R:3 Step=0 Time=0.0
1 A 1.0 2.0 3.0
1
Lattice=\"10 0 0 5 8.660254 0 0 0 10\" pbc=\"T T T\" Properties=id:I:1:species:S:1:pos:R:3 Step=1 Time=0.1
1 A 1.0 2.0 3.0
";
    let err_xyz = read_extended_xyz_frames_from_reader(Cursor::new(second_frame_bad))
        .expect_err("second frame hexagonal cell must fail in xyz_read");
    let msg_xyz = format!("{err_xyz:#}");
    assert!(
        msg_xyz.contains("frame 2") && msg_xyz.contains("line 5"),
        "xyz_read expected frame 2, line 5: {msg_xyz}"
    );

    let err_traj = expect_strict_err(second_frame_bad, "second frame hexagonal cell");
    let msg_traj = format!("{err_traj:#}");
    assert!(
        msg_traj.contains("frame 2") && msg_traj.contains("line 5"),
        "trajectory.rs expected frame 2, line 5: {msg_traj}"
    );
}

#[test]
fn accepts_valid_orthorhombic_2d_3d_tiny_noise_and_headerless_xyz() {
    // 2D with Lz = 1 and Lz = 0, plus tiny serialization noise within 1e-6 relative tolerance.
    let valid_2d_unit_z = single_frame_xyz("12 1e-9 0 -1e-9 15 0 0 0 1", "T T F", "1 2 0");
    let frames = read_extended_xyz_frames_from_reader(Cursor::new(&valid_2d_unit_z))
        .expect("valid 2D orthorhombic with tiny noise must pass xyz_read");
    assert!(!frames[0].snapshot.is_3d);
    assert_eq!(frames[0].snapshot.box_size, [12.0, 15.0, 0.0]);
    let traj = read_strict_trajectory(&valid_2d_unit_z)
        .expect("valid 2D orthorhombic with tiny noise must pass trajectory.rs");
    assert_eq!(traj.dimensions, 2);
    assert_eq!(traj.cell, DVec3::new(12.0, 15.0, 1.0));

    let valid_2d_zero_z = single_frame_xyz("12 0 0 0 15 0 0 0 0", "T T F", "1 2 0");
    let frames_2d0 = read_extended_xyz_frames_from_reader(Cursor::new(&valid_2d_zero_z))
        .expect("valid 2D orthorhombic with Lz=0 must pass xyz_read");
    assert!(!frames_2d0[0].snapshot.is_3d);
    assert_eq!(frames_2d0[0].snapshot.box_size, [12.0, 15.0, 0.0]);
    let traj_2d0 = read_strict_trajectory(&valid_2d_zero_z)
        .expect("valid 2D orthorhombic with Lz=0 must pass trajectory.rs");
    assert_eq!(traj_2d0.dimensions, 2);
    assert_eq!(traj_2d0.cell, DVec3::new(12.0, 15.0, 1.0));

    // 3D with tiny off-diagonal noise within 1e-6 * 20 = 2e-5.
    let valid_3d = single_frame_xyz("20 1e-6 -1e-6 1e-6 18 0 0 0 16", "T T T", "1 2 3");
    let frames_3d = read_extended_xyz_frames_from_reader(Cursor::new(&valid_3d))
        .expect("valid 3D orthorhombic with tiny noise must pass xyz_read");
    assert!(frames_3d[0].snapshot.is_3d);
    assert_eq!(frames_3d[0].snapshot.box_size, [20.0, 18.0, 16.0]);
    let traj_3d = read_strict_trajectory(&valid_3d)
        .expect("valid 3D orthorhombic with tiny noise must pass trajectory.rs");
    assert_eq!(traj_3d.dimensions, 3);
    assert_eq!(traj_3d.cell, DVec3::new(20.0, 18.0, 16.0));

    // Plain headerless XYZ still infers bounding box from particle coordinates.
    let headerless = "\
2
plain xyz comment line without Lattice
A 3.0 4.0 5.0
B 12.0 8.0 6.0
";
    let plain = read_extended_xyz_frames_from_reader(Cursor::new(headerless))
        .expect("headerless XYZ must still infer bounding box");
    assert_eq!(plain.len(), 1);
    assert!(plain[0].snapshot.is_3d);
    assert_eq!(plain[0].snapshot.box_size, [14.0, 10.0, 10.0]);
}
