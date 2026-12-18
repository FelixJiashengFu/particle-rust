use super::*;

fn read_xyz(xyz: &str, fields: Fields, start: u64, stop: Option<u64>) -> Result<Trajectory> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("traj.xyz");
    std::fs::write(&path, xyz)?;
    Trajectory::read(&path, fields, start, stop)
}

fn f(step: u64, rows: &str) -> String {
    let (n, time) = (rows.lines().count(), step as f64 * 0.1);
    format!(
        "{n}\nLattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"T T F\" \
         Properties=id:I:1:species:S:1:unwrapped_pos:R:3:velo:R:3 Step={step} Time={time}\n{rows}\n"
    )
}

#[test]
fn strictly_sorted_frames_preserve_positions_and_velocities() {
    let xyz = f(0, "1 Na 1 2 0 0.1 0.2 0\n5 Cl 3 4 0 -0.1 -0.2 0")
        + &f(10, "1 Na 1.5 2.5 0 0.3 0.4 0\n5 Cl 3.5 4.5 0 -0.3 -0.4 0");
    let t = read_xyz(&xyz, Fields::UnwrappedAndVelocity, 0, None).unwrap();
    assert_eq!(t.identities, vec![(1, "Na".into()), (5, "Cl".into())]);
    assert_eq!(t.frames.len(), 2);
    assert_eq!(t.frames[1].positions[0], DVec3::new(1.5, 2.5, 0.0));
    assert_eq!(t.frames[1].velocities[1], DVec3::new(-0.3, -0.4, 0.0));
}

#[test]
fn reordered_frame_zero_and_later_frames_align_by_id() {
    let xyz = f(
        0,
        "9 Cl 9 0 0 0.9 0 0\n2 Na 2 0 0 0.2 0 0\n5 Na 5 0 0 0.5 0 0",
    ) + &f(
        5,
        "2 Na 2.1 0 0 1.2 0 0\n9 Cl 9.1 0 0 1.9 0 0\n5 Na 5.1 0 0 1.5 0 0",
    ) + &f(
        10,
        "5 Na 5.2 0 0 2.5 0 0\n2 Na 2.2 0 0 2.2 0 0\n9 Cl 9.2 0 0 2.9 0 0",
    );
    let t = read_xyz(&xyz, Fields::UnwrappedAndVelocity, 0, None).unwrap();
    let ids: Vec<u64> = t.identities.iter().map(|(id, _)| *id).collect();
    assert_eq!(ids, vec![2, 5, 9]);
    assert_eq!(t.frames[0].positions[0], DVec3::new(2.0, 0.0, 0.0));
    assert_eq!(t.frames[1].positions[1], DVec3::new(5.1, 0.0, 0.0));
    assert_eq!(t.frames[1].velocities[2], DVec3::new(1.9, 0.0, 0.0));
    assert_eq!(t.frames[2].positions[2], DVec3::new(9.2, 0.0, 0.0));
    assert_eq!(t.frames[2].velocities[0], DVec3::new(2.2, 0.0, 0.0));
}

#[test]
fn duplicate_ids_and_species_mismatches_are_rejected() {
    let f0 = f(0, "1 Na 1 0 0 0 0 0\n2 Cl 2 0 0 0 0 0");
    let f0_3 = f(0, "1 Na 1 0 0 0 0 0\n2 Cl 2 0 0 0 0 0\n3 Na 3 0 0 0 0 0");
    for case in [
        f(0, "5 Na 1 0 0 0 0 0\n5 Na 2 0 0 0 0 0"),
        f0_3 + &f(5, "3 Na 3 0 0 0 0 0\n1 Na 1 0 0 0 0 0\n3 Na 3 0 0 0 0 0"),
        f0.clone() + &f(5, "1 Na 1 0 0 0 0 0\n2 Na 2 0 0 0 0 0"),
        f0 + &f(5, "2 Na 2 0 0 0 0 0\n1 Na 1 0 0 0 0 0"),
    ] {
        assert!(read_xyz(&case, Fields::Unwrapped, 0, None).is_err());
    }
}

#[test]
fn skipped_step_window_frames_still_validate_strictly() {
    let valid = f(0, "2 Cl 2 0 0 0 0 0\n1 Na 1 0 0 0 0 0")
        + &f(10, "1 Na 1.5 0 0 0.1 0 0\n2 Cl 2.5 0 0 0.2 0 0")
        + &f(20, "2 Cl 3 0 0 0 0 0\n1 Na 2 0 0 0 0 0");
    let t = read_xyz(&valid, Fields::UnwrappedAndVelocity, 10, Some(10)).unwrap();
    assert_eq!((t.frames.len(), t.frames[0].step), (1, 10));
    assert_eq!(t.identities, vec![(1, "Na".into()), (2, "Cl".into())]);
    assert_eq!(t.frames[0].positions[1], DVec3::new(2.5, 0.0, 0.0));
    let bad_before = valid.replace("1 Na 1 0 0 0 0 0", "1 Na nan 0 0 0 0 0");
    let bad_after = valid.replace("2 Cl 3 0 0 0 0 0", "2 Na 3 0 0 0 0 0");
    assert!(read_xyz(&bad_before, Fields::Unwrapped, 10, Some(10)).is_err());
    assert!(read_xyz(&bad_after, Fields::Unwrapped, 10, Some(10)).is_err());
}
