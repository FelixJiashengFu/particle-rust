//! Trajectories that end in the middle of a frame, as a killed run or a full disk leaves them.

use std::path::Path;

use hive_core::{parse_yaml_config, BoundaryMode, SimulationConfig};

use super::sample_snapshot;
use crate::export::write_extended_xyz;
use crate::export::xyz_read::*;

fn config() -> SimulationConfig {
    let yaml = "simulation:\n  count: 2\n  size: { width: 10, height: 10, depth: 10 }\nparticles:\n  Ar: { radius: 1 }\n  Si: { radius: 1 }\n";
    parse_yaml_config(yaml).expect("yaml")
}

/// Writes three frames, the way a run does it, and returns the length of the file after each.
fn write_three_frames(path: &Path) -> Vec<usize> {
    let cfg = config();
    (0..3)
        .map(|k| {
            let mut frame = sample_snapshot(10 * k, k as f64, true, BoundaryMode::Periodic);
            frame.positions[0][0] = 1.0 + k as f32;
            // The second species enters in the last frame only.
            frame.types = vec![0, u32::from(k == 2)];
            write_extended_xyz(path, &frame, &cfg, None, None, k > 0).expect("write");
            std::fs::metadata(path).unwrap().len() as usize
        })
        .collect()
}

#[test]
fn a_cut_at_any_byte_of_the_last_frame_leaves_the_frames_before_it() {
    let dir = tempfile::tempdir().unwrap();
    for name in ["frames.xyz", "frames.xyz.gz"] {
        let path = dir.path().join(name);
        let ends = write_three_frames(&path);
        let whole = std::fs::read(&path).unwrap();
        let expected = read_extended_xyz_frames(&path).unwrap();
        assert_eq!(expected.len(), 3);
        for end in ends[1] + 1..=whole.len() {
            std::fs::write(&path, &whole[..end]).unwrap();
            let frames = read_extended_xyz_frames(&path)
                .unwrap_or_else(|err| panic!("{name} cut at byte {end}: {err:#}"));
            // Without its last line break, or without the check sum of its compressed form, the
            // text of the last frame can already be complete.
            let complete = frames.len() == 3;
            assert!(frames.len() == 2 || end + 20 > whole.len(), "{name}: {end}");
            for (frame, expected) in frames.iter().zip(&expected) {
                let (a, b) = (&frame.snapshot, &expected.snapshot);
                assert_eq!((a.step, &a.positions), (b.step, &b.positions));
                assert_eq!((&a.velocities, &a.types), (&b.velocities, &b.types));
            }
            if !complete {
                assert_eq!(*frames[0].snapshot.species_names, ["Ar".to_string()]);
            }

            // One frame at a time gives the same answer.
            let (count, last) = read_extended_xyz_frame(&path, None).unwrap();
            assert_eq!(count, frames.len());
            assert_eq!(
                last.snapshot.positions,
                frames[count - 1].snapshot.positions
            );
            assert_eq!(read_extended_xyz_frame(&path, Some(1)).unwrap().0, 2);
            // Whoever asks for the broken frame gets the error.
            assert_eq!(complete, read_extended_xyz_frame(&path, Some(2)).is_ok());
        }
        // There has to be a complete frame.
        std::fs::write(&path, &whole[..ends[0] / 2]).unwrap();
        assert!(read_extended_xyz_frames(&path).is_err());
    }
}

#[test]
fn damage_before_the_end_stays_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("frames.xyz");
    let ends = write_three_frames(&path);
    let whole = std::fs::read_to_string(&path).unwrap();
    let error_of = |text: String| {
        std::fs::write(&path, text).unwrap();
        format!("{:#}", read_extended_xyz_frames(&path).unwrap_err())
    };
    // A part of the second frame is missing, but the third one follows.
    let gap = format!("{}{}", &whole[..ends[1] - 40], &whole[ends[1]..]);
    error_of(gap);
    // Complete lines, of which the last one is wrong.
    let line = whole[..ends[2] - 1].rfind('\n').unwrap() + 1;
    assert!(error_of(format!("{}Ar 1 2\n", &whole[..line])).contains("columns"));
    // Something that is not the start of a frame.
    assert!(error_of(format!("{whole}the end")).contains("particle count"));

    // Damaged compressed data are not an early end either.
    let path = dir.path().join("frames.xyz.gz");
    let ends = write_three_frames(&path);
    let mut bytes = std::fs::read(&path).unwrap();
    // The check sum of the second frame.
    bytes[ends[1] - 6] ^= 1;
    std::fs::write(&path, bytes).unwrap();
    assert!(read_extended_xyz_frames(&path).is_err());
}
