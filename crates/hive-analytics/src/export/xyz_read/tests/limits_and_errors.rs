use std::fs::File;
use std::io::{Cursor, Write};
use std::path::Path;
use std::sync::Arc;

use hive_core::MAX_SPECIES_COUNT;

use crate::export::xyz_read::*;

#[test]
fn rejects_truncated_or_malformed_xyz() {
    let truncated = "\
3
Lattice=\"10 0 0 0 10 0 0 0 10\" Properties=species:S:1:pos:R:3
A 1.0 2.0 3.0
A 4.0 5.0 6.0
";
    assert!(read_extended_xyz_from_reader(Cursor::new(truncated)).is_err());

    let bad_count = "not_a_number\nProperties=species:S:1:pos:R:3\n";
    assert!(read_extended_xyz_from_reader(Cursor::new(bad_count)).is_err());

    let empty = "   \n  \n";
    assert!(read_extended_xyz_from_reader(Cursor::new(empty)).is_err());

    // A hostile particle count must be rejected before it sizes any allocation.
    let huge_count = "99999999999999\nProperties=species:S:1:pos:R:3\n";
    let err = read_extended_xyz_from_reader(Cursor::new(huge_count)).unwrap_err();
    assert!(err.to_string().contains("exceeds the maximum"), "{err:#}");

    let bad_float = "\
1
Properties=species:S:1:pos:R:3
A 1.0 NaN 3.0
";
    assert!(read_extended_xyz_from_reader(Cursor::new(bad_float)).is_err());

    // Messages quote only the start of what they reject.
    let long = "é".repeat(5_000);
    for text in [
        format!("{long}\nProperties=species:S:1:pos:R:3\nA 1 2 3\n"),
        format!("1\nProperties={long}\nA 1 2 3\n"),
        format!("1\nProperties={long}:R:0\nA 1 2 3\n"),
        format!("1\nProperties=pos:R:{long}\nA 1 2 3\n"),
        format!("1\nLattice=\"{long}\"\nA 1 2 3\n"),
        format!("1\nProperties=species:S:1:pos:R:3\nA 1 {long} 3\n"),
        format!("1\nProperties=species:S:1:pos:R:3:id:I:1\nA 1 2 3 {long}\n"),
    ] {
        let error = read_extended_xyz_from_reader(Cursor::new(text)).unwrap_err();
        assert!(format!("{error:#}").len() < 500, "{error:#}");
    }
}

#[test]
fn reads_all_gallery_gzipped_trajectories_and_rejects_oversized_gzip() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let frames_dir = manifest_dir.join("../../docs/phase-gallery/frames");
    for name in [
        "argon-film.xyz.gz",
        "colloid-demixing.xyz.gz",
        "ionic-film.xyz.gz",
        "silicon-cycle.xyz.gz",
    ] {
        let path = frames_dir.join(name);
        let frames = read_extended_xyz(&path)
            .unwrap_or_else(|e| panic!("failed to load gallery trajectory {name}: {e:#}"));
        assert!(!frames.is_empty(), "{name} should have at least one frame");
        assert!(
            !frames[0].is_empty(),
            "{name} frame 0 should have particles"
        );
    }

    // Write a gzipped payload whose decompressed size exceeds MAX_TRAJECTORY_BYTES.
    let _tmp_dir_6 = tempfile::tempdir().expect("create temp dir");
    let bomb_path = _tmp_dir_6.path().join(format!(
        "hive_analytics_gz_bomb_{}_{}.xyz.gz",
        std::process::id(),
        line!()
    ));
    {
        let file = File::create(&bomb_path).expect("create gz bomb");
        let mut enc = flate2::write::GzEncoder::new(file, flate2::Compression::fast());
        let chunk = vec![b' '; 1024 * 1024];
        let mib_count = (MAX_TRAJECTORY_BYTES / (1024 * 1024)) + 2;
        for _ in 0..mib_count {
            enc.write_all(&chunk).expect("write bomb chunk");
        }
        enc.finish().expect("finish gz bomb");
    }
    let err = read_extended_xyz(&bomb_path).expect_err("oversized gzip must be rejected");
    assert!(
        format!("{err:#}").contains("exceeds maximum allowed size"),
        "unexpected error: {err:#}"
    );
}

#[test]
fn enforces_max_species_count_boundary_and_shares_metadata_via_arc() {
    // Exactly MAX_SPECIES_COUNT (256) distinct species across 2 frames must succeed and share Arc.
    let mut ok_data = String::new();
    for frame_idx in 0..2 {
        ok_data.push_str(&format!("{MAX_SPECIES_COUNT}\n"));
        ok_data.push_str(&format!(
            "Properties=species:S:1:pos:R:3 Step={frame_idx} Time={frame_idx}.0\n"
        ));
        for s in 0..MAX_SPECIES_COUNT {
            ok_data.push_str(&format!("S{s} 0.0 0.0 0.0\n"));
        }
    }
    let frames = read_extended_xyz_frames_from_reader(Cursor::new(&ok_data))
        .expect("256 distinct species must succeed");
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[0].snapshot.species_names.len(), MAX_SPECIES_COUNT);
    assert!(Arc::ptr_eq(
        &frames[0].snapshot.species_names,
        &frames[1].snapshot.species_names
    ));
    assert!(Arc::ptr_eq(
        &frames[0].snapshot.species_masses,
        &frames[1].snapshot.species_masses
    ));
    assert!(Arc::ptr_eq(
        &frames[0].snapshot.species_radii,
        &frames[1].snapshot.species_radii
    ));

    // 257th distinct species must fail cleanly with line context.
    let mut too_many = String::new();
    let count = MAX_SPECIES_COUNT + 1;
    too_many.push_str(&format!("{count}\nProperties=species:S:1:pos:R:3\n"));
    for s in 0..count {
        too_many.push_str(&format!("S{s} 0.0 0.0 0.0\n"));
    }
    let err = read_extended_xyz_frames_from_reader(Cursor::new(&too_many))
        .expect_err("257 distinct species must fail");
    let msg = format!("{err:#}");
    assert!(
        msg.contains(&format!("line {}", 2 + count)),
        "expected line context in error: {msg}"
    );
    assert!(
        msg.contains("exceeds the maximum allowed"),
        "unexpected error: {msg}"
    );
}

#[test]
fn enforces_max_species_count_on_header_metadata() {
    // 256 named entries repeated across two frames must succeed.
    let named_ok: String = (0..MAX_SPECIES_COUNT)
        .map(|i| format!("S{i}:1.5"))
        .collect::<Vec<_>>()
        .join(" ");
    let frame_ok = format!(
        "1\nProperties=species:S:1:pos:R:3 SpeciesMasses=\"{named_ok}\" SpeciesRadii=\"{named_ok}\"\nS0 0.0 0.0 0.0\n"
    );
    let two_frames = format!("{frame_ok}{frame_ok}");
    let frames = read_extended_xyz_frames_from_reader(Cursor::new(&two_frames))
        .expect("256 named metadata entries must succeed");
    assert_eq!(frames.len(), 2);

    // 257th named entry in SpeciesMasses must fail cleanly with line context.
    let named_over = format!("{named_ok} S{MAX_SPECIES_COUNT}:1.5");
    let bad_named = format!(
        "1\nProperties=species:S:1:pos:R:3 SpeciesMasses=\"{named_over}\"\nS0 0.0 0.0 0.0\n"
    );
    let err = read_extended_xyz_frames_from_reader(Cursor::new(&bad_named))
        .expect_err("257 named SpeciesMasses entries must fail");
    let msg = format!("{err:#}");
    assert!(msg.contains("line 2"), "expected line 2 context: {msg}");
    assert!(msg.contains("SpeciesMasses"), "expected field name: {msg}");

    // 256 positional entries succeed, 257th fails.
    let pos_ok = vec!["1.25"; MAX_SPECIES_COUNT].join(" ");
    let ok_positional =
        format!("1\nProperties=species:S:1:pos:R:3 SpeciesRadii=\"{pos_ok}\"\nS0 0.0 0.0 0.0\n");
    read_extended_xyz_frames_from_reader(Cursor::new(&ok_positional))
        .expect("256 positional metadata entries must succeed");

    let pos_over = vec!["1.25"; MAX_SPECIES_COUNT + 1].join(" ");
    let bad_positional =
        format!("1\nProperties=species:S:1:pos:R:3 SpeciesRadii=\"{pos_over}\"\nS0 0.0 0.0 0.0\n");
    let err = read_extended_xyz_frames_from_reader(Cursor::new(&bad_positional))
        .expect_err("257 positional SpeciesRadii entries must fail");
    let msg = format!("{err:#}");
    assert!(msg.contains("line 2"), "expected line 2 context: {msg}");
    assert!(msg.contains("SpeciesRadii"), "expected field name: {msg}");
}

#[test]
fn one_frame_can_be_read_from_a_file_beyond_the_trajectory_limits() {
    let frame = |k: usize| {
        let species = if k < 3 { "A" } else { "B" };
        format!("2\nProperties=species:S:1:pos:R:3 Step={k}\nA 0 0 {k}\n{species} 1 1 {k}\n")
    };
    let text: String = (0..5).map(frame).collect();
    let limits = Limits {
        frames: 1,
        particles: 2,
        bytes: 1024,
    };
    let read = |only| parse_frames(Cursor::new(&text), &limits, only, "test");
    assert!(read(None).is_err());
    for (index, count, step) in [(None, 5, 4), (Some(1), 2, 1), (Some(9), 5, 4)] {
        let (frames_read, frames) = read(Some(index)).unwrap();
        assert_eq!((frames_read, frames.len()), (count, 1));
        let snapshot = &frames[0].snapshot;
        assert_eq!((snapshot.step, snapshot.sim_time), (step, step as f64));
        assert_eq!(snapshot.types[1] as usize + 1, snapshot.species_names.len());
        assert!(!frames[0].has_box);
    }
}

#[test]
fn an_endless_line_is_refused_before_it_fills_the_memory() {
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), vec![b'A'; 6 * 1024 * 1024]).unwrap();
    let error = format!(
        "{:#}",
        read_extended_xyz_frame(file.path(), None).unwrap_err()
    );
    assert!(error.contains("line is longer"), "{:.200}", error);
    // Many ordinary lines may add up to more.
    let row = "A 0.123456 0.234567 0.345678\n".repeat(200_000);
    let text = format!("200000\nProperties=species:S:1:pos:R:3\n{row}");
    assert!(text.len() > 5 * 1024 * 1024);
    std::fs::write(file.path(), text).unwrap();
    let (count, frame) = read_extended_xyz_frame(file.path(), None).unwrap();
    assert_eq!((count, frame.snapshot.len()), (1, 200_000));
}

#[test]
fn enforces_frame_and_cumulative_particle_limits() {
    // Exact frame limit with trailing blank lines succeeds; one more frame fails.
    let ok_frames = "0\nProperties=species:S:1:pos:R:3\n".repeat(3) + "\n\n";
    let parsed = read_extended_xyz_frames_from_reader_with_limits(
        Cursor::new(&ok_frames),
        3,
        10,
        usize::MAX,
    )
    .expect("exact frame limit must succeed");
    assert_eq!(parsed.len(), 3);

    let too_many_frames = "0\nProperties=species:S:1:pos:R:3\n".repeat(4);
    let err = read_extended_xyz_frames_from_reader_with_limits(
        Cursor::new(&too_many_frames),
        3,
        10,
        usize::MAX,
    )
    .expect_err("exceeding max_frames must fail");
    let msg = format!("{err:#}");
    assert!(msg.contains("line 7"), "expected line 7 context: {msg}");
    assert!(
        msg.contains("trajectory frame count exceeds the maximum allowed"),
        "unexpected error: {msg}"
    );

    // Exceeding MAX_TRAJECTORY_FRAMES via the public reader fails cleanly.
    let over_public_frames = "0\n\n".repeat(MAX_TRAJECTORY_FRAMES + 1);
    let err = read_extended_xyz_frames_from_reader(Cursor::new(&over_public_frames))
        .expect_err("exceeding MAX_TRAJECTORY_FRAMES must fail");
    assert!(
        format!("{err:#}").contains("trajectory frame count exceeds the maximum allowed"),
        "unexpected error: {err:#}"
    );

    // Cumulative particle budget: 2 + 2 = 4 succeeds; adding another frame with 1 particle fails
    // before reading or allocating particle vectors.
    let frame_two = "2\nProperties=species:S:1:pos:R:3\nA 0 0 0\nA 1 0 0\n";
    let ok_particles = format!("{frame_two}{frame_two}");
    let parsed = read_extended_xyz_frames_from_reader_with_limits(
        Cursor::new(&ok_particles),
        10,
        4,
        usize::MAX,
    )
    .expect("exact cumulative particle budget must succeed");
    assert_eq!(parsed.len(), 2);

    let over_particles = format!("{frame_two}{frame_two}1\n");
    let err = read_extended_xyz_frames_from_reader_with_limits(
        Cursor::new(&over_particles),
        10,
        4,
        usize::MAX,
    )
    .expect_err("exceeding cumulative particle budget must fail");
    let msg = format!("{err:#}");
    assert!(msg.contains("line 9"), "expected line 9 context: {msg}");
    assert!(
        msg.contains("cumulative particle count 5 exceeds the maximum allowed (4)"),
        "unexpected error: {msg}"
    );
}

#[test]
fn rejects_quadratic_distinct_species_payload_without_oom() {
    let mut payload = String::new();
    for i in 0..20_000 {
        payload.push_str(&format!(
            "1\nProperties=species:S:1:pos:R:3\nS{i} 0.0 0.0 0.0\n"
        ));
    }
    let err = read_extended_xyz_from_reader(Cursor::new(&payload))
        .expect_err("20000 distinct species payload must return Err");
    assert!(
        format!("{err:#}").contains("distinct species count exceeds the maximum allowed"),
        "unexpected error: {err:#}"
    );
}

#[test]
fn rejects_overflowing_and_oversized_extxyz_property_columns() {
    // Explicit 64-bit u64::MAX literal (also reproduces usize::MAX overflow on 64-bit targets).
    let literal_overflow = "1\nProperties=x:R:18446744073709551615:pos:R:3\n0 0\n";
    let err = read_extended_xyz_frames_from_reader(Cursor::new(literal_overflow))
        .expect_err("overflowing Properties column count must return Err, not panic");
    assert!(
        !err.to_string().is_empty(),
        "expected non-empty error message"
    );

    // Platform-independent usize::MAX overflow.
    let usize_max_overflow = format!("1\nProperties=x:R:{}:pos:R:3\n0 0\n", usize::MAX);
    let err = read_extended_xyz_frames_from_reader(Cursor::new(usize_max_overflow))
        .expect_err("usize::MAX Properties column count must return Err");
    assert!(
        err.to_string().contains("exceeds the maximum allowed"),
        "unexpected error: {err:#}"
    );

    // Multi-property cumulative sum overflow where each property is below usize::MAX.
    let half_plus = (usize::MAX / 2) + 2;
    let multi_overflow = format!("1\nProperties=a:R:{half_plus}:b:R:{half_plus}:pos:R:3\n0 0 0\n");
    let err = read_extended_xyz_frames_from_reader(Cursor::new(multi_overflow))
        .expect_err("multi-property sum overflow must return Err");
    assert!(
        err.to_string().contains("exceeds the maximum allowed"),
        "unexpected error: {err:#}"
    );

    // Cumulative sum exceeding MAX_EXTXYZ_COLUMNS while each individual property is within cap.
    let half_cap = (MAX_EXTXYZ_COLUMNS / 2) + 1;
    let cumulative_over_cap = format!("1\nProperties=a:R:{half_cap}:b:R:{half_cap}\n0\n");
    let err = read_extended_xyz_frames_from_reader(Cursor::new(cumulative_over_cap))
        .expect_err("cumulative column count above MAX_EXTXYZ_COLUMNS must return Err");
    assert!(
        err.to_string().contains("exceeds the maximum allowed"),
        "unexpected error: {err:#}"
    );
}

#[test]
fn extxyz_limits_descriptor_fields_and_ignores_trailing_row_tokens() {
    let many = "extra:R:1:".repeat(MAX_EXTXYZ_COLUMNS);
    let input = format!("1\nProperties={many}pos:R:3\n1 2 3\n");
    let err = read_extended_xyz_frames_from_reader(Cursor::new(input)).unwrap_err();
    assert!(err
        .to_string()
        .contains("maximum allowed number of properties"));

    let width = MAX_EXTXYZ_COLUMNS - 3;
    let row = "0 ".repeat(width);
    let input = format!("1\nProperties=extra:R:{width}:pos:R:3\n{row}1 2 3 ignored\n");
    let frames = read_extended_xyz_frames_from_reader(Cursor::new(input)).unwrap();
    assert_eq!(frames[0].snapshot.positions, vec![[1.0, 2.0, 3.0]]);
}

#[test]
fn rejects_scalar_extxyz_properties_with_multiple_columns() {
    for prop in [
        "species:S:2",
        "id:I:2",
        "pe:R:2",
        "local_count:R:2",
        "cluster_id:I:2",
        "mass:R:2",
        "radius:R:2",
        "psi4:R:2",
        "psi6:R:2",
        "q4:R:2",
        "q6:R:2",
    ] {
        let input = format!("1\nProperties={prop}:pos:R:3\n0 0 1.0 2.0 3.0\n");
        let err = read_extended_xyz_frames_from_reader(Cursor::new(input))
            .expect_err(&format!("scalar property `{prop}` with cols > 1 must fail"));
        assert!(
            err.to_string().contains("expected 1 column"),
            "unexpected error for `{prop}`: {err:#}"
        );
    }
}

#[test]
fn aborts_repeated_zero_particle_frames_at_budget_and_frame_cap() {
    // Byte budget check on repeated zero-particle frames.
    let small_budget = 4096usize;
    let zero_frames = "0\n\n".repeat(100);
    let err =
        read_extended_xyz_frames_from_reader_with_budget(Cursor::new(&zero_frames), small_budget)
            .expect_err("zero-particle frames exceeding byte budget must be rejected");
    assert!(
        format!("{err:#}").contains("exceeds budget"),
        "unexpected error: {err:#}"
    );

    // Frame cap check on repeated zero-particle frames with a large byte budget.
    let many_zero_frames = "0\n\n".repeat(MAX_TRAJECTORY_FRAMES + 1);
    let err = read_extended_xyz_frames_from_reader_with_budget(
        Cursor::new(&many_zero_frames),
        usize::MAX,
    )
    .expect_err("zero-particle frames exceeding frame cap must be rejected");
    assert!(
        format!("{err:#}").contains("trajectory frame count exceeds the maximum allowed"),
        "unexpected error: {err:#}"
    );
}

#[test]
fn enforces_parsed_byte_budget_for_dense_particle_frames() {
    let mut frame = String::from("100\nProperties=species:S:1:pos:R:3\n");
    for i in 0..100 {
        frame.push_str(&format!("A {i}.0 0.0 0.0\n"));
    }
    let single_parsed = read_extended_xyz_frames_from_reader(Cursor::new(&frame))
        .expect("single dense frame should parse");
    let single_bytes = estimate_extended_xyz_frame_bytes(&single_parsed[0]);
    assert!(single_bytes > 6000);

    // Two frames fit comfortably within 2 * single_bytes + 128.
    let two_frames = format!("{frame}{frame}");
    let budget_for_two = single_bytes * 2 + 128;
    let ok_frames =
        read_extended_xyz_frames_from_reader_with_budget(Cursor::new(&two_frames), budget_for_two)
            .expect("two dense frames within budget should parse");
    let total_estimated: usize = ok_frames
        .iter()
        .map(estimate_extended_xyz_frame_bytes)
        .sum();
    assert!(total_estimated <= budget_for_two);

    // Three frames exceed the budget for two and must be rejected.
    let three_frames = format!("{frame}{frame}{frame}");
    let err = read_extended_xyz_frames_from_reader_with_budget(
        Cursor::new(&three_frames),
        budget_for_two,
    )
    .expect_err("dense frames exceeding byte budget must be rejected");
    assert!(
        format!("{err:#}").contains("exceeds budget"),
        "unexpected error: {err:#}"
    );
}
