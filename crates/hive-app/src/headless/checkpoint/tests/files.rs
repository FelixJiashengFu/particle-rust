//! Files that are damaged, belong to another run or are in use.

use super::*;

#[test]
fn a_damaged_checkpoint_is_noticed_and_the_one_before_it_is_used() {
    let folder = Folder::new(FLUID);
    let mut whole = folder.args("whole", 40);
    whole.restart = Default::default();
    cmd_run(whole).unwrap();
    let ckpt = folder.path("run.ckpt");
    type Damage = fn(&mut Vec<u8>);
    let damages: [(&str, Damage); 4] = [
        ("one bit", |bytes| *bytes.last_mut().unwrap() ^= 1),
        ("cut", |bytes| bytes.truncate(bytes.len() / 2)),
        ("empty", Vec::clear),
        ("other file", |bytes| *bytes = b"step,time\n0,0\n".to_vec()),
    ];
    for (label, damage) in damages {
        let mut args = folder.args("run", 30);
        args.restart.checkpoint_every = Some(8);
        args.restart.overwrite = true;
        cmd_run(args).unwrap();
        assert_eq!(step_of(&ckpt), 30);
        let mut bytes = std::fs::read(&ckpt).unwrap();
        damage(&mut bytes);
        std::fs::write(&ckpt, &bytes).unwrap();
        assert!(Checkpoint::from_bytes(&bytes).is_err(), "{label}");

        cmd_run(folder.resumed("run", 40)).unwrap();
        assert_same_files(&folder, "whole", "run", label);
    }

    // The process can also stop between the two renames of a new checkpoint.
    std::fs::rename(&ckpt, previous_file(&ckpt)).unwrap();
    assert!(exists(&ckpt));
    assert_eq!(step_of(&ckpt), 40);

    std::fs::write(&ckpt, b"nothing").unwrap();
    std::fs::remove_file(previous_file(&ckpt)).ok();
    let error = error_of(folder.resumed("run", 40));
    assert!(
        error.contains("run.ckpt: it is not a checkpoint"),
        "{error}"
    );
}

#[test]
fn a_changed_trajectory_is_not_continued() {
    let folder = Folder::new(FLUID);
    cmd_run(folder.args("run", 20)).unwrap();
    let xyz = folder.path("run/run.xyz");
    let frames = std::fs::read(&xyz).unwrap();
    // The last frame belongs to the final step and comes after the checkpoint.
    let shorter = &frames[..frames.len() / 2];
    let mut edited = frames.clone();
    edited[100] ^= 1;
    for wrong in [shorter, &edited] {
        std::fs::write(&xyz, wrong).unwrap();
        let error = error_of(folder.resumed("run", 30));
        assert!(error.contains("run.xyz"), "{error}");
        assert_eq!(std::fs::read(&xyz).unwrap(), wrong);
    }
    std::fs::write(&xyz, &frames).unwrap();
    cmd_run(folder.resumed("run", 30)).unwrap();
}

#[test]
fn resuming_a_renamed_trajectory_preserves_its_encoding() {
    for (original, incompatible, compatible) in [
        ("run.xyz", "other.xyz.gz", "other.xyz"),
        ("run.xyz.gz", "other.xyz", "other.xyz.GZ"),
    ] {
        let folder = Folder::new(FLUID);
        let mut args = folder.args("run", 17);
        args.out_xyz = Some(folder.path(original));
        cmd_run(args).unwrap();
        let frames = fs::read(folder.path(original)).unwrap();
        let resumed = |name| {
            let mut args = folder.resumed("run", 30);
            args.out_xyz = Some(folder.path(name));
            args
        };
        fs::rename(folder.path(original), folder.path(incompatible)).unwrap();
        let error = error_of(resumed(incompatible));
        assert!(error.contains("compression"), "{error}");
        assert_eq!(fs::read(folder.path(incompatible)).unwrap(), frames);
        fs::rename(folder.path(incompatible), folder.path(compatible)).unwrap();
        cmd_run(resumed(compatible)).unwrap();
        let frames = hive_analytics::read_extended_xyz(&folder.path(compatible)).unwrap();
        assert_eq!(frames.len(), 4);
    }
}

/// A run without its checkpoint can go on, and the one before must stay usable.
#[test]
fn only_the_first_checkpoint_has_to_succeed() {
    let folder = Folder::new(FLUID);
    cmd_run(folder.args("run", 10)).unwrap();
    let path = folder.path("run.ckpt");
    let record = load(&path).unwrap().0.record;
    let cfg = hive_core::parse_yaml_config(FLUID).unwrap();
    let sim = SimBackend::try_new(&cfg, BackendChoice::Cpu, 1, &Default::default()).unwrap();
    // A folder in the place of the older file makes the replacement fail.
    std::fs::remove_file(previous_file(&path)).unwrap();
    std::fs::create_dir_all(previous_file(&path).join("folder")).unwrap();

    let mut running = checkpointer(path.clone(), 5);
    let error = running.save(&sim, 0, &record).unwrap_err();
    assert!(error.to_string().contains("at step 0"), "{error:#}");
    running.last = Some((10, Instant::now()));
    running.save(&sim, 15, &record).unwrap();
    assert_eq!(step_of(&path), 10);
    assert!(!with_suffix(&path, ".new").exists());
}

/// The first checkpoint is older than the first frame, so that the frames in a file cannot show
/// yet whose they are. The same holds for a file that only receives the last frame.
#[test]
fn frames_of_another_run_are_not_replaced() {
    let folder = Folder::new(FLUID);
    let foreign = folder.path("foreign.xyz");
    std::fs::write(&foreign, "frames of another run").unwrap();
    let into = |out_xyz: &Path, xyz_every: Option<u64>| {
        let mut args = folder.resumed("run", 20);
        args.out_xyz = Some(out_xyz.to_path_buf());
        args.xyz_every = xyz_every;
        args
    };
    let own = folder.path("run/run.xyz");
    let ckpt = folder.path("run.ckpt");
    cmd_run(into(&own, Some(10))).unwrap();
    std::fs::rename(previous_file(&ckpt), &ckpt).unwrap();
    assert_eq!(step_of(&ckpt), 0);
    let error = error_of(into(&foreign, Some(10)));
    assert!(
        error.contains("foreign.xyz") && error.contains("run.xyz"),
        "{error}"
    );
    cmd_run(into(&own, Some(10))).unwrap();
    assert_eq!(hive_analytics::read_extended_xyz(&own).unwrap().len(), 3);

    let folder = Folder::new(FLUID);
    let into = |out_xyz: Option<&PathBuf>| {
        let mut args = folder.resumed("run", 20);
        args.out_xyz = out_xyz.cloned();
        args.xyz_every = None;
        args
    };
    cmd_run(into(None)).unwrap();
    let error = error_of(into(Some(&foreign)));
    assert!(error.contains("wrote no trajectory"), "{error}");
    let own = folder.path("last.xyz");
    cmd_run(into(Some(&own))).unwrap();
    assert_eq!(
        std::fs::read_to_string(&foreign).unwrap(),
        "frames of another run"
    );
}

#[test]
fn two_processes_cannot_work_on_one_run() {
    let folder = Folder::new(FLUID);
    cmd_run(folder.args("run", 10)).unwrap();
    let ckpt = folder.path("run.ckpt");
    let lock = crate::process_lock::ProcessLock::acquire(&ckpt).unwrap();
    let error = error_of(folder.resumed("run", 20));
    assert!(error.contains("another process"), "{error}");
    assert_eq!(step_of(&ckpt), 10);
    drop(lock);
    cmd_run(folder.resumed("run", 20)).unwrap();
    assert!(!with_suffix(&ckpt, ".lock").exists());
}
