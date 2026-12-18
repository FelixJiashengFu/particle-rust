use super::analysis::{
    boltzmann_weights_pct, bond_angle_deg, bond_distance, cosine_similarity, dihedral_angle_deg,
    euclidean_distance, kabsch_align, kabsch_rmsd, EmbeddingStats,
};
use super::*;
use crate::actions::StudioAction;
use crate::app_state::StudioState;
use crate::ui::i18n::UiLang;
use crate::ui::palette;
use glam::{Quat, Vec3};

fn aspirin_query() -> Query {
    Query {
        smiles: "CC(=O)Oc1ccccc1C(=O)O".into(),
        count: 6,
        encode: false,
        port: 8765,
    }
}

fn aspirin_study() -> Study {
    let ensemble: Ensemble = serde_json::from_str(include_str!("aspirin.json")).unwrap();
    Study::new(aspirin_query(), ensemble).unwrap()
}

#[test]
fn geometry_distance_angle_and_signed_dihedral_are_exact() {
    let a = Vec3::new(1.0, 0.0, 0.0);
    let b = Vec3::new(0.0, 0.0, 0.0);
    let c = Vec3::new(0.0, 0.0, 1.0);
    let d_cis = Vec3::new(1.0, 0.0, 1.0);
    let d_trans = Vec3::new(-1.0, 0.0, 1.0);
    let d_plus90 = Vec3::new(0.0, 1.0, 1.0);
    let d_minus90 = Vec3::new(0.0, -1.0, 1.0);

    assert!((bond_distance(a, b) - 1.0).abs() < 1e-6);
    assert!((bond_angle_deg(a, b, c).unwrap() - 90.0).abs() < 1e-4);
    assert!((bond_angle_deg(a, b, Vec3::new(-1.0, 0.0, 0.0)).unwrap() - 180.0).abs() < 1e-4);
    assert!(bond_angle_deg(b, b, c).is_none());

    assert!(dihedral_angle_deg(a, b, c, d_cis).unwrap().abs() < 1e-4);
    assert!((dihedral_angle_deg(a, b, c, d_trans).unwrap().abs() - 180.0).abs() < 1e-4);
    assert!((dihedral_angle_deg(a, b, c, d_plus90).unwrap() - 90.0).abs() < 1e-4);
    assert!((dihedral_angle_deg(a, b, c, d_minus90).unwrap() + 90.0).abs() < 1e-4);
    assert!(dihedral_angle_deg(a, b, b, d_cis).is_none());
}

#[test]
fn boltzmann_weights_sum_to_100_and_match_298_15k() {
    let weights = boltzmann_weights_pct(&[0.0, 0.592_484_7, 1.184_969_4]);
    let total: f64 = weights.iter().sum();
    assert!((total - 100.0).abs() < 1e-9);
    assert!(weights[0] > weights[1] && weights[1] > weights[2]);
    let ratio = weights[1] / weights[0];
    assert!((ratio - (-1.0_f64).exp()).abs() < 1e-4);
}

#[test]
fn kabsch_rmsd_recovers_zero_for_rigid_transform_and_rejects_reflections() {
    let study = aspirin_study();
    let ref_pos = &study.molecules[0].positions;
    let rot = Quat::from_euler(glam::EulerRot::XYZ, 0.7, -1.1, 0.4);
    let shift = Vec3::new(3.5, -2.1, 7.2);
    let transformed: Vec<Vec3> = ref_pos.iter().map(|&p| rot * p + shift).collect();

    let (aligned, rmsd) = kabsch_align(&transformed, ref_pos);
    assert!(
        rmsd < 1e-5,
        "expected ~0 RMSD for rigid transform, got {rmsd}"
    );
    for (a, r) in aligned.iter().zip(ref_pos) {
        assert!((*a - *r).length() < 1e-4);
    }

    // Chiral tetrahedron reflection must NOT yield 0 RMSD (proper rotation det=+1 only).
    let chiral = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.2, 0.0, 0.0),
        Vec3::new(0.0, 1.5, 0.0),
        Vec3::new(0.0, 0.0, 2.0),
    ];
    let reflected: Vec<Vec3> = chiral.iter().map(|p| Vec3::new(p.x, p.y, -p.z)).collect();
    assert!(kabsch_rmsd(&reflected, &chiral) > 0.2);

    // Conformer 1 vs conformer 0 of aspirin has positive finite RMSD.
    if study.molecules.len() > 1 {
        let conf_rmsd = kabsch_rmsd(&study.molecules[1].positions, ref_pos);
        assert!(conf_rmsd.is_finite() && conf_rmsd > 0.0);
    }
}

#[test]
fn embedding_stats_and_pairwise_similarity_are_accurate() {
    let mut a = vec![0.0_f32; 2048];
    let mut b = vec![0.0_f32; 2048];
    for i in 0..2048 {
        a[i] = if i < 512 {
            0.0
        } else {
            (i as f32 - 1024.0) * 0.001
        };
        b[i] = -a[i];
    }
    let stats = EmbeddingStats::compute(&a, 16);
    assert_eq!(stats.dim, 2048);
    assert_eq!(stats.bins.iter().map(|bin| bin.count).sum::<usize>(), 2048);
    assert!(stats.near_zero_count >= 512);
    assert!(stats.min < 0.0 && stats.max > 0.0 && stats.std_dev > 0.0 && stats.l2_norm > 0.0);

    assert!((cosine_similarity(&a, &a).unwrap() - 1.0).abs() < 1e-12);
    assert!((cosine_similarity(&a, &b).unwrap() + 1.0).abs() < 1e-12);
    assert!(euclidean_distance(&a, &a).unwrap().abs() < 1e-12);
    assert!((euclidean_distance(&a, &b).unwrap() - 2.0 * stats.l2_norm).abs() < 1e-5);
    assert!(cosine_similarity(&a, &[1.0, 2.0]).is_none());
}

#[test]
fn exported_bundle_roundtrips_with_zero_data_loss_and_rejects_corruption() {
    let mut study = aspirin_study();
    let emb: Vec<f32> = (0..2048).map(|i| (i as f32 - 1024.0) * 0.0005).collect();
    study.embedding = Some(emb.clone());
    study.query.encode = true;

    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("aspirin-bundle");
    study.export(&out).unwrap();

    let reloaded = Study::load_path(&out).unwrap();
    assert_eq!(reloaded.ensemble.canonical, study.ensemble.canonical);
    assert_eq!(reloaded.ensemble.method, study.ensemble.method);
    assert_eq!(reloaded.molecules.len(), study.molecules.len());
    for (a, b) in reloaded
        .ensemble
        .conformers
        .iter()
        .zip(&study.ensemble.conformers)
    {
        assert!((a.energy - b.energy).abs() < 1e-9);
        assert!((a.relative_energy - b.relative_energy).abs() < 1e-9);
        assert_eq!(a.converged, b.converged);
    }
    for (ma, mb) in reloaded.molecules.iter().zip(&study.molecules) {
        assert_eq!(ma.elements, mb.elements);
        assert_eq!(ma.bonds, mb.bonds);
        assert_eq!(ma.positions, mb.positions);
    }
    let reloaded_emb = reloaded.embedding.as_ref().unwrap();
    assert_eq!(reloaded_emb.len(), 2048);
    for (x, y) in reloaded_emb.iter().zip(&emb) {
        assert!((x - y).abs() < 1e-6);
    }

    // Corrupt embedding.csv with NaN -> must fail.
    let bad_dir = tmp.path().join("bad-bundle");
    study.export(&bad_dir).unwrap();
    let bad_csv = fs::read_to_string(bad_dir.join("embedding.csv"))
        .unwrap()
        .replacen("zao0,", "zao0,NaN#", 1);
    fs::write(bad_dir.join("embedding.csv"), bad_csv).unwrap();
    assert!(Study::load_path(&bad_dir).is_err());
}

#[test]
fn standalone_sdf_and_xyz_files_load_and_validate() {
    let study = aspirin_study();
    let tmp = tempfile::tempdir().unwrap();

    // Export bundle and load standalone ensemble.sdf and conformer-01.xyz directly.
    let out = tmp.path().join("bundle");
    study.export(&out).unwrap();

    let from_sdf = Study::load_path(&out.join("ensemble.sdf")).unwrap();
    assert_eq!(from_sdf.ensemble.method, "SDF");
    assert_eq!(from_sdf.molecules.len(), study.molecules.len());
    assert_eq!(from_sdf.molecules[0].elements, study.molecules[0].elements);

    let from_xyz = Study::load_path(&out.join("conformer-01.xyz")).unwrap();
    assert_eq!(from_xyz.ensemble.method, "XYZ");
    assert_eq!(from_xyz.molecules.len(), 1);
    assert_eq!(from_xyz.molecules[0].elements, study.molecules[0].elements);
    assert!(!from_xyz.molecules[0].bonds.is_empty());

    // Malformed XYZ with invalid element symbol must be rejected.
    let bad_xyz = tmp.path().join("bad.xyz");
    fs::write(&bad_xyz, "1\nbad\n123 0.0 0.0 0.0\n").unwrap();
    assert!(Study::load_path(&bad_xyz).is_err());
}

#[test]
fn shelf_preserves_prior_studies_supports_arrow_keys_and_renders_comparison() {
    let mut panel = view::Panel::new(None, None);
    assert_eq!(panel.studies.len(), 1);

    // Attach embedding to study 0, then push a second encoded study.
    let emb1: Vec<f32> = (0..2048).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
    let emb2: Vec<f32> = (0..2048).map(|i| ((i % 13) as f32 - 6.0) * 0.04).collect();
    let id1 = panel.studies[0].id;
    let ctx = egui::Context::default();
    let (tx, rx) = std::sync::mpsc::channel();
    panel.job = Some(rx);
    tx.send(Ok(view::Output::Vector {
        study_id: id1,
        values: emb1,
    }))
    .unwrap();
    panel.poll(&ctx, UiLang::En);
    assert!(panel.studies[0].study.embedding.is_some());

    let mut second = aspirin_study();
    second.embedding = Some(emb2);
    panel.push_study(second);
    assert_eq!(panel.studies.len(), 2);
    assert_eq!(panel.active_study, 1);
    assert!(panel.studies[0].study.embedding.is_some());
    assert!(panel.studies[1].study.embedding.is_some());

    // Select 2 atoms and enable reference overlay, then render with Down arrow key.
    panel.scene.toggle_atom(0);
    panel.scene.toggle_atom(1);
    panel.scene.overlay_ref = true;
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1200., 760.),
        )),
        events: vec![egui::Event::Key {
            key: egui::Key::ArrowDown,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
        ..Default::default()
    };
    let mut lang = UiLang::En;
    let mut out = ctx.run_ui(raw, |ui| {
        assert!(!panel.show(ui, &mut lang));
    });
    out.textures_delta.clear();
    assert_eq!(panel.active, 1);

    // Deleting active study falls back safely to the remaining study.
    panel.remove_study(1);
    assert_eq!(panel.studies.len(), 1);
    assert_eq!(panel.active_study, 0);
}

#[test]
fn cli_zao_bundle_flag_and_command_palette_entry_work() {
    use clap::Parser;

    let parsed = crate::cli::Cli::try_parse_from([
        "particle-hive-rs",
        "gui",
        "--zao-bundle",
        "/tmp/example-bundle",
    ])
    .unwrap();
    match parsed.command {
        Some(crate::cli::Command::Gui(args)) => {
            assert_eq!(
                args.zao_bundle.as_deref(),
                Some(Path::new("/tmp/example-bundle"))
            );
        }
        other => panic!("expected Gui command, got {other:?}"),
    }

    let state =
        StudioState::from_config(hive_core::SimulationConfig::default(), None, 42, UiLang::En)
            .unwrap();
    let entries = palette::entries(&state);
    assert!(
        entries
            .iter()
            .any(|e| matches!(e.action, StudioAction::OpenZao)),
        "Command Palette catalog must register StudioAction::OpenZao"
    );
}
