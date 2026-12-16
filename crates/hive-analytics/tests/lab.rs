#![allow(clippy::too_many_lines)]

use hive_analytics::scattering::reciprocal_plane;
use hive_core::{find_preset, parse_yaml_config, CpuSimulation, ParticleSnapshot};

fn snapshot(id: &str) -> ParticleSnapshot {
    let cfg = parse_yaml_config(find_preset(id).unwrap().yaml).unwrap();
    CpuSimulation::new(&cfg, 42).snapshot()
}

#[test]
fn projection_matches_every_signed_mode_and_omits_forward_scattering() {
    for (id, axes) in [("21", [0, 1]), ("22", [0, 2]), ("24", [1, 2])] {
        let s = snapshot(id);
        for sp in [None, Some(0)] {
            let plane = reciprocal_plane(&s, axes, 12, sp).unwrap();
            assert_eq!(plane.points.len(), 312);
            for point in plane.points {
                assert_ne!(point.index, [0; 2]);
                let mut re = 0.;
                let mut im = 0.;
                for (p, &kind) in s.positions.iter().zip(&s.types) {
                    if sp.is_some_and(|t| t != kind as usize) {
                        continue;
                    }
                    let theta = (0..2)
                        .map(|i| plane.spacing[i] * point.index[i] as f64 * p[axes[i]] as f64)
                        .sum::<f64>();
                    re += theta.cos();
                    im += theta.sin();
                }
                assert!(
                    (point.intensity - (re * re + im * im) / plane.particles as f64).abs() < 1e-9
                );
            }
        }
    }
    let s = snapshot("21");
    assert!(reciprocal_plane(&s, [0, 2], 12, None).is_err());
    assert!(reciprocal_plane(&s, [0, 1], i32::MAX, None).is_err());
    assert!(reciprocal_plane(&s, [0, 1], 12, Some(4)).is_err());
}

use hive_analytics::local::{local_map, Probe};
fn graphene_probe() -> Probe {
    Probe {
        center: None,
        neighbor: None,
        cutoff: 1.85,
        target: Some(3),
        angle_deg: Some(120.),
    }
}

#[test]
fn graphene_vacancy_disturbs_three_adjacent_sites() {
    let base = snapshot("21");
    let p = graphene_probe();
    let ideal = local_map(&base, None, p).unwrap();
    assert_eq!(ideal.stats.mismatches, Some(0));
    assert_eq!(ideal.stats.histogram, [0, 0, 0, 392]);
    assert!(ideal.stats.angle_rms_deg.unwrap() < 0.001);
    assert!(ideal.stats.mean_d2_min.is_none());
    let cfg = parse_yaml_config(find_preset("21").unwrap().yaml).unwrap();
    let edit = hive_core::crystal::CrystalEdit {
        edits: 1,
        from: Some("C".into()),
        ..Default::default()
    };
    let damaged = CpuSimulation::new(&edit.apply(&cfg).unwrap(), 42).snapshot();
    let map = local_map(&damaged, Some(&damaged), p).unwrap();
    assert_eq!(map.stats.mismatches, Some(3));
    assert_eq!(map.stats.fitted, 388);
    assert!(map.stats.mean_d2_min.unwrap() < 1e-18);
    assert!(local_map(&damaged, Some(&base), p).is_err());
}

#[test]
fn local_reference_follows_ids_through_sorting_and_wrapping() {
    let base = snapshot("21");
    let mut now = base.clone();
    for (r, u) in now.positions.iter_mut().zip(&mut now.unwrapped_positions) {
        r[0] = (r[0] + 2.0) % now.box_size[0];
        u[0] += 2.;
    }
    now.positions.reverse();
    now.unwrapped_positions.reverse();
    now.orig_ids.reverse();
    let probe = graphene_probe();
    let result = local_map(&now, Some(&base), probe).unwrap();
    assert!(result.stats.mean_d2_min.unwrap() < 1e-10);
    assert!(result.stats.rms_shift.unwrap() < 1e-5);
    assert!(result.sites.iter().all(|p| p.lost == Some(0)));
    now.orig_ids[0] = now.orig_ids[1];
    assert!(local_map(&now, Some(&base), probe).is_err());
}

#[test]
fn partial_shells_and_invalid_geometry_have_explicit_semantics() {
    let s = snapshot("22");
    let species = |name| s.species_names.iter().position(|x| x == name);
    let mut probe = Probe {
        center: species("Mo"),
        neighbor: species("S"),
        cutoff: 2.22,
        target: Some(6),
        angle_deg: None,
    };
    let result = local_map(&s, Some(&s), probe).unwrap();
    assert_eq!(result.stats.centers, 100);
    assert_eq!(result.stats.fitted, 100);
    assert_eq!(result.stats.mean_coordination, 6.);
    assert!(result.stats.distance_sd.unwrap() < 1e-4);
    probe.cutoff = 0.1;
    let empty = local_map(&s, None, probe).unwrap();
    assert!(empty.stats.distance_sd.is_none());
    assert_eq!(empty.stats.mismatches, Some(100));
    for r in [f32::NAN, -1., 5., 10.] {
        probe.cutoff = r;
        assert!(local_map(&s, None, probe).is_err());
    }
}

#[test]
fn b2_odd_reflection_cancels_for_equal_weights_but_not_one_sublattice() {
    let s = snapshot("30");
    let peak = |sp, h| {
        reciprocal_plane(&s, [0, 1], 12, sp)
            .unwrap()
            .points
            .into_iter()
            .find(|p| p.index == [h, 0])
            .unwrap()
            .intensity
    };
    assert!(peak(None, 6) < 1e-9);
    assert!((peak(Some(0), 6) - 216.).abs() < 1e-9);
    assert!((peak(None, 12) - 432.).abs() < 1e-9);
}
