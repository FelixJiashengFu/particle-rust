//! Regression test: the initializer's anti-overlap check must keep a small particle out of a
//! large one placed before it (v0.2 only checked the new particle's own radius).

#![allow(clippy::too_many_lines)]

use std::sync::Mutex;

use hive_core::{init_particles, parse_yaml_config, SimulationConfig, ValidatedConfig};

const YAML: &str = r#"
name: "big and small"
simulation:
  count: 240
  minGridSize: 6.0
  dT: 0.002
  threeDimensions: true
  boundary: periodic
  size: { width: 60, height: 60, depth: 60 }
particles:
  Big: { color: "ff0000", radius: 2.0, distribution: 1 }
  Small: { color: "0000ff", radius: 0.3, distribution: 3 }
"#;

#[test]
fn small_particles_do_not_spawn_inside_large_ones() {
    let cfg = ValidatedConfig::try_from(parse_yaml_config(YAML).expect("yaml")).expect("valid");
    for seed in 0..6 {
        let init = init_particles(&cfg, seed);
        let p = &init.particles;
        assert_eq!(p.len(), 240);
        let mut worst = f32::INFINITY;
        for i in 0..p.len() {
            for j in (i + 1)..p.len() {
                let a = p[i].pos_radius;
                let b = p[j].pos_radius;
                let d =
                    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
                let need = a[3].max(b[3]) * 1.1;
                worst = worst.min(d / need);
            }
        }
        // A sparse box always has room within the 12 tries, so no pair is closer than required.
        assert!(
            worst >= 0.999,
            "seed {seed}: closest pair at {worst:.3} of the required separation"
        );
    }
}

#[test]
fn initialization_is_still_deterministic() {
    let cfg = ValidatedConfig::try_from(parse_yaml_config(YAML).expect("yaml")).expect("valid");
    let a = init_particles(&cfg, 11);
    let b = init_particles(&cfg, 11);
    let pa: Vec<[f32; 4]> = a.particles.iter().map(|p| p.pos_radius).collect();
    let pb: Vec<[f32; 4]> = b.particles.iter().map(|p| p.pos_radius).collect();
    assert_eq!(pa, pb);
}

fn gas(count: u32, edge: f32, three_dimensions: bool) -> SimulationConfig {
    let yaml = format!("simulation:\n  count: {count}\n  threeDimensions: {three_dimensions}\n  boundary: periodic\n  initTemperature: 1.0\n  size: {{ width: {edge}, height: {edge}, depth: {edge} }}\nparticles:\n  A: {{ radius: 0.5, distribution: 1 }}\n");
    parse_yaml_config(&yaml).expect("yaml")
}

/// Hash of every bit that the initializer decides.
fn digest(cfg: &SimulationConfig, seed: u64) -> u64 {
    let init = init_particles(cfg, seed);
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for p in &init.particles {
        let floats = p.pos_radius.iter().chain(&p.vel_inv_mass);
        for bits in floats.map(|v| v.to_bits()).chain(p.meta) {
            hash = (hash ^ u64::from(bits)).wrapping_mul(0x100_0000_01b3);
        }
    }
    hash
}

/// The numbers were recorded with v0.17.0, which tried 12 positions up to 4,000 particles, 4 up to
/// 25,000 and only one above. Where that was enough, the same seed still gives the same start.
#[test]
fn starts_without_overlaps_are_those_of_earlier_versions() {
    for (count, edge, three_dimensions, recorded) in [
        (900, 36.0, false, 0x6c9d_1eed_a42a_c098),
        (4_000, 100.0, false, 0x470c_41c0_ef6a_6663),
        (12_000, 400.0, false, 0xfaef_4de5_9833_8dd1),
        (25_000, 1_000.0, true, 0x3c90_0e4a_7103_490c),
        (30_000, 4_000.0, true, 0x55d5_df6b_bea3_ba9b),
    ] {
        let cfg = gas(count, edge, three_dimensions);
        assert_eq!(digest(&cfg, 7), recorded, "{count} particles");
    }
    // Particles of different sizes, some of which need more than one try.
    let mixture = parse_yaml_config(&YAML.replace("240", "3000")).expect("yaml");
    assert_eq!(digest(&mixture, 7), 0x0074_79cd_43ae_6371);
}

/// Pairs closer than the separation of 1.1 radii that the initializer aims at.
fn overlaps(cfg: &SimulationConfig, seed: u64) -> usize {
    const SEPARATION: f32 = 0.55 * 0.999;
    let init = init_particles(cfg, seed);
    let mut sites: Vec<[f32; 4]> = init.particles.iter().map(|p| p.pos_radius).collect();
    sites.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let closer = |i: usize| {
        let a = sites[i];
        let near = sites[i + 1..]
            .iter()
            .take_while(move |b| b[0] - a[0] < SEPARATION);
        near.filter(move |b| {
            let square = |k: usize| (b[k] - a[k]).powi(2);
            square(0) + square(1) + square(2) < SEPARATION * SEPARATION
        })
        .count()
    };
    (0..sites.len()).map(closer).sum()
}

#[test]
fn the_size_of_the_system_does_not_change_the_quality_of_the_start() {
    // Moderate densities, at which 12 tries always find a place.
    for count in [3_900, 4_100, 24_900, 25_100, 60_000] {
        let flat = gas(count, (count as f32 / 0.4).sqrt(), false);
        assert_eq!(overlaps(&flat, 7), 0, "{count} particles in 2D");
        let deep = gas(count, (count as f32 / 0.375).cbrt(), true);
        assert_eq!(overlaps(&deep, 7), 0, "{count} particles in 3D");
    }
    // At a density that random placement cannot reach, the share of overlaps is the same.
    let share = |count: u32| {
        // Particles keep a distance of 1 from the edges.
        let cfg = gas(count, (count as f32 / 1.4).sqrt() + 2.0, false);
        overlaps(&cfg, 7) as f64 / f64::from(count)
    };
    let small = share(4_000);
    assert!(small > 0.03, "{small}");
    for count in [4_100, 24_900, 25_100, 60_000] {
        let ratio = share(count) / small;
        assert!((ratio - 1.0).abs() < 0.15, "{count} particles: {ratio}");
    }
}

static WARNINGS: Mutex<Vec<String>> = Mutex::new(Vec::new());

struct Collector;

impl log::Log for Collector {
    fn enabled(&self, _: &log::Metadata<'_>) -> bool {
        true
    }
    fn log(&self, record: &log::Record<'_>) {
        WARNINGS.lock().unwrap().push(record.args().to_string());
    }
    fn flush(&self) {}
}

#[test]
fn failed_placements_are_counted_and_the_warning_names_a_remedy() {
    log::set_logger(&Collector).expect("no other logger");
    log::set_max_level(log::LevelFilter::Warn);
    // 777 particles where at most one or two fit, and as many with enough room.
    init_particles(&gas(777, 1.2, false), 1);
    init_particles(&gas(778, 200.0, false), 1);
    let warnings = WARNINGS.lock().unwrap();
    let about = |count: &str| -> Vec<&String> {
        let of = format!("of {count} particles");
        warnings.iter().filter(|text| text.contains(&of)).collect()
    };
    let [warning] = about("777")[..] else {
        panic!("{warnings:?}");
    };
    let failed: usize = warning.split(' ').next().unwrap().parse().unwrap();
    assert!((770..777).contains(&failed), "{warning}");
    assert!(warning.contains("initialLattice"), "{warning}");
    assert!(about("778").is_empty());
}
