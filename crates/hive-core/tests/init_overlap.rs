//! Regression test: the initializer's anti-overlap check must keep a small particle out of a
//! large one placed before it (v0.2 only checked the new particle's own radius).

#![allow(clippy::too_many_lines)]

use hive_core::{init_particles, parse_yaml_config, ValidatedConfig};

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
