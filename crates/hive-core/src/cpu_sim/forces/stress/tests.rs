use crate::cpu_sim::CpuSimulation;
use crate::gpu_types::{AuxParticleGpu, ParticleGpu};
use crate::yaml_compat::parse_yaml_config;
use crate::SimulationConfig;

const SPECIES: &str =
    "particles:\n  A: { mass: 1.0, distribution: 1.0 }\n  B: { mass: 2.5, distribution: 1.0 }\n";

const SHIFTED_LJ: &str = "interactions:\n  lennardJones:\n    A-A: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }\n    A-B: { sigma: 0.9, epsilon: 1.3, shiftedForceCutoff: 2.2 }\n    B-B: { sigma: 0.8, epsilon: 0.7, shiftedForceCutoff: 2.0 }\n";
const YUKAWA_WCA: &str = "interactions:\n  yukawa:\n    A-B: { strength: -2.0, kappa: 1.1, cutoff: 2.4 }\n    A-A: { strength: 2.0, kappa: 1.1, cutoff: 2.4 }\n  wca:\n    A-A: { sigma: 1.0, epsilon: 1.0 }\n    A-B: { sigma: 1.0, epsilon: 1.0 }\n    B-B: { sigma: 1.0, epsilon: 1.0 }\n";
const STILLINGER_WEBER: &str = "interactions:\n  stillinger_weber:\n    global: { epsilon: 1.0, sigma: 1.0, a: 1.8, lambda: 21.0, gamma: 1.2, A: 7.049556, B: 0.6022246, p: 4.0, q: 0.0 }\n";
const TERSOFF: &str = "interactions:\n  tersoff_simple:\n    A-A: { A: 40.0, B: 12.0, lambda1: 2.8, lambda2: 1.3, beta: 0.4, n: 1.2, cutoffR: 2.0, cutoffD: 0.3 }\n    A-B: { A: 35.0, B: 10.0, lambda1: 2.6, lambda2: 1.2, beta: 0.3, n: 1.0, cutoffR: 2.0, cutoffD: 0.3 }\n";

fn config(forces: &str, boundary: &str, three_dimensions: bool, edge: f32) -> SimulationConfig {
    parse_yaml_config(&format!(
        "simulation:\n  count: 216\n  dT: 0.002\n  boundary: {boundary}\n  threeDimensions: {three_dimensions}\n  minGridSize: 2.5\n  wallEpsilon: 0.0\n  initTemperature: 1.2\n  cutoffR: 2.0\n  cutoffD: 0.3\n  size: {{ width: {edge}, height: {edge}, depth: {edge} }}\n{SPECIES}{forces}"
    ))
    .expect("parse")
}

/// A jittered lattice: close enough to interact, never overlapping.
fn particles(side: usize, layers: usize, spacing: f32, origin: f32) -> Vec<ParticleGpu> {
    let jitter = |seed: usize| ((seed * 7919 % 101) as f32 / 101.0 - 0.5) * 0.16 * spacing;
    let mut out = Vec::new();
    for ix in 0..side {
        for iy in 0..side {
            for iz in 0..layers {
                let id = out.len();
                let type_id = (id % 3 == 0) as u32;
                let z = if layers == 1 {
                    0.0
                } else {
                    origin + (iz as f32 + 0.5) * spacing + jitter(id * 5 + 3)
                };
                let vz = if layers == 1 {
                    0.0
                } else {
                    jitter(id * 17 + 9)
                };
                out.push(ParticleGpu {
                    pos_radius: [
                        origin + (ix as f32 + 0.5) * spacing + jitter(id * 3 + 1),
                        origin + (iy as f32 + 0.5) * spacing + jitter(id * 11 + 2),
                        z,
                        0.5,
                    ],
                    vel_inv_mass: [
                        jitter(id * 13 + 4),
                        jitter(id * 19 + 6),
                        vz,
                        if type_id == 0 { 1.0 } else { 0.4 },
                    ],
                    force_pot: [0.0; 4],
                    meta: [type_id, id as u32, u32::MAX, 0],
                });
            }
        }
    }
    out
}

fn simulation(cfg: &SimulationConfig, particles: Vec<ParticleGpu>) -> CpuSimulation {
    let aux = vec![AuxParticleGpu::default(); particles.len()];
    CpuSimulation::from_particles(cfg, particles, aux, 1)
}

#[test]
fn trace_equals_the_scalar_pressure_for_every_force_type() {
    for (name, forces) in [
        ("none", ""),
        ("shifted LJ", SHIFTED_LJ),
        ("Yukawa + WCA", YUKAWA_WCA),
        ("Stillinger-Weber", STILLINGER_WEBER),
        ("Tersoff", TERSOFF),
    ] {
        for (three_dimensions, side, layers) in [(true, 6, 6), (false, 12, 1)] {
            let edge = side as f32 * 1.1;
            let cfg = config(forces, "Periodic", three_dimensions, edge);
            let sim = simulation(&cfg, particles(side, layers, 1.1, 0.0));
            let stats = sim.stats();
            assert_eq!(forces.is_empty(), stats.sum_virial.abs() < 1.0, "{name}");
            let dims = if three_dimensions { 3.0 } else { 2.0 };
            let volume = f64::from(edge).powf(dims);
            let scalar =
                f64::from(2.0f32.mul_add(stats.sum_ke, stats.sum_virial)) / (dims * volume);
            let tensor = sim.pressure_tensor();
            assert!(
                (tensor.mean(three_dimensions) - scalar).abs() < 2e-5 * scalar.abs().max(1.0),
                "{name}, 3D {three_dimensions}: {} against {scalar}",
                tensor.mean(three_dimensions)
            );
            if !three_dimensions {
                assert_eq!([tensor.0[2], tensor.0[4], tensor.0[5]], [0.0; 3]);
            }
        }
    }
}

/// The configurational part is `−(1/V)·∂U/∂ε` for a strain `r → (1 + ε)·r`, shear included.
/// A free cluster far from the walls can be sheared without a tilted periodic cell.
#[test]
fn every_component_is_the_strain_derivative_of_the_energy() {
    for (name, forces) in [
        ("shifted LJ", SHIFTED_LJ),
        ("Yukawa + WCA", YUKAWA_WCA),
        ("Stillinger-Weber", STILLINGER_WEBER),
    ] {
        for (three_dimensions, side, layers) in [(true, 4, 4), (false, 6, 1)] {
            let edge = 30.0f32;
            let cfg = config(forces, "SoftWall", three_dimensions, edge);
            let mut start = particles(side, layers, 1.08, 12.0);
            for p in &mut start {
                p.vel_inv_mass = [0.0, 0.0, 0.0, p.vel_inv_mass[3]];
            }
            let volume = f64::from(edge).powi(if three_dimensions { 3 } else { 2 });
            let tensor = simulation(&cfg, start.clone()).pressure_tensor().0;
            let energy = |row: usize, column: usize, strain: f32| {
                let mut moved = start.clone();
                for p in &mut moved {
                    let x = p.pos_radius;
                    p.pos_radius[row] = x[row] + strain * x[column];
                }
                simulation(&cfg, moved)
                    .particles
                    .iter()
                    .map(|p| f64::from(p.force_pot[3]))
                    .sum::<f64>()
            };
            let pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
            let scale = tensor.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(scale * volume > 1.0, "{name}: nothing interacts");
            for (component, &(a, b)) in tensor.iter().zip(&pairs) {
                if !three_dimensions && b == 2 {
                    continue;
                }
                let h = 1e-3f32;
                let derivative = (energy(a, b, h) - energy(a, b, -h)) / (2.0 * f64::from(h));
                let expected = -derivative / volume;
                assert!(
                    (component - expected).abs() < 6e-3 * scale,
                    "{name}, 3D {three_dimensions}, component {a}{b}: {component} against {expected} (scale {scale})"
                );
            }
        }
    }
}

#[test]
fn kinetic_part_is_the_momentum_flux() {
    let cfg = config("", "Periodic", true, 10.0);
    let mut p = particles(1, 1, 1.0, 2.0);
    p[0].vel_inv_mass = [1.0, -2.0, 0.5, 0.25];
    p[0].meta[0] = 0;
    let tensor = simulation(&cfg, p).pressure_tensor().0;
    let expected = [1.0, 4.0, 0.25, -2.0, 0.5, -1.0].map(|v| 4.0 * v / 1000.0);
    for (got, want) in tensor.iter().zip(expected) {
        assert!((got - want).abs() < 1e-9, "{tensor:?}");
    }
}
