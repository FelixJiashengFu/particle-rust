use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;

use crate::config::{SimulationConfig, MAX_PARTICLE_COUNT, MAX_SPECIES_COUNT};
use crate::gpu_types::{AuxParticleGpu, ParticleGpu};
use crate::state::ParticleSnapshot;

/// A placed particle's position and radius.
type PlacedSite = ([f32; 3], f32);

/// Random positions that are tried for one particle before it is placed on top of another.
const MAX_TRIES: usize = 12;

pub struct InitializedParticles {
    pub particles: Vec<ParticleGpu>,
    pub aux: Vec<AuxParticleGpu>,
}

fn sample_finite_coord(rng: &mut ChaCha8Rng, low: f32, dim: f32) -> f32 {
    let high = (dim - low).max(low + 1e-3);
    if low.is_finite() && high.is_finite() && low < high && (high - low).is_finite() {
        rng.gen_range(low..high)
    } else if low.is_finite() {
        low
    } else {
        0.0
    }
}

fn shuffled_types(config: &SimulationConfig, rng: &mut ChaCha8Rng) -> anyhow::Result<Vec<u32>> {
    let count = config.simulation.count as usize;
    // Compute exact per-species particle counts summing to `count`.
    let finite_weight = |w: f32| -> f64 {
        if w.is_finite() {
            w.max(0.0) as f64
        } else {
            0.0
        }
    };
    let total_weight: f64 = config
        .particles
        .iter()
        .map(|s| finite_weight(s.def.distribution))
        .sum();
    let mut counts = Vec::new();
    counts
        .try_reserve_exact(config.particles.len())
        .map_err(|e| anyhow::anyhow!("Failed to allocate species counts buffer: {e}"))?;
    counts.resize(config.particles.len(), 0usize);
    if !total_weight.is_finite() || total_weight <= 0.0 {
        counts[0] = count;
    } else {
        let mut assigned = 0usize;
        let mut remainders: Vec<(usize, f64)> = Vec::new();
        remainders
            .try_reserve_exact(config.particles.len())
            .map_err(|e| anyhow::anyhow!("Failed to allocate species remainder buffer: {e}"))?;
        for (i, s) in config.particles.iter().enumerate() {
            let exact = count as f64 * (finite_weight(s.def.distribution) / total_weight);
            let base = exact.floor() as usize;
            counts[i] = base;
            assigned += base;
            remainders.push((i, exact - base as f64));
        }
        remainders.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        for (idx, _) in remainders.into_iter().take(count.saturating_sub(assigned)) {
            counts[idx] += 1;
        }
    }

    // Build species ID sequence and shuffle so species are spatially well-mixed.
    let mut type_ids = Vec::new();
    type_ids
        .try_reserve_exact(count)
        .map_err(|e| anyhow::anyhow!("Failed to allocate type IDs for {count} particles: {e}"))?;
    for (sp_idx, &c) in counts.iter().enumerate() {
        type_ids.resize(type_ids.len() + c, sp_idx as u32);
    }
    for i in (1..type_ids.len()).rev() {
        let j = rng.gen_range(0..=i);
        type_ids.swap(i, j);
    }

    Ok(type_ids)
}

/// Initializes particles deterministically from `config` and `seed`.
pub fn init_particles(config: &SimulationConfig, seed: u64) -> InitializedParticles {
    try_init_particles(config, seed).unwrap_or_else(|e| panic!("{e}"))
}

fn sanitize_box_dim(v: f32) -> f32 {
    if v.is_finite() {
        v.max(1e-3)
    } else {
        1.0
    }
}

fn finite_nonneg(v: f32) -> f32 {
    if v.is_finite() {
        v.max(0.0)
    } else {
        0.0
    }
}

fn sanitized_box_dims(config: &SimulationConfig) -> [f32; 3] {
    [
        sanitize_box_dim(config.simulation.size.width),
        sanitize_box_dim(config.simulation.size.height),
        if config.simulation.three_dimensions {
            sanitize_box_dim(config.simulation.size.depth)
        } else {
            0.0
        },
    ]
}

fn sample_random_position(
    rng: &mut ChaCha8Rng,
    margins: [f32; 3],
    box_arr: [f32; 3],
    is_3d: bool,
) -> [f32; 3] {
    [
        sample_finite_coord(rng, margins[0], box_arr[0]),
        sample_finite_coord(rng, margins[1], box_arr[1]),
        if is_3d {
            sample_finite_coord(rng, margins[2], box_arr[2])
        } else {
            0.0
        },
    ]
}

fn initial_candidate_position(
    orig_id: usize,
    cell: Option<&crate::config::InitialCell>,
    lattice: Option<usize>,
    box_arr: [f32; 3],
    margins: [f32; 3],
    is_3d: bool,
    rng: &mut ChaCha8Rng,
) -> [f32; 3] {
    if let Some(cell) = cell {
        cell.position(orig_id, box_arr)
    } else if let Some(side) = lattice {
        let center = |i: usize, length: f32| ((i as f32 + 0.5) / side as f32) * length;
        [
            center(orig_id % side, box_arr[0]),
            center(orig_id / side % side, box_arr[1]),
            center(orig_id / (side * side), box_arr[2]),
        ]
    } else {
        sample_random_position(rng, margins, box_arr, is_3d)
    }
}

fn occupied_cell_key(pos: [f32; 3], cell_spacing: f32, is_3d: bool) -> (i32, i32, i32) {
    (
        (pos[0] / cell_spacing).floor() as i32,
        (pos[1] / cell_spacing).floor() as i32,
        if is_3d {
            (pos[2] / cell_spacing).floor() as i32
        } else {
            0
        },
    )
}

fn has_overlap(
    occupied: &HashMap<(i32, i32, i32), Vec<PlacedSite>>,
    candidate: [f32; 3],
    radius: f32,
    cell_spacing: f32,
    is_3d: bool,
) -> bool {
    let (cx, cy, cz) = occupied_cell_key(candidate, cell_spacing, is_3d);
    let dz_range = if is_3d { -1..=1 } else { 0..=0 };
    for dx in -1..=1 {
        for dy in -1..=1 {
            for dz in dz_range.clone() {
                if let Some(pts) = occupied.get(&(
                    cx.saturating_add(dx),
                    cy.saturating_add(dy),
                    cz.saturating_add(dz),
                )) {
                    for (p, other_radius) in pts {
                        // The larger of the two radii sets the separation: a small
                        // particle must not land inside a large one placed before it.
                        let min_sep = (radius.max(*other_radius) * 1.1).max(0.35);
                        let ddx = candidate[0] - p[0];
                        let ddy = candidate[1] - p[1];
                        let ddz = candidate[2] - p[2];
                        if ddx * ddx + ddy * ddy + ddz * ddz < min_sep * min_sep {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

/// Best-effort rejection sampler for random starts. Its cost grows linearly with the number of
/// particles, because a cell holds only few of them.
struct RandomPlacement {
    occupied: HashMap<(i32, i32, i32), Vec<PlacedSite>>,
    cell_spacing: f32,
    box_arr: [f32; 3],
    is_3d: bool,
    /// Particles that overlap another one after all tries.
    failed: usize,
}

impl RandomPlacement {
    /// Places a particle at `candidate`, or at the first of some further random positions that is
    /// free.
    fn place(
        &mut self,
        mut candidate: [f32; 3],
        radius: f32,
        margins: [f32; 3],
        rng: &mut ChaCha8Rng,
    ) -> [f32; 3] {
        let (spacing, is_3d) = (self.cell_spacing, self.is_3d);
        let mut tries = 1;
        while has_overlap(&self.occupied, candidate, radius, spacing, is_3d) {
            if tries == MAX_TRIES {
                self.failed += 1;
                break;
            }
            candidate = sample_random_position(rng, margins, self.box_arr, is_3d);
            tries += 1;
        }
        let key = occupied_cell_key(candidate, spacing, is_3d);
        let site = (candidate, radius);
        self.occupied.entry(key).or_default().push(site);
        candidate
    }

    /// Warns about the first few starts only, because a sweep can have thousands of them.
    fn warn_about_overlaps(&self, count: usize) {
        const SHOWN: usize = 3;
        static REPORTED: AtomicUsize = AtomicUsize::new(0);
        if self.failed == 0 {
            return;
        }
        match REPORTED.fetch_add(1, Ordering::Relaxed) {
            0..SHOWN => log::warn!(
                "{} of {count} particles start on top of others, because {MAX_TRIES} random positions were all taken. Such a start can heat up or explode. Set initialLattice or initialCell, or run with `integrator: minimize` first and continue from its last frame.",
                self.failed
            ),
            SHOWN => log::warn!("Further starts with overlapping particles are not reported."),
            _ => {}
        }
    }
}

fn assign_maxwell_boltzmann_velocities(
    particles: &mut [ParticleGpu],
    temp: f32,
    is_3d: bool,
    rng: &mut ChaCha8Rng,
) {
    let mut com_momentum = [0.0f64; 3];
    let mut total_mass = 0.0f64;
    for p in particles.iter_mut() {
        let mass = 1.0 / p.vel_inv_mass[3].max(1e-6);
        let sigma_v = (temp / mass).sqrt();
        let vx: f32 = rng.sample::<f32, _>(StandardNormal) * sigma_v;
        let vy: f32 = rng.sample::<f32, _>(StandardNormal) * sigma_v;
        let vz: f32 = if is_3d {
            rng.sample::<f32, _>(StandardNormal) * sigma_v
        } else {
            0.0
        };
        p.vel_inv_mass[0] = vx;
        p.vel_inv_mass[1] = vy;
        p.vel_inv_mass[2] = vz;
        com_momentum[0] += (vx * mass) as f64;
        com_momentum[1] += (vy * mass) as f64;
        com_momentum[2] += (vz * mass) as f64;
        total_mass += mass as f64;
    }
    if particles.len() > 1 && total_mass > 0.0 {
        let v_cm = [
            (com_momentum[0] / total_mass) as f32,
            (com_momentum[1] / total_mass) as f32,
            (com_momentum[2] / total_mass) as f32,
        ];
        for p in particles.iter_mut() {
            p.vel_inv_mass[0] -= v_cm[0];
            p.vel_inv_mass[1] -= v_cm[1];
            if is_3d {
                p.vel_inv_mass[2] -= v_cm[2];
            }
        }
    }
}

/// Draws Maxwell–Boltzmann velocities without net momentum for a frame that has none.
pub fn draw_thermal_velocities(snapshot: &mut ParticleSnapshot, temperature: f32, seed: u64) {
    let mut particles: Vec<ParticleGpu> = snapshot
        .types
        .iter()
        .map(|&t| {
            let mass = snapshot.species_masses.get(t as usize).copied();
            ParticleGpu {
                vel_inv_mass: [0.0, 0.0, 0.0, 1.0 / mass.unwrap_or(1.0).max(1e-4)],
                ..Default::default()
            }
        })
        .collect();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    assign_maxwell_boltzmann_velocities(&mut particles, temperature, snapshot.is_3d, &mut rng);
    snapshot.velocities = particles
        .iter()
        .map(|p| [p.vel_inv_mass[0], p.vel_inv_mass[1], p.vel_inv_mass[2]])
        .collect();
}

/// Initializes particles deterministically from `config` and `seed`, enforcing particle/species
/// limits and using fallible reservations to prevent unchecked OOM aborts.
pub fn try_init_particles(
    config: &SimulationConfig,
    seed: u64,
) -> anyhow::Result<InitializedParticles> {
    if config.simulation.count > MAX_PARTICLE_COUNT {
        anyhow::bail!(
            "Particle count ({}) exceeds the maximum allowed particle count ({MAX_PARTICLE_COUNT}).",
            config.simulation.count
        );
    }
    if config.particles.len() > MAX_SPECIES_COUNT {
        anyhow::bail!(
            "Species count ({}) exceeds the maximum allowed species count ({MAX_SPECIES_COUNT}).",
            config.particles.len()
        );
    }

    let lattice = config.simulation.lattice_side()?;
    let cell = config.simulation.initial_cell.as_ref();
    let fixed_types = config.cell_species()?;
    let count = config.simulation.count as usize;
    if count == 0 || config.particles.is_empty() {
        return Ok(InitializedParticles {
            particles: Vec::new(),
            aux: Vec::new(),
        });
    }

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let is_3d = config.simulation.three_dimensions;
    let box_arr = sanitized_box_dims(config);

    // A labelled basis repeats once per cell. A shuffled list spans the entire box.
    let type_ids = match fixed_types {
        Some(basis) => basis,
        None => shuffled_types(config, &mut rng)?,
    };

    let max_radius = config
        .particles
        .iter()
        .map(|s| finite_nonneg(s.def.radius))
        .fold(0.5f32, f32::max);
    // Slightly more than the largest separation that `has_overlap` asks for.
    let cell_spacing = (max_radius * 1.2).max(0.5);
    let mut placement = RandomPlacement {
        occupied: HashMap::new(),
        cell_spacing,
        box_arr,
        is_3d,
        failed: 0,
    };

    let mut particles = Vec::new();
    particles
        .try_reserve_exact(count)
        .map_err(|e| anyhow::anyhow!("Failed to allocate {count} particles: {e}"))?;
    let mut aux = Vec::new();
    aux.try_reserve_exact(count).map_err(|e| {
        anyhow::anyhow!("Failed to allocate auxiliary data for {count} particles: {e}")
    })?;

    for (orig_id, &type_id) in type_ids.iter().cycle().take(count).enumerate() {
        let def = &config.particles[type_id as usize].def;
        let radius = finite_nonneg(def.radius);
        let mass = if def.mass.is_finite() {
            def.mass.max(1e-4)
        } else {
            1.0
        };
        let inv_mass = 1.0 / mass;

        let margins = [
            (radius + 0.5).min(box_arr[0] * 0.25),
            (radius + 0.5).min(box_arr[1] * 0.25),
            if is_3d {
                (radius + 0.5).min(box_arr[2] * 0.25)
            } else {
                0.0
            },
        ];

        let mut chosen =
            initial_candidate_position(orig_id, cell, lattice, box_arr, margins, is_3d, &mut rng);

        if cell.is_none() && lattice.is_none() {
            chosen = placement.place(chosen, radius, margins, &mut rng);
        }

        particles.push(ParticleGpu {
            pos_radius: [chosen[0], chosen[1], chosen[2], radius],
            vel_inv_mass: [0.0, 0.0, 0.0, inv_mass],
            force_pot: [0.0, 0.0, 0.0, 0.0],
            meta: [type_id, orig_id as u32, u32::MAX, 0],
        });
        aux.push(AuxParticleGpu {
            unwrapped_local: [chosen[0], chosen[1], chosen[2], 0.0],
        });
    }

    placement.warn_about_overlaps(count);

    // Optional Maxwell-Boltzmann initial velocity distribution
    if let Some(temp) = config
        .simulation
        .init_temperature
        .filter(|&t| t.is_finite() && t > 0.0)
    {
        assign_maxwell_boltzmann_velocities(&mut particles, temp, is_3d, &mut rng);
    }

    Ok(InitializedParticles { particles, aux })
}
