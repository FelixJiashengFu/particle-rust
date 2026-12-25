//! The complete dynamic state of an engine, for checkpoints.

use anyhow::{ensure, Context};
use bytemuck::{Pod, Zeroable};

use crate::barostat::BarostatCounts;
use crate::config::BoxSize;
use crate::gpu_types::{AuxParticleGpu, GpuStatsOut, ParticleGpu};

/// Everything besides the configuration and the seed that the next step depends on.
///
/// The particles keep the order in memory of their engine. That order decides how the forces are
/// rounded, so that only a state that preserves it continues exactly like the original run.
/// Random numbers are functions of the seed, the step and the particle, and have no state.
#[derive(Debug, Clone)]
pub struct EngineState {
    pub step: u64,
    pub sim_time: f64,
    /// The live box.
    pub box_size: BoxSize,
    pub nose_hoover_xi: f32,
    /// Reductions of the last force evaluation. The virial exists nowhere else.
    pub stats: GpuStatsOut,
    pub volume_moves: BarostatCounts,
    pub particles: Vec<ParticleGpu>,
    pub aux: Vec<AuxParticleGpu>,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Header {
    step: u64,
    sim_time: f64,
    particles: u64,
    volume_moves: [u64; 3],
    box_size: [f32; 3],
    nose_hoover_xi: f32,
    stats: GpuStatsOut,
}

const HEADER_BYTES: usize = std::mem::size_of::<Header>();
const PARTICLE_BYTES: usize = std::mem::size_of::<ParticleGpu>();
const AUX_BYTES: usize = std::mem::size_of::<AuxParticleGpu>();

fn read_all<T: Pod>(bytes: &[u8]) -> Vec<T> {
    bytes
        .chunks_exact(std::mem::size_of::<T>())
        .map(bytemuck::pod_read_unaligned)
        .collect()
}

impl EngineState {
    /// All values with all their bits, little-endian as on every supported platform.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        self.append_to(&mut bytes);
        bytes
    }

    /// Appends [`Self::to_bytes`] to `out` without another copy of the particles.
    pub fn append_to(&self, out: &mut Vec<u8>) {
        let moves = self.volume_moves;
        let header = Header {
            step: self.step,
            sim_time: self.sim_time,
            particles: self.particles.len() as u64,
            volume_moves: [moves.attempted, moves.accepted, moves.too_small],
            box_size: [
                self.box_size.width,
                self.box_size.height,
                self.box_size.depth,
            ],
            nose_hoover_xi: self.nose_hoover_xi,
            stats: self.stats,
        };
        let particles = bytemuck::cast_slice(&self.particles);
        let aux = bytemuck::cast_slice(&self.aux);
        out.reserve_exact(HEADER_BYTES + particles.len() + aux.len());
        out.extend_from_slice(bytemuck::bytes_of(&header));
        out.extend_from_slice(particles);
        out.extend_from_slice(aux);
    }

    pub fn from_bytes(bytes: &[u8]) -> anyhow::Result<Self> {
        let (header, rest) = bytes
            .split_at_checked(HEADER_BYTES)
            .context("the engine state is too short")?;
        let header: Header = bytemuck::pod_read_unaligned(header);
        let count = usize::try_from(header.particles)?;
        ensure!(
            count.checked_mul(PARTICLE_BYTES + AUX_BYTES) == Some(rest.len()),
            "the engine state does not have the size of {count} particles"
        );
        let (particles, aux) = rest.split_at(count * PARTICLE_BYTES);
        let [width, height, depth] = header.box_size;
        let [attempted, accepted, too_small] = header.volume_moves;
        Ok(Self {
            step: header.step,
            sim_time: header.sim_time,
            box_size: BoxSize {
                width,
                height,
                depth,
            },
            nose_hoover_xi: header.nose_hoover_xi,
            stats: header.stats,
            volume_moves: BarostatCounts {
                attempted,
                accepted,
                too_small,
            },
            particles: read_all(particles),
            aux: read_all(aux),
        })
    }

    /// Refuses a state that cannot belong to an engine with `particles` particles.
    pub fn ensure_particles(&self, particles: usize) -> anyhow::Result<()> {
        ensure!(
            self.particles.len() == particles && self.aux.len() == particles,
            "the saved state has {} particles instead of {particles}",
            self.particles.len()
        );
        Ok(())
    }
}
