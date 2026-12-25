mod alloc;
mod transitions;

use crate::compute::sw_buffers::SwBuffers;
use crate::prefix_sum::PrefixSumDispatch;

/// Workload sizing parameters for [`GpuBuffers::allocate`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GpuBufferAllocDesc {
    pub particle_count: usize,
    pub species_count: usize,
    pub reaction_count: usize,
    pub total_cells: u32,
    pub sw_enabled: bool,
}

pub struct GpuBuffers {
    pub particle_cap: usize,
    pub order_params_cap: usize,
    pub cluster_upload_cap: usize,
    pub species_cap: usize,
    pub reaction_cap: usize,
    pub total_cells: u32,
    pub uniform_stride: u64,

    pub uniform_ring: wgpu::Buffer,
    pub uniform_static: wgpu::Buffer,
    pub visual_uniforms: wgpu::Buffer,

    pub particles_a: wgpu::Buffer,
    pub particles_b: wgpu::Buffer,
    pub aux_a: wgpu::Buffer,
    pub aux_b: wgpu::Buffer,
    pub particle_colors: wgpu::Buffer,
    pub order_params: wgpu::Buffer,
    pub cluster_upload: wgpu::Buffer,
    pub virial: wgpu::Buffer,

    pub cell_counts: wgpu::Buffer,
    pub cell_offsets: wgpu::Buffer,
    pub cell_cursor: wgpu::Buffer,
    pub cell_items: wgpu::Buffer,

    pub species: wgpu::Buffer,
    pub pair_table: wgpu::Buffer,
    pub reactions: wgpu::Buffer,
    pub reaction_claims: wgpu::Buffer,

    pub partial_stats: wgpu::Buffer,
    pub partial_minmax: wgpu::Buffer,
    pub stats_out: wgpu::Buffer,
    pub stats_readback: wgpu::Buffer,
    pub thermo_state: wgpu::Buffer,

    pub bond_instances: wgpu::Buffer,
    pub bond_indirect: wgpu::Buffer,

    pub pick_params: wgpu::Buffer,
    pub picked_out: wgpu::Buffer,

    pub bg_spatial_hash: wgpu::BindGroup,
    pub bg_verlet: wgpu::BindGroup,
    pub bg_local_count: wgpu::BindGroup,
    pub bg_forces: wgpu::BindGroup,
    pub bg_reduce: wgpu::BindGroup,
    pub bg_reactions: wgpu::BindGroup,
    pub bg_color: wgpu::BindGroup,
    pub bg_bonds: wgpu::BindGroup,
    pub bg_pick: wgpu::BindGroup,
    pub sw: Option<SwBuffers>,
    pub prefix_sum_dispatch: PrefixSumDispatch,
}

/// Makes an error of wgpu during `allocate`, above all missing memory, an `Err`. The caller can
/// then keep the buffers it has.
pub(crate) fn allocate_or_err<T>(
    device: &wgpu::Device,
    allocate: impl FnOnce() -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    let invalid = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let allocated = allocate();
    // A buffer without memory also makes the bind groups that hold it invalid.
    let memory = pollster::block_on(memory.pop());
    let invalid = pollster::block_on(invalid.pop());
    match memory.or(invalid) {
        Some(err) => anyhow::bail!("could not allocate GPU buffers: {err}"),
        None => allocated,
    }
}

pub(crate) fn create_rw_storage(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    copy_src: bool,
) -> wgpu::Buffer {
    let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    if copy_src {
        usage |= wgpu::BufferUsages::COPY_SRC;
    }
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(64),
        usage,
        mapped_at_creation: false,
    })
}

pub(crate) struct UniformBuffers {
    pub uniform_stride: u64,
    pub uniform_ring: wgpu::Buffer,
    pub uniform_static: wgpu::Buffer,
    pub visual_uniforms: wgpu::Buffer,
}

pub(crate) struct ParticleBuffers {
    pub particles_a: wgpu::Buffer,
    pub particles_b: wgpu::Buffer,
    pub aux_a: wgpu::Buffer,
    pub aux_b: wgpu::Buffer,
    pub particle_colors: wgpu::Buffer,
    pub order_params: wgpu::Buffer,
    pub cluster_upload: wgpu::Buffer,
    pub virial: wgpu::Buffer,
}

pub(crate) struct GridBuffers {
    pub cell_counts: wgpu::Buffer,
    pub cell_offsets: wgpu::Buffer,
    pub cell_cursor: wgpu::Buffer,
    pub cell_items: wgpu::Buffer,
}

pub(crate) struct InteractionBuffers {
    pub species: wgpu::Buffer,
    pub pair_table: wgpu::Buffer,
    pub reactions: wgpu::Buffer,
    pub reaction_claims: wgpu::Buffer,
}

pub(crate) struct StatsBuffers {
    pub partial_stats: wgpu::Buffer,
    pub partial_minmax: wgpu::Buffer,
    pub stats_out: wgpu::Buffer,
    pub stats_readback: wgpu::Buffer,
    pub thermo_state: wgpu::Buffer,
}

pub(crate) struct BondBuffers {
    pub bond_instances: wgpu::Buffer,
    pub bond_indirect: wgpu::Buffer,
}

pub(crate) struct PickBuffers {
    pub pick_params: wgpu::Buffer,
    pub picked_out: wgpu::Buffer,
}

pub(super) struct AllocatedBuffers {
    pub uniforms: UniformBuffers,
    pub particles: ParticleBuffers,
    pub grid: GridBuffers,
    pub interactions: InteractionBuffers,
    pub stats: StatsBuffers,
    pub bonds: BondBuffers,
    pub pick: PickBuffers,
}

pub(super) struct ComputeBindGroups {
    pub bg_spatial_hash: wgpu::BindGroup,
    pub bg_verlet: wgpu::BindGroup,
    pub bg_local_count: wgpu::BindGroup,
    pub bg_forces: wgpu::BindGroup,
    pub bg_reduce: wgpu::BindGroup,
    pub bg_reactions: wgpu::BindGroup,
    pub bg_color: wgpu::BindGroup,
    pub bg_bonds: wgpu::BindGroup,
    pub bg_pick: wgpu::BindGroup,
}

pub(crate) enum SwTransition {
    Keep,
    Clear,
    Install(SwBuffers),
}

pub(crate) enum PreparedBufferTransition {
    Replace(Box<GpuBuffers>),
    Reuse {
        prefix_sum: Option<(PrefixSumDispatch, u32)>,
        sw: SwTransition,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_allocation_is_an_error_and_leaves_the_device_usable() {
        let Ok(sim) = crate::GpuSimulation::new_headless(&Default::default(), 1) else {
            eprintln!("Skipping allocation test: no wgpu adapter available");
            return;
        };
        let create = |size| {
            allocate_or_err(sim.device(), || {
                Ok(sim.device().create_buffer(&wgpu::BufferDescriptor {
                    label: Some("allocation_test"),
                    size,
                    usage: wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }))
            })
        };
        let err = create(u64::MAX / 2).expect_err("no adapter has that much memory");
        assert!(err.to_string().contains("allocation_test"), "{err}");
        assert_eq!(sim.fault(), None, "the caller got the error");
        assert!(create(64).is_ok());
    }
}
