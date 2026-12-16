use std::num::NonZeroU64;

use hive_core::{
    AuxParticleGpu, GpuStatsOut, PairInteractionGpu, ParticleGpu, ReactionRuleGpu, SimUniformsGpu,
    SpeciesGpu, SwTripletGpu, MAX_GRID_CELLS, MAX_PARTICLE_COUNT, MAX_SPECIES_COUNT,
};
use wgpu::util::DeviceExt;

use crate::compute::stages::forces::{create_forces_bg, create_local_count_bg};
use crate::compute::stages::integration::create_verlet_bg;
use crate::compute::stages::reactions::create_reactions_bg;
use crate::compute::stages::reduction::create_reduce_bg;
use crate::compute::stages::spatial_hash::create_spatial_hash_bg;
use crate::compute::stages::visualization::{create_bonds_bg, create_color_bg, create_pick_bg};
use crate::compute::sw_buffers::{allocate_sw_buffers, SwBufferBindings, SwBuffers};
use crate::compute::{ComputePipelines, BATCH_UNIFORM_SLOTS, MAX_DENSE_ORIG_ID_LEN};
use crate::limits::GpuLimitsValidator;
use crate::prefix_sum::PrefixSumDispatch;
use crate::readback::{PickParamsGpu, PickedParticleGpu};
use crate::types::{
    BondInstanceGpu, DrawIndirectArgsGpu, SwBondGpu, ThermoStateGpu, VisualUniformsGpu,
    MAX_GPU_BONDS, SW_MAX_BONDS_PER_PARTICLE,
};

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

struct AllocatedBuffers {
    uniforms: UniformBuffers,
    particles: ParticleBuffers,
    grid: GridBuffers,
    interactions: InteractionBuffers,
    stats: StatsBuffers,
    bonds: BondBuffers,
    pick: PickBuffers,
}

struct ComputeBindGroups {
    bg_spatial_hash: wgpu::BindGroup,
    bg_verlet: wgpu::BindGroup,
    bg_local_count: wgpu::BindGroup,
    bg_forces: wgpu::BindGroup,
    bg_reduce: wgpu::BindGroup,
    bg_reactions: wgpu::BindGroup,
    bg_color: wgpu::BindGroup,
    bg_bonds: wgpu::BindGroup,
    bg_pick: wgpu::BindGroup,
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

impl GpuBuffers {
    pub fn allocate(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipelines: &mut ComputePipelines,
        desc: GpuBufferAllocDesc,
    ) -> anyhow::Result<Self> {
        let buffers = Self::allocate_uncommitted(device, pipelines, desc)?;
        pipelines
            .prefix_sum
            .commit_dispatch(queue, &buffers.prefix_sum_dispatch);
        Ok(buffers)
    }

    /// Prepare the full replacement without writing any uniforms until the caller commits it.
    #[expect(
        clippy::too_many_lines,
        reason = "legacy function predating workspace too_many_lines gate"
    )]
    pub(crate) fn allocate_uncommitted(
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        desc: GpuBufferAllocDesc,
    ) -> anyhow::Result<Self> {
        let GpuBufferAllocDesc {
            particle_count,
            species_count,
            reaction_count,
            total_cells,
            sw_enabled,
        } = desc;

        if particle_count > MAX_PARTICLE_COUNT as usize {
            anyhow::bail!(
                "GPU particle count ({particle_count}) exceeds the maximum allowed particle count ({MAX_PARTICLE_COUNT})."
            );
        }
        if species_count > MAX_SPECIES_COUNT {
            anyhow::bail!(
                "GPU species count ({species_count}) exceeds the maximum allowed species count ({MAX_SPECIES_COUNT})."
            );
        }

        let particle_cap = particle_count.max(64);
        let species_cap = species_count.max(1);
        let reaction_cap = reaction_count.max(1);
        let cell_cap = total_cells.clamp(1, MAX_GRID_CELLS);
        // Every size the helpers below compute is checked here first (overflow and device
        // limits), so they can multiply plainly.
        Self::validate_buffer_sizes(device, particle_cap, species_cap, reaction_cap, sw_enabled)?;
        // Grid cells, prefix-sum capacity, dispatch workgroups and binding sizes, all against
        // this device's limits, before anything is allocated.
        GpuLimitsValidator::from_device(device).validate_simulation_workload_with_sw(
            particle_count,
            species_count,
            reaction_count,
            cell_cap,
            sw_enabled,
        )?;

        pipelines.prefix_sum.validate_count(device, cell_cap)?;
        let allocated = AllocatedBuffers {
            uniforms: Self::allocate_uniform_buffers(device),
            particles: Self::allocate_particle_buffers(device, particle_cap),
            grid: Self::allocate_grid_buffers(device),
            interactions: Self::allocate_interaction_buffers(
                device,
                particle_cap,
                species_cap,
                reaction_cap,
            ),
            stats: Self::allocate_stats_buffers(device, particle_cap),
            bonds: Self::allocate_bond_buffers(device),
            pick: Self::allocate_pick_buffers(device),
        };

        let bgs = Self::create_bind_groups(device, pipelines, &allocated);
        let sw = if sw_enabled {
            Some(allocate_sw_buffers(
                device,
                pipelines,
                particle_cap,
                species_cap,
                SwBufferBindings {
                    uniform_ring: &allocated.uniforms.uniform_ring,
                    particles_b: &allocated.particles.particles_b,
                    cell_offsets: &allocated.grid.cell_offsets,
                    cell_counts: &allocated.grid.cell_counts,
                    pair_table: &allocated.interactions.pair_table,
                    particles_a: &allocated.particles.particles_a,
                },
            ))
        } else {
            None
        };

        let prefix_sum_dispatch = pipelines.prefix_sum.build_dispatch(
            device,
            &allocated.grid.cell_counts,
            &allocated.grid.cell_offsets,
            cell_cap,
        )?;

        let AllocatedBuffers {
            uniforms,
            particles,
            grid,
            interactions,
            stats,
            bonds,
            pick,
        } = allocated;

        Ok(Self {
            particle_cap,
            order_params_cap: particle_cap,
            cluster_upload_cap: particle_cap,
            species_cap,
            reaction_cap,
            total_cells: cell_cap,
            uniform_stride: uniforms.uniform_stride,
            uniform_ring: uniforms.uniform_ring,
            uniform_static: uniforms.uniform_static,
            visual_uniforms: uniforms.visual_uniforms,
            particles_a: particles.particles_a,
            particles_b: particles.particles_b,
            aux_a: particles.aux_a,
            aux_b: particles.aux_b,
            particle_colors: particles.particle_colors,
            order_params: particles.order_params,
            cluster_upload: particles.cluster_upload,
            virial: particles.virial,
            cell_counts: grid.cell_counts,
            cell_offsets: grid.cell_offsets,
            cell_cursor: grid.cell_cursor,
            species: interactions.species,
            pair_table: interactions.pair_table,
            reactions: interactions.reactions,
            reaction_claims: interactions.reaction_claims,
            partial_stats: stats.partial_stats,
            partial_minmax: stats.partial_minmax,
            stats_out: stats.stats_out,
            stats_readback: stats.stats_readback,
            thermo_state: stats.thermo_state,
            bond_instances: bonds.bond_instances,
            bond_indirect: bonds.bond_indirect,
            pick_params: pick.pick_params,
            picked_out: pick.picked_out,
            bg_spatial_hash: bgs.bg_spatial_hash,
            bg_verlet: bgs.bg_verlet,
            bg_local_count: bgs.bg_local_count,
            bg_forces: bgs.bg_forces,
            bg_reduce: bgs.bg_reduce,
            bg_reactions: bgs.bg_reactions,
            bg_color: bgs.bg_color,
            bg_bonds: bgs.bg_bonds,
            bg_pick: bgs.bg_pick,
            sw,
            prefix_sum_dispatch,
        })
    }

    /// Validates a single storage buffer byte size against device buffer and storage binding limits.
    pub(crate) fn checked_storage_bytes(
        device: &wgpu::Device,
        count: usize,
        elem_size: usize,
        label: &str,
    ) -> anyhow::Result<u64> {
        let limits = device.limits();
        let max_allowed = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let bytes = (count as u64)
            .checked_mul(elem_size as u64)
            .ok_or_else(|| anyhow::anyhow!("GPU buffer `{label}` byte size overflow."))?;
        if bytes > max_allowed {
            anyhow::bail!(
                "GPU buffer `{label}` requires {bytes} bytes, exceeding device limit ({max_allowed} bytes)."
            );
        }
        Ok(bytes)
    }

    /// Rejects buffer sizes that overflow or exceed the device's buffer / storage binding limits.
    fn validate_buffer_sizes(
        device: &wgpu::Device,
        particle_cap: usize,
        species_cap: usize,
        reaction_cap: usize,
        sw_enabled: bool,
    ) -> anyhow::Result<()> {
        let checked_bytes = |count: usize, elem_size: usize, label: &str| -> anyhow::Result<u64> {
            Self::checked_storage_bytes(device, count, elem_size, label)
        };

        checked_bytes(
            particle_cap,
            std::mem::size_of::<ParticleGpu>(),
            "particles",
        )?;
        checked_bytes(particle_cap, std::mem::size_of::<AuxParticleGpu>(), "aux")?;
        checked_bytes(
            particle_cap,
            std::mem::size_of::<[f32; 4]>(),
            "particle_colors",
        )?;
        checked_bytes(particle_cap, 4, "particle_scalars")?;
        checked_bytes(particle_cap, 4, "order_params")?;
        checked_bytes(particle_cap, 4, "cluster_upload")?;
        let num_wg_256 = (particle_cap.div_ceil(256).max(1)) as u64;
        num_wg_256
            .checked_mul(16)
            .ok_or_else(|| anyhow::anyhow!("GPU buffer `partial_stats` byte size overflow."))?;
        checked_bytes(
            species_cap,
            std::mem::size_of::<SpeciesGpu>(),
            "species_buf",
        )?;
        let pair_entries = species_cap.checked_mul(species_cap).ok_or_else(|| {
            anyhow::anyhow!("GPU pair table entry count overflow for {species_cap} species.")
        })?;
        checked_bytes(
            pair_entries,
            std::mem::size_of::<PairInteractionGpu>(),
            "pair_table_buf",
        )?;
        checked_bytes(
            reaction_cap,
            std::mem::size_of::<ReactionRuleGpu>(),
            "reactions_buf",
        )?;
        if sw_enabled {
            let sw_slots = particle_cap
                .checked_mul(SW_MAX_BONDS_PER_PARTICLE)
                .ok_or_else(|| anyhow::anyhow!("GPU buffer `sw_bonds` slot count overflow."))?;
            checked_bytes(sw_slots, std::mem::size_of::<SwBondGpu>(), "sw_bonds")?;
            checked_bytes(particle_cap, 4, "sw_counts")?;
            let arm_pairs = species_cap
                .checked_mul(species_cap.checked_add(1).ok_or_else(|| {
                    anyhow::anyhow!("GPU SW triplet table size overflow for {species_cap} species.")
                })?)
                .ok_or_else(|| {
                    anyhow::anyhow!("GPU SW triplet table size overflow for {species_cap} species.")
                })?
                / 2;
            let triplet_entries = species_cap.checked_mul(arm_pairs).ok_or_else(|| {
                anyhow::anyhow!("GPU SW triplet table size overflow for {species_cap} species.")
            })?;
            checked_bytes(
                triplet_entries,
                std::mem::size_of::<SwTripletGpu>(),
                "sw_triplets_buf",
            )?;
        }
        Ok(())
    }

    fn allocate_pick_buffers(device: &wgpu::Device) -> PickBuffers {
        let pick_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pick_params"),
            contents: bytemuck::bytes_of(&PickParamsGpu::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let picked_out = create_rw_storage(
            device,
            "picked_out",
            std::mem::size_of::<PickedParticleGpu>() as u64,
            true,
        );
        PickBuffers {
            pick_params,
            picked_out,
        }
    }

    fn allocate_uniform_buffers(device: &wgpu::Device) -> UniformBuffers {
        let align = (device.limits().min_uniform_buffer_offset_alignment as u64).max(256);
        let sim_u_sz = std::mem::size_of::<SimUniformsGpu>() as u64;
        let uniform_stride = align.max(sim_u_sz.div_ceil(align) * align);

        let uniform_ring = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sim_uniform_ring"),
            size: uniform_stride * (BATCH_UNIFORM_SLOTS as u64),
            usage: wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let uniform_static = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sim_uniform_static"),
            contents: bytemuck::bytes_of(&SimUniformsGpu::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let visual_uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("visual_uniforms"),
            contents: bytemuck::bytes_of(&VisualUniformsGpu::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        UniformBuffers {
            uniform_stride,
            uniform_ring,
            uniform_static,
            visual_uniforms,
        }
    }

    fn allocate_particle_buffers(device: &wgpu::Device, particle_cap: usize) -> ParticleBuffers {
        let p_bytes = (particle_cap * std::mem::size_of::<ParticleGpu>()) as u64;
        let a_bytes = (particle_cap * std::mem::size_of::<AuxParticleGpu>()) as u64;
        let c_bytes = (particle_cap * std::mem::size_of::<[f32; 4]>()) as u64;
        let f_bytes = (particle_cap * 4) as u64;

        ParticleBuffers {
            particles_a: create_rw_storage(device, "particles_a", p_bytes, true),
            particles_b: create_rw_storage(device, "particles_b", p_bytes, true),
            aux_a: create_rw_storage(device, "aux_a", a_bytes, true),
            aux_b: create_rw_storage(device, "aux_b", a_bytes, true),
            particle_colors: create_rw_storage(device, "particle_colors", c_bytes, true),
            order_params: create_rw_storage(device, "order_params", f_bytes, false),
            cluster_upload: create_rw_storage(device, "cluster_upload", f_bytes, false),
            virial: create_rw_storage(device, "virial", f_bytes, false),
        }
    }

    fn allocate_grid_buffers(device: &wgpu::Device) -> GridBuffers {
        let grid_bytes = (MAX_GRID_CELLS as u64) * 4;
        GridBuffers {
            cell_counts: create_rw_storage(device, "cell_counts", grid_bytes, true),
            cell_offsets: create_rw_storage(device, "cell_offsets", grid_bytes, true),
            cell_cursor: create_rw_storage(device, "cell_cursor", grid_bytes, false),
        }
    }

    fn allocate_interaction_buffers(
        device: &wgpu::Device,
        particle_cap: usize,
        species_cap: usize,
        reaction_cap: usize,
    ) -> InteractionBuffers {
        let f_bytes = (particle_cap * 4) as u64;
        InteractionBuffers {
            species: create_rw_storage(
                device,
                "species_buf",
                (species_cap * std::mem::size_of::<SpeciesGpu>()) as u64,
                false,
            ),
            pair_table: create_rw_storage(
                device,
                "pair_table_buf",
                (species_cap * species_cap * std::mem::size_of::<PairInteractionGpu>()) as u64,
                false,
            ),
            reactions: create_rw_storage(
                device,
                "reactions_buf",
                (reaction_cap * std::mem::size_of::<ReactionRuleGpu>()) as u64,
                false,
            ),
            reaction_claims: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("reaction_claims_and_dispatch"),
                size: (12 + f_bytes).max(64),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
                mapped_at_creation: false,
            }),
        }
    }

    fn allocate_stats_buffers(device: &wgpu::Device, particle_cap: usize) -> StatsBuffers {
        let num_wg_256 = (particle_cap.div_ceil(256).max(1)) as u64;
        let partial_stats = create_rw_storage(device, "partial_stats", num_wg_256 * 16, false);
        let partial_minmax = create_rw_storage(device, "partial_minmax", num_wg_256 * 8, false);
        let stats_out = create_rw_storage(
            device,
            "stats_out",
            std::mem::size_of::<GpuStatsOut>() as u64,
            true,
        );
        let stats_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stats_readback"),
            size: std::mem::size_of::<GpuStatsOut>() as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let thermo_state = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("thermo_state"),
            contents: bytemuck::bytes_of(&ThermoStateGpu::default()),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });

        StatsBuffers {
            partial_stats,
            partial_minmax,
            stats_out,
            stats_readback,
            thermo_state,
        }
    }

    fn allocate_bond_buffers(device: &wgpu::Device) -> BondBuffers {
        let bond_instances = create_rw_storage(
            device,
            "bond_instances",
            (MAX_GPU_BONDS as u64) * (std::mem::size_of::<BondInstanceGpu>() as u64),
            false,
        );
        let bond_indirect = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bond_indirect"),
            contents: bytemuck::bytes_of(&DrawIndirectArgsGpu {
                vertex_count: 72,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            }),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });

        BondBuffers {
            bond_instances,
            bond_indirect,
        }
    }

    fn create_bind_groups(
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        allocated: &AllocatedBuffers,
    ) -> ComputeBindGroups {
        let AllocatedBuffers {
            uniforms,
            particles,
            grid,
            interactions,
            stats,
            bonds,
            pick,
        } = allocated;
        let sim_u_sz = std::mem::size_of::<SimUniformsGpu>() as u64;
        let dyn_ring = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &uniforms.uniform_ring,
            offset: 0,
            size: NonZeroU64::new(sim_u_sz),
        });

        ComputeBindGroups {
            bg_spatial_hash: create_spatial_hash_bg(
                device,
                &pipelines.bgl_spatial_hash,
                &dyn_ring,
                particles,
                grid,
            ),
            bg_verlet: create_verlet_bg(device, &pipelines.bgl_verlet, &dyn_ring, particles),
            bg_local_count: create_local_count_bg(
                device,
                &pipelines.bgl_local_count,
                &dyn_ring,
                particles,
                grid,
            ),
            bg_forces: create_forces_bg(
                device,
                &pipelines.bgl_forces,
                &dyn_ring,
                particles,
                grid,
                interactions,
            ),
            bg_reduce: create_reduce_bg(device, &pipelines.bgl_reduce, &dyn_ring, particles, stats),
            bg_reactions: create_reactions_bg(
                device,
                &pipelines.bgl_reactions,
                dyn_ring,
                particles,
                grid,
                interactions,
            ),
            bg_color: create_color_bg(
                device,
                &pipelines.bgl_color,
                uniforms,
                particles,
                interactions,
                stats,
            ),
            bg_bonds: create_bonds_bg(
                device,
                &pipelines.bgl_bonds,
                uniforms,
                particles,
                grid,
                interactions,
                bonds,
            ),
            bg_pick: create_pick_bg(device, &pipelines.bgl_pick, particles, pick),
        }
    }

    /// Validates and prepares any Stillinger-Weber buffer transition without mutating `self`.
    pub(crate) fn prepare_sw_transition(
        &self,
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        sw_enabled: bool,
    ) -> anyhow::Result<SwTransition> {
        if sw_enabled {
            if self.sw.is_none() {
                GpuLimitsValidator::from_device(device)
                    .validate_sw_buffers(self.particle_cap, self.species_cap)?;
                Ok(SwTransition::Install(allocate_sw_buffers(
                    device,
                    pipelines,
                    self.particle_cap,
                    self.species_cap,
                    SwBufferBindings {
                        uniform_ring: &self.uniform_ring,
                        particles_b: &self.particles_b,
                        cell_offsets: &self.cell_offsets,
                        cell_counts: &self.cell_counts,
                        pair_table: &self.pair_table,
                        particles_a: &self.particles_a,
                    },
                )))
            } else {
                Ok(SwTransition::Keep)
            }
        } else if self.sw.is_some() {
            Ok(SwTransition::Clear)
        } else {
            Ok(SwTransition::Keep)
        }
    }

    /// Applies a previously validated [`SwTransition`] infallibly.
    pub(crate) fn apply_sw_transition(&mut self, transition: SwTransition) {
        match transition {
            SwTransition::Keep => {}
            SwTransition::Clear => self.sw = None,
            SwTransition::Install(sw) => self.sw = Some(sw),
        }
    }

    /// Validates and builds a new prefix-sum dispatch when `total_cells` changes, without
    /// writing GPU scan uniforms or mutating `self` or `PrefixSumPipeline::cached_count`.
    pub(crate) fn prepare_prefix_sum_dispatch(
        &self,
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        total_cells: u32,
    ) -> anyhow::Result<Option<(PrefixSumDispatch, u32)>> {
        let clamped = total_cells.clamp(1, MAX_GRID_CELLS);
        if clamped == self.total_cells {
            return Ok(None);
        }
        let dispatch = pipelines.prefix_sum.build_dispatch(
            device,
            &self.cell_counts,
            &self.cell_offsets,
            clamped,
        )?;
        Ok(Some((dispatch, clamped)))
    }

    /// Lazily allocates Stillinger-Weber neighbor buffers when `sw_enabled` becomes true,
    /// and releases them when `sw_enabled` becomes false.
    pub fn sync_sw_buffers(
        &mut self,
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        sw_enabled: bool,
    ) -> anyhow::Result<()> {
        let transition = self.prepare_sw_transition(device, pipelines, sw_enabled)?;
        self.apply_sw_transition(transition);
        Ok(())
    }

    pub fn refresh_prefix_sum_count(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipelines: &mut ComputePipelines,
        total_cells: u32,
    ) -> anyhow::Result<()> {
        let total_cells = total_cells.clamp(1, MAX_GRID_CELLS);
        let dispatch = pipelines.prefix_sum.build_dispatch(
            device,
            &self.cell_counts,
            &self.cell_offsets,
            total_cells,
        )?;
        pipelines.prefix_sum.commit_dispatch(queue, &dispatch);
        self.prefix_sum_dispatch = dispatch;
        self.total_cells = total_cells;
        Ok(())
    }

    fn max_overlay_elements(device: &wgpu::Device) -> usize {
        let limits = device.limits();
        let max_allowed = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        ((max_allowed / 4) as usize).min(MAX_DENSE_ORIG_ID_LEN)
    }

    /// Grows `cluster_upload` to fit `required_len` (capped at `MAX_DENSE_ORIG_ID_LEN` and device
    /// storage buffer limits) and recreates `bg_verlet` if reallocated.
    /// Returns the number of elements that can safely be uploaded (`<= self.cluster_upload_cap`).
    pub fn ensure_cluster_upload_capacity(
        &mut self,
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        required_len: usize,
    ) -> usize {
        let max_elems = Self::max_overlay_elements(device);
        let clamped_req = required_len.min(max_elems);
        if required_len > max_elems {
            log::warn!(
                "Clamping cluster overlay upload from {required_len} to {max_elems} entries (dense orig_id cap / device limit)"
            );
        }
        if clamped_req > self.cluster_upload_cap {
            let new_cap = clamped_req
                .max(self.cluster_upload_cap.saturating_mul(2))
                .min(max_elems)
                .max(64);
            match Self::checked_storage_bytes(device, new_cap, 4, "cluster_upload") {
                Ok(bytes) => {
                    self.cluster_upload = create_rw_storage(device, "cluster_upload", bytes, false);
                    self.cluster_upload_cap = new_cap;
                    self.rebuild_verlet_bg(device, pipelines);
                }
                Err(err) => {
                    log::warn!("Unable to grow cluster_upload buffer: {err:#}");
                }
            }
        }
        clamped_req.min(self.cluster_upload_cap)
    }

    /// Grows `order_params` to fit `required_len` (capped at `MAX_DENSE_ORIG_ID_LEN` and device
    /// storage buffer limits) and recreates `bg_color` if reallocated.
    /// Returns the number of elements that can safely be uploaded (`<= self.order_params_cap`).
    pub fn ensure_order_params_capacity(
        &mut self,
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        required_len: usize,
    ) -> usize {
        let max_elems = Self::max_overlay_elements(device);
        let clamped_req = required_len.min(max_elems);
        if required_len > max_elems {
            log::warn!(
                "Clamping order parameter upload from {required_len} to {max_elems} entries (dense orig_id cap / device limit)"
            );
        }
        if clamped_req > self.order_params_cap {
            let new_cap = clamped_req
                .max(self.order_params_cap.saturating_mul(2))
                .min(max_elems)
                .max(64);
            match Self::checked_storage_bytes(device, new_cap, 4, "order_params") {
                Ok(bytes) => {
                    self.order_params = create_rw_storage(device, "order_params", bytes, false);
                    self.order_params_cap = new_cap;
                    self.rebuild_color_bg(device, pipelines);
                }
                Err(err) => {
                    log::warn!("Unable to grow order_params buffer: {err:#}");
                }
            }
        }
        clamped_req.min(self.order_params_cap)
    }

    fn rebuild_verlet_bg(&mut self, device: &wgpu::Device, pipelines: &ComputePipelines) {
        let sim_u_sz = std::mem::size_of::<SimUniformsGpu>() as u64;
        let dyn_ring = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.uniform_ring,
            offset: 0,
            size: NonZeroU64::new(sim_u_sz),
        });
        self.bg_verlet = crate::compute::VERLET_STAGE.create_bind_group(
            device,
            &pipelines.bgl_verlet,
            &[
                dyn_ring,
                self.particles_a.as_entire_binding(),
                self.aux_a.as_entire_binding(),
                self.cluster_upload.as_entire_binding(),
            ],
        );
    }

    fn rebuild_color_bg(&mut self, device: &wgpu::Device, pipelines: &ComputePipelines) {
        self.bg_color = crate::compute::COLOR_STAGE.create_bind_group(
            device,
            &pipelines.bgl_color,
            &[
                self.uniform_static.as_entire_binding(),
                self.visual_uniforms.as_entire_binding(),
                self.particles_a.as_entire_binding(),
                self.aux_a.as_entire_binding(),
                self.species.as_entire_binding(),
                self.order_params.as_entire_binding(),
                self.thermo_state.as_entire_binding(),
                self.particle_colors.as_entire_binding(),
                self.partial_minmax.as_entire_binding(),
            ],
        );
    }
}
