use std::num::NonZeroU64;

use hive_core::{SimUniformsGpu, MAX_GRID_CELLS, MAX_PARTICLE_COUNT, MAX_SPECIES_COUNT};
use wgpu::util::DeviceExt;

use crate::compute::buffers::{
    allocate_or_err, create_rw_storage, AllocatedBuffers, BondBuffers, ComputeBindGroups,
    GpuBufferAllocDesc, GpuBuffers, GridBuffers, InteractionBuffers, ParticleBuffers, PickBuffers,
    StatsBuffers, UniformBuffers,
};
use crate::compute::stages::forces::{create_forces_bg, create_local_count_bg};
use crate::compute::stages::integration::{create_verlet_bg, VerletBgBuffers};
use crate::compute::stages::reactions::create_reactions_bg;
use crate::compute::stages::reduction::create_reduce_bg;
use crate::compute::stages::spatial_hash::create_spatial_hash_bg;
use crate::compute::stages::visualization::{
    create_bonds_bg, create_color_bg, create_pick_bg, ColorBgBuffers,
};
use crate::compute::sw_buffers::{allocate_sw_buffers, SwBufferBindings, SwBuffers};
use crate::compute::ComputePipelines;
use crate::limits::{BufferPlanEntry, GpuLimitsValidator, SimulationBufferPlan, SwBufferPlan};
use crate::prefix_sum::PrefixSumDispatch;
use crate::readback::PickParamsGpu;
use crate::types::{DrawIndirectArgsGpu, ThermoStateGpu, VisualUniformsGpu};

fn create_planned_rw_storage(
    device: &wgpu::Device,
    entry: BufferPlanEntry,
    copy_src: bool,
) -> wgpu::Buffer {
    create_rw_storage(device, entry.label, entry.size_bytes, copy_src)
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
    pub(crate) fn allocate_uncommitted(
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        desc: GpuBufferAllocDesc,
    ) -> anyhow::Result<Self> {
        let (plan, sw_plan) = Self::validate_and_build_plans(device, pipelines, desc)?;
        allocate_or_err(device, || {
            Self::allocate_planned(device, pipelines, &plan, sw_plan.as_ref())
        })
    }

    fn allocate_planned(
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        plan: &SimulationBufferPlan,
        sw_plan: Option<&SwBufferPlan>,
    ) -> anyhow::Result<Self> {
        let allocated = Self::allocate_all_buffers(device, plan);
        let bgs = Self::create_bind_groups(device, pipelines, &allocated);
        let sw = Self::allocate_optional_sw_buffers(device, pipelines, sw_plan, &allocated);
        let prefix_sum_dispatch = pipelines.prefix_sum.build_dispatch(
            device,
            &allocated.grid.cell_counts,
            &allocated.grid.cell_offsets,
            plan.cell_cap,
        )?;
        Ok(Self::assemble(
            plan,
            allocated,
            bgs,
            sw,
            prefix_sum_dispatch,
        ))
    }

    fn validate_and_build_plans(
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        desc: GpuBufferAllocDesc,
    ) -> anyhow::Result<(SimulationBufferPlan, Option<SwBufferPlan>)> {
        if desc.particle_count > MAX_PARTICLE_COUNT as usize {
            anyhow::bail!(
                "GPU particle count ({}) exceeds the maximum allowed particle count ({MAX_PARTICLE_COUNT}).",
                desc.particle_count
            );
        }
        if desc.species_count > MAX_SPECIES_COUNT {
            anyhow::bail!(
                "GPU species count ({}) exceeds the maximum allowed species count ({MAX_SPECIES_COUNT}).",
                desc.species_count
            );
        }

        let cell_cap = desc.total_cells.clamp(1, MAX_GRID_CELLS);
        let validator = GpuLimitsValidator::from_device(device);
        let plan = SimulationBufferPlan::new(
            desc.particle_count,
            desc.species_count,
            desc.reaction_count,
            cell_cap,
            validator.limits().min_uniform_buffer_offset_alignment,
        )?;
        validator.validate_simulation_plan(&plan)?;
        let sw_plan = if desc.sw_enabled {
            let sw = SwBufferPlan::new(desc.particle_count, desc.species_count)?;
            validator.validate_sw_plan(&sw)?;
            Some(sw)
        } else {
            None
        };
        pipelines.prefix_sum.validate_count(device, plan.cell_cap)?;
        Ok((plan, sw_plan))
    }

    fn allocate_all_buffers(
        device: &wgpu::Device,
        plan: &SimulationBufferPlan,
    ) -> AllocatedBuffers {
        AllocatedBuffers {
            uniforms: Self::allocate_uniform_buffers(device, plan),
            particles: Self::allocate_particle_buffers(device, plan),
            grid: Self::allocate_grid_buffers(device, plan),
            interactions: Self::allocate_interaction_buffers(device, plan),
            stats: Self::allocate_stats_buffers(device, plan),
            bonds: Self::allocate_bond_buffers(device, plan),
            pick: Self::allocate_pick_buffers(device, plan),
        }
    }

    fn allocate_optional_sw_buffers(
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        sw_plan: Option<&SwBufferPlan>,
        allocated: &AllocatedBuffers,
    ) -> Option<SwBuffers> {
        sw_plan.map(|plan| {
            allocate_sw_buffers(
                device,
                pipelines,
                plan,
                SwBufferBindings {
                    uniform_ring: &allocated.uniforms.uniform_ring,
                    particles_b: &allocated.particles.particles_b,
                    cell_offsets: &allocated.grid.cell_offsets,
                    cell_counts: &allocated.grid.cell_counts,
                    pair_table: &allocated.interactions.pair_table,
                    particles_a: &allocated.particles.particles_a,
                },
            )
        })
    }

    fn assemble(
        plan: &SimulationBufferPlan,
        allocated: AllocatedBuffers,
        bgs: ComputeBindGroups,
        sw: Option<SwBuffers>,
        prefix_sum_dispatch: PrefixSumDispatch,
    ) -> Self {
        let AllocatedBuffers {
            uniforms,
            particles,
            grid,
            interactions,
            stats,
            bonds,
            pick,
        } = allocated;

        Self {
            particle_cap: plan.particle_cap,
            order_params_cap: plan.particle_cap,
            cluster_upload_cap: plan.particle_cap,
            species_cap: plan.species_cap,
            reaction_cap: plan.reaction_cap,
            total_cells: plan.cell_cap,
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
            cell_items: grid.cell_items,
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
        }
    }

    fn allocate_pick_buffers(device: &wgpu::Device, plan: &SimulationBufferPlan) -> PickBuffers {
        let pick_init = PickParamsGpu::default();
        let pick_bytes = bytemuck::bytes_of(&pick_init);
        debug_assert_eq!(pick_bytes.len() as u64, plan.pick_params.size_bytes);
        let pick_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(plan.pick_params.label),
            contents: pick_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let picked_out = create_planned_rw_storage(device, plan.picked_out, true);
        PickBuffers {
            pick_params,
            picked_out,
        }
    }

    fn allocate_uniform_buffers(
        device: &wgpu::Device,
        plan: &SimulationBufferPlan,
    ) -> UniformBuffers {
        let uniform_ring = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(plan.uniform_ring.label),
            size: plan.uniform_ring.size_bytes,
            usage: wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let sim_init = SimUniformsGpu::default();
        let sim_bytes = bytemuck::bytes_of(&sim_init);
        debug_assert_eq!(sim_bytes.len() as u64, plan.uniform_static.size_bytes);
        let uniform_static = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(plan.uniform_static.label),
            contents: sim_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let vis_init = VisualUniformsGpu::default();
        let vis_bytes = bytemuck::bytes_of(&vis_init);
        debug_assert_eq!(vis_bytes.len() as u64, plan.visual_uniforms.size_bytes);
        let visual_uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(plan.visual_uniforms.label),
            contents: vis_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        UniformBuffers {
            uniform_stride: plan.uniform_stride,
            uniform_ring,
            uniform_static,
            visual_uniforms,
        }
    }

    fn allocate_particle_buffers(
        device: &wgpu::Device,
        plan: &SimulationBufferPlan,
    ) -> ParticleBuffers {
        ParticleBuffers {
            particles_a: create_planned_rw_storage(device, plan.particles_a, true),
            particles_b: create_planned_rw_storage(device, plan.particles_b, true),
            aux_a: create_planned_rw_storage(device, plan.aux_a, true),
            aux_b: create_planned_rw_storage(device, plan.aux_b, true),
            particle_colors: create_planned_rw_storage(device, plan.particle_colors, true),
            order_params: create_planned_rw_storage(device, plan.order_params, false),
            cluster_upload: create_planned_rw_storage(device, plan.cluster_upload, false),
            virial: create_planned_rw_storage(device, plan.virial, true),
        }
    }

    fn allocate_grid_buffers(device: &wgpu::Device, plan: &SimulationBufferPlan) -> GridBuffers {
        GridBuffers {
            cell_counts: create_planned_rw_storage(device, plan.cell_counts, true),
            cell_offsets: create_planned_rw_storage(device, plan.cell_offsets, true),
            cell_cursor: create_planned_rw_storage(device, plan.cell_cursor, false),
            cell_items: create_planned_rw_storage(device, plan.cell_items, false),
        }
    }

    fn allocate_interaction_buffers(
        device: &wgpu::Device,
        plan: &SimulationBufferPlan,
    ) -> InteractionBuffers {
        InteractionBuffers {
            species: create_planned_rw_storage(device, plan.species, false),
            pair_table: create_planned_rw_storage(device, plan.pair_table, false),
            reactions: create_planned_rw_storage(device, plan.reactions, false),
            reaction_claims: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(plan.reaction_claims.label),
                size: plan.reaction_claims.size_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
                mapped_at_creation: false,
            }),
        }
    }

    fn allocate_stats_buffers(device: &wgpu::Device, plan: &SimulationBufferPlan) -> StatsBuffers {
        let partial_stats = create_planned_rw_storage(device, plan.partial_stats, false);
        let partial_minmax = create_planned_rw_storage(device, plan.partial_minmax, false);
        let stats_out = create_planned_rw_storage(device, plan.stats_out, true);
        let stats_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(plan.stats_readback.label),
            size: plan.stats_readback.size_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let thermo_init = ThermoStateGpu::default();
        let thermo_bytes = bytemuck::bytes_of(&thermo_init);
        debug_assert_eq!(thermo_bytes.len() as u64, plan.thermo_state.size_bytes);
        let thermo_state = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(plan.thermo_state.label),
            contents: thermo_bytes,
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

    fn allocate_bond_buffers(device: &wgpu::Device, plan: &SimulationBufferPlan) -> BondBuffers {
        let bond_instances = create_planned_rw_storage(device, plan.bond_instances, false);
        let bond_init = DrawIndirectArgsGpu {
            vertex_count: 72,
            instance_count: 0,
            first_vertex: 0,
            first_instance: 0,
        };
        let bond_bytes = bytemuck::bytes_of(&bond_init);
        debug_assert_eq!(bond_bytes.len() as u64, plan.bond_indirect.size_bytes);
        let bond_indirect = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(plan.bond_indirect.label),
            contents: bond_bytes,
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
            bg_verlet: create_verlet_bg(
                device,
                &pipelines.bgl_verlet,
                &dyn_ring,
                VerletBgBuffers {
                    particles_a: &particles.particles_a,
                    aux_a: &particles.aux_a,
                    cluster_upload: &particles.cluster_upload,
                },
            ),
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
                ColorBgBuffers {
                    uniform_static: &uniforms.uniform_static,
                    visual_uniforms: &uniforms.visual_uniforms,
                    particles_a: &particles.particles_a,
                    aux_a: &particles.aux_a,
                    species: &interactions.species,
                    order_params: &particles.order_params,
                    thermo_state: &stats.thermo_state,
                    particle_colors: &particles.particle_colors,
                    partial_minmax: &stats.partial_minmax,
                },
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
}
