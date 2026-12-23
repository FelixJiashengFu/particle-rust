use hive_core::SimUniformsGpu;

use crate::compute::buffers::{create_rw_storage, GpuBuffers};
use crate::compute::descriptors::{BindingSpec, ComputeStageDescriptor, SIM_UNIFORM_SIZE};
use crate::compute::BATCH_UNIFORM_SLOTS;

const PARTIALS: BindingSpec = BindingSpec::storage(6, "partials", false);

pub const STRESS_PAIR_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "stress_pairs",
    shader_name: "stress.wgsl",
    shader_label: "stress_wgsl",
    bgl_label: "bgl_stress_pairs",
    pl_label: "pl_stress_pairs",
    bg_label: "bg_stress_pairs",
    entry_points: &["stress_pairs"],
    bindings: &[
        BindingSpec::uniform(0, "uniforms", true, SIM_UNIFORM_SIZE),
        BindingSpec::storage(1, "particles", true),
        BindingSpec::storage(2, "aux", true),
        BindingSpec::storage(3, "cell_offsets", true),
        BindingSpec::storage(4, "cell_counts", true),
        BindingSpec::storage(5, "pair_table", true),
        PARTIALS,
    ],
};

pub const STRESS_THREE_BODY_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "stress_three_body",
    shader_name: "stress.wgsl",
    shader_label: "stress_wgsl",
    bgl_label: "bgl_stress_three_body",
    pl_label: "pl_stress_three_body",
    bg_label: "bg_stress_three_body",
    entry_points: &["stress_three_body"],
    bindings: &[
        BindingSpec::uniform(0, "uniforms", true, SIM_UNIFORM_SIZE),
        BindingSpec::storage(1, "particles", true),
        PARTIALS,
        BindingSpec::storage(8, "sw_bonds", true),
        BindingSpec::storage(9, "sw_counts", true),
        BindingSpec::storage(10, "sw_triplets", true),
    ],
};

pub const STRESS_REDUCE_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "stress_reduce",
    shader_name: "stress.wgsl",
    shader_label: "stress_wgsl",
    bgl_label: "bgl_stress_reduce",
    pl_label: "pl_stress_reduce",
    bg_label: "bg_stress_reduce",
    entry_points: &["stress_reduce"],
    bindings: &[
        BindingSpec::uniform(0, "uniforms", true, SIM_UNIFORM_SIZE),
        PARTIALS,
        BindingSpec::storage(7, "series", false),
    ],
};

/// Bytes of one `SymmetricTensor`.
const TENSOR_BYTES: u64 = 32;
/// Bytes of the series: one tensor for every slot of a step batch.
pub(crate) const SERIES_BYTES: u64 = BATCH_UNIFORM_SLOTS as u64 * TENSOR_BYTES;

struct Pass {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

/// Pipelines of the pressure tensor. Most runs never need them, so they are built on first use.
pub(crate) struct StressPipelines {
    pairs: Pass,
    three_body: Pass,
    reduce: Pass,
}

impl StressPipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(STRESS_PAIR_STAGE.shader_label),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::STRESS.into()),
        });
        let pass = |stage: &ComputeStageDescriptor| {
            let layout = stage.create_bind_group_layout(device);
            let pipeline_layout = stage.create_pipeline_layout(device, &layout);
            let pipeline =
                stage.make_pipeline(device, stage.name, &pipeline_layout, &module, stage.name);
            Pass { pipeline, layout }
        };
        Self {
            pairs: pass(&STRESS_PAIR_STAGE),
            three_body: pass(&STRESS_THREE_BODY_STAGE),
            reduce: pass(&STRESS_REDUCE_STAGE),
        }
    }
}

/// The pressure tensor passes bound to the buffers that are live now.
pub(crate) struct StressPasses {
    /// Pipeline, bind group and whether the pass runs over all particles, in order.
    passes: Vec<(wgpu::ComputePipeline, wgpu::BindGroup, bool)>,
    series: wgpu::Buffer,
    pub(crate) staging: wgpu::Buffer,
}

impl StressPasses {
    pub(crate) fn new(
        device: &wgpu::Device,
        pipelines: &StressPipelines,
        buffers: &GpuBuffers,
        particle_count: u32,
    ) -> Self {
        let groups = u64::from(particle_count.div_ceil(64).max(1));
        // The second half holds the three-body part.
        let partials =
            create_rw_storage(device, "stress_partials", 2 * groups * TENSOR_BYTES, false);
        let series = create_rw_storage(device, "stress_series", SERIES_BYTES, true);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stress_staging"),
            size: SERIES_BYTES,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniforms = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &buffers.uniform_ring,
            offset: 0,
            size: std::num::NonZeroU64::new(std::mem::size_of::<SimUniformsGpu>() as u64),
        });
        let bind = |stage: &ComputeStageDescriptor, pass: &Pass, storage: &[&wgpu::Buffer]| {
            let resources: Vec<_> = std::iter::once(uniforms.clone())
                .chain(storage.iter().map(|buffer| buffer.as_entire_binding()))
                .collect();
            (
                pass.pipeline.clone(),
                stage.create_bind_group(device, &pass.layout, &resources),
            )
        };

        let mut passes = Vec::with_capacity(3);
        let (pipeline, group) = bind(
            &STRESS_PAIR_STAGE,
            &pipelines.pairs,
            &[
                &buffers.particles_a,
                &buffers.aux_a,
                &buffers.cell_offsets,
                &buffers.cell_counts,
                &buffers.pair_table,
                &partials,
            ],
        );
        passes.push((pipeline, group, true));
        if let Some(sw) = &buffers.sw {
            let (pipeline, group) = bind(
                &STRESS_THREE_BODY_STAGE,
                &pipelines.three_body,
                &[
                    &buffers.particles_a,
                    &partials,
                    &sw.sw_bonds,
                    &sw.sw_counts,
                    &sw.sw_triplets,
                ],
            );
            passes.push((pipeline, group, true));
        }
        let (pipeline, group) = bind(
            &STRESS_REDUCE_STAGE,
            &pipelines.reduce,
            &[&partials, &series],
        );
        passes.push((pipeline, group, false));
        Self {
            passes,
            series,
            staging,
        }
    }

    /// Adds one sample for the step whose uniforms are at `dyn_offset`.
    pub(crate) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dyn_offset: u32,
        particle_count: u32,
    ) {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("stress"),
            timestamp_writes: None,
        });
        for (pipeline, group, over_particles) in &self.passes {
            cpass.set_pipeline(pipeline);
            cpass.set_bind_group(0, group, &[dyn_offset]);
            let groups = if *over_particles {
                particle_count.div_ceil(64).max(1)
            } else {
                1
            };
            cpass.dispatch_workgroups(groups, 1, 1);
        }
    }

    pub(crate) fn encode_copy(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.copy_buffer_to_buffer(&self.series, 0, &self.staging, 0, SERIES_BYTES);
    }
}
