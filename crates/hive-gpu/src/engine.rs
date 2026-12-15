use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::Context;
use hive_core::{
    try_init_particles, AuxParticleGpu, GpuStatsOut, IntegratorMode, OverrideUpdateError,
    PairInteractionGpu, ParticleGpu, ParticleSnapshot, ReactionRuleGpu, RuntimeOverrides,
    SimUniformsGpu, SimulationConfig, SpeciesGpu, SwTripletGpu, ThermostatMode, ValidatedConfig,
    MAX_PARTICLE_COUNT,
};
use pollster::block_on;

use crate::compute::{
    ComputePipelines, GpuBufferAllocDesc, GpuBuffers, PreparedBufferTransition, BATCH_UNIFORM_SLOTS,
};
use crate::limits::GpuLimitsValidator;
use crate::readback::{
    build_particle_snapshot, map_buffer_read_sync, InspectReadbackRequest, InspectReadbackRing,
    InspectedParticle, RawSnapshotReadback, SnapshotReadbackRequest, SnapshotReadbackRing,
    SyncSnapshotStaging,
};
use crate::types::{
    BrushState, ColorMode, DrawIndirectArgsGpu, ThermoStateGpu, VisualOptions, VisualUniformsGpu,
};

static NEXT_SIM_ID: AtomicU64 = AtomicU64::new(1);

/// Requests a headless wgpu adapter, preferring a high-performance hardware GPU
/// and falling back to a software adapter (such as Mesa Lavapipe or Windows WARP)
/// when no hardware adapter is available.
pub fn request_headless_adapter(
    instance: &wgpu::Instance,
) -> Result<wgpu::Adapter, wgpu::RequestAdapterError> {
    block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .or_else(|_| {
        block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
            ..Default::default()
        }))
    })
}

/// High-throughput WebGPU/wgpu particle molecular dynamics simulation engine.
pub struct GpuSimulation {
    id: u64,
    buffer_generation: u64,
    sim_epoch: u64,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    adapter_name: String,

    base_config: SimulationConfig,
    effective_config: SimulationConfig,
    overrides: RuntimeOverrides,
    brush: BrushState,

    pipelines: ComputePipelines,
    pub(crate) buffers: GpuBuffers,
    /// CPU staging for the per-pass uniform ring, reused across `step` calls.
    ring_staging: Vec<u8>,
    snapshot_ring: SnapshotReadbackRing,
    sync_staging: SyncSnapshotStaging,
    inspect_ring: InspectReadbackRing,

    particle_count: u32,
    next_orig_id: u32,
    has_convert_to: bool,
    step_count: u64,
    sim_time: f64,
    rng_seed: u32,
    grid_dirty: bool,
    local_count_fresh: bool,
}

impl GpuSimulation {
    /// Creates a `GpuSimulation` sharing an existing `wgpu::Device` and `wgpu::Queue` (e.g. from `eframe`).
    pub fn new_with_device(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        config: &SimulationConfig,
        seed: u64,
    ) -> anyhow::Result<Self> {
        Self::new_with_device_and_capacity(device, queue, config, seed, 0)
    }

    /// Creates a `GpuSimulation` sharing an existing `wgpu::Device` and `wgpu::Queue`,
    /// pre-sizing particle buffers to at least `min_particle_cap` particles.
    pub fn new_with_device_and_capacity(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        config: &SimulationConfig,
        seed: u64,
        min_particle_cap: usize,
    ) -> anyhow::Result<Self> {
        let mut pipelines = ComputePipelines::new(&device)?;
        let effective_config = config.clone();
        let init = try_init_particles(&effective_config, seed)?;
        let particle_count = init.particles.len() as u32;
        let initial_cap = init.particles.len().max(min_particle_cap);
        let (_, grid_cells) = effective_config.effective_grid();
        let total_cells = grid_cells[0]
            .saturating_mul(grid_cells[1])
            .saturating_mul(grid_cells[2]);

        let species_data = effective_config.to_gpu_species();
        let pair_data = effective_config.try_to_gpu_pair_table()?;
        let sw_triplet_data = effective_config.try_to_gpu_sw_triplets()?;
        let rxn_data = effective_config.to_gpu_reactions();

        let buffers = GpuBuffers::allocate(
            &device,
            &queue,
            &mut pipelines,
            GpuBufferAllocDesc {
                particle_count: initial_cap,
                species_count: species_data.len(),
                reaction_count: rxn_data.len(),
                total_cells,
                sw_enabled: effective_config.has_stillinger_weber(),
            },
        )?;

        let has_convert_to = effective_config
            .particles
            .iter()
            .any(|p| p.def.convert_to.is_some());

        let mut sim = Self {
            id: NEXT_SIM_ID.fetch_add(1, Ordering::Relaxed),
            buffer_generation: 1,
            sim_epoch: 1,
            device,
            queue,
            adapter_name: "shared-wgpu-device".to_string(),
            base_config: config.clone(),
            effective_config,
            overrides: RuntimeOverrides::default(),
            brush: BrushState::default(),
            pipelines,
            ring_staging: vec![0u8; BATCH_UNIFORM_SLOTS * (buffers.uniform_stride as usize)],
            buffers,
            snapshot_ring: SnapshotReadbackRing::new(),
            sync_staging: SyncSnapshotStaging::new(),
            inspect_ring: InspectReadbackRing::new(),
            particle_count,
            next_orig_id: particle_count,
            has_convert_to,
            step_count: 0,
            sim_time: 0.0,
            rng_seed: hive_core::potentials::derive_rng_seed(seed),
            grid_dirty: true,
            local_count_fresh: false,
        };

        sim.upload_initial_buffers(
            &init.particles,
            &init.aux,
            &species_data,
            &pair_data,
            &sw_triplet_data,
            &rxn_data,
        );
        sim.initialize_forces();
        Ok(sim)
    }

    /// Creates a `GpuSimulation` sharing an existing `wgpu::Device` and `wgpu::Queue`,
    /// initialized directly from a `ParticleSnapshot` without seed generation or initial force recomputation.
    pub fn from_snapshot_with_device(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        config: &SimulationConfig,
        snapshot: &ParticleSnapshot,
    ) -> anyhow::Result<Self> {
        let mut pipelines = ComputePipelines::new(&device)?;
        let effective_config = config.clone();
        let (particles, aux, next_orig_id) = pack_snapshot_particles(&effective_config, snapshot);
        let particle_count = particles.len() as u32;
        let (_, grid_cells) = effective_config.effective_grid();
        let total_cells = grid_cells[0]
            .saturating_mul(grid_cells[1])
            .saturating_mul(grid_cells[2]);

        let species_data = effective_config.to_gpu_species();
        let pair_data = effective_config.try_to_gpu_pair_table()?;
        let sw_triplet_data = effective_config.try_to_gpu_sw_triplets()?;
        let rxn_data = effective_config.to_gpu_reactions();

        let buffers = GpuBuffers::allocate(
            &device,
            &queue,
            &mut pipelines,
            GpuBufferAllocDesc {
                particle_count: particles.len(),
                species_count: species_data.len(),
                reaction_count: rxn_data.len(),
                total_cells,
                sw_enabled: effective_config.has_stillinger_weber(),
            },
        )?;

        let has_convert_to = effective_config
            .particles
            .iter()
            .any(|p| p.def.convert_to.is_some());

        let sim = Self {
            id: NEXT_SIM_ID.fetch_add(1, Ordering::Relaxed),
            buffer_generation: 1,
            sim_epoch: 1,
            device,
            queue,
            adapter_name: "shared-wgpu-device".to_string(),
            base_config: config.clone(),
            effective_config,
            overrides: RuntimeOverrides::default(),
            brush: BrushState::default(),
            pipelines,
            ring_staging: vec![0u8; BATCH_UNIFORM_SLOTS * (buffers.uniform_stride as usize)],
            buffers,
            snapshot_ring: SnapshotReadbackRing::new(),
            sync_staging: SyncSnapshotStaging::new(),
            inspect_ring: InspectReadbackRing::new(),
            particle_count,
            next_orig_id,
            has_convert_to,
            step_count: snapshot.step,
            sim_time: snapshot.sim_time,
            rng_seed: (snapshot.step as u32) ^ ((snapshot.step >> 32) as u32) ^ 0x9e3779b9,
            grid_dirty: true,
            local_count_fresh: false,
        };

        sim.upload_initial_buffers(
            &particles,
            &aux,
            &species_data,
            &pair_data,
            &sw_triplet_data,
            &rxn_data,
        );
        sim.refresh_snapshot_stats();
        Ok(sim)
    }

    fn create_headless_device() -> anyhow::Result<(Arc<wgpu::Device>, Arc<wgpu::Queue>, String)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = request_headless_adapter(&instance).context(
            "No suitable GPU or software fallback adapter found for hive-gpu (try `--backend cpu` for headless CPU execution)",
        )?;

        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            eprintln!(
                "Warning: no hardware GPU adapter found; falling back to software renderer `{}` (use `--backend cpu` for faster headless CPU execution).",
                info.name
            );
        }
        let adapter_name = info.name;
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("hive_gpu_headless_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: Default::default(),
            memory_hints: Default::default(),
            trace: Default::default(),
        }))
        .context("Failed to create headless wgpu device")?;

        Ok((Arc::new(device), Arc::new(queue), adapter_name))
    }

    /// Creates a standalone headless `GpuSimulation` selecting the best high-performance GPU adapter,
    /// falling back to a software adapter when no hardware GPU is available.
    pub fn new_headless(config: &SimulationConfig, seed: u64) -> anyhow::Result<Self> {
        Self::new_headless_with_capacity(config, seed, 0)
    }

    /// Creates a standalone headless `GpuSimulation` with particle buffers pre-sized
    /// to at least `min_particle_cap` particles.
    pub fn new_headless_with_capacity(
        config: &SimulationConfig,
        seed: u64,
        min_particle_cap: usize,
    ) -> anyhow::Result<Self> {
        let (device, queue, adapter_name) = Self::create_headless_device()?;
        let mut sim =
            Self::new_with_device_and_capacity(device, queue, config, seed, min_particle_cap)?;
        sim.adapter_name = adapter_name;
        Ok(sim)
    }

    /// Creates a standalone headless `GpuSimulation` populated directly from a `ParticleSnapshot`.
    pub fn new_headless_from_snapshot(
        config: &SimulationConfig,
        snapshot: &ParticleSnapshot,
    ) -> anyhow::Result<Self> {
        let (device, queue, adapter_name) = Self::create_headless_device()?;
        let mut sim = Self::from_snapshot_with_device(device, queue, config, snapshot)?;
        sim.adapter_name = adapter_name;
        Ok(sim)
    }

    /// Validates all GPU limits and prepares any buffer reallocation, prefix-sum update, or
    /// Stillinger-Weber buffer transition without mutating `self` or writing GPU uniform buffers.
    fn prepare_buffer_transition(
        &self,
        particle_count: usize,
        species_count: usize,
        reaction_count: usize,
        total_cells: u32,
        sw_enabled: bool,
    ) -> anyhow::Result<PreparedBufferTransition> {
        let validator = GpuLimitsValidator::from_device(&self.device);
        let sw_cap_oversized = sw_enabled
            && validator
                .validate_sw_buffers(self.buffers.particle_cap, self.buffers.species_cap)
                .is_err();
        let need_realloc = particle_count > self.buffers.particle_cap
            || species_count > self.buffers.species_cap
            || reaction_count > self.buffers.reaction_cap
            || sw_cap_oversized;

        if need_realloc {
            let buffers = GpuBuffers::allocate_uncommitted(
                &self.device,
                &self.pipelines,
                GpuBufferAllocDesc {
                    particle_count,
                    species_count,
                    reaction_count,
                    total_cells,
                    sw_enabled,
                },
            )?;
            Ok(PreparedBufferTransition::Replace(Box::new(buffers)))
        } else {
            let prefix_sum = self.buffers.prepare_prefix_sum_dispatch(
                &self.device,
                &self.pipelines,
                total_cells,
            )?;
            let sw =
                self.buffers
                    .prepare_sw_transition(&self.device, &self.pipelines, sw_enabled)?;
            Ok(PreparedBufferTransition::Reuse { prefix_sum, sw })
        }
    }

    /// Commits a previously validated [`PreparedBufferTransition`] infallibly, updating
    /// GPU scan uniforms and `PrefixSumPipeline::cached_count` only after all checks passed.
    /// Returns `true` if buffers or `total_cells` changed.
    fn commit_buffer_transition(&mut self, transition: PreparedBufferTransition) -> bool {
        match transition {
            PreparedBufferTransition::Replace(new_buffers) => {
                self.pipelines
                    .prefix_sum
                    .commit_dispatch(&self.queue, &new_buffers.prefix_sum_dispatch);
                self.buffers = *new_buffers;
                true
            }
            PreparedBufferTransition::Reuse { prefix_sum, sw } => {
                let grid_changed = if let Some((dispatch, total_cells)) = prefix_sum {
                    self.pipelines
                        .prefix_sum
                        .commit_dispatch(&self.queue, &dispatch);
                    self.buffers.prefix_sum_dispatch = dispatch;
                    self.buffers.total_cells = total_cells;
                    true
                } else {
                    false
                };
                self.buffers.apply_sw_transition(sw);
                grid_changed
            }
        }
    }

    /// Uploads a CPU `ParticleSnapshot` (positions, velocities, forces, types, and metadata)
    /// directly into GPU buffers without stepping the GPU engine.
    pub fn upload_snapshot(&mut self, snapshot: &ParticleSnapshot) -> anyhow::Result<()> {
        let (particles, aux, next_orig_id) =
            pack_snapshot_particles(&self.effective_config, snapshot);
        let species_data = self.effective_config.to_gpu_species();
        let pair_data = self.effective_config.try_to_gpu_pair_table()?;
        let sw_triplet_data = self.effective_config.try_to_gpu_sw_triplets()?;
        let rxn_data = self.effective_config.to_gpu_reactions();
        let (_, grid_cells) = self.effective_config.effective_grid();
        let total_cells = grid_cells[0]
            .saturating_mul(grid_cells[1])
            .saturating_mul(grid_cells[2]);

        let sw_enabled = self.effective_config.has_stillinger_weber();
        let transition = self.prepare_buffer_transition(
            particles.len(),
            species_data.len(),
            rxn_data.len(),
            total_cells,
            sw_enabled,
        )?;
        self.commit_buffer_transition(transition);

        // Always bump buffer generation, simulation epoch, and drop staging rings on snapshot
        // upload so any in-flight async readbacks or background analytics jobs from the previous
        // state are discarded.
        self.invalidate_readback_rings();
        self.sim_epoch = self.sim_epoch.wrapping_add(1);

        self.particle_count = particles.len() as u32;
        self.next_orig_id = next_orig_id;
        self.step_count = snapshot.step;
        self.sim_time = snapshot.sim_time;
        self.grid_dirty = true;
        self.local_count_fresh = false;

        self.upload_initial_buffers(
            &particles,
            &aux,
            &species_data,
            &pair_data,
            &sw_triplet_data,
            &rxn_data,
        );
        self.refresh_snapshot_stats();
        Ok(())
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn buffer_generation(&self) -> u64 {
        self.buffer_generation
    }

    /// Monotonic simulation trajectory epoch. Increments only on full simulation reset/reload
    /// or snapshot upload, not when GPU buffers reallocate to accommodate spawned particles.
    pub fn sim_epoch(&self) -> u64 {
        self.sim_epoch
    }

    pub fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }

    pub fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    pub fn config(&self) -> &SimulationConfig {
        &self.effective_config
    }

    pub fn base_config(&self) -> &SimulationConfig {
        &self.base_config
    }

    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    pub fn sim_time(&self) -> f64 {
        self.sim_time
    }

    pub fn particle_count(&self) -> u32 {
        self.particle_count
    }

    pub(crate) fn next_orig_id(&self) -> u32 {
        self.next_orig_id
    }

    /// Returns whether the lazily allocated Stillinger-Weber 3-body neighbor buffers are currently allocated.
    pub fn has_sw_buffers(&self) -> bool {
        self.buffers.sw.is_some()
    }

    /// Returns the currently allocated GPU particle buffer capacity.
    pub fn particle_cap(&self) -> usize {
        self.buffers.particle_cap
    }

    /// Returns the currently active spatial-hash grid cell count.
    pub fn total_cells(&self) -> u32 {
        self.buffers.total_cells
    }

    /// Returns the currently active runtime overrides.
    pub fn overrides(&self) -> &RuntimeOverrides {
        &self.overrides
    }

    /// Returns the last element count committed to the GPU prefix-sum uniform buffers.
    pub fn prefix_sum_cached_count(&self) -> u32 {
        self.pipelines.prefix_sum.cached_count()
    }

    fn upload_initial_buffers(
        &self,
        particles: &[ParticleGpu],
        aux: &[AuxParticleGpu],
        species: &[SpeciesGpu],
        pair_table: &[PairInteractionGpu],
        sw_triplets: &[SwTripletGpu],
        reactions: &[ReactionRuleGpu],
    ) {
        if !particles.is_empty() {
            self.queue.write_buffer(
                &self.buffers.particles_a,
                0,
                bytemuck::cast_slice(particles),
            );
            self.queue
                .write_buffer(&self.buffers.aux_a, 0, bytemuck::cast_slice(aux));
        }
        if !species.is_empty() {
            self.queue
                .write_buffer(&self.buffers.species, 0, bytemuck::cast_slice(species));
        }
        if !pair_table.is_empty() {
            self.queue.write_buffer(
                &self.buffers.pair_table,
                0,
                bytemuck::cast_slice(pair_table),
            );
        }
        if let Some(sw) = self.buffers.sw.as_ref() {
            if !sw_triplets.is_empty() {
                self.queue
                    .write_buffer(&sw.sw_triplets, 0, bytemuck::cast_slice(sw_triplets));
            }
        }
        if !reactions.is_empty() {
            self.queue
                .write_buffer(&self.buffers.reactions, 0, bytemuck::cast_slice(reactions));
        }
        self.queue.write_buffer(
            &self.buffers.thermo_state,
            0,
            bytemuck::bytes_of(&ThermoStateGpu::default()),
        );
        self.queue.write_buffer(
            &self.buffers.stats_out,
            0,
            bytemuck::bytes_of(&GpuStatsOut::default()),
        );
        let u0 = self.build_step_uniforms(self.step_count);
        self.queue
            .write_buffer(&self.buffers.uniform_static, 0, bytemuck::bytes_of(&u0));
        self.queue
            .write_buffer(&self.buffers.uniform_ring, 0, bytemuck::bytes_of(&u0));
        self.clear_overlay_buffers();
    }

    fn clear_cluster_upload_tail(&self, start_idx: usize) {
        const CLEAR_CHUNK: [i32; 4096] = [-1; 4096];
        let mut cursor = start_idx.min(self.buffers.cluster_upload_cap);
        while cursor < self.buffers.cluster_upload_cap {
            let count = (self.buffers.cluster_upload_cap - cursor).min(CLEAR_CHUNK.len());
            self.queue.write_buffer(
                &self.buffers.cluster_upload,
                (cursor * 4) as u64,
                bytemuck::cast_slice(&CLEAR_CHUNK[..count]),
            );
            cursor += count;
        }
    }

    fn clear_order_params_tail(&self, start_idx: usize) {
        let start = start_idx.min(self.buffers.order_params_cap);
        if start >= self.buffers.order_params_cap {
            return;
        }
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.buffers.order_params, (start * 4) as u64, None);
        self.queue.submit(Some(encoder.finish()));
    }

    fn clear_overlay_buffers(&self) {
        self.clear_cluster_upload_tail(0);
        self.clear_order_params_tail(0);
    }

    fn build_step_uniforms(&self, step_idx: u64) -> SimUniformsGpu {
        let mut u = self
            .effective_config
            .to_gpu_uniforms(step_idx, self.rng_seed);
        u.counts[0] = self.particle_count;
        let (target_v2, target_strength) = self
            .effective_config
            .resolve_thermostat_targets(step_idx, &self.overrides);
        u.thermo_params[0] = target_v2;
        u.thermo_params[1] = target_strength;
        u.flags[0] = self.brush.mode.as_u32();
        u.brush_pos = [
            self.brush.position[0],
            self.brush.position[1],
            self.brush.position[2],
            self.brush.radius,
        ];
        u.brush_dir = [
            self.brush.direction[0],
            self.brush.direction[1],
            self.brush.direction[2],
            self.brush.strength,
        ];
        u
    }

    fn encode_spatial_hash(&self, encoder: &mut wgpu::CommandEncoder, dyn_offset: u32) {
        let cell_wg = self.buffers.total_cells.div_ceil(64).max(1);
        let part_wg = self.particle_count.div_ceil(64).max(1);
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spatial_hash_count"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.zero_cells);
            cpass.set_bind_group(0, &self.buffers.bg_spatial_hash, &[dyn_offset]);
            cpass.dispatch_workgroups(cell_wg, 1, 1);

            if self.particle_count > 0 {
                cpass.set_pipeline(&self.pipelines.count_cells);
                cpass.dispatch_workgroups(part_wg, 1, 1);
            }
        }

        // The dispatch was validated when the buffers were sized; a failure here means the grid
        // was left unscanned for this pass, which the log records.
        if let Err(err) = self
            .pipelines
            .prefix_sum
            .encode(encoder, &self.buffers.prefix_sum_dispatch)
        {
            log::error!("GPU prefix sum skipped: {err}");
        }

        if self.particle_count > 0 {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spatial_hash_scatter"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.scatter_particles);
            cpass.set_bind_group(0, &self.buffers.bg_spatial_hash, &[dyn_offset]);
            cpass.dispatch_workgroups(part_wg, 1, 1);
        }
    }

    fn encode_sw_three_body(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dyn_offset: u32,
        part_wg: u32,
    ) {
        let Some(sw) = self.buffers.sw.as_ref() else {
            return;
        };
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sw_build_neighbors"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.sw_build_neighbors);
            cpass.set_bind_group(0, &sw.bg_sw_build, &[dyn_offset]);
            cpass.dispatch_workgroups(part_wg, 1, 1);
        }
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sw_eval_three_body"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.sw_eval_three_body);
            cpass.set_bind_group(0, &sw.bg_sw_eval, &[dyn_offset]);
            cpass.dispatch_workgroups(part_wg, 1, 1);
        }
    }

    fn encode_sw_three_body_indirect(&self, encoder: &mut wgpu::CommandEncoder, dyn_offset: u32) {
        let Some(sw) = self.buffers.sw.as_ref() else {
            return;
        };
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("refresh_sw_build_neighbors"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.sw_build_neighbors);
            cpass.set_bind_group(0, &sw.bg_sw_build, &[dyn_offset]);
            cpass.dispatch_workgroups_indirect(&self.buffers.reaction_claims, 0);
        }
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("refresh_sw_eval_three_body"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.sw_eval_three_body);
            cpass.set_bind_group(0, &sw.bg_sw_eval, &[dyn_offset]);
            cpass.dispatch_workgroups_indirect(&self.buffers.reaction_claims, 0);
        }
    }

    fn encode_reduce_stats(&self, encoder: &mut wgpu::CommandEncoder, dyn_offset: u32) {
        let wg_256 = self.particle_count.div_ceil(256).max(1);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("reduce_stats"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.pipelines.reduce_particles);
        cpass.set_bind_group(0, &self.buffers.bg_reduce, &[dyn_offset]);
        cpass.dispatch_workgroups(wg_256, 1, 1);

        cpass.set_pipeline(&self.pipelines.reduce_partials);
        cpass.dispatch_workgroups(1, 1, 1);
    }

    fn refresh_snapshot_stats(&self) {
        if self.particle_count == 0 {
            return;
        }
        // Snapshots carry velocity and potential energy, but no pair virials. Discard
        // any virials left over from the previous state before reducing the upload.
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.buffers.virial, 0, None);
        self.encode_reduce_stats(&mut encoder, 0);
        self.queue.submit(Some(encoder.finish()));
    }

    fn initialize_forces(&mut self) {
        if self.particle_count == 0 {
            self.queue.write_buffer(
                &self.buffers.stats_out,
                0,
                bytemuck::bytes_of(&GpuStatsOut::default()),
            );
            self.grid_dirty = false;
            return;
        }
        let u0 = self.build_step_uniforms(self.step_count);
        self.queue
            .write_buffer(&self.buffers.uniform_ring, 0, bytemuck::bytes_of(&u0));
        self.queue
            .write_buffer(&self.buffers.uniform_static, 0, bytemuck::bytes_of(&u0));

        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.encode_spatial_hash(&mut encoder, 0);

        let part_wg = self.particle_count.div_ceil(64).max(1);
        let need_local = self.effective_config.requires_local_count();
        if need_local {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("init_local_count"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.local_count);
            cpass.set_bind_group(0, &self.buffers.bg_local_count, &[0]);
            cpass.dispatch_workgroups(part_wg, 1, 1);
        }

        let sw_enabled = self.effective_config.has_stillinger_weber();
        if sw_enabled {
            self.encode_sw_three_body(&mut encoder, 0, part_wg);
        }

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("init_forces"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.compute_forces_only);
            cpass.set_bind_group(0, &self.buffers.bg_forces, &[0]);
            cpass.dispatch_workgroups(part_wg, 1, 1);
        }

        let p_bytes = (self.particle_count as u64) * (std::mem::size_of::<ParticleGpu>() as u64);
        let a_bytes = (self.particle_count as u64) * (std::mem::size_of::<AuxParticleGpu>() as u64);
        let _ = p_bytes;
        encoder.copy_buffer_to_buffer(&self.buffers.aux_b, 0, &self.buffers.aux_a, 0, a_bytes);
        self.encode_reduce_stats(&mut encoder, 0);

        self.queue.submit(Some(encoder.finish()));
        self.grid_dirty = false;
        self.local_count_fresh = need_local;
    }

    /// Advances the simulation by `passes` physics timesteps on the GPU.
    pub fn step(&mut self, passes: u32) {
        if passes == 0 {
            return;
        }
        let dt = self.effective_config.simulation.dt as f64;
        if self.particle_count == 0 {
            self.step_count = self.step_count.saturating_add(passes as u64);
            self.sim_time += dt * (passes as f64);
            return;
        }

        let part_wg = self.particle_count.div_ceil(64).max(1);
        let p_bytes = (self.particle_count as u64) * (std::mem::size_of::<ParticleGpu>() as u64);
        let a_bytes = (self.particle_count as u64) * (std::mem::size_of::<AuxParticleGpu>() as u64);

        let need_local = self.effective_config.requires_local_count();
        let sw_enabled = self.effective_config.has_stillinger_weber();
        let integrator = self.effective_config.simulation.integrator;
        let thermostat = self.effective_config.simulation.thermostat;
        let need_thermostat = integrator == IntegratorMode::VelocityVerlet
            && matches!(
                thermostat,
                ThermostatMode::Berendsen | ThermostatMode::NoseHoover | ThermostatMode::Langevin
            );
        // Only Berendsen / Nose-Hoover read the reduced kinetic energy every substep; otherwise
        // the stats reduction runs once, on the final substep, where readbacks see it.
        let need_thermostat_stats = integrator == IntegratorMode::VelocityVerlet
            && matches!(
                thermostat,
                ThermostatMode::Berendsen | ThermostatMode::NoseHoover
            );
        let has_rxns = !self.effective_config.reactions.is_empty();
        let can_mutate_species = has_rxns || self.has_convert_to;

        let stride = self.buffers.uniform_stride as usize;
        let sim_u_sz = std::mem::size_of::<SimUniformsGpu>();
        let required_len = BATCH_UNIFORM_SLOTS * stride;
        if self.ring_staging.len() != required_len {
            self.ring_staging.resize(required_len, 0);
        }

        let mut remaining = passes;
        while remaining > 0 {
            let chunk = remaining.min(BATCH_UNIFORM_SLOTS as u32);
            for i in 0..chunk {
                let u = self.build_step_uniforms(self.step_count + i as u64);
                let off = (i as usize) * stride;
                self.ring_staging[off..off + sim_u_sz].copy_from_slice(bytemuck::bytes_of(&u));
            }
            self.queue.write_buffer(
                &self.buffers.uniform_ring,
                0,
                &self.ring_staging[..(chunk as usize) * stride],
            );

            let mut encoder = self.device.create_command_encoder(&Default::default());
            for i in 0..chunk {
                let dyn_off = i * (stride as u32);
                let cur_step = self.step_count + i as u64;
                let final_substep = is_final_substep(remaining, chunk, i);
                let reaction_step = can_mutate_species
                    && self
                        .effective_config
                        .should_run_reactions_at_step(cur_step.saturating_add(1));
                let stats_schedule = substep_stats_schedule(
                    need_thermostat,
                    need_thermostat_stats,
                    final_substep && !reaction_step,
                );

                // 1. Half-step / drift / BAOAB / Minimize
                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("verlet_half"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&self.pipelines.verlet_half);
                    cpass.set_bind_group(0, &self.buffers.bg_verlet, &[dyn_off]);
                    cpass.dispatch_workgroups(part_wg, 1, 1);
                }

                // 2. Spatial hash + multi-level Blelloch prefix sum + scatter
                self.encode_spatial_hash(&mut encoder, dyn_off);

                // 3. Optional local coordination count (Tersoff)
                if need_local {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("local_count"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&self.pipelines.local_count);
                    cpass.set_bind_group(0, &self.buffers.bg_local_count, &[dyn_off]);
                    cpass.dispatch_workgroups(part_wg, 1, 1);
                }

                // 3b. Optional precomputed 3-body Stillinger-Weber passes
                if sw_enabled {
                    self.encode_sw_three_body(&mut encoder, dyn_off, part_wg);
                }

                // 4. Pairwise + external forces + SoftWall + brush + 2nd half-kick
                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("forces_and_step"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&self.pipelines.compute_forces_and_step);
                    cpass.set_bind_group(0, &self.buffers.bg_forces, &[dyn_off]);
                    cpass.dispatch_workgroups(part_wg, 1, 1);
                }
                encoder.copy_buffer_to_buffer(
                    &self.buffers.aux_b,
                    0,
                    &self.buffers.aux_a,
                    0,
                    a_bytes,
                );

                // 5. GPU tree reduction for [sum_v2, sum_ke, sum_pe, sum_virial]
                if stats_schedule.reduce_before_thermostat {
                    self.encode_reduce_stats(&mut encoder, dyn_off);
                }

                // 6. Optional thermostat scaling + post-thermostat stats reduction
                if need_thermostat {
                    {
                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("thermostat"),
                            timestamp_writes: None,
                        });
                        cpass.set_bind_group(0, &self.buffers.bg_reduce, &[dyn_off]);
                        if stats_schedule.compute_thermostat_scale {
                            cpass.set_pipeline(&self.pipelines.thermostat_compute_scale);
                            cpass.dispatch_workgroups(1, 1, 1);
                        }
                        cpass.set_pipeline(&self.pipelines.thermostat_apply);
                        cpass.dispatch_workgroups(part_wg, 1, 1);
                    }
                    if stats_schedule.reduce_after_thermostat {
                        self.encode_reduce_stats(&mut encoder, dyn_off);
                    }
                }

                // 7. Chemical reactions every `conversion_rate` steps
                if reaction_step {
                    encoder.copy_buffer_to_buffer(
                        &self.buffers.particles_a,
                        0,
                        &self.buffers.particles_b,
                        0,
                        p_bytes,
                    );
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("reactions"),
                        timestamp_writes: None,
                    });
                    cpass.set_bind_group(0, &self.buffers.bg_reactions, &[dyn_off]);
                    cpass.set_pipeline(&self.pipelines.zero_claims);
                    cpass.dispatch_workgroups(part_wg, 1, 1);
                    if has_rxns {
                        cpass.set_pipeline(&self.pipelines.apply_pair_reactions);
                        cpass.dispatch_workgroups(part_wg, 1, 1);
                    }
                    if self.has_convert_to {
                        cpass.set_pipeline(&self.pipelines.apply_convert_to);
                        cpass.dispatch_workgroups(part_wg, 1, 1);
                    }
                    drop(cpass);
                    // The grid order still matches the unchanged positions. Refresh the
                    // sorted force input with the new species and inverse masses.
                    encoder.copy_buffer_to_buffer(
                        &self.buffers.particles_a,
                        0,
                        &self.buffers.particles_b,
                        0,
                        p_bytes,
                    );
                    if sw_enabled {
                        self.encode_sw_three_body_indirect(&mut encoder, dyn_off);
                    }
                    {
                        let mut refresh =
                            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                label: Some("refresh_product_forces"),
                                timestamp_writes: None,
                            });
                        refresh.set_pipeline(&self.pipelines.compute_forces_only);
                        refresh.set_bind_group(0, &self.buffers.bg_forces, &[dyn_off]);
                        refresh.dispatch_workgroups_indirect(&self.buffers.reaction_claims, 0);
                    }
                    if final_substep {
                        self.encode_reduce_stats(&mut encoder, dyn_off);
                    }
                }
            }

            let last_off = ((chunk - 1) as u64) * (stride as u64);
            encoder.copy_buffer_to_buffer(
                &self.buffers.uniform_ring,
                last_off,
                &self.buffers.uniform_static,
                0,
                sim_u_sz as u64,
            );

            self.queue.submit(Some(encoder.finish()));
            self.step_count = self.step_count.saturating_add(chunk as u64);
            self.sim_time += dt * (chunk as f64);
            remaining -= chunk;
        }

        self.grid_dirty = false;
        self.local_count_fresh = need_local;
    }

    pub fn update_overrides(
        &mut self,
        overrides: &RuntimeOverrides,
    ) -> Result<(), OverrideUpdateError> {
        if self.overrides == *overrides {
            return Ok(());
        }
        let effective = ValidatedConfig::try_new(self.base_config.apply_overrides(overrides))
            .map_err(|err| {
                log::warn!(
                    "Rejected invalid RuntimeOverrides in GpuSimulation::update_overrides: {err}"
                );
                OverrideUpdateError::InvalidConfig(err)
            })?
            .into_inner();
        let pair_table = effective
            .try_to_gpu_pair_table()
            .map_err(|err| OverrideUpdateError::InteractionTable(format!("{err:#}")))?;
        let sw_triplets = effective
            .try_to_gpu_sw_triplets()
            .map_err(|err| OverrideUpdateError::InteractionTable(format!("{err:#}")))?;
        let refresh_forces = self.effective_config.force_parameters_differ(&effective);
        let (_, cells) = effective.effective_grid();
        let total_cells = cells[0].saturating_mul(cells[1]).saturating_mul(cells[2]);

        // Validate and prepare both prefix-sum and Stillinger-Weber buffer transitions before
        // mutating `self.overrides`, `self.buffers.total_cells`, `self.grid_dirty`, or GPU uniforms.
        let prefix_sum = match self.buffers.prepare_prefix_sum_dispatch(
            &self.device,
            &self.pipelines,
            total_cells,
        ) {
            Ok(ps) => ps,
            Err(err) => {
                log::warn!("Rejected RuntimeOverrides exceeding GPU limits: {err:#}");
                return Err(OverrideUpdateError::GpuLimitExceeded(format!("{err:#}")));
            }
        };
        let sw_transition = match self.buffers.prepare_sw_transition(
            &self.device,
            &self.pipelines,
            effective.has_stillinger_weber(),
        ) {
            Ok(sw) => sw,
            Err(err) => {
                log::warn!("Rejected RuntimeOverrides exceeding GPU SW limits: {err:#}");
                return Err(OverrideUpdateError::GpuLimitExceeded(format!("{err:#}")));
            }
        };

        // Uploaded frames can carry their own mass and radius. Preserve each cached
        // field until an override actually changes that field for this species.
        let mut species = effective.to_gpu_species();
        for ((packed, old), new) in species
            .iter_mut()
            .zip(&self.effective_config.particles)
            .zip(&effective.particles)
        {
            packed.convert_meta[2] = i32::from(old.def.radius != new.def.radius);
            packed.convert_meta[3] = i32::from(old.def.mass != new.def.mass);
        }
        let reactions = effective.to_gpu_reactions();

        // All fallible checks and allocations succeeded; commit atomically.
        if self.commit_buffer_transition(PreparedBufferTransition::Reuse {
            prefix_sum,
            sw: sw_transition,
        }) {
            self.grid_dirty = true;
        }
        self.overrides = overrides.clone();
        self.effective_config = effective;

        if !species.is_empty() {
            self.queue
                .write_buffer(&self.buffers.species, 0, bytemuck::cast_slice(&species));
        }
        if !pair_table.is_empty() {
            self.queue.write_buffer(
                &self.buffers.pair_table,
                0,
                bytemuck::cast_slice(&pair_table),
            );
        }
        if let Some(sw) = self.buffers.sw.as_ref() {
            if !sw_triplets.is_empty() {
                self.queue
                    .write_buffer(&sw.sw_triplets, 0, bytemuck::cast_slice(&sw_triplets));
            }
        }
        if !reactions.is_empty() {
            self.queue
                .write_buffer(&self.buffers.reactions, 0, bytemuck::cast_slice(&reactions));
        }
        if refresh_forces {
            self.initialize_forces();
        } else {
            let u = self.build_step_uniforms(self.step_count);
            self.queue
                .write_buffer(&self.buffers.uniform_static, 0, bytemuck::bytes_of(&u));
        }
        Ok(())
    }

    pub fn set_brush(&mut self, brush: BrushState) {
        self.brush = brush;
        let u = self.build_step_uniforms(self.step_count);
        self.queue
            .write_buffer(&self.buffers.uniform_static, 0, bytemuck::bytes_of(&u));
    }

    pub fn reload_config(&mut self, config: &SimulationConfig, seed: u64) -> anyhow::Result<()> {
        let (overrides, effective_config) = Self::resolve_reload_overrides(
            config,
            &self.overrides,
            "GpuSimulation::reload_config",
        )?;
        self.reload_effective(config, effective_config, overrides, seed, false)
    }

    fn resolve_reload_overrides(
        config: &SimulationConfig,
        overrides: &RuntimeOverrides,
        context: &'static str,
    ) -> anyhow::Result<(RuntimeOverrides, SimulationConfig)> {
        match ValidatedConfig::try_new(config.apply_overrides(overrides)) {
            Ok(eff) => Ok((overrides.clone(), eff.into_inner())),
            Err(err) if *overrides != RuntimeOverrides::default() => {
                log::warn!("Clearing incompatible RuntimeOverrides in {context}: {err}");
                Ok((
                    RuntimeOverrides::default(),
                    ValidatedConfig::try_new(config.clone())?.into_inner(),
                ))
            }
            Err(err) => Err(err.into()),
        }
    }

    /// Atomically replaces the base configuration, runtime overrides, and RNG seed in place,
    /// reusing the existing GPU device, compute pipelines, and (when capacities suffice) buffers.
    pub fn reload_config_with_overrides(
        &mut self,
        base_config: &SimulationConfig,
        overrides: &RuntimeOverrides,
        seed: u64,
    ) -> anyhow::Result<()> {
        let effective_config =
            ValidatedConfig::try_new(base_config.apply_overrides(overrides))?.into_inner();
        self.reload_effective(base_config, effective_config, overrides.clone(), seed, true)
    }

    fn reload_effective(
        &mut self,
        base_config: &SimulationConfig,
        effective_config: SimulationConfig,
        overrides: RuntimeOverrides,
        seed: u64,
        reset_brush: bool,
    ) -> anyhow::Result<()> {
        let init = try_init_particles(&effective_config, seed)?;
        let species_data = effective_config.to_gpu_species();
        let pair_data = effective_config.try_to_gpu_pair_table()?;
        let sw_triplet_data = effective_config.try_to_gpu_sw_triplets()?;
        let rxn_data = effective_config.to_gpu_reactions();
        let (_, grid_cells) = effective_config.effective_grid();
        let total_cells = grid_cells[0]
            .saturating_mul(grid_cells[1])
            .saturating_mul(grid_cells[2]);

        let sw_enabled = effective_config.has_stillinger_weber();
        let transition = self.prepare_buffer_transition(
            init.particles.len(),
            species_data.len(),
            rxn_data.len(),
            total_cells,
            sw_enabled,
        )?;
        self.commit_buffer_transition(transition);

        // Always bump generation and drop staging rings on reset/reload so any in-flight
        // async readbacks or background analytics jobs from the previous state are discarded.
        self.invalidate_readback_rings();
        self.sim_epoch = self.sim_epoch.wrapping_add(1);

        self.base_config = base_config.clone();
        self.effective_config = effective_config;
        self.overrides = overrides;
        if reset_brush {
            self.brush = BrushState::default();
        }
        self.particle_count = init.particles.len() as u32;
        self.next_orig_id = self.particle_count;
        self.has_convert_to = self
            .effective_config
            .particles
            .iter()
            .any(|p| p.def.convert_to.is_some());
        self.step_count = 0;
        self.sim_time = 0.0;
        self.rng_seed = hive_core::potentials::derive_rng_seed(seed);
        self.grid_dirty = true;
        self.local_count_fresh = false;

        self.upload_initial_buffers(
            &init.particles,
            &init.aux,
            &species_data,
            &pair_data,
            &sw_triplet_data,
            &rxn_data,
        );
        self.initialize_forces();
        Ok(())
    }

    /// Atomically reloads `config` (with `overrides`) and uploads `snapshot` as the initial state.
    /// On failure, the previous simulation state, overrides, buffers, and GPU uniforms remain unchanged.
    pub fn reload_config_with_snapshot(
        &mut self,
        config: &SimulationConfig,
        overrides: &RuntimeOverrides,
        snapshot: &ParticleSnapshot,
    ) -> anyhow::Result<()> {
        let (next_overrides, effective_config) = Self::resolve_reload_overrides(
            config,
            overrides,
            "GpuSimulation::reload_config_with_snapshot",
        )?;
        let (particles, aux, next_orig_id) = pack_snapshot_particles(&effective_config, snapshot);
        let species_data = effective_config.to_gpu_species();
        let pair_data = effective_config.try_to_gpu_pair_table()?;
        let sw_triplet_data = effective_config.try_to_gpu_sw_triplets()?;
        let rxn_data = effective_config.to_gpu_reactions();
        let (_, grid_cells) = effective_config.effective_grid();
        let total_cells = grid_cells[0]
            .saturating_mul(grid_cells[1])
            .saturating_mul(grid_cells[2]);

        let sw_enabled = effective_config.has_stillinger_weber();
        let transition = self.prepare_buffer_transition(
            particles.len(),
            species_data.len(),
            rxn_data.len(),
            total_cells,
            sw_enabled,
        )?;
        self.commit_buffer_transition(transition);

        // Always bump generation and drop staging rings on reload so any in-flight
        // async readbacks or background analytics jobs from the previous state are discarded.
        self.invalidate_readback_rings();
        self.sim_epoch = self.sim_epoch.wrapping_add(1);

        self.base_config = config.clone();
        self.effective_config = effective_config;
        self.overrides = next_overrides;
        self.particle_count = particles.len() as u32;
        self.next_orig_id = next_orig_id;
        self.has_convert_to = self
            .effective_config
            .particles
            .iter()
            .any(|p| p.def.convert_to.is_some());
        self.step_count = snapshot.step;
        self.sim_time = snapshot.sim_time;
        self.rng_seed = (snapshot.step as u32) ^ ((snapshot.step >> 32) as u32) ^ 0x9e3779b9;
        self.grid_dirty = true;
        self.local_count_fresh = false;

        self.upload_initial_buffers(
            &particles,
            &aux,
            &species_data,
            &pair_data,
            &sw_triplet_data,
            &rxn_data,
        );
        self.refresh_snapshot_stats();
        Ok(())
    }

    /// Spawns an additional particle at `pos` with velocity `vel`, returning its assigned `orig_id`.
    pub fn spawn_particle(&mut self, species_idx: usize, pos: [f32; 3], vel: [f32; 3]) -> u32 {
        let sp_count = self.effective_config.species_count();
        if sp_count == 0 {
            return 0;
        }
        let sid = species_idx.min(sp_count - 1);
        let is_3d = self.effective_config.simulation.three_dimensions;
        let mut p_pos = pos;
        let mut p_vel = vel;
        if !is_3d {
            p_pos[2] = 0.0;
            p_vel[2] = 0.0;
        }
        if self.effective_config.simulation.boundary == hive_core::BoundaryMode::Periodic {
            p_pos = self.effective_config.wrap_position(p_pos);
        } else {
            let box_arr = self.effective_config.simulation.size.as_array(is_3d);
            p_pos[0] = p_pos[0].clamp(1e-4, box_arr[0] - 1e-4);
            p_pos[1] = p_pos[1].clamp(1e-4, box_arr[1] - 1e-4);
            if is_3d {
                p_pos[2] = p_pos[2].clamp(1e-4, box_arr[2] - 1e-4);
            }
        }

        let orig_id = self.next_orig_id;
        self.next_orig_id = self.next_orig_id.saturating_add(1);
        let old_count = self.particle_count as usize;
        let new_count = old_count + 1;
        let sw_enabled = self.effective_config.has_stillinger_weber();
        let max_cap = GpuLimitsValidator::from_device(&self.device)
            .max_particle_cap(sw_enabled)
            .min(MAX_PARTICLE_COUNT as usize);
        if new_count > max_cap {
            log::warn!(
                "Cannot spawn particle: count {new_count} exceeds device maximum ({max_cap}) for {} simulation",
                if sw_enabled { "Stillinger-Weber" } else { "pairwise" }
            );
            self.next_orig_id = orig_id;
            return 0;
        }

        if new_count > self.buffers.particle_cap {
            // Growing reallocates the buffers: without a complete readback every particle
            // would be lost, so a failed or short readback refuses the spawn instead.
            let (snap_particles, snap_aux) = match (
                self.readback_raw_particles(),
                self.readback_raw_aux(),
            ) {
                (Ok(p), Ok(a)) if p.len() == old_count && a.len() == old_count => (p, a),
                (Err(err), _) | (_, Err(err)) => {
                    log::error!(
                        "Failed to read back particles before growing GPU buffers: {err:#}"
                    );
                    self.next_orig_id = orig_id;
                    return 0;
                }
                _ => {
                    log::error!(
                            "Particle readback length mismatch before growing GPU buffers (expected {old_count})"
                        );
                    self.next_orig_id = orig_id;
                    return 0;
                }
            };
            let new_cap = (self.buffers.particle_cap.saturating_mul(2))
                .max(new_count)
                .min(max_cap);
            let new_buffers = match GpuBuffers::allocate(
                &self.device,
                &self.queue,
                &mut self.pipelines,
                GpuBufferAllocDesc {
                    particle_count: new_cap,
                    species_count: self.buffers.species_cap,
                    reaction_count: self.buffers.reaction_cap,
                    total_cells: self.buffers.total_cells,
                    sw_enabled,
                },
            ) {
                Ok(buffers) => buffers,
                Err(err) => {
                    log::error!(
                        "Failed to grow GPU buffers to capacity {new_cap} during spawn_particle: {err:#}"
                    );
                    self.next_orig_id = orig_id;
                    return 0;
                }
            };
            self.buffers = new_buffers;
            self.invalidate_readback_rings();
            let species_data = self.effective_config.to_gpu_species();
            let pair_data = self.effective_config.to_gpu_pair_table();
            let sw_triplet_data = self.effective_config.to_gpu_sw_triplets();
            let rxn_data = self.effective_config.to_gpu_reactions();
            self.upload_initial_buffers(
                &snap_particles,
                &snap_aux,
                &species_data,
                &pair_data,
                &sw_triplet_data,
                &rxn_data,
            );
        }

        let def = &self.effective_config.particles[sid].def;
        let inv_mass = 1.0 / def.mass.max(1e-4);
        let new_p = ParticleGpu {
            pos_radius: [p_pos[0], p_pos[1], p_pos[2], def.radius.max(0.0)],
            vel_inv_mass: [p_vel[0], p_vel[1], p_vel[2], inv_mass],
            force_pot: [0.0, 0.0, 0.0, 0.0],
            meta: [sid as u32, orig_id, u32::MAX, 0],
        };
        let new_a = AuxParticleGpu {
            unwrapped_local: [p_pos[0], p_pos[1], p_pos[2], 0.0],
        };

        let p_offset = (old_count * std::mem::size_of::<ParticleGpu>()) as u64;
        let a_offset = (old_count * std::mem::size_of::<AuxParticleGpu>()) as u64;
        self.queue.write_buffer(
            &self.buffers.particles_a,
            p_offset,
            bytemuck::bytes_of(&new_p),
        );
        self.queue
            .write_buffer(&self.buffers.aux_a, a_offset, bytemuck::bytes_of(&new_a));

        self.particle_count = new_count as u32;
        self.grid_dirty = true;
        self.local_count_fresh = false;
        let u = self.build_step_uniforms(self.step_count);
        self.queue
            .write_buffer(&self.buffers.uniform_static, 0, bytemuck::bytes_of(&u));
        self.queue
            .write_buffer(&self.buffers.uniform_ring, 0, bytemuck::bytes_of(&u));
        orig_id
    }

    /// Uploads cluster IDs (`-1` = noise/unassigned, `>= 0` = cluster ID) indexed by `orig_id`.
    pub fn upload_clusters(&mut self, cluster_by_orig_id: &[i32]) {
        if self.particle_count == 0 {
            return;
        }
        let upload_len = self.buffers.ensure_cluster_upload_capacity(
            &self.device,
            &self.pipelines,
            cluster_by_orig_id.len(),
        );
        if upload_len > 0 {
            self.queue.write_buffer(
                &self.buffers.cluster_upload,
                0,
                bytemuck::cast_slice(&cluster_by_orig_id[..upload_len]),
            );
        }
        self.clear_cluster_upload_tail(upload_len);

        let u = self.build_step_uniforms(self.step_count);
        self.queue
            .write_buffer(&self.buffers.uniform_ring, 0, bytemuck::bytes_of(&u));

        let part_wg = self.particle_count.div_ceil(64).max(1);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("apply_clusters"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.apply_clusters);
            cpass.set_bind_group(0, &self.buffers.bg_verlet, &[0]);
            cpass.dispatch_workgroups(part_wg, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));
    }

    /// Uploads per-particle order parameters (`psi4`/`psi6`/`q4`/`q6`) indexed by `orig_id`.
    pub fn upload_order_params(&mut self, order_by_orig_id: &[f32]) {
        let upload_len = self.buffers.ensure_order_params_capacity(
            &self.device,
            &self.pipelines,
            order_by_orig_id.len(),
        );
        if upload_len > 0 {
            self.queue.write_buffer(
                &self.buffers.order_params,
                0,
                bytemuck::cast_slice(&order_by_orig_id[..upload_len]),
            );
        }
        self.clear_order_params_tail(upload_len);
    }

    /// Runs visual preparation and reads back `[min, max]` from `thermo_state.bounds`.
    /// Intended for GPU integration tests only; never call in the render loop.
    #[doc(hidden)]
    pub fn readback_metric_bounds_for_test(
        &mut self,
        visual: &VisualOptions,
    ) -> anyhow::Result<[f32; 2]> {
        let sz = std::mem::size_of::<ThermoStateGpu>() as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("thermo_state_test_readback"),
            size: sz,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.encode_color_and_bonds(&mut encoder, visual, 50.0);
        encoder.copy_buffer_to_buffer(&self.buffers.thermo_state, 0, &staging, 0, sz);
        self.queue.submit(Some(encoder.finish()));

        map_buffer_read_sync(
            &self.device,
            &staging,
            "thermo_state_test_readback",
            |data| {
                let bytes = data.get(..sz as usize).with_context(|| {
                    format!(
                        "GPU thermo_state readback truncated: got {} bytes, expected {sz}",
                        data.len()
                    )
                })?;
                let state = *bytemuck::from_bytes::<ThermoStateGpu>(bytes);
                Ok([state.bounds[0], state.bounds[1]])
            },
        )
    }

    /// Reads back current GPU reduction statistics `[sum_v2, sum_ke, sum_pe, sum_virial]`.
    /// Errors (logged) when the readback cannot be mapped, e.g. after the device was lost.
    pub fn readback_stats(&self) -> anyhow::Result<GpuStatsOut> {
        if self.particle_count == 0 {
            return Ok(GpuStatsOut::default());
        }
        let sz = std::mem::size_of::<GpuStatsOut>() as u64;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(
            &self.buffers.stats_out,
            0,
            &self.buffers.stats_readback,
            0,
            sz,
        );
        self.queue.submit(Some(encoder.finish()));

        map_buffer_read_sync(
            &self.device,
            &self.buffers.stats_readback,
            "stats_readback",
            |data| {
                let bytes = data.get(..sz as usize).with_context(|| {
                    format!(
                        "GPU stats readback truncated: got {} bytes, expected {sz}",
                        data.len()
                    )
                })?;
                Ok(*bytemuck::from_bytes::<GpuStatsOut>(bytes))
            },
        )
        .inspect_err(|err| log::error!("GPU readback `stats_readback` failed: {err:#}"))
    }

    /// Copies the first `bytes` of `source` back to the CPU; errors (logged) when mapping fails.
    fn read_buffer<T: bytemuck::Pod>(
        &self,
        source: &wgpu::Buffer,
        bytes: u64,
        label: &str,
    ) -> anyhow::Result<Vec<T>> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(source, 0, &staging, 0, bytes);
        self.queue.submit(Some(encoder.finish()));

        map_buffer_read_sync(&self.device, &staging, label, |data| {
            let slice = bytemuck::try_cast_slice::<u8, T>(data)
                .map_err(|err| anyhow::anyhow!("GPU readback `{label}` cast failed: {err}"))?;
            Ok(slice.to_vec())
        })
        .inspect_err(|err| log::error!("GPU readback `{label}` failed: {err:#}"))
    }

    fn readback_raw_particles(&self) -> anyhow::Result<Vec<ParticleGpu>> {
        let n = self.particle_count as usize;
        if n == 0 {
            return Ok(Vec::new());
        }
        let bytes = (n * std::mem::size_of::<ParticleGpu>()) as u64;
        self.read_buffer(&self.buffers.particles_a, bytes, "particles_readback")
    }

    fn readback_raw_aux(&self) -> anyhow::Result<Vec<AuxParticleGpu>> {
        let n = self.particle_count as usize;
        if n == 0 {
            return Ok(Vec::new());
        }
        let bytes = (n * std::mem::size_of::<AuxParticleGpu>()) as u64;
        self.read_buffer(&self.buffers.aux_a, bytes, "aux_readback")
    }
    fn encode_refresh_grid_if_dirty(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if !self.grid_dirty || self.particle_count == 0 {
            return;
        }
        let p_bytes = (self.particle_count as u64) * (std::mem::size_of::<ParticleGpu>() as u64);
        let a_bytes = (self.particle_count as u64) * (std::mem::size_of::<AuxParticleGpu>() as u64);
        self.encode_spatial_hash(encoder, 0);
        encoder.copy_buffer_to_buffer(
            &self.buffers.particles_b,
            0,
            &self.buffers.particles_a,
            0,
            p_bytes,
        );
        encoder.copy_buffer_to_buffer(&self.buffers.aux_b, 0, &self.buffers.aux_a, 0, a_bytes);
        self.grid_dirty = false;
    }

    fn encode_local_count_pass(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let part_wg = self.particle_count.div_ceil(64).max(1);
        let p_bytes = (self.particle_count as u64) * (std::mem::size_of::<ParticleGpu>() as u64);
        let a_bytes = (self.particle_count as u64) * (std::mem::size_of::<AuxParticleGpu>() as u64);
        encoder.copy_buffer_to_buffer(
            &self.buffers.particles_a,
            0,
            &self.buffers.particles_b,
            0,
            p_bytes,
        );
        encoder.copy_buffer_to_buffer(&self.buffers.aux_a, 0, &self.buffers.aux_b, 0, a_bytes);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("neighbors_local_count"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.pipelines.local_count);
        cpass.set_bind_group(0, &self.buffers.bg_local_count, &[0]);
        cpass.dispatch_workgroups(part_wg, 1, 1);
        drop(cpass);
        encoder.copy_buffer_to_buffer(&self.buffers.aux_b, 0, &self.buffers.aux_a, 0, a_bytes);
        self.local_count_fresh = true;
    }

    /// Ensures per-particle smooth neighbour counts (`local_counts`) are up to date on the GPU
    /// before snapshot readback (e.g. when inspecting a particle in a pure pairwise simulation).
    /// Returns immediately if the simulation is empty or `local_count` is already fresh.
    pub fn ensure_local_count(&mut self) {
        if self.particle_count == 0 || self.local_count_fresh {
            return;
        }
        let u = self.build_step_uniforms(self.step_count);
        self.queue
            .write_buffer(&self.buffers.uniform_static, 0, bytemuck::bytes_of(&u));
        self.queue
            .write_buffer(&self.buffers.uniform_ring, 0, bytemuck::bytes_of(&u));

        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.encode_refresh_grid_if_dirty(&mut encoder);
        self.encode_local_count_pass(&mut encoder);
        self.queue.submit(Some(encoder.finish()));
    }

    /// Reads back the complete particle state from GPU into a CPU `ParticleSnapshot`,
    /// ordered canonically by `orig_id` when contiguous.
    pub fn readback_snapshot(&self) -> anyhow::Result<ParticleSnapshot> {
        let raw_p = self.readback_raw_particles()?;
        let raw_a = self.readback_raw_aux()?;
        Ok(build_particle_snapshot(
            raw_p,
            raw_a,
            &self.effective_config,
            self.step_count,
            self.sim_time,
        ))
    }

    /// Synchronously reads back both the complete particle state (`ParticleSnapshot`) and the
    /// 16-byte GPU reduction statistics (`GpuStatsOut`) in a single command submission and a
    /// single blocking device poll, reusing `MAP_READ | COPY_DST` staging buffers across calls.
    pub fn readback_snapshot_with_stats(
        &mut self,
    ) -> anyhow::Result<(ParticleSnapshot, GpuStatsOut)> {
        let (raw_p, raw_a, stats) = self.sync_staging.readback_sync(
            &self.device,
            &self.queue,
            &self.buffers.particles_a,
            &self.buffers.aux_a,
            &self.buffers.stats_out,
            self.buffers.particle_cap,
            self.particle_count,
            self.buffer_generation,
        )?;
        let snap = build_particle_snapshot(
            raw_p,
            raw_a,
            &self.effective_config,
            self.step_count,
            self.sim_time,
        );
        Ok((snap, stats))
    }

    /// Returns `(allocated_particle_cap, allocation_count)` for the synchronous batched readback
    /// staging buffers (for diagnostics/tests).
    pub fn sync_readback_staging_metrics(&self) -> (usize, u64) {
        self.sync_staging.metrics()
    }

    fn invalidate_readback_rings(&mut self) {
        self.buffer_generation = self.buffer_generation.wrapping_add(1);
        self.snapshot_ring.clear();
        self.sync_staging.clear();
        self.inspect_ring.clear();
    }

    /// Queues a non-blocking snapshot copy (`particles_a`, `aux_a`, `stats_out`) into an idle
    /// slot of the double-buffered staging ring and initiates `map_async`.
    /// Returns `false` if all ring slots are currently in-flight.
    pub fn request_snapshot_readback(&mut self) -> bool {
        self.snapshot_ring.request(
            &self.device,
            &self.queue,
            SnapshotReadbackRequest {
                particles_src: &self.buffers.particles_a,
                aux_src: &self.buffers.aux_a,
                stats_src: &self.buffers.stats_out,
                particle_cap: self.buffers.particle_cap,
                particle_count: self.particle_count,
                generation: self.buffer_generation,
                step: self.step_count,
                sim_time: self.sim_time,
            },
        )
    }

    /// Advances pending snapshot mappings non-blockingly (`PollType::Poll`) and returns the
    /// newest completed raw snapshot matching the current `buffer_generation`.
    pub fn poll_snapshot_readback(&mut self) -> Option<RawSnapshotReadback> {
        self.snapshot_ring
            .poll(&self.device, self.buffer_generation)
    }

    /// Returns true if a non-blocking snapshot readback is currently in-flight.
    pub fn has_inflight_snapshot_readback(&self) -> bool {
        self.snapshot_ring.has_inflight()
    }

    /// Returns the currently allocated snapshot ring capacity and slot count (for diagnostics/tests).
    pub fn snapshot_ring_metrics(&self) -> (usize, usize) {
        (
            self.snapshot_ring.allocated_cap(),
            self.snapshot_ring.slot_count(),
        )
    }

    /// Queues a non-blocking targeted single-particle readback for `orig_id`.
    /// Dispatches a lightweight GPU compute lookup and copies only 96 bytes into a reusable
    /// staging slot. Returns `false` if all slots are busy or there are no particles.
    pub fn request_particle_readback(&mut self, orig_id: u32) -> bool {
        self.inspect_ring.request(
            &self.device,
            &self.queue,
            InspectReadbackRequest {
                reset_pipeline: &self.pipelines.reset_picked,
                find_pipeline: &self.pipelines.find_particle,
                bg_pick: &self.buffers.bg_pick,
                pick_params_buf: &self.buffers.pick_params,
                picked_out_buf: &self.buffers.picked_out,
                orig_id,
                particle_count: self.particle_count,
                generation: self.buffer_generation,
                step: self.step_count,
                sim_time: self.sim_time,
            },
        )
    }

    /// Advances pending single-particle mappings non-blockingly (`PollType::Poll`) and returns
    /// the newest completed particle matching the current `buffer_generation`.
    pub fn poll_particle_readback(&mut self) -> Option<InspectedParticle> {
        self.inspect_ring.poll(&self.device, self.buffer_generation)
    }

    /// Returns true if a targeted single-particle readback is currently in-flight.
    pub fn has_inflight_particle_readback(&self) -> bool {
        self.inspect_ring.has_inflight()
    }

    /// Runs the color and bond extraction compute passes without rendering to a surface,
    /// returning per-particle RGBA colors and the extracted bond instance count.
    pub fn evaluate_visual_readback(
        &mut self,
        visual: &VisualOptions,
    ) -> anyhow::Result<(Vec<[f32; 4]>, u32)> {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.encode_color_and_bonds(&mut encoder, visual, 50.0);
        self.queue.submit(Some(encoder.finish()));

        let colors = if self.particle_count == 0 {
            Vec::new()
        } else {
            let bytes = (self.particle_count as u64) * (std::mem::size_of::<[f32; 4]>() as u64);
            self.read_buffer(
                &self.buffers.particle_colors,
                bytes,
                "particle_colors_readback",
            )?
        };
        let indirect: Vec<DrawIndirectArgsGpu> = self.read_buffer(
            &self.buffers.bond_indirect,
            std::mem::size_of::<DrawIndirectArgsGpu>() as u64,
            "bond_indirect_readback",
        )?;
        let bond_count = indirect.first().map_or(0, |args| args.instance_count);
        Ok((colors, bond_count))
    }

    pub(crate) fn encode_color_and_bonds(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        visual: &VisualOptions,
        cam_distance: f32,
    ) {
        let u = self.build_step_uniforms(self.step_count);
        self.queue
            .write_buffer(&self.buffers.uniform_static, 0, bytemuck::bytes_of(&u));
        self.queue
            .write_buffer(&self.buffers.uniform_ring, 0, bytemuck::bytes_of(&u));

        let use_manual = visual.color_range_min.is_some() && visual.color_range_max.is_some();
        let vis_u = VisualUniformsGpu::from_options(visual, cam_distance);
        self.queue
            .write_buffer(&self.buffers.visual_uniforms, 0, bytemuck::bytes_of(&vis_u));

        if self.particle_count == 0 {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("reset_bonds_empty"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.reset_bond_indirect);
            cpass.set_bind_group(0, &self.buffers.bg_bonds, &[]);
            cpass.dispatch_workgroups(1, 1, 1);
            return;
        }

        let part_wg = self.particle_count.div_ceil(64).max(1);

        // Ensure spatial hash is fresh (e.g., after spawn_particle while paused)
        self.encode_refresh_grid_if_dirty(encoder);

        // Dispatch local_count if Neighbors coloring or scalar filtering is active and not yet fresh
        let needs_local_count = visual.color_mode == ColorMode::Neighbors
            || (visual.scalar_filter_mode != crate::types::ScalarFilterMode::Off
                && visual.scalar_filter_metric == ColorMode::Neighbors);
        if needs_local_count && !self.local_count_fresh {
            self.encode_local_count_pass(encoder);
        }

        // Compute particle colors (with GPU auto min/max reduction for scalar modes)
        let needs_minmax = matches!(
            visual.color_mode,
            ColorMode::Speed
                | ColorMode::Force
                | ColorMode::PotentialEnergy
                | ColorMode::Neighbors
                | ColorMode::OrderParam
        ) && !use_manual;

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("color_particles"),
                timestamp_writes: None,
            });
            cpass.set_bind_group(0, &self.buffers.bg_color, &[]);
            if needs_minmax {
                let wg_256 = self.particle_count.div_ceil(256).max(1);
                cpass.set_pipeline(&self.pipelines.reduce_metric_minmax);
                cpass.dispatch_workgroups(wg_256, 1, 1);

                cpass.set_pipeline(&self.pipelines.finalize_metric_minmax);
                cpass.dispatch_workgroups(1, 1, 1);
            }
            cpass.set_pipeline(&self.pipelines.write_colors);
            cpass.dispatch_workgroups(part_wg, 1, 1);
        }

        // Extract dynamic GPU bonds
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("extract_bonds"),
                timestamp_writes: None,
            });
            cpass.set_bind_group(0, &self.buffers.bg_bonds, &[]);
            cpass.set_pipeline(&self.pipelines.reset_bond_indirect);
            cpass.dispatch_workgroups(1, 1, 1);

            if visual.show_bonds && !self.effective_config.bond_rules.is_empty() {
                cpass.set_pipeline(&self.pipelines.extract_bonds);
                cpass.dispatch_workgroups(part_wg, 1, 1);

                cpass.set_pipeline(&self.pipelines.clamp_bond_indirect);
                cpass.dispatch_workgroups(1, 1, 1);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SubstepStatsSchedule {
    reduce_before_thermostat: bool,
    compute_thermostat_scale: bool,
    reduce_after_thermostat: bool,
}

#[inline]
fn is_final_substep(remaining: u32, chunk: u32, substep_idx: u32) -> bool {
    remaining == chunk && substep_idx + 1 == chunk
}

#[inline]
fn substep_stats_schedule(
    need_thermostat: bool,
    need_thermostat_stats: bool,
    final_substep: bool,
) -> SubstepStatsSchedule {
    SubstepStatsSchedule {
        reduce_before_thermostat: need_thermostat_stats || (!need_thermostat && final_substep),
        compute_thermostat_scale: need_thermostat_stats,
        reduce_after_thermostat: need_thermostat && final_substep,
    }
}

#[inline]
fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

#[inline]
fn sanitize_vec3(v: [f32; 3]) -> [f32; 3] {
    [sanitize_f32(v[0]), sanitize_f32(v[1]), sanitize_f32(v[2])]
}

fn pack_snapshot_particles(
    config: &SimulationConfig,
    snapshot: &ParticleSnapshot,
) -> (Vec<ParticleGpu>, Vec<AuxParticleGpu>, u32) {
    let n = snapshot.positions.len();
    let num_species = config.particles.len();
    let mut particles = Vec::with_capacity(n);
    let mut aux = Vec::with_capacity(n);
    let mut max_orig_id_plus_one: u32 = 0;
    let mut oob_type_count: usize = 0;
    let mut max_oob_type_id: u32 = 0;

    for i in 0..n {
        let pos = sanitize_vec3(snapshot.positions[i]);
        let vel = sanitize_vec3(snapshot.velocities.get(i).copied().unwrap_or([0.0; 3]));
        let force = sanitize_vec3(snapshot.forces.get(i).copied().unwrap_or([0.0; 3]));
        let pot = sanitize_f32(snapshot.potential_energies.get(i).copied().unwrap_or(0.0));
        let unwrapped = sanitize_vec3(snapshot.unwrapped_positions.get(i).copied().unwrap_or(pos));
        let local_count = sanitize_f32(snapshot.local_counts.get(i).copied().unwrap_or(0.0));
        let type_id = snapshot.types.get(i).copied().unwrap_or(0);
        if (type_id as usize) >= num_species {
            oob_type_count += 1;
            max_oob_type_id = max_oob_type_id.max(type_id);
        }
        let orig_id = snapshot.orig_ids.get(i).copied().unwrap_or(i as u32);
        let cluster_id = snapshot
            .cluster_ids
            .as_ref()
            .and_then(|c| c.get(i).copied())
            .unwrap_or(u32::MAX);

        let raw_radius = snapshot
            .species_radii
            .get(type_id as usize)
            .copied()
            .or_else(|| config.particles.get(type_id as usize).map(|s| s.def.radius))
            .unwrap_or(1.0);
        let radius = if raw_radius.is_finite() {
            raw_radius.max(0.0)
        } else {
            1.0
        };

        let raw_mass = snapshot
            .species_masses
            .get(type_id as usize)
            .copied()
            .or_else(|| config.particles.get(type_id as usize).map(|s| s.def.mass))
            .unwrap_or(1.0);
        let mass = if raw_mass.is_finite() {
            raw_mass.max(1e-4)
        } else {
            1.0
        };
        let inv_mass = 1.0 / mass;

        max_orig_id_plus_one = max_orig_id_plus_one.max(orig_id.saturating_add(1));

        particles.push(ParticleGpu {
            pos_radius: [pos[0], pos[1], pos[2], radius],
            vel_inv_mass: [vel[0], vel[1], vel[2], inv_mass],
            force_pot: [force[0], force[1], force[2], pot],
            meta: [type_id, orig_id, cluster_id, 0],
        });
        aux.push(AuxParticleGpu {
            unwrapped_local: [unwrapped[0], unwrapped[1], unwrapped[2], local_count],
        });
    }

    if oob_type_count > 0 {
        log::warn!(
            "pack_snapshot_particles: {oob_type_count} particle(s) have type_id >= config species count ({num_species}); max type_id={max_oob_type_id}"
        );
    }

    let next_orig_id = max_orig_id_plus_one.max(n as u32);
    (particles, aux, next_orig_id)
}

#[cfg(test)]
mod tests {
    use hive_core::{parse_yaml_config, BoundaryMode, ParticleSnapshot};

    use super::pack_snapshot_particles;

    fn sample_config() -> hive_core::SimulationConfig {
        let yaml = r#"
simulation:
  count: 2
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: true
  boundary: periodic
  size: { width: 20, height: 20, depth: 20 }
particles:
  A: { color: "ff5533", radius: 1.5, mass: 2.0, distribution: 1 }
  B: { color: "3388ff", radius: 0.8, mass: 0.5, distribution: 1 }
"#;
        parse_yaml_config(yaml).expect("valid yaml")
    }

    #[test]
    fn pack_snapshot_particles_preserves_fields_and_next_orig_id() {
        let cfg = sample_config();
        let snap = ParticleSnapshot {
            positions: vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            velocities: vec![[0.1, 0.2, 0.3], [-0.4, -0.5, -0.6]],
            forces: vec![[10.0, 20.0, 30.0], [-1.0, -2.0, -3.0]],
            potential_energies: vec![-2.5, 1.25],
            unwrapped_positions: vec![[21.0, 2.0, 3.0], [4.0, -15.0, 6.0]],
            types: vec![0, 1],
            orig_ids: vec![7, 2],
            local_counts: vec![3.0, 5.0],
            cluster_ids: Some(vec![4, u32::MAX]),
            step: 42,
            sim_time: 0.084,
            box_size: [20.0, 20.0, 20.0],
            is_3d: true,
            boundary: BoundaryMode::Periodic,
            species_names: vec!["A".into(), "B".into()].into(),
            species_masses: vec![2.0, 0.5].into(),
            species_radii: vec![1.5, 0.8].into(),
        };

        let (particles, aux, next_orig_id) = pack_snapshot_particles(&cfg, &snap);
        assert_eq!(particles.len(), 2);
        assert_eq!(aux.len(), 2);
        assert_eq!(next_orig_id, 8);

        assert_eq!(particles[0].pos_radius, [1.0, 2.0, 3.0, 1.5]);
        assert_eq!(particles[0].vel_inv_mass, [0.1, 0.2, 0.3, 0.5]);
        assert_eq!(particles[0].force_pot, [10.0, 20.0, 30.0, -2.5]);
        assert_eq!(particles[0].meta, [0, 7, 4, 0]);
        assert_eq!(aux[0].unwrapped_local, [21.0, 2.0, 3.0, 3.0]);

        assert_eq!(particles[1].pos_radius, [4.0, 5.0, 6.0, 0.8]);
        assert_eq!(particles[1].vel_inv_mass, [-0.4, -0.5, -0.6, 2.0]);
        assert_eq!(particles[1].force_pot, [-1.0, -2.0, -3.0, 1.25]);
        assert_eq!(particles[1].meta, [1, 2, u32::MAX, 0]);
        assert_eq!(aux[1].unwrapped_local, [4.0, -15.0, 6.0, 5.0]);
    }

    #[test]
    fn pack_snapshot_particles_handles_empty_missing_and_near_zero_values() {
        let cfg = sample_config();

        // Empty snapshot
        let empty = ParticleSnapshot {
            positions: vec![],
            velocities: vec![],
            forces: vec![],
            potential_energies: vec![],
            unwrapped_positions: vec![],
            types: vec![],
            orig_ids: vec![],
            local_counts: vec![],
            cluster_ids: None,
            step: 0,
            sim_time: 0.0,
            box_size: [20.0, 20.0, 20.0],
            is_3d: true,
            boundary: BoundaryMode::Periodic,
            species_names: Vec::new().into(),
            species_masses: Vec::new().into(),
            species_radii: Vec::new().into(),
        };
        let (p_empty, a_empty, next_empty) = pack_snapshot_particles(&cfg, &empty);
        assert!(p_empty.is_empty());
        assert!(a_empty.is_empty());
        assert_eq!(next_empty, 0);

        // Near-zero/NaN mass, negative radius, and out-of-range type index
        let edge = ParticleSnapshot {
            positions: vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
            velocities: vec![],
            forces: vec![],
            potential_energies: vec![],
            unwrapped_positions: vec![],
            types: vec![0, 1, 99],
            orig_ids: vec![],
            local_counts: vec![],
            cluster_ids: None,
            step: 5,
            sim_time: 0.01,
            box_size: [20.0, 20.0, 20.0],
            is_3d: true,
            boundary: BoundaryMode::Periodic,
            species_names: vec!["A".into(), "B".into()].into(),
            species_masses: vec![0.0, f32::NAN].into(),
            species_radii: vec![-3.0, f32::INFINITY].into(),
        };
        let (p_edge, a_edge, next_edge) = pack_snapshot_particles(&cfg, &edge);
        assert_eq!(p_edge.len(), 3);
        assert_eq!(next_edge, 3);
        // Negative radius clamped to 0.0; zero mass clamped to 1e-4 -> inv_mass = 1e4
        assert_eq!(p_edge[0].pos_radius[3], 0.0);
        assert!((p_edge[0].vel_inv_mass[3] - 1e4).abs() < 1e-1);
        // Non-finite radius/mass fall back to 1.0
        assert_eq!(p_edge[1].pos_radius[3], 1.0);
        assert_eq!(p_edge[1].vel_inv_mass[3], 1.0);
        // Out-of-bounds type index falls back safely to radius=1.0, inv_mass=1.0
        assert_eq!(p_edge[2].pos_radius[3], 1.0);
        assert_eq!(p_edge[2].vel_inv_mass[3], 1.0);
        assert_eq!(p_edge[2].meta, [99, 2, u32::MAX, 0]);
        // Missing unwrapped_positions fall back to positions
        assert_eq!(a_edge[2].unwrapped_local, [7.0, 8.0, 9.0, 0.0]);
    }

    #[test]
    fn pack_snapshot_particles_sanitizes_non_finite_fields_to_zero() {
        let cfg = sample_config();
        let snap = ParticleSnapshot {
            positions: vec![
                [f32::NAN, 2.0, f32::INFINITY],
                [f32::NEG_INFINITY, -1.5, f32::NAN],
            ],
            velocities: vec![
                [f32::INFINITY, f32::NAN, 0.5],
                [-0.25, f32::NEG_INFINITY, 0.75],
            ],
            forces: vec![
                [1.0, f32::NEG_INFINITY, f32::NAN],
                [f32::NAN, f32::INFINITY, -2.0],
            ],
            potential_energies: vec![f32::NAN, f32::NEG_INFINITY],
            unwrapped_positions: vec![
                [f32::INFINITY, 4.0, f32::NAN],
                [f32::NAN, f32::NEG_INFINITY, 6.0],
            ],
            types: vec![0, 99],
            orig_ids: vec![1, 2],
            local_counts: vec![f32::INFINITY, f32::NAN],
            cluster_ids: None,
            step: 10,
            sim_time: 0.02,
            box_size: [20.0, 20.0, 20.0],
            is_3d: true,
            boundary: BoundaryMode::Periodic,
            species_names: vec!["A".into(), "B".into()].into(),
            species_masses: vec![2.0, 0.5].into(),
            species_radii: vec![1.5, 0.8].into(),
        };

        let (particles, aux, next_orig_id) = pack_snapshot_particles(&cfg, &snap);
        assert_eq!(particles.len(), 2);
        assert_eq!(aux.len(), 2);
        assert_eq!(next_orig_id, 3);

        assert_eq!(particles[0].pos_radius, [0.0, 2.0, 0.0, 1.5]);
        assert_eq!(particles[0].vel_inv_mass, [0.0, 0.0, 0.5, 0.5]);
        assert_eq!(particles[0].force_pot, [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(particles[0].meta, [0, 1, u32::MAX, 0]);
        assert_eq!(aux[0].unwrapped_local, [0.0, 4.0, 0.0, 0.0]);

        assert_eq!(particles[1].pos_radius, [0.0, -1.5, 0.0, 1.0]);
        assert_eq!(particles[1].vel_inv_mass, [-0.25, 0.0, 0.75, 1.0]);
        assert_eq!(particles[1].force_pot, [0.0, 0.0, -2.0, 0.0]);
        assert_eq!(particles[1].meta, [99, 2, u32::MAX, 0]);
        assert_eq!(aux[1].unwrapped_local, [0.0, 0.0, 6.0, 0.0]);
    }

    use super::{
        is_final_substep, substep_stats_schedule, IntegratorMode, ThermostatMode,
        BATCH_UNIFORM_SLOTS,
    };

    fn count_batch_reductions(
        integrator: IntegratorMode,
        thermostat: ThermostatMode,
        passes: u32,
    ) -> (u32, u32, u32) {
        let need_thermostat = integrator == IntegratorMode::VelocityVerlet
            && matches!(
                thermostat,
                ThermostatMode::Berendsen | ThermostatMode::NoseHoover | ThermostatMode::Langevin
            );
        let need_thermostat_stats = integrator == IntegratorMode::VelocityVerlet
            && matches!(
                thermostat,
                ThermostatMode::Berendsen | ThermostatMode::NoseHoover
            );

        let mut pre_reductions = 0u32;
        let mut scale_dispatches = 0u32;
        let mut post_reductions = 0u32;
        let mut remaining = passes;
        while remaining > 0 {
            let chunk = remaining.min(BATCH_UNIFORM_SLOTS as u32);
            for i in 0..chunk {
                let schedule = substep_stats_schedule(
                    need_thermostat,
                    need_thermostat_stats,
                    is_final_substep(remaining, chunk, i),
                );
                if schedule.reduce_before_thermostat {
                    pre_reductions += 1;
                }
                if need_thermostat && schedule.compute_thermostat_scale {
                    scale_dispatches += 1;
                }
                if need_thermostat && schedule.reduce_after_thermostat {
                    post_reductions += 1;
                }
            }
            remaining -= chunk;
        }
        (pre_reductions, scale_dispatches, post_reductions)
    }

    #[test]
    fn stats_reduction_schedule_counts_across_modes_and_chunks() {
        let batch_slots = BATCH_UNIFORM_SLOTS as u32;
        let pass_counts = [0, 1, 8, batch_slots, batch_slots + 1, batch_slots * 2 + 5];

        for &passes in &pass_counts {
            let expected_final = u32::from(passes > 0);

            // NVE (VelocityVerlet + None)
            assert_eq!(
                count_batch_reductions(
                    IntegratorMode::VelocityVerlet,
                    ThermostatMode::None,
                    passes
                ),
                (expected_final, 0, 0),
                "NVE passes={passes}"
            );

            // Berendsen
            assert_eq!(
                count_batch_reductions(
                    IntegratorMode::VelocityVerlet,
                    ThermostatMode::Berendsen,
                    passes
                ),
                (passes, passes, expected_final),
                "Berendsen passes={passes}"
            );

            // NoseHoover
            assert_eq!(
                count_batch_reductions(
                    IntegratorMode::VelocityVerlet,
                    ThermostatMode::NoseHoover,
                    passes
                ),
                (passes, passes, expected_final),
                "NoseHoover passes={passes}"
            );

            // Langevin thermostat under VelocityVerlet
            assert_eq!(
                count_batch_reductions(
                    IntegratorMode::VelocityVerlet,
                    ThermostatMode::Langevin,
                    passes
                ),
                (0, 0, expected_final),
                "Langevin passes={passes}"
            );

            // Langevin BAOAB integrator (thermostat setting ignored by GPU)
            for thermostat in [
                ThermostatMode::None,
                ThermostatMode::Berendsen,
                ThermostatMode::NoseHoover,
                ThermostatMode::Langevin,
            ] {
                assert_eq!(
                    count_batch_reductions(IntegratorMode::Langevin, thermostat, passes),
                    (expected_final, 0, 0),
                    "LangevinBAOAB ({thermostat:?}) passes={passes}"
                );
            }

            // Minimize integrator (thermostat setting ignored by GPU)
            for thermostat in [
                ThermostatMode::None,
                ThermostatMode::Berendsen,
                ThermostatMode::NoseHoover,
                ThermostatMode::Langevin,
            ] {
                assert_eq!(
                    count_batch_reductions(IntegratorMode::Minimize, thermostat, passes),
                    (expected_final, 0, 0),
                    "Minimize ({thermostat:?}) passes={passes}"
                );
            }
        }
    }
}
