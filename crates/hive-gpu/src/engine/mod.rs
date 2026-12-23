mod barostat;
mod config;
mod lifecycle;
mod passes;
mod readback_ops;
mod step;
mod stress;
#[cfg(test)]
mod tests;
mod visual_cache;
#[cfg(test)]
mod visual_cache_tests;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::Context;
use hive_core::{
    pack_snapshot_particles, try_init_particles, AuxParticleGpu, BoxSize, ParticleGpu,
    ParticleSnapshot, RuntimeOverrides, SimUniformsGpu, SimulationConfig,
};
use pollster::block_on;

use crate::compute::stages::stress::StressPipelines;
use crate::compute::{ComputePipelines, GpuBufferAllocDesc, GpuBuffers, BATCH_UNIFORM_SLOTS};
use crate::readback::{InspectReadbackRing, SnapshotReadbackRing, SyncSnapshotStaging};
use crate::types::BrushState;

use barostat::VolumeMoves;
use visual_cache::VisualCacheState;
#[cfg(test)]
pub use visual_cache::VisualPassStats;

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
    pub(super) id: u64,
    pub(super) buffer_generation: u64,
    pub(super) sim_epoch: u64,
    pub(super) device: Arc<wgpu::Device>,
    pub(super) queue: Arc<wgpu::Queue>,
    pub(super) adapter_name: String,

    pub(super) base_config: SimulationConfig,
    pub(super) effective_config: SimulationConfig,
    pub(super) overrides: RuntimeOverrides,
    pub(super) brush: BrushState,

    pub(super) pipelines: ComputePipelines,
    pub(crate) buffers: GpuBuffers,
    /// CPU staging for the per-pass uniform ring, reused across `step` calls.
    pub(super) ring_staging: Vec<u8>,
    pub(super) snapshot_ring: SnapshotReadbackRing,
    pub(super) sync_staging: Mutex<SyncSnapshotStaging>,
    pub(super) inspect_ring: InspectReadbackRing,

    pub(super) particle_count: u32,
    pub(super) next_orig_id: u32,
    pub(super) has_convert_to: bool,
    pub(super) step_count: u64,
    pub(super) sim_time: f64,
    pub(super) rng_seed: u32,
    pub(super) grid_dirty: bool,
    pub(super) forces_dirty: bool,
    pub(super) local_count_fresh: bool,
    volume_moves: VolumeMoves,
    stress_pipelines: Option<StressPipelines>,
    visual_cache: VisualCacheState,
    #[cfg(test)]
    visual_pass_stats: VisualPassStats,
    #[cfg(test)]
    pub(super) pre_step_force_refreshes: u64,
}

struct InitialPackedState {
    particles: Vec<ParticleGpu>,
    aux: Vec<AuxParticleGpu>,
    /// The box when it differs from the configured one.
    live_box: Option<BoxSize>,
    min_particle_cap: usize,
    next_orig_id: u32,
    step_count: u64,
    sim_time: f64,
    rng_seed: u32,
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
        let init = try_init_particles(config, seed)?;
        let particle_count = init.particles.len() as u32;
        let mut sim = Self::build_from_packed(
            device,
            queue,
            config,
            InitialPackedState {
                particles: init.particles,
                aux: init.aux,
                live_box: None,
                min_particle_cap,
                next_orig_id: particle_count,
                step_count: 0,
                sim_time: 0.0,
                rng_seed: hive_core::potentials::derive_rng_seed(seed),
            },
        )?;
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
        let (particles, aux, next_orig_id) = pack_snapshot_particles(config, snapshot);
        let sim = Self::build_from_packed(
            device,
            queue,
            config,
            InitialPackedState {
                particles,
                aux,
                live_box: snapshot.live_box(config),
                min_particle_cap: 0,
                next_orig_id,
                step_count: snapshot.step,
                sim_time: snapshot.sim_time,
                rng_seed: hive_core::potentials::derive_rng_seed(snapshot.step),
            },
        )?;
        sim.refresh_snapshot_stats();
        Ok(sim)
    }

    fn build_from_packed(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        config: &SimulationConfig,
        state: InitialPackedState,
    ) -> anyhow::Result<Self> {
        let mut pipelines = ComputePipelines::new(&device)?;
        let mut effective_config = config.clone();
        if let Some(size) = state.live_box {
            effective_config.simulation.size = size;
        }
        let particle_count = state.particles.len() as u32;
        let initial_cap = state.particles.len().max(state.min_particle_cap);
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
            sync_staging: Mutex::new(SyncSnapshotStaging::new()),
            inspect_ring: InspectReadbackRing::new(),
            particle_count,
            next_orig_id: state.next_orig_id,
            has_convert_to,
            step_count: state.step_count,
            sim_time: state.sim_time,
            rng_seed: state.rng_seed,
            grid_dirty: true,
            forces_dirty: true,
            local_count_fresh: false,
            volume_moves: VolumeMoves::default(),
            stress_pipelines: None,
            visual_cache: VisualCacheState::default(),
            #[cfg(test)]
            visual_pass_stats: VisualPassStats::default(),
            #[cfg(test)]
            pre_step_force_refreshes: 0,
        };

        sim.upload_initial_buffers(
            &state.particles,
            &state.aux,
            &species_data,
            &pair_data,
            &sw_triplet_data,
            &rxn_data,
        );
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

    pub(super) fn build_step_uniforms(&self, step_idx: u64) -> SimUniformsGpu {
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

    /// Writes the uniforms of the passes outside a step batch, which all read slot zero.
    pub(super) fn write_uniforms(&self, uniforms: &SimUniformsGpu) {
        for buffer in [&self.buffers.uniform_static, &self.buffers.uniform_ring] {
            self.queue
                .write_buffer(buffer, 0, bytemuck::bytes_of(uniforms));
        }
    }

    pub fn set_brush(&mut self, brush: BrushState) {
        self.brush = brush;
        let u = self.build_step_uniforms(self.step_count);
        self.queue
            .write_buffer(&self.buffers.uniform_static, 0, bytemuck::bytes_of(&u));
    }
}
