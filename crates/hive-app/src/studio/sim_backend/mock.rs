use super::*;

#[derive(Debug, Default)]
pub struct MockCallLog {
    pub steps: Vec<u32>,
    pub overrides: Vec<RuntimeOverrides>,
    pub reloads: usize,
    pub snapshot_reloads: usize,
    pub order_uploads: usize,
    pub cluster_uploads: usize,
    pub snapshot_uploads: usize,
    pub spawns: usize,
    pub spawn_positions: Vec<[f32; 3]>,
    pub poison_reports: usize,
}

pub struct MockSimBackend {
    inner: Mutex<MockSimInner>,
}

struct MockSimInner {
    step: u64,
    sim_time: f64,
    snapshot: ParticleSnapshot,
    stats: GpuStatsOut,
    poisoned: bool,
    readback_fails: bool,
    reload_fails: bool,
    trajectory_reload_fails: bool,
    upload_fails: bool,
    sim_epoch_fails: bool,
    override_error: Option<OverrideUpdateError>,
    buffer_generation: u64,
    sim_epoch: u64,
    pending_async_snapshot: Option<RawSnapshotReadback>,
    snapshot_requests: usize,
    particle_requests: Vec<u32>,
    log: MockCallLog,
}

impl MockSimBackend {
    pub fn new(snapshot: ParticleSnapshot) -> Self {
        Self {
            inner: Mutex::new(MockSimInner {
                step: snapshot.step,
                sim_time: snapshot.sim_time,
                snapshot,
                stats: GpuStatsOut::default(),
                poisoned: false,
                readback_fails: false,
                reload_fails: false,
                trajectory_reload_fails: false,
                upload_fails: false,
                sim_epoch_fails: false,
                override_error: None,
                buffer_generation: 0,
                sim_epoch: 0,
                pending_async_snapshot: None,
                snapshot_requests: 0,
                particle_requests: Vec::new(),
                log: MockCallLog::default(),
            }),
        }
    }

    pub fn with_poisoned(self, poisoned: bool) -> Self {
        self.inner.lock().unwrap().poisoned = poisoned;
        self
    }

    /// Makes synchronous readbacks fail like a lost GPU device would.
    pub fn with_failing_readbacks(self, fails: bool) -> Self {
        self.inner.lock().unwrap().readback_fails = fails;
        self
    }

    /// Makes `reload_config` fail like a GPU limit rejection would.
    pub fn with_failing_reloads(self, fails: bool) -> Self {
        self.inner.lock().unwrap().reload_fails = fails;
        self
    }

    /// Makes `reload_config_with_snapshot` fail like a rejected trajectory upload would.
    pub fn with_failing_trajectory_reloads(self, fails: bool) -> Self {
        self.inner.lock().unwrap().trajectory_reload_fails = fails;
        self
    }

    /// Configures the next `update_overrides` call(s) to fail with a typed engine error.
    pub fn set_override_error(&self, err: Option<OverrideUpdateError>) {
        self.inner.lock().unwrap().override_error = err;
    }

    /// Toggles lock poisoning at runtime for fault-injection tests.
    pub fn set_poisoned(&self, poisoned: bool) {
        self.inner.lock().unwrap().poisoned = poisoned;
    }

    /// Makes `upload_snapshot` return a GPU upload error.
    pub fn set_upload_fails(&self, fails: bool) {
        self.inner.lock().unwrap().upload_fails = fails;
    }

    /// Makes `sim_epoch` return a lock error without poisoning other calls.
    pub fn set_sim_epoch_fails(&self, fails: bool) {
        self.inner.lock().unwrap().sim_epoch_fails = fails;
    }

    pub fn snapshot_for_config(
        cfg: &SimulationConfig,
        count: usize,
        step: u64,
    ) -> ParticleSnapshot {
        let is_3d = cfg.simulation.three_dimensions;
        let box_size = cfg.simulation.size.as_array(is_3d);
        let mut positions = Vec::with_capacity(count);
        let mut velocities = Vec::with_capacity(count);
        let mut forces = Vec::with_capacity(count);
        let mut types = Vec::with_capacity(count);
        let mut orig_ids = Vec::with_capacity(count);
        let mut potential_energies = Vec::with_capacity(count);
        let mut local_counts = Vec::with_capacity(count);

        let cols = (count as f32).sqrt().ceil().max(1.0) as usize;
        for i in 0..count {
            let x = (i % cols) as f32 * 2.5 + 2.0;
            let y = (i / cols) as f32 * 2.5 + 2.0;
            let z = if is_3d { (i % 3) as f32 * 2.5 } else { 0.0 };
            positions.push([x, y, z]);
            velocities.push([0.5, -0.25, 0.0]);
            forces.push([0.1, 0.0, 0.0]);
            types.push(0);
            orig_ids.push(i as u32);
            potential_energies.push(-1.0);
            local_counts.push(2.0);
        }

        let species_names = cfg.particles.iter().map(|s| s.name.clone()).collect();
        let species_masses = cfg.particles.iter().map(|s| s.def.mass).collect();
        let species_radii = cfg.particles.iter().map(|s| s.def.radius).collect();

        ParticleSnapshot {
            step,
            sim_time: step as f64 * cfg.simulation.dt as f64,
            box_size,
            is_3d,
            boundary: cfg.simulation.boundary,
            species_names,
            species_masses,
            species_radii,
            unwrapped_positions: positions.clone(),
            positions,
            velocities,
            forces,
            types,
            orig_ids,
            potential_energies,
            local_counts,
            cluster_ids: None,
        }
    }

    pub fn log_snapshot_uploads(&self) -> usize {
        self.inner.lock().unwrap().log.snapshot_uploads
    }

    pub fn spawn_positions(&self) -> Vec<[f32; 3]> {
        self.inner.lock().unwrap().log.spawn_positions.clone()
    }
    pub fn log_snapshot_reloads(&self) -> usize {
        self.inner.lock().unwrap().log.snapshot_reloads
    }

    pub fn readback_requests(&self) -> (usize, Vec<u32>) {
        let g = self.inner.lock().unwrap();
        (g.snapshot_requests, g.particle_requests.clone())
    }

    pub fn log_snapshot(&self) -> (Vec<u32>, usize, usize, usize, usize) {
        let g = self.inner.lock().unwrap();
        (
            g.log.steps.clone(),
            g.log.reloads,
            g.log.order_uploads,
            g.log.cluster_uploads,
            g.log.overrides.len(),
        )
    }

    /// Simulates a GPU buffer reallocation caused by `spawn_particle`: increments
    /// `buffer_generation` without incrementing `sim_epoch` and discards any queued
    /// async snapshot readback.
    pub fn simulate_spawn_reallocation(&self) -> u64 {
        let mut g = self.inner.lock().unwrap();
        g.buffer_generation = g.buffer_generation.wrapping_add(1);
        g.pending_async_snapshot = None;
        g.buffer_generation
    }

    pub fn current_buffer_generation(&self) -> u64 {
        self.inner.lock().unwrap().buffer_generation
    }

    pub fn enqueue_async_snapshot(&self, raw: RawSnapshotReadback) {
        self.inner.lock().unwrap().pending_async_snapshot = Some(raw);
    }
}

impl SimulationBackend for MockSimBackend {
    fn step_count(&self) -> Result<u64, SimLockError> {
        let g = self.inner.lock().unwrap();
        if g.poisoned {
            return Err(SimLockError {
                context: "step_count",
            });
        }
        Ok(g.step)
    }

    fn telemetry_counters(&self) -> Result<(u64, f64, usize), SimLockError> {
        let g = self.inner.lock().unwrap();
        if g.poisoned {
            return Err(SimLockError {
                context: "telemetry_counters",
            });
        }
        Ok((g.step, g.sim_time, g.snapshot.len()))
    }

    fn step(&self, passes: u32) -> Result<(), SimLockError> {
        let mut g = self.inner.lock().unwrap();
        if g.poisoned {
            return Err(SimLockError { context: "step" });
        }
        g.step += passes as u64;
        g.sim_time += passes as f64 * 0.0025;
        g.snapshot.step = g.step;
        g.snapshot.sim_time = g.sim_time;
        g.log.steps.push(passes);
        Ok(())
    }

    fn ensure_local_count(&self) -> Result<(), SimLockError> {
        Ok(())
    }

    fn step_once_with_snapshot(
        &self,
        _with_local_count: bool,
    ) -> Result<GpuReadback<(GpuStatsOut, ParticleSnapshot)>, SimLockError> {
        self.step(1)?;
        let stats = self.inner.lock().unwrap().stats;
        Ok(self.readback_snapshot()?.map(|snap| (stats, snap)))
    }

    fn update_overrides(
        &self,
        overrides: &RuntimeOverrides,
    ) -> Result<Result<(), OverrideUpdateError>, SimLockError> {
        let mut g = self.inner.lock().unwrap();
        if g.poisoned {
            return Err(SimLockError {
                context: "update_overrides",
            });
        }
        if let Some(err) = g.override_error.clone() {
            return Ok(Err(err));
        }
        g.log.overrides.push(overrides.clone());
        Ok(Ok(()))
    }

    fn set_brush(&self, _brush: BrushState) -> Result<(), SimLockError> {
        let g = self.inner.lock().unwrap();
        if g.poisoned {
            return Err(SimLockError {
                context: "set_brush",
            });
        }
        Ok(())
    }

    fn reload_config(
        &self,
        config: &SimulationConfig,
        overrides: &RuntimeOverrides,
        _seed: u64,
    ) -> Result<ReloadResult, SimLockError> {
        let mut g = self.inner.lock().unwrap();
        if g.poisoned {
            return Err(SimLockError {
                context: "reload_config",
            });
        }
        if g.reload_fails {
            return Ok(Err(anyhow::anyhow!("mock GPU reload limit failure")));
        }
        g.step = 0;
        g.sim_time = 0.0;
        g.snapshot = Self::snapshot_for_config(config, 12, 0);
        g.log.overrides.push(overrides.clone());
        g.log.reloads += 1;
        g.buffer_generation += 1;
        g.sim_epoch += 1;
        g.pending_async_snapshot = None;
        Ok(Ok((g.snapshot.clone(), g.stats)))
    }

    fn reload_config_with_snapshot(
        &self,
        _config: &SimulationConfig,
        overrides: &RuntimeOverrides,
        snapshot: &ParticleSnapshot,
    ) -> Result<anyhow::Result<GpuStatsOut>, SimLockError> {
        let mut g = self.inner.lock().unwrap();
        if g.poisoned {
            return Err(SimLockError {
                context: "reload_config_with_snapshot",
            });
        }
        if g.reload_fails || g.trajectory_reload_fails {
            return Ok(Err(anyhow::anyhow!("mock GPU trajectory upload failure")));
        }
        g.step = snapshot.step;
        g.sim_time = snapshot.sim_time;
        g.snapshot = snapshot.clone();
        g.log.overrides.push(overrides.clone());
        g.log.snapshot_reloads += 1;
        g.buffer_generation += 1;
        g.sim_epoch += 1;
        g.pending_async_snapshot = None;
        Ok(Ok(g.stats))
    }

    fn spawn_particle(
        &self,
        _species_idx: usize,
        pos: [f32; 3],
        _vel: [f32; 3],
    ) -> Result<u32, SimLockError> {
        let mut g = self.inner.lock().unwrap();
        if g.poisoned {
            return Err(SimLockError {
                context: "spawn_particle",
            });
        }
        g.log.spawns += 1;
        g.log.spawn_positions.push(pos);
        Ok(g.snapshot.len() as u32)
    }

    fn upload_snapshot(
        &self,
        snapshot: &ParticleSnapshot,
    ) -> Result<anyhow::Result<()>, SimLockError> {
        let mut g = self.inner.lock().unwrap();
        if g.poisoned {
            return Err(SimLockError {
                context: "upload_snapshot",
            });
        }
        if g.upload_fails {
            return Ok(Err(anyhow::anyhow!("mock GPU snapshot upload failure")));
        }
        g.step = snapshot.step;
        g.sim_time = snapshot.sim_time;
        g.snapshot = snapshot.clone();
        g.buffer_generation += 1;
        g.sim_epoch += 1;
        g.pending_async_snapshot = None;
        g.log.snapshot_uploads += 1;
        Ok(Ok(()))
    }

    fn upload_clusters(&self, _cluster_by_orig_id: &[i32]) -> Result<(), SimLockError> {
        let mut g = self.inner.lock().unwrap();
        if g.poisoned {
            return Err(SimLockError {
                context: "upload_clusters",
            });
        }
        g.log.cluster_uploads += 1;
        Ok(())
    }

    fn upload_order_params(&self, _order_by_orig_id: &[f32]) -> Result<(), SimLockError> {
        let mut g = self.inner.lock().unwrap();
        if g.poisoned {
            return Err(SimLockError {
                context: "upload_order_params",
            });
        }
        g.log.order_uploads += 1;
        Ok(())
    }

    fn readback_snapshot(&self) -> Result<GpuReadback<ParticleSnapshot>, SimLockError> {
        let g = self.inner.lock().unwrap();
        if g.poisoned {
            return Err(SimLockError {
                context: "readback_snapshot",
            });
        }
        if g.readback_fails {
            return Ok(Err(anyhow::anyhow!("mock GPU readback failure")));
        }
        Ok(Ok(g.snapshot.clone()))
    }

    fn readback_snapshot_with_stats(
        &self,
        include_stats: bool,
    ) -> Result<GpuReadback<(ParticleSnapshot, Option<GpuStatsOut>)>, SimLockError> {
        let snap = self.readback_snapshot()?;
        let stats = include_stats.then(|| self.inner.lock().unwrap().stats);
        Ok(snap.map(|snap| (snap, stats)))
    }

    fn sim_epoch(&self) -> Result<u64, SimLockError> {
        let g = self.inner.lock().unwrap();
        if g.poisoned || g.sim_epoch_fails {
            return Err(SimLockError {
                context: "sim_epoch",
            });
        }
        Ok(g.sim_epoch)
    }

    fn request_snapshot_readback(&self) -> Result<bool, SimLockError> {
        let mut g = self.inner.lock().unwrap();
        if g.poisoned {
            return Err(SimLockError {
                context: "request_snapshot_readback",
            });
        }
        g.snapshot_requests += 1;
        Ok(true)
    }

    fn request_particle_readback(&self, orig_id: u32) -> Result<bool, SimLockError> {
        let mut g = self.inner.lock().unwrap();
        if g.poisoned {
            return Err(SimLockError {
                context: "request_particle_readback",
            });
        }
        g.particle_requests.push(orig_id);
        Ok(true)
    }

    fn poll_async_readbacks(&self) -> Result<AsyncReadbacks, SimLockError> {
        let mut g = self.inner.lock().unwrap();
        if g.poisoned {
            return Err(SimLockError {
                context: "poll_async_readbacks",
            });
        }
        Ok(AsyncReadbacks {
            snapshot: g.pending_async_snapshot.take(),
            particle: None,
            buffer_generation: g.buffer_generation,
            sim_epoch: g.sim_epoch,
            box_size: g.snapshot.box_size.into(),
        })
    }

    fn has_inflight_readbacks(&self) -> Result<bool, SimLockError> {
        Ok(false)
    }

    fn report_lock_error(&self, state: &mut StudioState, err: &SimLockError) {
        mark_gpu_fault(state);
        let mut g = self.inner.lock().unwrap();
        if g.log.poison_reports == 0 {
            state.set_status(format!("Mock lock error: {err}"), true);
        }
        g.log.poison_reports += 1;
    }

    fn recover_from_poison(&self) -> bool {
        let mut g = self.inner.lock().unwrap();
        std::mem::replace(&mut g.poisoned, false)
    }
}
