use hive_core::{
    BoundaryMode, BoxSize, ParticleDef, ParticleSnapshot, SimulationConfig, SpeciesSpec,
};

pub(crate) struct TestRng(u64);

impl TestRng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub(crate) fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    pub(crate) fn gen_range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }

    pub(crate) fn normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

pub(crate) fn make_empty_snapshot(
    is_3d: bool,
    boundary: BoundaryMode,
    box_size: [f32; 3],
) -> ParticleSnapshot {
    ParticleSnapshot {
        positions: Vec::new(),
        velocities: Vec::new(),
        forces: Vec::new(),
        potential_energies: Vec::new(),
        unwrapped_positions: Vec::new(),
        types: Vec::new(),
        orig_ids: Vec::new(),
        local_counts: Vec::new(),
        cluster_ids: None,
        step: 0,
        sim_time: 0.0,
        box_size,
        is_3d,
        boundary,
        species_names: vec!["A".to_string()].into(),
        species_masses: vec![1.0].into(),
        species_radii: vec![0.5].into(),
    }
}

pub(crate) fn make_snapshot_from_positions(
    positions: Vec<[f32; 3]>,
    is_3d: bool,
    boundary: BoundaryMode,
    box_size: [f32; 3],
) -> ParticleSnapshot {
    let n = positions.len();
    let mut snap = make_empty_snapshot(is_3d, boundary, box_size);
    snap.unwrapped_positions = positions.clone();
    snap.positions = positions;
    snap.velocities = vec![[0.0; 3]; n];
    snap.forces = vec![[0.0; 3]; n];
    snap.potential_energies = vec![0.0; n];
    snap.types = vec![0; n];
    snap.orig_ids = (0..n as u32).collect();
    snap.local_counts = vec![0.0; n];
    snap
}

pub(crate) fn default_test_config(
    is_3d: bool,
    boundary: BoundaryMode,
    box_size: [f32; 3],
) -> SimulationConfig {
    let mut cfg = SimulationConfig::default();
    cfg.simulation.three_dimensions = is_3d;
    cfg.simulation.boundary = boundary;
    cfg.simulation.size = BoxSize {
        width: box_size[0],
        height: box_size[1],
        depth: box_size[2],
    };
    cfg.particles = vec![SpeciesSpec {
        name: "Alpha".to_string(),
        def: ParticleDef::default(),
    }];
    cfg
}
