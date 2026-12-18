use anyhow::Result;

/// Full-system time-series observables omitted when exporting an active particle selection subset.
pub(super) const SUBSET_OMITTED_OBSERVABLES: &[&str] = &[
    "thermo_stats",
    "diffusion",
    "per_species_diffusion",
    "order_stats",
    "msd",
    "order_history",
];

/// Human-readable caveat explaining subset scope omissions and kinetic-only pressure.
pub(super) const SUBSET_OMISSION_REASON: &str = "active-selection subset export omits full-system time-series histories and statistics (thermo_stats, diffusion, per_species_diffusion, order_stats, msd, order_history) and excludes full-system interaction virial from pressure (kinetic-only pressure)";

/// Appends subset-scope omissions and explanation to existing caveat fields.
pub(super) fn append_subset_omissions(
    omitted_observables: &mut Vec<String>,
    omitted_reason: &mut Option<String>,
) {
    for &name in SUBSET_OMITTED_OBSERVABLES {
        if !omitted_observables.iter().any(|existing| existing == name) {
            omitted_observables.push(name.to_string());
        }
    }
    match omitted_reason.as_mut() {
        Some(existing) => {
            existing.push_str("; ");
            existing.push_str(SUBSET_OMISSION_REASON);
        }
        None => *omitted_reason = Some(SUBSET_OMISSION_REASON.to_string()),
    }
}

pub(super) struct HeavyObservableGuard {
    pub(super) cache_is_fresh: bool,
    pub(super) heavy_allowed: bool,
    particle_count: usize,
    max_heavy_particles: usize,
    pub(super) omitted_observables: Vec<String>,
    pub(super) omitted_reason: Option<String>,
}

impl HeavyObservableGuard {
    pub(super) fn new(
        cache_is_fresh: bool,
        particle_count: usize,
        max_heavy_particles: usize,
    ) -> Self {
        Self {
            cache_is_fresh,
            heavy_allowed: particle_count <= max_heavy_particles,
            particle_count,
            max_heavy_particles,
            omitted_observables: Vec::new(),
            omitted_reason: None,
        }
    }

    fn guard_reason(&self) -> String {
        format!(
            "particle count {} exceeds max_heavy_particles guard ({})",
            self.particle_count, self.max_heavy_particles
        )
    }

    pub(super) fn record_guard_omission(&mut self, name: &str) {
        self.omitted_observables.push(name.to_string());
        let reason = self.guard_reason();
        self.omitted_reason.get_or_insert(reason);
    }

    pub(super) fn record_error_omission(&mut self, name: &str, err: &anyhow::Error) {
        self.omitted_observables.push(name.to_string());
        let msg = format!("{name}: {err}");
        match self.omitted_reason.as_mut() {
            Some(existing) => {
                existing.push_str("; ");
                existing.push_str(&msg);
            }
            None => self.omitted_reason = Some(msg),
        }
    }

    pub(super) fn resolve<T: Clone>(
        &mut self,
        name: &str,
        cached: Option<&T>,
        compute: impl FnOnce() -> T,
    ) -> Option<T> {
        self.resolve_fallible(name, cached, || Ok(compute()))
    }

    pub(super) fn resolve_fallible<T: Clone>(
        &mut self,
        name: &str,
        cached: Option<&T>,
        compute: impl FnOnce() -> Result<T>,
    ) -> Option<T> {
        if self.cache_is_fresh {
            if let Some(val) = cached {
                return Some(val.clone());
            }
        }
        if self.heavy_allowed {
            match compute() {
                Ok(val) => Some(val),
                Err(err) => {
                    self.record_error_omission(name, &err);
                    None
                }
            }
        } else {
            self.record_guard_omission(name);
            None
        }
    }
}
