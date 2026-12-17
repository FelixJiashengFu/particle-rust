//! Mixing-history hydration for Extended XYZ trajectories.

use std::sync::Arc;

use hive_core::{ParticleSnapshot, SimulationConfig};

use super::{OrderHydrationPolicy, TrajectoryHydrationOptions};
use crate::mixing::{mixing_snapshot, MixingFrame};
use crate::pipeline::{AnalyticsParams, DEFAULT_MAX_HEAVY_PARTICLES};

pub(super) fn hydrate_mixing_history(
    frames: &[Arc<ParticleSnapshot>],
    config: &SimulationConfig,
    options: &TrajectoryHydrationOptions<'_>,
) -> (Vec<MixingFrame>, Option<f32>) {
    if config.species_count() < 2 {
        return (Vec::new(), None);
    }
    let cutoff = options.mixing_cutoff.or_else(|| {
        AnalyticsParams::for_config(config)
            .materials
            .map(|m| m.cutoff)
    });
    let Some(cutoff) = cutoff.filter(|c| c.is_finite() && *c > 0.0) else {
        return (Vec::new(), None);
    };
    let max_heavy = match options.order_policy {
        OrderHydrationPolicy::EmbeddedOrRecompute {
            max_heavy_particles,
        } => max_heavy_particles,
        OrderHydrationPolicy::EmbeddedOnly | OrderHydrationPolicy::Skip => {
            DEFAULT_MAX_HEAVY_PARTICLES
        }
    };
    let mut history = Vec::new();
    for frame in frames {
        if frame.len() > max_heavy || frame.species_names.len() < 2 {
            continue;
        }
        if let Ok(mix) = mixing_snapshot(frame, cutoff) {
            if history
                .last()
                .is_none_or(|p: &MixingFrame| mix.time > p.time + 1e-12)
            {
                history.push(mix);
            }
            if let Some(cap) = options.mixing_history_capacity {
                if history.len() > cap {
                    let excess = history.len() - cap;
                    history.drain(0..excess);
                }
            }
        }
    }
    (history, Some(cutoff))
}
