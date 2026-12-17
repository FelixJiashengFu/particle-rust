//! Bounded LRU cache and Laboratory helpers for deterministic on-demand frame replay.
use super::super::{
    export::ExportTarget,
    reading::Trial,
    study::{Condition, Observation, Study},
};
use super::{Laboratory, Work};
use crate::lab::worker::{self, Job};
use std::collections::VecDeque;
use std::sync::Arc;

pub(super) const REPLAY_CACHE_CAPACITY: usize = 16;

pub(super) fn num(v: Option<f64>) -> String {
    match v {
        Some(x) if !x.is_finite() => "—".to_owned(),
        Some(0.) => "0".to_owned(),
        Some(x) if x.abs() < 0.001 || x.abs() >= 1e5 => format!("{x:.3e}"),
        Some(x) => format!("{x:.5}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_owned(),
        None => "—".to_owned(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct ReplayKey {
    pub study_gen: u64,
    pub case: usize,
    pub seed: u64,
    pub step: u64,
}

pub(super) struct ObservationCache {
    capacity: usize,
    entries: VecDeque<(ReplayKey, Arc<Observation>)>,
}

impl Default for ObservationCache {
    fn default() -> Self {
        Self::new(REPLAY_CACHE_CAPACITY)
    }
}

impl ObservationCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: VecDeque::with_capacity(capacity.max(1)),
        }
    }

    pub fn peek(&self, key: ReplayKey) -> Option<&Observation> {
        self.entries
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, obs)| obs.as_ref())
    }

    pub fn get_arc(&mut self, key: ReplayKey) -> Option<Arc<Observation>> {
        let pos = self.entries.iter().position(|(k, _)| *k == key)?;
        let entry = self.entries.remove(pos)?;
        let obs = entry.1.clone();
        self.entries.push_back(entry);
        Some(obs)
    }

    pub fn insert(&mut self, key: ReplayKey, obs: Arc<Observation>) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            self.entries.remove(pos);
        } else if self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back((key, obs));
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

impl Laboratory {
    pub(super) fn scan_plan_localized(
        &self,
        lang: crate::ui::i18n::UiLang,
    ) -> anyhow::Result<crate::lab::study::Plan> {
        use crate::lab::study::SweepAxis;
        use crate::ui::i18n::Msg;
        let mut plan = self.plan.clone();
        plan.seeds = self
            .seeds
            .replace('，', ",")
            .split(',')
            .map(|s| s.trim().parse::<u64>())
            .collect::<std::result::Result<_, _>>()
            .map_err(|_| anyhow::anyhow!("{}", lang.tr(Msg::LabBadSeeds)))?;
        crate::config_io::validate_unique_seeds(&plan.seeds, 16, "seeds")
            .map_err(|e| anyhow::anyhow!("{} ({e})", lang.tr(Msg::LabBadSeeds)))?;
        if let Some(axis) = self.sweep_axis.clone() {
            let [a, b] = self.range;
            anyhow::ensure!(
                a.is_finite() && b.is_finite() && (a - b).abs() > f32::EPSILON,
                "{}",
                lang.tr(Msg::LabScanRangeError)
            );
            plan.values = if matches!(axis, SweepAxis::DefectCount) {
                (0..self.points)
                    .map(|j| {
                        let raw = if j + 1 == self.points {
                            b
                        } else {
                            a + (b - a) * (j as f32 / (self.points - 1) as f32)
                        };
                        raw.round()
                    })
                    .collect()
            } else {
                (0..self.points)
                    .map(|j| {
                        if j + 1 == self.points {
                            b
                        } else {
                            a + (b - a) * (j as f32 / (self.points - 1) as f32)
                        }
                    })
                    .collect()
            };
            if axis.is_crystal() && self.can_edit_crystal() {
                let mut edit = self.edit.clone();
                if matches!(axis, SweepAxis::DefectCount) && edit.from.is_none() {
                    edit.from = self.cfg.species_names().into_iter().next();
                }
                plan.base_edit = Some(edit);
            }
            plan.set_sweep_axis(Some(axis));
        }
        Ok(plan)
    }

    pub(super) fn active_condition_seed(&self, c: &Condition) -> u64 {
        self.selected_seed
            .filter(|&seed| c.trials.iter().any(|t| t.seed == seed))
            .unwrap_or_else(|| c.trials[0].seed)
    }

    pub(super) fn active_trial<'a>(&self, c: &'a Condition) -> &'a Trial {
        let seed = self.active_condition_seed(c);
        c.trials
            .iter()
            .find(|t| t.seed == seed)
            .unwrap_or(&c.trials[0])
    }

    pub(super) fn active_sample_index(&self, trial: &Trial) -> usize {
        let last = trial.readings.len().saturating_sub(1);
        self.selected_sample.map_or(last, |idx| idx.min(last))
    }

    pub(super) fn active_selection(&self, c: &Condition) -> (u64, usize, u64) {
        let trial = self.active_trial(c);
        let sample_idx = self.active_sample_index(trial);
        let step = trial
            .readings
            .get(sample_idx)
            .map_or(c.example.map.step, |r| r.step);
        (trial.seed, sample_idx, step)
    }

    pub(super) fn is_default_example(&self, c: &Condition) -> bool {
        let (seed, _, step) = self.active_selection(c);
        seed == c.trials[0].seed && step == c.example.map.step
    }

    pub(super) fn active_replay_key(&self, c: &Condition) -> ReplayKey {
        let (seed, _, step) = self.active_selection(c);
        ReplayKey {
            study_gen: self.study_gen,
            case: self.case,
            seed,
            step,
        }
    }

    #[cfg(test)]
    pub(super) fn active_study_observation<'a>(
        &'a self,
        c: &'a Condition,
    ) -> Option<&'a Observation> {
        if self.is_default_example(c) {
            return Some(&c.example);
        }
        self.replay_cache.peek(self.active_replay_key(c))
    }

    pub(super) fn active_export_target(&self, study: &Study) -> ExportTarget {
        let Some(c) = study.conditions.get(self.case) else {
            return ExportTarget::default();
        };
        if self.is_default_example(c) {
            return ExportTarget::default();
        }
        let (seed, _, step) = self.active_selection(c);
        ExportTarget {
            seed: Some(seed),
            step: Some(step),
        }
    }

    pub(super) fn select_study_frame(
        &mut self,
        ctx: &egui::Context,
        case: usize,
        seed: u64,
        sample_idx: usize,
    ) {
        self.case = case;
        self.selected_seed = Some(seed);
        self.selected_sample = Some(sample_idx);
        self.show_example = true;
        self.model_changed = false;
        self.analysis_changed = false;
        self.scan = false;
        self.ruler.0.clear();
        self.obs_version = self.obs_version.wrapping_add(1);
        self.ensure_selected_replayed(ctx);
    }

    pub(super) fn ensure_selected_replayed(&mut self, ctx: &egui::Context) {
        if !self.show_example {
            return;
        }
        let Some(study) = self.last.as_ref() else {
            return;
        };
        let Some(c) = study.conditions.get(self.case) else {
            return;
        };
        if self.is_default_example(c) {
            return;
        }
        let key = self.active_replay_key(c);
        if self.replay_cache.peek(key).is_some() {
            return;
        }
        match &self.job {
            Some((Work::Replay(active_key), _)) if *active_key == key => return,
            Some((Work::Replay(_), _)) => {
                // Cancel stale replay so clicking a new (seed, step) responds immediately.
                self.job = None;
            }
            Some(_) => return,
            None => {}
        }
        let yaml = c.yaml.clone();
        let plan = study.plan.clone();
        match Job::spawn(ctx, move |progress| {
            worker::replay(&yaml, &plan, key.seed, key.step, progress)
        }) {
            Ok(job) => {
                self.job = Some((Work::Replay(key), job));
                self.error = None;
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hive_core::{find_preset, parse_yaml_config};

    fn dummy_obs() -> Arc<Observation> {
        let cfg = parse_yaml_config(find_preset("21").unwrap().yaml).unwrap();
        let plan = crate::lab::study::Plan::new(&cfg);
        let snap = hive_core::CpuSimulation::new(&cfg, 7).snapshot();
        Arc::new(Observation::from_snapshot(&snap, None, &plan).unwrap())
    }

    #[test]
    fn observation_cache_evicts_least_recently_used_entry() {
        let mut cache = ObservationCache::new(2);
        let obs = dummy_obs();
        let k1 = ReplayKey {
            study_gen: 1,
            case: 0,
            seed: 17,
            step: 4,
        };
        let k2 = ReplayKey {
            study_gen: 1,
            case: 0,
            seed: 42,
            step: 4,
        };
        let k3 = ReplayKey {
            study_gen: 1,
            case: 0,
            seed: 73,
            step: 4,
        };
        cache.insert(k1, obs.clone());
        cache.insert(k2, obs.clone());
        assert_eq!(cache.len(), 2);
        cache.insert(k3, obs);
        assert_eq!(cache.len(), 2);
        assert!(cache.peek(k1).is_none(), "oldest key should be evicted");
        assert!(cache.peek(k2).is_some());
        assert!(cache.peek(k3).is_some());
    }
}
