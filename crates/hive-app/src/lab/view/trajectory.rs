//! Retained trajectory frames, bounded LRU observation cache, cancellable background
//! evaluation, and scrubber UI for inspecting multi-frame Extended XYZ trajectories.
use super::{Laboratory, Work};
use crate::lab::reading::Reading;
use crate::lab::study::Observation;
use crate::lab::worker::{self, Job};
use crate::ui::{
    glass,
    i18n::{Msg, UiLang},
    theme::{accent, accent_dim, wash},
};
use egui::{Key, Modifiers, RichText, Slider, Stroke, Ui};
use hive_analytics::ThermoHistory;
use hive_core::{ParticleSnapshot, SimulationConfig};
use std::collections::VecDeque;
use std::sync::Arc;

mod series_ui;
mod summary;
use summary::SummaryScanJob;

pub(super) const TRAJECTORY_CACHE_CAPACITY: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct TrajectoryKey {
    pub gen: u64,
    pub frame_idx: usize,
    pub reference_idx: Option<usize>,
}

pub(super) struct TrajectoryCache {
    capacity: usize,
    entries: VecDeque<(TrajectoryKey, Arc<Observation>)>,
}

impl Default for TrajectoryCache {
    fn default() -> Self {
        Self::new(TRAJECTORY_CACHE_CAPACITY)
    }
}

impl TrajectoryCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: VecDeque::with_capacity(capacity.max(1)),
        }
    }

    pub fn peek(&self, key: TrajectoryKey) -> Option<&Observation> {
        self.entries
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, obs)| obs.as_ref())
    }

    pub fn get_arc(&mut self, key: TrajectoryKey) -> Option<Arc<Observation>> {
        let pos = self.entries.iter().position(|(k, _)| *k == key)?;
        let entry = self.entries.remove(pos)?;
        let obs = entry.1.clone();
        self.entries.push_back(entry);
        Some(obs)
    }

    pub fn insert(&mut self, key: TrajectoryKey, obs: Arc<Observation>) {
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

#[derive(Default)]
pub(super) struct TrajectoryState {
    pub frames: Vec<Arc<ParticleSnapshot>>,
    pub thermo_history: ThermoHistory,
    pub source_path: Option<String>,
    pub summaries: Vec<Option<Reading>>,
    pub summary_done: usize,
    pub summary_scan: Option<SummaryScanJob>,
    pub summary_scan_gen: Option<u64>,
    pub active_idx: usize,
    pub reference_idx: Option<usize>,
    pub gen: u64,
    pub cache: TrajectoryCache,
    pub last_obs: Option<Arc<Observation>>,
    pub slider_focused: bool,
}

impl TrajectoryState {
    pub fn load(
        &mut self,
        frames: Vec<Arc<ParticleSnapshot>>,
        thermo_history: ThermoHistory,
        source_path: Option<String>,
        initial_obs: Arc<Observation>,
        cfg: &SimulationConfig,
    ) {
        self.summary_scan = None;
        self.summary_scan_gen = None;
        self.frames = frames;
        self.thermo_history = thermo_history;
        self.source_path = source_path;
        self.summaries = vec![None; self.frames.len()];
        self.summary_done = 0;
        self.active_idx = self.frames.len().saturating_sub(1);
        self.reference_idx = (self.frames.len() >= 2).then_some(0);
        self.gen = self.gen.wrapping_add(1);
        self.cache.clear();
        self.slider_focused = false;
        if !self.frames.is_empty() {
            let key = self.active_key();
            self.cache.insert(key, Arc::clone(&initial_obs));
            self.seed_summary_from_obs(self.active_idx, &initial_obs, cfg);
            self.last_obs = Some(initial_obs);
        } else {
            self.last_obs = None;
        }
    }

    pub fn clear(&mut self) {
        self.summary_scan = None;
        self.summary_scan_gen = None;
        self.frames.clear();
        self.thermo_history.clear();
        self.source_path = None;
        self.summaries.clear();
        self.summary_done = 0;
        self.active_idx = 0;
        self.reference_idx = None;
        self.gen = self.gen.wrapping_add(1);
        self.cache.clear();
        self.last_obs = None;
        self.slider_focused = false;
    }

    pub fn invalidate_cache(&mut self) {
        self.summary_scan = None;
        self.summary_scan_gen = None;
        self.gen = self.gen.wrapping_add(1);
        self.cache.clear();
        self.summaries.fill(None);
        self.summary_done = 0;
    }

    pub fn is_active(&self) -> bool {
        !self.frames.is_empty()
    }

    pub fn is_multi_frame(&self) -> bool {
        self.frames.len() >= 2
    }

    pub fn clamp_index(&self, idx: usize) -> usize {
        if self.frames.is_empty() {
            0
        } else {
            idx.min(self.frames.len() - 1)
        }
    }

    pub fn active_key(&self) -> TrajectoryKey {
        TrajectoryKey {
            gen: self.gen,
            frame_idx: self.active_idx,
            reference_idx: self.reference_idx,
        }
    }

    pub fn active_snapshot(&self) -> Option<Arc<ParticleSnapshot>> {
        self.frames.get(self.active_idx).cloned()
    }

    pub fn reference_snapshot(&self) -> Option<Arc<ParticleSnapshot>> {
        self.reference_idx
            .and_then(|idx| self.frames.get(idx))
            .cloned()
    }

    pub fn active_or_last_obs(&mut self) -> Option<Arc<Observation>> {
        if !self.is_active() {
            return None;
        }
        let key = self.active_key();
        if let Some(obs) = self.cache.get_arc(key) {
            self.last_obs = Some(Arc::clone(&obs));
            return Some(obs);
        }
        self.last_obs.clone()
    }
}

impl Laboratory {
    pub(super) fn cancel_trajectory_job(&mut self) {
        if matches!(self.job, Some((Work::Trajectory(_), _))) {
            self.job = None;
        }
    }

    pub(super) fn is_trajectory_job_active(&self) -> bool {
        matches!(self.job, Some((Work::Trajectory(_), _)))
    }

    pub(super) fn finish_trajectory_frame(
        &mut self,
        key: TrajectoryKey,
        observation: Box<Observation>,
    ) {
        if key.gen != self.trajectory.gen || !self.trajectory.is_active() {
            return;
        }
        let obs = Arc::from(*observation);
        self.trajectory.cache.insert(key, Arc::clone(&obs));
        self.trajectory
            .seed_summary_from_obs(key.frame_idx, &obs, &self.cfg);
        if key == self.trajectory.active_key() {
            self.trajectory.last_obs = Some(obs);
            self.obs_version = self.obs_version.wrapping_add(1);
            self.clear_selection();
            self.cursor_obs_version = self.obs_version;
            self.analysis_changed = false;
        }
    }

    pub(super) fn select_trajectory_frame(&mut self, ctx: &egui::Context, idx: usize) {
        if !self.trajectory.is_active() {
            return;
        }
        let target = self.trajectory.clamp_index(idx);
        let key = TrajectoryKey {
            gen: self.trajectory.gen,
            frame_idx: target,
            reference_idx: self.trajectory.reference_idx,
        };
        if target == self.trajectory.active_idx && self.trajectory.cache.peek(key).is_some() {
            return;
        }
        self.trajectory.active_idx = target;
        if let Some(obs) = self.trajectory.cache.get_arc(key) {
            self.cancel_trajectory_job();
            self.trajectory.last_obs = Some(obs);
            self.obs_version = self.obs_version.wrapping_add(1);
            self.clear_selection();
            self.cursor_obs_version = self.obs_version;
            return;
        }
        self.ensure_active_trajectory_frame(ctx);
    }

    pub(super) fn set_trajectory_reference(&mut self, ctx: &egui::Context, ref_idx: usize) {
        if !self.trajectory.is_multi_frame() {
            return;
        }
        let target = self.trajectory.clamp_index(ref_idx);
        if self.trajectory.reference_idx == Some(target) {
            return;
        }
        self.trajectory.reference_idx = Some(target);
        self.trajectory.invalidate_cache();
        self.ensure_active_trajectory_frame(ctx);
        self.ensure_trajectory_summary_scan(ctx);
    }

    pub(super) fn invalidate_trajectory_and_recompute(&mut self, ctx: &egui::Context) {
        if !self.trajectory.is_active() || self.show_example {
            return;
        }
        self.trajectory.invalidate_cache();
        self.analysis_changed = false;
        self.ensure_active_trajectory_frame(ctx);
        self.ensure_trajectory_summary_scan(ctx);
    }

    pub(super) fn ensure_active_trajectory_frame(&mut self, ctx: &egui::Context) {
        if !self.trajectory.is_active() || self.show_example || self.dialogs.has_active() {
            return;
        }
        let key = self.trajectory.active_key();
        if self.trajectory.cache.peek(key).is_some() {
            return;
        }
        match &self.job {
            Some((Work::Trajectory(active_key), _)) if *active_key == key => return,
            Some((Work::Trajectory(_), _)) => {
                // Cancel stale frame evaluation so rapid scrubbing stays responsive.
                self.job = None;
            }
            Some(_) => return,
            None => {}
        }
        let Some(frame) = self.trajectory.active_snapshot() else {
            return;
        };
        let reference = self.trajectory.reference_snapshot();
        let plan = self.plan.clone();
        match Job::spawn(ctx, move |_| {
            worker::captured(&frame, reference.as_deref(), &plan)
        }) {
            Ok(job) => {
                self.job = Some((Work::Trajectory(key), job));
                self.error = None;
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum TrajectoryAction {
    None,
    SelectFrame(usize),
    SetReference(usize),
}

impl TrajectoryState {
    pub fn show_scrubber(&mut self, ui: &mut Ui, l: UiLang, computing: bool) -> TrajectoryAction {
        self.slider_focused = false;
        if !self.is_multi_frame() {
            return TrajectoryAction::None;
        }
        let total = self.frames.len();
        let active = self.active_idx.min(total - 1);
        let step = self.frames[active].step;
        let ref_idx = self.reference_idx;
        let mut action = TrajectoryAction::None;

        egui::Frame::new()
            .fill(wash(12))
            .corner_radius(8)
            .inner_margin(egui::Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add_enabled(active > 0, egui::Button::new(l.tr(Msg::Prev)))
                        .clicked()
                    {
                        action = TrajectoryAction::SelectFrame(active.saturating_sub(1));
                    }
                    let mut one_based = active + 1;
                    let slider = ui.add(
                        Slider::new(&mut one_based, 1..=total)
                            .show_value(false)
                            .clamping(egui::SliderClamping::Always),
                    );
                    glass::a11y_name(&slider, l.tr(Msg::LabFrame));
                    self.slider_focused = slider.has_focus();
                    if slider.changed() {
                        action = TrajectoryAction::SelectFrame(one_based.saturating_sub(1));
                    }
                    if ui
                        .add_enabled(active + 1 < total, egui::Button::new(l.tr(Msg::Next)))
                        .clicked()
                    {
                        action = TrajectoryAction::SelectFrame((active + 1).min(total - 1));
                    }
                    ui.label(
                        RichText::new(format!(
                            "{} {} / {} · {} {}",
                            l.tr(Msg::LabFrame),
                            active + 1,
                            total,
                            l.tr(Msg::Step),
                            step
                        ))
                        .monospace()
                        .size(12.),
                    );
                    if computing {
                        ui.spinner();
                        ui.ctx()
                            .request_repaint_after(std::time::Duration::from_millis(35));
                    }
                    if let Some(r_idx) = ref_idx {
                        let ref_step = self.frames[r_idx].step;
                        ui.label(
                            RichText::new(format!(
                                "{} {} ({} {})",
                                l.tr(Msg::LabRefFrame),
                                r_idx + 1,
                                l.tr(Msg::Step),
                                ref_step
                            ))
                            .size(12.)
                            .color(accent()),
                        );
                    }
                    let is_pinned = ref_idx == Some(active);
                    if ui
                        .add_enabled(
                            !is_pinned,
                            egui::Button::new(l.tr(Msg::LabPinReference))
                                .fill(accent_dim())
                                .stroke(Stroke::new(1., accent())),
                        )
                        .clicked()
                    {
                        action = TrajectoryAction::SetReference(active);
                    }
                    if ref_idx != Some(0) && ui.button(l.tr(Msg::LabResetReference)).clicked() {
                        action = TrajectoryAction::SetReference(0);
                    }
                });
            });
        action
    }
}

impl Laboratory {
    pub(super) fn apply_trajectory_action(
        &mut self,
        ctx: &egui::Context,
        action: TrajectoryAction,
    ) {
        match action {
            TrajectoryAction::None => {}
            TrajectoryAction::SelectFrame(idx) => self.select_trajectory_frame(ctx, idx),
            TrajectoryAction::SetReference(r_idx) => self.set_trajectory_reference(ctx, r_idx),
        }
    }

    pub(super) fn handle_trajectory_keys(&mut self, ctx: &egui::Context) {
        if self.scan
            || self.show_example
            || self.dialogs.has_active()
            || !self.trajectory.is_multi_frame()
            || self.trajectory.slider_focused
            || ctx.text_edit_focused()
            || egui::Popup::is_any_open(ctx)
        {
            return;
        }
        let delta = ctx.input_mut(|i| {
            if i.consume_key(Modifiers::NONE, Key::ArrowLeft) {
                Some(-1_isize)
            } else if i.consume_key(Modifiers::NONE, Key::ArrowRight) {
                Some(1_isize)
            } else {
                None
            }
        });
        let Some(delta) = delta else {
            return;
        };
        let target = if delta < 0 {
            self.trajectory.active_idx.saturating_sub(1)
        } else {
            self.trajectory.active_idx.saturating_add(1)
        };
        self.select_trajectory_frame(ctx, target);
    }
}
