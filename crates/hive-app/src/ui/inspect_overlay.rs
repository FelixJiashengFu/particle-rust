//! The particle inspector: a glass card at the top left of the viewport with the live state of
//! the selected particle, a Follow toggle and a close button.

use egui::{Align2, Color32, Id, Pos2, RichText, Vec2};
use hive_analytics::{ClusterResult, OrderMetrics};
use hive_core::ParticleSnapshot;
use hive_gpu::InspectedParticle;

use crate::app_state::StudioState;
use crate::ui::glass::{self, GlassKind};
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::icons::{self, Icon};
use crate::ui::math::formula_styled;
use crate::ui::theme::{
    accent, accent_dim, compact_button, emerald, strong, text_muted, text_primary,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InspectAction {
    None,
    Close,
    ToggleFollow,
    PrevParticle,
    NextParticle,
    IsolateCluster(u32),
}

/// The order parameter of particle `orig_id`, looked up by id: the metrics were computed on an
/// earlier snapshot, whose particle order (and count, after spawning) may differ from now.
pub fn order_for(
    order: &OrderMetrics,
    order_orig_ids: &[u32],
    orig_id: u32,
    is_3d: bool,
) -> Option<(f32, f32)> {
    let idx = order_orig_ids.iter().position(|&id| id == orig_id)?;
    if is_3d {
        Some((
            *order.per_particle_q4.get(idx)?,
            *order.per_particle_q6.get(idx)?,
        ))
    } else {
        Some((
            *order.per_particle_psi4.get(idx)?,
            *order.per_particle_psi6.get(idx)?,
        ))
    }
}

struct InspectorData<'a> {
    sel_oid: u32,
    sp_name: &'a str,
    swatch: Color32,
    pos: [f32; 3],
    speed: f32,
    fmag: f32,
    pe: f32,
    local_n: f32,
    cluster_id: Option<u32>,
    cluster_str: String,
    order_str: String,
}

#[allow(clippy::too_many_arguments)]
fn resolve_inspector_data<'a>(
    state: &'a StudioState,
    live_particle: Option<&InspectedParticle>,
    snapshot: Option<&'a ParticleSnapshot>,
    order: Option<&OrderMetrics>,
    order_orig_ids: &[u32],
    clusters: Option<&ClusterResult>,
) -> Option<InspectorData<'a>> {
    let lang = state.chrome.lang;
    let sel_oid = state.tool.selected_orig_id?;
    let is_3d = state.sim.effective_config().simulation.three_dimensions;
    let (type_id, pos, vel, frc, pe, local_n) =
        if let Some(lp) = live_particle.filter(|p| p.orig_id == sel_oid) {
            let (p, a) = (&lp.particle, &lp.aux);
            (
                p.meta[0] as usize,
                [p.pos_radius[0], p.pos_radius[1], p.pos_radius[2]],
                [p.vel_inv_mass[0], p.vel_inv_mass[1], p.vel_inv_mass[2]],
                [p.force_pot[0], p.force_pot[1], p.force_pot[2]],
                p.force_pot[3],
                a.unwrapped_local[3],
            )
        } else {
            let snap = snapshot?;
            let idx = snap.orig_ids.iter().position(|&oid| oid == sel_oid)?;
            (
                snap.types.get(idx).copied().unwrap_or(0) as usize,
                snap.positions[idx],
                snap.velocities[idx],
                snap.forces[idx],
                snap.potential_energies.get(idx).copied().unwrap_or(0.0),
                snap.local_counts.get(idx).copied().unwrap_or(0.0),
            )
        };
    let sp_name = state
        .sim
        .effective_config()
        .particles
        .get(type_id)
        .map(|s| s.name.as_str())
        .or_else(|| {
            snapshot
                .and_then(|s| s.species_names.get(type_id))
                .map(String::as_str)
        })
        .unwrap_or("?");
    let speed = (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]).sqrt();
    let fmag = (frc[0] * frc[0] + frc[1] * frc[1] + frc[2] * frc[2]).sqrt();
    let (cluster_id, cluster_str) = if let Some(cl) = clusters {
        match cl.assignments_by_orig_id.get(sel_oid as usize).copied() {
            Some(c) if c >= 0 => (Some(c as u32), format!("#{c}")),
            _ => (None, lang.tr(Msg::Noise).to_string()),
        }
    } else {
        (None, "–".to_string())
    };
    let order_str = match order.and_then(|o| order_for(o, order_orig_ids, sel_oid, is_3d)) {
        Some((a, b)) if is_3d => format!(r"q_4 = {a:.3}\quad q_6 = {b:.3}"),
        Some((a, b)) => format!(r"ψ_4 = {a:.3}\quad ψ_6 = {b:.3}"),
        None => "–".to_string(),
    };
    let sp_color = state
        .sim
        .effective_config()
        .species_def(type_id)
        .map(|d| d.color_rgba())
        .unwrap_or([1.0, 1.0, 1.0, 1.0]);
    let swatch = Color32::from_rgb(
        (sp_color[0] * 255.0) as u8,
        (sp_color[1] * 255.0) as u8,
        (sp_color[2] * 255.0) as u8,
    );
    Some(InspectorData {
        sel_oid,
        sp_name,
        swatch,
        pos,
        speed,
        fmag,
        pe,
        local_n,
        cluster_id,
        cluster_str,
        order_str,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn show_inspector(
    ctx: &egui::Context,
    anchor: Pos2,
    max_width: f32,
    state: &StudioState,
    live_particle: Option<&InspectedParticle>,
    snapshot: Option<&ParticleSnapshot>,
    order: Option<&OrderMetrics>,
    order_orig_ids: &[u32],
    clusters: Option<&ClusterResult>,
) -> InspectAction {
    let Some(data) = resolve_inspector_data(
        state,
        live_particle,
        snapshot,
        order,
        order_orig_ids,
        clusters,
    ) else {
        return InspectAction::None;
    };
    let lang = state.chrome.lang;
    let mut action = InspectAction::None;
    let card_width = 292.0_f32.min(max_width.max(180.0));

    glass::floating(
        ctx,
        Id::unique("particle_inspector"),
        Align2::LEFT_TOP,
        anchor,
        GlassKind::Panel,
        Some(18.0),
        egui::Margin::symmetric(14, 10),
        1.0,
        |ui| {
            ui.set_width(card_width);
            action = inspector_header(
                ui,
                lang,
                state.chrome.single_key_shortcuts,
                state.runtime.follow_selected,
                &data,
            );
            ui.add_space(4.0);
            let grid_action = inspector_grid(ui, lang, state.filters.isolate_cluster_id, &data);
            if grid_action != InspectAction::None {
                action = grid_action;
            }
            if state.runtime.follow_selected {
                ui.label(
                    RichText::new(lang.tr(Msg::CameraIsFollowing))
                        .size(11.0)
                        .color(accent()),
                );
            }
            let follow_status = if state.runtime.follow_selected {
                lang.tr(Msg::CameraIsFollowing)
            } else {
                ""
            };
            glass::a11y_live_status(
                ui,
                Id::unique("particle_inspector_follow_status"),
                follow_status,
            );
        },
    );
    action
}

fn inspector_header(
    ui: &mut egui::Ui,
    lang: UiLang,
    shortcut_mode: crate::app_state::SingleKeyShortcutMode,
    follow_selected: bool,
    data: &InspectorData<'_>,
) -> InspectAction {
    let mut action = InspectAction::None;
    ui.horizontal(|ui| {
        let (dot, _) = ui.allocate_exact_size(Vec2::splat(12.0), egui::Sense::hover());
        ui.painter().circle_filled(dot.center(), 5.5, data.swatch);
        let title = match lang {
            UiLang::Zh => format!("粒子 #{} · {}", data.sel_oid, data.sp_name),
            UiLang::En => format!("Particle #{} · {}", data.sel_oid, data.sp_name),
            UiLang::Fr => format!("Particule n° {} · {}", data.sel_oid, data.sp_name),
            UiLang::De => format!("Teilchen Nr. {} · {}", data.sel_oid, data.sp_name),
            UiLang::Uk => format!("Частинка №{} · {}", data.sel_oid, data.sp_name),
        };
        let buttons_w = 4.0 * 24.0 + 28.0;
        let title_w = (ui.available_width() - buttons_w).max(40.0);
        ui.add_sized(
            Vec2::new(title_w, 22.0),
            egui::Label::new(RichText::new(&title).strong().size(13.5).color(strong())).truncate(),
        )
        .on_hover_text(&title);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let close_tip = lang.tr(Msg::DeselectEsc);
            if glass::icon_button(ui, 24.0, false, close_tip, |p, r, c| {
                icons::paint(p, Icon::Close, r, c)
            })
            .on_hover_text(close_tip)
            .clicked()
            {
                action = InspectAction::Close;
            }
            let follow_tip = if shortcut_mode == crate::app_state::SingleKeyShortcutMode::Enabled {
                lang.tr(Msg::CameraFollowsG).to_string()
            } else {
                shortcut_mode.format_tooltip(lang.tr(Msg::FollowTheSelectedParticle), "G")
            };
            if glass::icon_button(ui, 24.0, follow_selected, &follow_tip, |p, r, c| {
                icons::paint(p, Icon::Follow, r, c)
            })
            .on_hover_text(&follow_tip)
            .clicked()
            {
                action = InspectAction::ToggleFollow;
            }
            let next_tip = if shortcut_mode == crate::app_state::SingleKeyShortcutMode::Enabled {
                lang.tr(Msg::NextParticleShort).to_string()
            } else {
                shortcut_mode.format_tooltip(lang.tr(Msg::SelectNextParticle), "N")
            };
            if glass::icon_button(ui, 24.0, false, &next_tip, |p, r, c| {
                icons::paint(p, Icon::ChevronRight, r, c)
            })
            .on_hover_text(&next_tip)
            .clicked()
            {
                action = InspectAction::NextParticle;
            }
            let prev_tip = if shortcut_mode == crate::app_state::SingleKeyShortcutMode::Enabled {
                lang.tr(Msg::PreviousParticleShort).to_string()
            } else {
                shortcut_mode.format_tooltip(lang.tr(Msg::SelectPreviousParticle), "Shift+N")
            };
            if glass::icon_button(ui, 24.0, false, &prev_tip, |p, r, c| {
                icons::paint(p, Icon::ChevronLeft, r, c)
            })
            .on_hover_text(&prev_tip)
            .clicked()
            {
                action = InspectAction::PrevParticle;
            }
        });
    });
    action
}

fn inspector_grid(
    ui: &mut egui::Ui,
    lang: UiLang,
    isolated_cluster: Option<u32>,
    data: &InspectorData<'_>,
) -> InspectAction {
    let mut action = InspectAction::None;
    let key = |s: &str| RichText::new(s.to_string()).size(11.5).color(text_muted());
    let val = |s: String| {
        RichText::new(s)
            .size(11.5)
            .monospace()
            .color(text_primary())
    };
    egui::Grid::new("inspector_grid")
        .num_columns(2)
        .spacing([12.0, 3.0])
        .show(ui, |ui| {
            ui.label(key(lang.tr(Msg::ParticlePosition)));
            ui.label(val(format!(
                "{:.2}, {:.2}, {:.2}",
                data.pos[0], data.pos[1], data.pos[2]
            )));
            ui.end_row();
            ui.label(key(lang.tr(Msg::Velocity)));
            formula_styled(
                ui,
                &format!("|v| = {:.3}", data.speed),
                13.0,
                text_primary(),
            );
            ui.end_row();
            ui.label(key(lang.tr(Msg::Force)));
            formula_styled(ui, &format!("|F| = {:.2}", data.fmag), 13.0, text_primary());
            ui.end_row();
            ui.label(key(lang.tr(Msg::Potential)));
            ui.label(val(format!("{:.4}", data.pe)));
            ui.end_row();
            ui.label(key(lang.tr(Msg::Neighbours)));
            ui.label(val(format!("{:.2}", data.local_n)));
            ui.end_row();
            ui.label(key(lang.tr(Msg::Cluster)));
            if let Some(cid) = data.cluster_id {
                ui.horizontal(|ui| {
                    ui.label(val(data.cluster_str.clone()));
                    let is_isolated = isolated_cluster == Some(cid);
                    let resp = if is_isolated {
                        ui.add(
                            egui::Button::new(
                                RichText::new(lang.tr(Msg::IsolateClusterShort))
                                    .size(11.5)
                                    .color(accent()),
                            )
                            .fill(accent_dim())
                            .corner_radius(egui::CornerRadius::same(7)),
                        )
                    } else {
                        compact_button(ui, lang.tr(Msg::IsolateClusterShort))
                    };
                    if resp.on_hover_text(lang.tr(Msg::IsolateCluster)).clicked() {
                        action = InspectAction::IsolateCluster(cid);
                    }
                });
            } else {
                ui.label(val(data.cluster_str.clone()));
            }
            ui.end_row();
            ui.label(key(lang.tr(Msg::Order)));
            formula_styled(ui, &data.order_str, 13.0, emerald());
            ui.end_row();
        });
    action
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_lookup_uses_ids_not_indices() {
        let order = OrderMetrics {
            per_particle_psi4: vec![0.1, 0.2, 0.3],
            per_particle_psi6: vec![0.4, 0.5, 0.6],
            ..Default::default()
        };
        // Computed on a snapshot holding particles 0, 1 and 5 (2..=4 were spawned later).
        let ids = [0, 1, 5];
        assert_eq!(order_for(&order, &ids, 5, false), Some((0.3, 0.6)));
        assert_eq!(order_for(&order, &ids, 2, false), None);
    }

    #[test]
    fn inspector_follow_status_emits_polite_accesskit_live_region() {
        let preset = &hive_core::builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
        let sim = hive_core::CpuSimulation::new(state.sim.effective_config(), 1);
        let snap = sim.snapshot();
        state.tool.selected_orig_id = Some(snap.orig_ids[0]);
        state.runtime.follow_selected = false;

        let ctx = egui::Context::default();
        ctx.enable_accesskit();

        let run_frame = |state: &StudioState| {
            let mut out = ctx.run_ui(Default::default(), |ui| {
                let _ = show_inspector(
                    ui.ctx(),
                    Pos2::new(20.0, 20.0),
                    292.0,
                    state,
                    None,
                    Some(&snap),
                    None,
                    &[],
                    None,
                );
            });
            out.textures_delta.clear();
            out.platform_output
                .accesskit_update
                .expect("accesskit update")
        };

        // Warm up Area sizing pass + verify persistent Status node is mounted empty first.
        let _ = run_frame(&state);
        let up_idle = run_frame(&state);
        let idle_status = up_idle
            .nodes
            .iter()
            .find(|(_, n)| n.role() == egui::accesskit::Role::Status)
            .map(|(_, n)| n)
            .expect("persistent Status node when follow is off");
        assert_eq!(idle_status.live(), Some(egui::accesskit::Live::Polite));
        assert!(idle_status.is_live_atomic());
        assert_eq!(idle_status.label(), Some(""));

        // Enable camera follow -> updates polite live region without stealing focus.
        state.runtime.follow_selected = true;
        let up_follow = run_frame(&state);
        let follow_status = up_follow
            .nodes
            .iter()
            .find(|(_, n)| n.role() == egui::accesskit::Role::Status)
            .map(|(_, n)| n)
            .expect("Status node when follow is on");
        assert_eq!(follow_status.live(), Some(egui::accesskit::Live::Polite));
        assert!(follow_status.is_live_atomic());
        assert_eq!(
            follow_status.label(),
            Some(UiLang::En.tr(Msg::CameraIsFollowing))
        );
    }

    #[test]
    fn clicking_cluster_isolate_button_returns_isolate_action() {
        let preset = &hive_core::builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("preset");
        state.tool.selected_orig_id = Some(0);
        state.visuals.color_mode = crate::choices::ColorModeChoice::Speed;
        let snap = crate::studio::sim_backend::mock::MockSimBackend::snapshot_for_config(
            state.sim.effective_config(),
            4,
            0,
        );
        let clusters = ClusterResult {
            assignments_by_orig_id: vec![2, 0, -1, 1],
            sizes: vec![1, 1, 1],
            num_clusters: 3,
            noise_count: 1,
            size_histogram: vec![(1, 3)],
            mean_size: 1.0,
            largest_cluster: 1,
        };

        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let run = |events: Vec<egui::Event>| -> (egui::FullOutput, InspectAction) {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    Pos2::ZERO,
                    Vec2::new(640.0, 480.0),
                )),
                events,
                ..Default::default()
            };
            let mut act = InspectAction::None;
            let mut out = ctx.run_ui(input, |_ui| {
                act = show_inspector(
                    &ctx,
                    Pos2::new(16.0, 16.0),
                    292.0,
                    &state,
                    None,
                    Some(&snap),
                    None,
                    &[],
                    Some(&clusters),
                );
            });
            out.textures_delta.clear();
            (out, act)
        };

        // Warmup frames so floating Area settles and populates AccessKit nodes.
        let _ = run(vec![]);
        let (out, _) = run(vec![]);
        let ppp = out.pixels_per_point;
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit update");
        let (_, btn) = update
            .nodes
            .iter()
            .find(|(_, n)| n.role() == egui::Role::Button && n.label() == Some("Isolate"))
            .expect("missing Isolate button");
        let b = btn.bounds().expect("Isolate button bounds");
        let pos = Pos2::new(
            ((b.x0 + b.x1) * 0.5) as f32 / ppp,
            ((b.y0 + b.y1) * 0.5) as f32 / ppp,
        );
        let (_, act) = run(vec![
            egui::Event::PointerMoved(pos),
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            },
        ]);
        assert_eq!(act, InspectAction::IsolateCluster(2));
        assert_eq!(
            state.visuals.color_mode,
            crate::choices::ColorModeChoice::Speed
        );
    }
}
