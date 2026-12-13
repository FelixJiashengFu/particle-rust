use egui::{CornerRadius, Id, Key, Modifiers, Pos2, Rect, RichText, Sense, Ui, Vec2};

use crate::actions::StudioAction;
use crate::app_state::StudioState;
use crate::ui::glass::{self, GlassKind, SPRING_PANEL, SPRING_SLIDE};
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::icons::{self, Icon};
use crate::ui::theme::{accent, strong, text_muted, text_primary, text_secondary, wash};

use super::catalog::entries;
use super::search::{search, trap_modal_focus, PaletteEntry, PaletteState};

const ROW: f32 = 34.0;
pub(super) const MAX_ROWS: usize = 9;

/// Shows the palette when open; returns the action chosen this frame.
pub fn show_palette(
    ctx: &egui::Context,
    screen: Rect,
    palette: &mut PaletteState,
    state: &StudioState,
) -> StudioAction {
    let id = Id::unique("command_palette");
    let shown = glass::spring(
        ctx,
        id.with("shown"),
        if palette.open { 1.0 } else { 0.0 },
        SPRING_PANEL,
    );
    if !palette.open && shown < 0.01 {
        return StudioAction::None;
    }
    let lang = state.chrome.lang;
    let all = entries(state);
    let found = search(&all, &palette.query);
    if let Some(early) = handle_palette_keys(ctx, palette, &found) {
        return early;
    }
    palette.cursor = palette.cursor.min(found.len().saturating_sub(1));

    let rows = found.len().clamp(1, MAX_ROWS);
    let width = 580.0_f32.min(screen.width() - 40.0);
    let height = 62.0 + rows as f32 * ROW + 12.0;
    let top = screen.top() + screen.height() * 0.14 + (1.0 - shown) * 16.0;
    let rect = Rect::from_min_size(
        Pos2::new(screen.center().x - width * 0.5, top),
        Vec2::new(width, height),
    );
    let mut chosen = StudioAction::None;
    let mut close = false;
    let mut focus_ring = Vec::with_capacity(1 + rows);

    let card_resp = glass::card(
        ctx,
        id,
        egui::Order::Foreground,
        rect,
        22.0,
        GlassKind::Panel,
        shown,
        egui::Margin::symmetric(14, 12),
        |ui| {
            palette_search_bar(ui, palette, lang, &mut focus_ring);
            ui.add_space(6.0);
            palette_results_list(
                ui,
                ctx,
                id,
                palette,
                &found,
                rows,
                shown,
                lang,
                &mut focus_ring,
                &mut chosen,
                &mut close,
            );
        },
    );

    if palette.open
        && ctx.input(|i| {
            i.pointer.any_click() && i.pointer.interact_pos().is_some_and(|p| !rect.contains(p))
        })
    {
        close = true;
    }
    if close {
        palette.close(ctx);
    } else if palette.open {
        trap_modal_focus(ctx, card_resp.response.layer_id, &focus_ring);
    }
    chosen
}

fn handle_palette_keys(
    ctx: &egui::Context,
    palette: &mut PaletteState,
    found: &[PaletteEntry],
) -> Option<StudioAction> {
    if !palette.open {
        return None;
    }
    // Prevent egui's built-in focus navigation from shifting focus before `trap_modal_focus`.
    ctx.memory_mut(|m| m.move_focus(egui::FocusDirection::None));
    let (down, up, enter, escape) = ctx.input_mut(|i| {
        (
            i.consume_key(Modifiers::NONE, Key::ArrowDown),
            i.consume_key(Modifiers::NONE, Key::ArrowUp),
            i.consume_key(Modifiers::NONE, Key::Enter),
            i.consume_key(Modifiers::NONE, Key::Escape),
        )
    });
    if escape {
        palette.close(ctx);
        return Some(StudioAction::None);
    }
    if down {
        palette.cursor = (palette.cursor + 1).min(found.len().saturating_sub(1));
    }
    if up {
        palette.cursor = palette.cursor.saturating_sub(1);
    }
    if enter {
        if let Some(e) = found.get(palette.cursor) {
            palette.close(ctx);
            return Some(e.action);
        }
    }
    None
}

fn palette_search_bar(
    ui: &mut Ui,
    palette: &mut PaletteState,
    lang: UiLang,
    focus_ring: &mut Vec<Id>,
) {
    let bar = ui.horizontal(|ui| {
        let (r, _) = ui.allocate_exact_size(Vec2::splat(20.0), Sense::hover());
        icons::paint(ui.painter(), Icon::Search, r.shrink(2.0), text_secondary());
        let search_label = lang.tr(Msg::SearchPresetsToolsColoringAndActions);
        let edit = egui::TextEdit::singleline(&mut palette.query)
            .hint_text(search_label)
            .frame(egui::Frame::NONE)
            .font(egui::FontId::proportional(16.0))
            .desired_width(ui.available_width() - 70.0);
        let resp = ui.add(edit);
        glass::a11y_name(&resp, search_label);
        focus_ring.push(resp.id);
        if palette.focus.take_pending() {
            resp.request_focus();
        }
        if resp.changed() {
            palette.cursor = 0;
            palette.scroll_offset = 0;
        }
        ui.label(
            RichText::new("Esc")
                .size(11.0)
                .monospace()
                .color(text_muted()),
        );
        resp
    });
    let bar_rect = bar.response.rect.expand2(Vec2::new(4.0, 3.0));
    let painter = ui.painter_at(bar_rect.expand(4.0));
    glass::paint_focus_ring_rect(&painter, &bar.inner, bar_rect, 10.0);
}

#[allow(clippy::too_many_arguments)]
fn palette_results_list(
    ui: &mut Ui,
    ctx: &egui::Context,
    id: Id,
    palette: &mut PaletteState,
    found: &[PaletteEntry],
    rows: usize,
    shown: f32,
    lang: UiLang,
    focus_ring: &mut Vec<Id>,
    chosen: &mut StudioAction,
    close: &mut bool,
) {
    let (list_rect, list_resp) = ui.allocate_exact_size(
        Vec2::new(ui.available_width(), rows as f32 * ROW),
        Sense::hover(),
    );
    let max_scroll = found.len().saturating_sub(MAX_ROWS);
    if list_resp.hovered() && max_scroll > 0 {
        let wheel_y = ui.input(|i| i.smooth_scroll_delta.y);
        if wheel_y.abs() >= 4.0 {
            let step = (wheel_y.abs() / ROW).ceil() as usize;
            if wheel_y < 0.0 {
                palette.scroll_offset = (palette.scroll_offset + step).min(max_scroll);
            } else {
                palette.scroll_offset = palette.scroll_offset.saturating_sub(step);
            }
            palette.cursor = palette.cursor.clamp(
                palette.scroll_offset,
                (palette.scroll_offset + MAX_ROWS - 1).min(found.len().saturating_sub(1)),
            );
        }
    }
    if palette.cursor < palette.scroll_offset {
        palette.scroll_offset = palette.cursor;
    } else if palette.cursor >= palette.scroll_offset + MAX_ROWS {
        palette.scroll_offset = palette.cursor + 1 - MAX_ROWS;
    }
    palette.scroll_offset = palette.scroll_offset.min(max_scroll);
    let first = palette.scroll_offset;
    let empty_msg = if found.is_empty() {
        lang.tr(Msg::NoMatches)
    } else {
        ""
    };
    glass::a11y_live_status_debounced(
        ui,
        id.with("empty_status"),
        empty_msg,
        glass::LIVE_STATUS_DEBOUNCE_SECS,
    );
    if found.is_empty() {
        let empty_rect = Rect::from_min_size(
            list_rect.left_top() + Vec2::new(8.0, 0.0),
            Vec2::new((list_rect.width() - 16.0).max(0.0), ROW),
        );
        ui.scope_builder(
            egui::UiBuilder::new()
                .max_rect(empty_rect)
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
            |ui| {
                ui.add(
                    egui::Label::new(
                        RichText::new(lang.tr(Msg::NoMatches))
                            .size(13.0)
                            .color(text_muted()),
                    )
                    .selectable(false),
                );
            },
        );
    }
    let cursor_y = list_rect.top() + (palette.cursor - first) as f32 * ROW;
    let y = glass::spring(ctx, id.with("cursor"), cursor_y, SPRING_SLIDE);
    if !found.is_empty() {
        let lens = Rect::from_min_size(
            Pos2::new(list_rect.left(), y),
            Vec2::new(list_rect.width(), ROW),
        )
        .shrink2(Vec2::new(0.0, 2.0));
        glass::push(ctx, lens, 12.0, GlassKind::Highlight, shown);
    }
    for (row, e) in found.iter().enumerate().skip(first).take(MAX_ROWS) {
        let r = Rect::from_min_size(
            Pos2::new(
                list_rect.left(),
                list_rect.top() + (row - first) as f32 * ROW,
            ),
            Vec2::new(list_rect.width(), ROW),
        );
        palette_row(ui, id, row, e, r, palette, focus_ring, chosen, close);
    }
}

#[allow(clippy::too_many_arguments)]
fn palette_row(
    ui: &mut Ui,
    id: Id,
    row: usize,
    e: &PaletteEntry,
    r: Rect,
    palette: &mut PaletteState,
    focus_ring: &mut Vec<Id>,
    chosen: &mut StudioAction,
    close: &mut bool,
) {
    let resp = ui.interact(r, id.with(("row", row)), Sense::click());
    focus_ring.push(resp.id);
    if resp.gained_focus() {
        palette.cursor = row;
    }
    if resp.hovered() && ui.input(|i| i.pointer.delta() != Vec2::ZERO) {
        palette.cursor = row;
    }
    if resp.clicked() {
        *chosen = e.action;
        *close = true;
    }
    let p = ui.painter();
    let active = row == palette.cursor;
    let row_label = if e.keys.is_empty() {
        format!("{} — {}", e.title, e.group)
    } else {
        format!("{} ({}) — {}", e.title, e.keys, e.group)
    };
    glass::a11y_selected(&resp, egui::Role::ListBoxOption, active, row_label);
    let mut right = r.right() - 12.0;
    if !e.keys.is_empty() {
        let g = p.layout_no_wrap(
            e.keys.to_string(),
            egui::FontId::monospace(11.0),
            text_secondary(),
        );
        let kr = Rect::from_min_size(
            Pos2::new(right - g.size().x - 12.0, r.center().y - 10.0),
            Vec2::new(g.size().x + 12.0, 20.0),
        );
        p.rect_filled(kr, CornerRadius::same(6), wash(16));
        p.galley(
            kr.min + Vec2::new(6.0, (20.0 - g.size().y) * 0.5),
            g,
            text_secondary(),
        );
        right = kr.left() - 10.0;
    }
    let group_galley = p.layout_no_wrap(
        e.group.to_string(),
        egui::FontId::proportional(11.5),
        if active { accent() } else { text_muted() },
    );
    let group_left = right - group_galley.size().x;
    p.galley(
        Pos2::new(group_left, r.center().y - group_galley.size().y * 0.5),
        group_galley,
        if active { accent() } else { text_muted() },
    );
    let title_left = r.left() + 12.0;
    let max_title_w = (group_left - title_left - 10.0).max(24.0);
    let mut job = egui::text::LayoutJob::single_section(
        e.title.clone(),
        egui::TextFormat::simple(
            egui::FontId::proportional(14.0),
            if active { strong() } else { text_primary() },
        ),
    );
    job.wrap = egui::text::TextWrapping {
        max_rows: 1,
        break_anywhere: true,
        overflow_character: Some('…'),
        max_width: max_title_w,
    };
    let title_galley = ui.fonts_mut(|f| f.layout_job(job));
    p.galley(
        Pos2::new(title_left, r.center().y - title_galley.size().y * 0.5),
        title_galley,
        if active { strong() } else { text_primary() },
    );
    glass::paint_focus_ring_rect(p, &resp, r.shrink2(Vec2::new(1.0, 2.0)), 12.0);
}
