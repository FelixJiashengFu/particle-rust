use egui::{Id, Key, Modifiers};

use crate::actions::StudioAction;

/// Tracks keyboard focus return target and initial-focus request for a modal overlay.
#[derive(Debug, Clone, Default)]
pub struct ModalFocusState {
    return_focus: Option<Id>,
    focus_pending: bool,
}

impl ModalFocusState {
    /// Save the currently focused non-modal widget and request initial focus on the next frame.
    pub fn on_open(&mut self, ctx: &egui::Context) {
        self.return_focus = ctx.memory(|m| m.focused());
        self.focus_pending = true;
    }

    /// Restore focus to the saved widget, or clear modal focus if none was saved.
    pub fn on_close(&mut self, ctx: &egui::Context) {
        self.focus_pending = false;
        let return_focus = self.return_focus.take();
        ctx.memory_mut(|m| {
            if let Some(prev) = return_focus {
                m.request_focus(prev);
            } else if let Some(focused) = m.focused() {
                m.surrender_focus(focused);
            }
        });
    }

    pub(super) fn take_pending(&mut self) -> bool {
        std::mem::take(&mut self.focus_pending)
    }
}

/// Lock focus interaction to `layer_id` and keep `Tab` / `Shift+Tab` cycling inside `focus_ring`.
pub fn trap_modal_focus(ctx: &egui::Context, layer_id: egui::LayerId, focus_ring: &[Id]) {
    ctx.memory_mut(|m| {
        m.set_modal_layer(layer_id);
        m.move_focus(egui::FocusDirection::None);
    });
    let (shift_tab, tab) = ctx.input_mut(|i| {
        (
            i.consume_key(Modifiers::SHIFT, Key::Tab),
            i.consume_key(Modifiers::NONE, Key::Tab),
        )
    });
    if focus_ring.is_empty() {
        return;
    }
    let focused = ctx.memory(|m| m.focused());
    let pos = focused.and_then(|f| focus_ring.iter().position(|&id| id == f));
    let next = if shift_tab {
        Some(match pos {
            Some(i) => focus_ring[(i + focus_ring.len() - 1) % focus_ring.len()],
            None => *focus_ring.last().unwrap(),
        })
    } else if tab {
        Some(match pos {
            Some(i) => focus_ring[(i + 1) % focus_ring.len()],
            None => focus_ring[0],
        })
    } else if pos.is_none() {
        Some(focus_ring[0])
    } else {
        None
    };
    if let Some(target) = next {
        ctx.memory_mut(|m| m.request_focus(target));
    }
}

/// The palette's own state.
#[derive(Debug, Clone, Default)]
pub struct PaletteState {
    pub open: bool,
    pub query: String,
    pub cursor: usize,
    pub scroll_offset: usize,
    pub(super) focus: ModalFocusState,
}

impl PaletteState {
    pub fn open(&mut self, ctx: &egui::Context) {
        self.open = true;
        self.query.clear();
        self.cursor = 0;
        self.scroll_offset = 0;
        self.focus.on_open(ctx);
    }

    pub fn close(&mut self, ctx: &egui::Context) {
        self.open = false;
        self.focus.on_close(ctx);
    }
}

/// One thing the palette can do.
#[derive(Clone)]
pub struct PaletteEntry {
    pub action: StudioAction,
    pub title: String,
    pub group: &'static str,
    pub keys: String,
    /// Extra words matched but not shown (the other language's title, ids).
    pub aliases: String,
}

pub(super) fn entry(
    action: StudioAction,
    title: impl Into<String>,
    group: &'static str,
    keys: impl Into<String>,
    aliases: impl Into<String>,
) -> PaletteEntry {
    PaletteEntry {
        action,
        title: title.into(),
        group,
        keys: keys.into(),
        aliases: aliases.into(),
    }
}

/// Case-insensitive subsequence match with bonuses for consecutive letters and word starts.
/// `None` when not every query character appears in order.
pub fn fuzzy_score(query: &str, text: &str) -> Option<i32> {
    let q: Vec<char> = query
        .chars()
        .filter(|c| !c.is_whitespace())
        .flat_map(char::to_lowercase)
        .collect();
    if q.is_empty() {
        return Some(0);
    }
    let t: Vec<char> = text.chars().flat_map(char::to_lowercase).collect();
    let mut score = 0;
    let mut qi = 0;
    let mut prev_match: Option<usize> = None;
    for (ti, &ch) in t.iter().enumerate() {
        if qi < q.len() && ch == q[qi] {
            score += 10;
            if prev_match == Some(ti.wrapping_sub(1)) {
                score += 15;
            }
            let at_word_start = ti == 0 || !t[ti - 1].is_alphanumeric();
            if at_word_start {
                score += 20;
            }
            prev_match = Some(ti);
            qi += 1;
        }
    }
    if qi == q.len() {
        // Shorter texts with the same matches rank higher.
        Some(score - (t.len() as i32 / 8))
    } else {
        None
    }
}

/// Entries matching `query`, best first (title matches count double).
pub fn search(all: &[PaletteEntry], query: &str) -> Vec<PaletteEntry> {
    if query.trim().is_empty() {
        return all.to_vec();
    }
    let mut scored: Vec<(i32, usize)> = all
        .iter()
        .enumerate()
        .filter_map(|(i, e)| {
            let title = fuzzy_score(query, &e.title).map(|s| s * 2);
            let alias = fuzzy_score(query, &format!("{} {}", e.group, e.aliases));
            title.max(alias).map(|s| (s, i))
        })
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    scored.into_iter().map(|(_, i)| all[i].clone()).collect()
}
