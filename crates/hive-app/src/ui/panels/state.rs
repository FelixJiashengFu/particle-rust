use egui::{Rect, Vec2};
use serde::{Deserialize, Serialize};

use crate::ui::i18n::{Msg, UiLang};

/// The two panels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PanelId {
    Workbench,
    Inspector,
}

impl PanelId {
    pub const ALL: [Self; 2] = [Self::Workbench, Self::Inspector];

    pub fn index(self) -> usize {
        match self {
            Self::Workbench => 0,
            Self::Inspector => 1,
        }
    }

    pub fn other(self) -> Self {
        match self {
            Self::Workbench => Self::Inspector,
            Self::Inspector => Self::Workbench,
        }
    }

    pub fn label(self, lang: UiLang) -> &'static str {
        match self {
            Self::Workbench => lang.tr(Msg::Workbench),
            Self::Inspector => lang.tr(Msg::Inspector),
        }
    }
}

/// Localized panel-scoped action label (e.g. `"Workbench: Narrower (Alt+Left)"`).
pub fn panel_action_label(id: PanelId, lang: UiLang, msg: Msg) -> String {
    format!("{}: {}", id.label(lang), lang.tr(msg))
}

/// Localized panel-scoped reset-size label matching the panel's current dock side.
pub fn panel_reset_label(id: PanelId, lang: UiLang, kind: DockSide) -> String {
    let panel = id.label(lang);
    match (lang, kind) {
        (UiLang::En, DockSide::Left | DockSide::Right) => format!("Reset {panel} width"),
        (UiLang::En, DockSide::Top | DockSide::Bottom) => format!("Reset {panel} height"),
        (UiLang::En, DockSide::Float) => format!("Reset {panel} floating size"),
        (UiLang::Zh, DockSide::Left | DockSide::Right) => format!("重置{panel}宽度"),
        (UiLang::Zh, DockSide::Top | DockSide::Bottom) => format!("重置{panel}高度"),
        (UiLang::Zh, DockSide::Float) => format!("重置{panel}浮动尺寸"),
        (UiLang::Uk | UiLang::Fr | UiLang::De, DockSide::Left | DockSide::Right) => {
            panel_action_label(id, lang, Msg::ResetPanelWidth)
        }
        (UiLang::Uk | UiLang::Fr | UiLang::De, DockSide::Top | DockSide::Bottom) => {
            panel_action_label(id, lang, Msg::ResetPanelHeight)
        }
        (UiLang::Uk | UiLang::Fr | UiLang::De, DockSide::Float) => {
            panel_action_label(id, lang, Msg::ResetFloatingSize)
        }
    }
}

/// Where a panel lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DockSide {
    #[default]
    Left,
    Right,
    Top,
    Bottom,
    Float,
}

impl DockSide {
    pub const EDGES: [Self; 4] = [Self::Left, Self::Right, Self::Top, Self::Bottom];

    pub fn is_vertical_edge(self) -> bool {
        matches!(self, Self::Left | Self::Right)
    }

    pub fn label(self, lang: UiLang) -> &'static str {
        match self {
            Self::Left => lang.tr(Msg::DockLeft),
            Self::Right => lang.tr(Msg::DockRight),
            Self::Top => lang.tr(Msg::DockTop2),
            Self::Bottom => lang.tr(Msg::DockBottom2),
            Self::Float => lang.tr(Msg::Float),
        }
    }

    /// The unit vector pointing out of the window through this edge.
    pub fn outward(self) -> Vec2 {
        match self {
            Self::Left => Vec2::new(-1.0, 0.0),
            Self::Right => Vec2::new(1.0, 0.0),
            Self::Top => Vec2::new(0.0, -1.0),
            Self::Bottom => Vec2::new(0.0, 1.0),
            Self::Float => Vec2::ZERO,
        }
    }
}

/// Which side of the scene the tool rail sits on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RailSide {
    #[default]
    Left,
    Right,
}

pub const MIN_WIDTH: f32 = 250.0;
pub const MAX_WIDTH: f32 = 720.0;
pub const MIN_HEIGHT: f32 = 170.0;
pub const MAX_HEIGHT: f32 = 900.0;
pub const MIN_FLOAT: Vec2 = Vec2::new(260.0, 220.0);
/// Discrete panel resize step (points) for keyboard shortcuts and single-click steppers.
pub const SIZE_STEP: f32 = 32.0;
/// Discrete shared-edge split ratio step for keyboard shortcuts and single-click steppers.
pub const SPLIT_STEP: f32 = 0.05;

/// How one panel is placed (persisted).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PanelPlacement {
    pub open: bool,
    pub side: DockSide,
    /// The edge it goes back to when it stops floating.
    pub last_edge: DockSide,
    /// Width when docked left or right, height when docked top or bottom (points).
    pub width: f32,
    pub height: f32,
    /// Floating: top-left corner relative to the window, and size (points).
    pub float_pos: [f32; 2],
    pub float_size: [f32; 2],
}

impl Default for PanelPlacement {
    fn default() -> Self {
        Self {
            open: true,
            side: DockSide::Left,
            last_edge: DockSide::Left,
            width: 340.0,
            height: 300.0,
            float_pos: [120.0, 110.0],
            float_size: [360.0, 560.0],
        }
    }
}

impl PanelPlacement {
    fn docked(side: DockSide, width: f32) -> Self {
        Self {
            side,
            last_edge: side,
            width,
            ..Default::default()
        }
    }

    pub fn sanitized(mut self) -> Self {
        let fix =
            |v: f32, lo: f32, hi: f32, d: f32| if v.is_finite() { v.clamp(lo, hi) } else { d };
        let d = Self::default();
        self.width = fix(self.width, MIN_WIDTH, MAX_WIDTH, d.width);
        self.height = fix(self.height, MIN_HEIGHT, MAX_HEIGHT, d.height);
        self.float_pos = [
            fix(self.float_pos[0], -4000.0, 8000.0, d.float_pos[0]),
            fix(self.float_pos[1], -4000.0, 8000.0, d.float_pos[1]),
        ];
        self.float_size = [
            fix(self.float_size[0], MIN_FLOAT.x, 1600.0, d.float_size[0]),
            fix(self.float_size[1], MIN_FLOAT.y, 1400.0, d.float_size[1]),
        ];
        if self.last_edge == DockSide::Float {
            self.last_edge = DockSide::Left;
        }
        self
    }
}

/// Ready-made arrangements (the Layout menu and the command palette).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutPreset {
    /// Workbench left, inspector right.
    Classic,
    /// Inspector left, workbench right.
    Mirrored,
    /// Workbench left, inspector across the bottom: wide plots.
    BottomDrawer,
    /// Both stacked on the right: the scene keeps the whole left.
    StackedRight,
    /// Both float above the scene.
    Floating,
    /// Both hidden.
    Focus,
}

impl LayoutPreset {
    pub const ALL: [Self; 6] = [
        Self::Classic,
        Self::Mirrored,
        Self::BottomDrawer,
        Self::StackedRight,
        Self::Floating,
        Self::Focus,
    ];

    pub fn label(self, lang: UiLang) -> &'static str {
        match self {
            Self::Classic => lang.tr(Msg::ClassicLeftRight),
            Self::Mirrored => lang.tr(Msg::MirroredSwappedSides),
            Self::BottomDrawer => lang.tr(Msg::BottomDrawerInspectorBelow),
            Self::StackedRight => lang.tr(Msg::StackedRightBothOnTheRight),
            Self::Floating => lang.tr(Msg::FloatingPanelsOverTheScene),
            Self::Focus => lang.tr(Msg::FocusHideBothPanels),
        }
    }
}

/// Where both panels and the rail go (persisted).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PanelPrefs {
    pub workbench: PanelPlacement,
    pub inspector: PanelPlacement,
    /// When both share an edge: the workbench's share of it (0.2..=0.8).
    pub split: f32,
    pub rail: RailSide,
}

impl Default for PanelPrefs {
    fn default() -> Self {
        Self {
            workbench: PanelPlacement::docked(DockSide::Left, 340.0),
            inspector: PanelPlacement {
                float_pos: [-1.0, -1.0], // resolved to the right half on first float
                ..PanelPlacement::docked(DockSide::Right, 360.0)
            },
            split: 0.5,
            rail: RailSide::Left,
        }
    }
}

impl PanelPrefs {
    pub fn get(&self, id: PanelId) -> &PanelPlacement {
        match id {
            PanelId::Workbench => &self.workbench,
            PanelId::Inspector => &self.inspector,
        }
    }

    pub fn get_mut(&mut self, id: PanelId) -> &mut PanelPlacement {
        match id {
            PanelId::Workbench => &mut self.workbench,
            PanelId::Inspector => &mut self.inspector,
        }
    }

    pub fn sanitized(mut self) -> Self {
        self.workbench = self.workbench.sanitized();
        self.inspector = self.inspector.sanitized();
        self.split = if self.split.is_finite() {
            self.split.clamp(0.2, 0.8)
        } else {
            0.5
        };
        self
    }

    pub fn toggle(&mut self, id: PanelId) {
        let p = self.get_mut(id);
        p.open = !p.open;
    }

    /// True when both panels are open and docked on the same window edge.
    pub fn shares_edge(&self) -> bool {
        self.workbench.open
            && self.inspector.open
            && self.workbench.side != DockSide::Float
            && self.workbench.side == self.inspector.side
    }

    /// Resizes `id` by discrete `(dw_steps, dh_steps)`, clamping to panel bounds and keeping
    /// shared-edge thickness synchronized.
    pub fn resize_step(&mut self, id: PanelId, dw_steps: i8, dh_steps: i8) {
        let dw = f32::from(dw_steps) * SIZE_STEP;
        let dh = f32::from(dh_steps) * SIZE_STEP;
        let side = self.get(id).side;
        let both_here = self.get(id.other()).side == side;
        match side {
            DockSide::Left | DockSide::Right => {
                if dw != 0.0 {
                    let w = (self.get(id).width + dw).clamp(MIN_WIDTH, MAX_WIDTH);
                    self.get_mut(id).width = w;
                    if both_here {
                        self.get_mut(id.other()).width = w;
                    }
                }
            }
            DockSide::Top | DockSide::Bottom => {
                if dh != 0.0 {
                    let h = (self.get(id).height + dh).clamp(MIN_HEIGHT, MAX_HEIGHT);
                    self.get_mut(id).height = h;
                    if both_here {
                        self.get_mut(id.other()).height = h;
                    }
                }
            }
            DockSide::Float => {
                let p = self.get_mut(id);
                if dw != 0.0 {
                    p.float_size[0] = (p.float_size[0] + dw).clamp(MIN_FLOAT.x, MAX_WIDTH);
                }
                if dh != 0.0 {
                    p.float_size[1] = (p.float_size[1] + dh).clamp(MIN_FLOAT.y, MAX_HEIGHT);
                }
            }
        }
    }

    /// Resets `id`'s size to its default for its current dock mode.
    pub fn reset_panel_size(&mut self, id: PanelId) {
        let defaults = Self::default();
        let def = *defaults.get(id);
        let side = self.get(id).side;
        let both_here = self.get(id.other()).side == side;
        match side {
            DockSide::Left | DockSide::Right => {
                self.get_mut(id).width = def.width;
                if both_here {
                    self.get_mut(id.other()).width = def.width;
                }
            }
            DockSide::Top | DockSide::Bottom => {
                self.get_mut(id).height = def.height;
                if both_here {
                    self.get_mut(id.other()).height = def.height;
                }
            }
            DockSide::Float => {
                self.get_mut(id).float_size = def.float_size;
            }
        }
    }

    /// Adjusts `split` by `delta * SPLIT_STEP` within `0.2..=0.8` when both panels share an edge.
    /// Returns `true` if the split was updated.
    pub fn adjust_split(&mut self, delta: i8) -> bool {
        if !self.shares_edge() || delta == 0 {
            return false;
        }
        self.split = (self.split + f32::from(delta) * SPLIT_STEP).clamp(0.2, 0.8);
        true
    }

    /// Resets the shared-edge split ratio to 0.5.
    pub fn reset_split(&mut self) {
        self.split = Self::default().split;
    }

    /// Moves a panel to `side`. A panel joining another on an edge takes its thickness, so
    /// the two share one column (or row). Floating keeps `float_rect` when given.
    pub fn dock(&mut self, id: PanelId, side: DockSide, float_rect: Option<Rect>) {
        let other = *self.get(id.other());
        let p = self.get_mut(id);
        p.side = side;
        p.open = true;
        match side {
            DockSide::Float => {
                if let Some(r) = float_rect {
                    p.float_pos = [r.left(), r.top()];
                    p.float_size = [r.width().max(MIN_FLOAT.x), r.height().max(MIN_FLOAT.y)];
                }
            }
            edge => {
                p.last_edge = edge;
                if other.side == edge {
                    if edge.is_vertical_edge() {
                        p.width = other.width;
                    } else {
                        p.height = other.height;
                    }
                }
            }
        }
    }

    pub fn apply_preset(&mut self, preset: LayoutPreset) {
        let (wb, ins) = (self.workbench, self.inspector);
        let keep = |mut p: PanelPlacement, side: DockSide| {
            p.open = true;
            p.side = side;
            if side != DockSide::Float {
                p.last_edge = side;
            }
            p
        };
        match preset {
            LayoutPreset::Classic => {
                self.workbench = keep(wb, DockSide::Left);
                self.inspector = keep(ins, DockSide::Right);
            }
            LayoutPreset::Mirrored => {
                self.workbench = keep(wb, DockSide::Right);
                self.inspector = keep(ins, DockSide::Left);
            }
            LayoutPreset::BottomDrawer => {
                self.workbench = keep(wb, DockSide::Left);
                self.inspector = keep(ins, DockSide::Bottom);
                self.inspector.height = self.inspector.height.max(280.0);
            }
            LayoutPreset::StackedRight => {
                self.workbench = keep(wb, DockSide::Right);
                self.inspector = keep(ins, DockSide::Right);
                let w = wb.width.max(ins.width);
                self.workbench.width = w;
                self.inspector.width = w;
                self.split = 0.45;
            }
            LayoutPreset::Floating => {
                self.workbench = keep(wb, DockSide::Float);
                self.inspector = keep(ins, DockSide::Float);
                self.workbench.float_pos = [70.0, 76.0];
                // A negative position means "the right half of whatever window this is".
                self.inspector.float_pos = [-1.0, -1.0];
            }
            LayoutPreset::Focus => {
                self.workbench.open = false;
                self.inspector.open = false;
            }
        }
    }
}
