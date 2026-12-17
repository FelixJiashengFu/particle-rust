use egui::Color32;

use crate::ui::themes::pal;

// Colours come from the active theme's palette (`ui::themes`): dark or light glass, text that
// keeps its contrast on it, and the chosen accent. `BG_OBSIDIAN` is only the fallback colour a
// screenshot is composited on.
pub const BG_OBSIDIAN: Color32 = Color32::from_rgb(9, 12, 19);

pub fn accent() -> Color32 {
    pal().accent
}
pub fn accent_dim() -> Color32 {
    pal().accent_dim
}
pub fn amber() -> Color32 {
    pal().amber
}
pub fn amber_dim() -> Color32 {
    pal().amber_dim
}
pub fn emerald() -> Color32 {
    pal().emerald
}
pub fn emerald_dim() -> Color32 {
    pal().emerald_dim
}
pub fn rose() -> Color32 {
    pal().rose
}
pub fn rose_dim() -> Color32 {
    pal().rose_dim
}
pub fn text_primary() -> Color32 {
    pal().text
}
pub fn text_secondary() -> Color32 {
    pal().text2
}
pub fn text_muted() -> Color32 {
    pal().muted
}
/// The strongest text: white on dark glass, near-black on light glass.
pub fn strong() -> Color32 {
    pal().strong()
}
/// A wash for controls on glass: white on dark themes, ink on light ones (premultiplied).
pub fn wash(alpha: u8) -> Color32 {
    pal().wash(alpha)
}
/// Calibrated resting control and card border (>= 3.0:1 against `panel_tint`).
pub fn border() -> Color32 {
    pal().border
}
/// Calibrated hovered/open control border (>= 3.0:1 against `panel_tint`).
pub fn border_strong() -> Color32 {
    pal().border_strong
}
/// Calibrated foreground/stroke color for active plot brushes.
pub fn brush_fg() -> Color32 {
    pal().brush_fg
}
/// Calibrated translucent fill color for active plot brush bands and status badges.
pub fn brush_fill() -> Color32 {
    pal().brush_fill
}
/// Calibrated plot series line color (`index` wraps across the 6-color palette).
pub fn plot_series(index: usize) -> Color32 {
    let series = pal().plot_series;
    series[index % series.len()]
}

/// Molecular viewer canvas background color, adapting to dark and light themes.
pub fn molecule_canvas_bg() -> Color32 {
    if pal().dark {
        Color32::from_rgb(11, 23, 38)
    } else {
        Color32::from_rgb(236, 241, 247)
    }
}

/// Molecular viewer background dot-grid color, adapting to dark and light themes.
pub fn molecule_canvas_grid() -> Color32 {
    if pal().dark {
        Color32::from_rgb(23, 39, 57)
    } else {
        Color32::from_rgb(204, 214, 226)
    }
}

/// Molecular viewer bond stroke color, adapting to dark and light themes.
pub fn molecule_bond_color() -> Color32 {
    if pal().dark {
        Color32::from_rgb(147, 172, 199)
    } else {
        Color32::from_rgb(92, 108, 128)
    }
}

/// Molecular viewer atom outline color, adapting to dark and light themes.
pub fn molecule_atom_outline() -> Color32 {
    if pal().dark {
        Color32::from_rgb(6, 16, 33)
    } else {
        Color32::from_rgb(56, 70, 88)
    }
}

/// Palette-aware CPK element color for molecular visualizations.
pub fn cpk_element_color(symbol: &str) -> Color32 {
    if pal().dark {
        match symbol {
            "H" => Color32::from_rgb(215, 232, 240),
            "C" => Color32::from_rgb(87, 122, 159),
            "O" => Color32::from_rgb(229, 78, 78),
            "N" => Color32::from_rgb(58, 107, 244),
            "F" | "Cl" => Color32::from_rgb(47, 192, 130),
            "S" => Color32::from_rgb(245, 195, 44),
            "P" => Color32::from_rgb(249, 142, 54),
            "Br" => Color32::from_rgb(170, 79, 54),
            _ => Color32::from_rgb(148, 107, 190),
        }
    } else {
        match symbol {
            "H" => Color32::from_rgb(196, 212, 224),
            "C" => Color32::from_rgb(72, 104, 138),
            "O" => Color32::from_rgb(212, 62, 62),
            "N" => Color32::from_rgb(48, 92, 218),
            "F" | "Cl" => Color32::from_rgb(34, 162, 108),
            "S" => Color32::from_rgb(218, 165, 20),
            "P" => Color32::from_rgb(224, 118, 32),
            "Br" => Color32::from_rgb(154, 68, 46),
            _ => Color32::from_rgb(128, 88, 172),
        }
    }
}

/// High-contrast label ink color for atom symbols rendered over `cpk_element_color`.
pub fn cpk_label_ink(symbol: &str) -> Color32 {
    if matches!(symbol, "H" | "F" | "Cl" | "S" | "P") {
        Color32::BLACK
    } else {
        Color32::WHITE
    }
}
