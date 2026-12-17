use egui::{RichText, Slider, Ui};

use crate::app_state::{SimConfigState, VisualFilterState};
use crate::studio::analytics_controller::SelectionCounts;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::theme::{compact_button, labeled_row, text_secondary};

/// Axis-aligned X/Y/Z slab slice controls under `Viewport & camera`.
pub(super) fn slab_slice_section(
    ui: &mut Ui,
    lang: UiLang,
    filters: &mut VisualFilterState,
    sim: &SimConfigState,
    selection: SelectionCounts,
) {
    let is_3d = sim.effective_config().simulation.three_dimensions;
    let box_arr = sim.effective_config().simulation.size.as_array(is_3d);
    let extents = [
        box_arr[0].max(1.0),
        box_arr[1].max(1.0),
        box_arr[2].max(1.0),
    ];

    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(lang.tr(Msg::SliceSlab))
                .size(11.0)
                .strong()
                .color(text_secondary()),
        );
        if filters.slab_axis_mask(is_3d) != 0 {
            if selection.total > 0 {
                ui.label(
                    RichText::new(format!("{} / {}", selection.visible, selection.total))
                        .size(11.0)
                        .monospace()
                        .color(text_secondary()),
                );
            }
            if compact_button(ui, lang.tr(Msg::ResetSlab)).clicked() {
                filters.reset_slab(extents);
            }
        }
    });

    let axes: &[(usize, &str)] = if is_3d {
        &[(0, "X"), (1, "Y"), (2, "Z")]
    } else {
        &[(0, "X"), (1, "Y")]
    };
    for &(axis, name) in axes {
        let max_ext = extents[axis];
        let mut enabled = filters.slab_enabled[axis];
        if ui
            .checkbox(&mut enabled, format!("{} {}", name, lang.tr(Msg::Slab)))
            .changed()
        {
            filters.slab_enabled[axis] = enabled;
            if enabled {
                filters.slab_min[axis] = filters.slab_min[axis].clamp(0.0, max_ext);
                filters.slab_max[axis] = filters.slab_max[axis].clamp(0.0, max_ext);
                if filters.slab_max[axis] <= filters.slab_min[axis] {
                    filters.slab_min[axis] = 0.0;
                    filters.slab_max[axis] = max_ext;
                }
            }
        }
        if filters.slab_enabled[axis] {
            let lo = &mut filters.slab_min[axis];
            let hi = &mut filters.slab_max[axis];
            *lo = lo.clamp(0.0, max_ext);
            *hi = hi.clamp(0.0, max_ext);
            labeled_row(
                ui,
                &format!("{name} {}", lang.tr(Msg::RangeMin)),
                |ui, label_id| {
                    if ui
                        .add(Slider::new(lo, 0.0..=max_ext))
                        .labelled_by(label_id)
                        .changed()
                        && *lo > *hi
                    {
                        *hi = *lo;
                    }
                },
            );
            labeled_row(
                ui,
                &format!("{name} {}", lang.tr(Msg::RangeMax)),
                |ui, label_id| {
                    if ui
                        .add(Slider::new(hi, 0.0..=max_ext))
                        .labelled_by(label_id)
                        .changed()
                        && *hi < *lo
                    {
                        *lo = *hi;
                    }
                },
            );
        }
    }
}
