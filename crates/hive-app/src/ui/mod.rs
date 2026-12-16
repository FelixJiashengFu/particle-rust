#![cfg_attr(not(test), warn(clippy::too_many_lines))]

pub mod analytics_tab;
pub mod annealing_tab;
pub mod appearance_tab;
pub mod dock;
pub mod file_dialog;
pub mod glass;
pub mod i18n;
pub mod icons;
pub mod inspect_overlay;
pub mod materials_tab;
pub mod math;
pub mod palette;
pub mod panels;
pub mod param_metadata;
pub mod params_tab;
pub mod presets_tab;
#[cfg(test)]
pub(crate) mod test_support;
pub mod theme;
pub mod themes;
pub mod toasts;
pub mod visuals_tab;
pub mod workspace_header;
pub mod yaml_tab;
