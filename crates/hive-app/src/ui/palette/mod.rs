//! The command palette (Ctrl/⌘ + K) and the keyboard shortcut sheet (F1 or ?), both glass cards
//! over the viewport. The palette finds presets, tools, colour modes and actions by fuzzy match
//! in either language.

mod catalog;
mod catalog_view;
mod help;
mod modal;
mod search;
#[cfg(test)]
mod tests;

#[cfg(test)]
pub use catalog::entries;
#[cfg(test)]
pub use help::help_rows;
pub use help::show_help;
pub use modal::show_palette;
#[cfg(test)]
pub use search::{fuzzy_score, search, PaletteEntry};
pub use search::{ModalFocusState, PaletteState};
