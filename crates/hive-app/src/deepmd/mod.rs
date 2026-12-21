//! Small local neural-potential workspace. Its state is independent of the GPU scene.
mod command;
mod dynamics;
mod network;
#[cfg(test)]
mod tests;
mod view;
pub use command::{run, Args};
pub use view::Panel;
pub const SHORTCUT: &str = if cfg!(target_os = "macos") {
    "⇧⌘ D"
} else {
    "Ctrl+Shift+D"
};
