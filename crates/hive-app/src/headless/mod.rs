#![cfg_attr(not(test), warn(clippy::too_many_lines))]

mod analyze;
mod backend;
mod bench;
mod driver;
mod export;
mod render;
mod run;

#[cfg(test)]
mod tests;

pub use self::analyze::cmd_analyze;
#[cfg(test)]
pub(crate) use self::analyze::hydrate_analysis_trajectory;
pub(crate) use self::backend::SimBackend;
pub use self::bench::cmd_bench;
pub(crate) use self::driver::{drive_headless_simulation, HeadlessDriverOptions};
pub use self::render::cmd_render;
pub use self::run::cmd_run;
