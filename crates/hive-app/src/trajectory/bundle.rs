//! CLI adapter for `trajectory bundle` (deprecated alias forwarding to `analyze`).

use anyhow::Result;

use crate::cli::AnalyzeArgs;

#[derive(Debug, Clone, clap::Args)]
pub struct BundleArgs {
    #[command(flatten)]
    pub analyze: AnalyzeArgs,
}

impl std::ops::Deref for BundleArgs {
    type Target = AnalyzeArgs;

    fn deref(&self) -> &Self::Target {
        &self.analyze
    }
}

impl std::ops::DerefMut for BundleArgs {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.analyze
    }
}

pub(super) fn run(args: BundleArgs) -> Result<()> {
    eprintln!(
        "Warning: `trajectory bundle` is deprecated and will be removed in a future release; use `analyze` instead."
    );
    crate::headless::cmd_analyze(args.analyze)
}
