use super::*;

mod exec;
mod plan;
mod publish;

#[cfg(test)]
pub(super) use exec::{execute_sweep_job, SweepExecContext};
#[cfg(test)]
pub(super) use plan::SweepJob;
#[cfg(test)]
pub(super) use publish::write_sweep_table_csv;

/// Executes the `sweep` subcommand.
pub fn cmd_sweep(args: SweepArgs) -> Result<()> {
    let sweep_plan = plan::plan_sweep(&args)?;
    let (outcomes, total_wall_secs) = exec::execute_sweep_plan(&sweep_plan, &args)?;
    publish::aggregate_and_publish_sweep(&sweep_plan, &args, &outcomes, total_wall_secs)
}
