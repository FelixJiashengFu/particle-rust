use std::time::Instant;

use anyhow::Result;
use hive_core::{ensure_valid_config, CpuSimulation};
use hive_gpu::GpuSimulation;

use crate::cli::{BackendChoice, BenchArgs};
use crate::config_io::{load_config_source, scale_benchmark_config};
use crate::orchestration::step_chunked;

/// Executes the `bench` subcommand across one or more particle counts.
pub fn cmd_bench(args: BenchArgs) -> Result<()> {
    let loaded = load_config_source(None, args.preset.as_deref(), "10_benchmark_100k")?;
    let base_cfg = loaded.config;

    println!(
        "Benchmarking `{}` ({:?}, {} steps per count)",
        loaded.preset_id.as_deref().unwrap_or(&base_cfg.name),
        args.backend,
        args.steps
    );
    println!(
        "{:<10} {:<8} {:>8} {:>12} {:>12} {:>16}  DEVICE",
        "COUNT", "BACKEND", "STEPS", "WALL (ms)", "ms/step", "M p-steps/s"
    );
    println!("{}", "-".repeat(86));

    for &count in &args.counts {
        let cfg = scale_benchmark_config(&base_cfg, count);
        ensure_valid_config(&cfg)?;
        match args.backend {
            BackendChoice::Gpu => {
                let mut sim = GpuSimulation::new_headless(&cfg, args.seed)?;
                let dev_name = sim.adapter_name().to_string();
                sim.step(5);
                let _ = sim.readback_stats()?;

                let t0 = Instant::now();
                step_chunked(args.steps, |c| sim.step(c));
                // Force full GPU completion before reading wall time
                let _ = sim.readback_stats()?;
                let secs = t0.elapsed().as_secs_f64();

                let ms = secs * 1000.0;
                let ms_step = ms / args.steps.max(1) as f64;
                let mp_s = (count as f64 * args.steps as f64) / (secs.max(1e-9) * 1e6);
                println!(
                    "{:<10} {:<8} {:>8} {:>12.2} {:>12.4} {:>16.2}  {}",
                    count, "gpu", args.steps, ms, ms_step, mp_s, dev_name
                );
            }
            BackendChoice::Cpu => {
                let mut sim = CpuSimulation::try_new(&cfg, args.seed)?;
                sim.step(2);

                let t0 = Instant::now();
                step_chunked(args.steps, |c| sim.step(c));
                let secs = t0.elapsed().as_secs_f64();

                let ms = secs * 1000.0;
                let ms_step = ms / args.steps.max(1) as f64;
                let mp_s = (count as f64 * args.steps as f64) / (secs.max(1e-9) * 1e6);
                println!(
                    "{:<10} {:<8} {:>8} {:>12.2} {:>12.4} {:>16.2}  CPU (Rayon)",
                    count, "cpu", args.steps, ms, ms_step, mp_s
                );
            }
        }
    }

    Ok(())
}
