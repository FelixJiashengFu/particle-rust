use hive_core::ThermostatMode;

use super::*;
use crate::thermo::ThermoPoint;

#[test]
fn a_non_canonical_run_reports_no_heat_capacity() {
    let (mut cfg, snap, history, _) = make_test_fixture();
    let mut build = |thermostat, drift: f32| {
        cfg.simulation.thermostat = thermostat;
        let mut energies = ThermoHistory::new(64);
        for step in 0..64u64 {
            energies.push(ThermoPoint {
                step,
                time: step as f64,
                temperature: 1.5,
                potential_energy: (step * 7 % 11) as f32 + drift * step as f32,
                ..history.points()[0].clone()
            });
        }
        let export_config = AnalyticsExportConfig::for_config(&cfg);
        AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &cfg,
            snapshot: &snap,
            thermo_history: Some(&energies),
            virial: Some(0.0),
            msd_history: None,
            msd_origin_time: None,
            order_history: None,
            wall_secs: None,
            provenance: make_provenance(&cfg, &export_config.params),
            export_config,
            cached: CachedObservables::default(),
            force_recompute: false,
        })
    };
    let good = build(ThermostatMode::NoseHoover, 0.0);
    let steady = good.thermo_stats.unwrap();
    let table = format_thermo_markdown_table(&steady, &good.provenance, &good.caveats);
    let value = format!("C_V/(N k_B) = {:.3} (NVT", steady.cv_per_particle.unwrap());
    assert!(table.contains(&value), "{table}");
    // Longer sampling would not help a drifting run with this thermostat either.
    for drift in [0.0, 1.0] {
        let damped = build(ThermostatMode::Berendsen, drift);
        let sum = damped.thermo_stats.unwrap();
        assert_eq!(sum.cv_per_particle, None);
        assert_eq!(sum.cv_omitted_reason, damped.caveats.non_canonical_reason);
        // Studio passes statistics that still hold a value.
        let table = format_thermo_markdown_table(&steady, &damped.provenance, &damped.caveats);
        assert!(table.contains("C_V/(N k_B) = — (not canonical: Berendsen"));
    }
}
