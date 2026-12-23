use crate::stats::{Ensemble, ThermoSummary};

use super::config::{ExportCaveats, RunProvenance};
use crate::caveats::is_drift_significant;

/// Formats a thermodynamic summary into a Markdown table preserving `drift_err`,
/// drift significance flags (`|drift| > 3 * drift_err`), non-canonical `C_V` warnings,
/// equilibration discard fraction, and compact run provenance.
pub fn format_thermo_markdown_table(
    sum: &ThermoSummary,
    provenance: &RunProvenance,
    caveats: &ExportCaveats,
) -> String {
    let mut md = String::from(
        "| quantity | mean | SEM | σ | drift/t | drift_err | drift_sig | n | g |\n|---|---|---|---|---|---|---|---|---|\n",
    );
    for (name, st) in [
        ("T", &sum.temperature),
        ("KE", &sum.kinetic),
        ("PE", &sum.potential),
        ("Etot", &sum.total),
        ("P", &sum.pressure),
    ]
    .into_iter()
    .chain(sum.density.as_ref().map(|density| ("ρ", density)))
    {
        let sig = is_drift_significant(st);
        let drift_err_str = match st.drift_err {
            Some(err) if err.is_finite() => format!("{err:.2e}"),
            _ => "—".to_string(),
        };
        let sig_str = if sig { "⚠ yes" } else { "no" };
        md.push_str(&format!(
            "| {name} | {:.6} | {:.2e} | {:.4e} | {:.3e} | {drift_err_str} | {sig_str} | {} | {:.1} |\n",
            st.mean, st.sem, st.std, st.drift, st.n, st.inefficiency
        ));
    }

    let ens = match sum.ensemble {
        Ensemble::Nve => "NVE · kinetic fluctuations (Lebowitz)",
        Ensemble::Nvt => "NVT · total-energy fluctuations",
        Ensemble::Npt => "NPT · not defined by energy fluctuations",
    };
    let cv = sum
        .cv_per_particle
        .map_or("—".to_string(), |v| format!("{v:.3}"));

    if caveats.canonical_fluctuations {
        md.push_str(&format!("\nC_V/(N k_B) = {cv} ({ens})\n"));
    } else {
        let reason = caveats
            .non_canonical_reason
            .as_deref()
            .unwrap_or("non-canonical ensemble");
        md.push_str(&format!(
            "\nC_V/(N k_B) = {cv} ({ens}) — ⚠ WARNING: not canonical, indicative only ({reason})\n"
        ));
    }

    md.push_str(&format!(
        "Equilibration discard: {:.0}% (stats_discard={:.2})\n",
        provenance.analytics_params.stats_discard * 100.0,
        provenance.analytics_params.stats_discard
    ));
    md.push_str(&format!("Provenance: {}\n", provenance.compact_summary()));
    md
}
