"""Serve completed HIVE research, sweep, lab, and zao bundles over read-only MCP stdio (macOS/Linux)."""

from __future__ import annotations

import sys
from pathlib import Path

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from research_mcp_pkg import (  # noqa: E402
    MAX_CONDITIONS,
    MAX_CSV,
    MAX_JSON,
    MAX_SEEDS,
    MAX_STUDY_JSON,
    ORDER,
    ORDER_OBSERVABLES,
    QM_SCHEMA,
    SCHEMA_V1,
    SCHEMA_V2,
    SPECTRUM,
    THERMO,
    _bundle,
    _bundle_context,
    _curve,
    _directory,
    _PublicError,
    _thermo_curve,
    list_studies_data,
    main,
    order_curve_data,
    order_summary_data,
    paired_comparison_data,
    qm_results_data,
    sampling_diagnostics_data,
    seed_summary_data,
    server,
    structure_factor_data,
    study_conditions_data,
    zao_conformer_summary_data,
)

__all__ = [
    "MAX_CONDITIONS",
    "MAX_CSV",
    "MAX_JSON",
    "MAX_SEEDS",
    "MAX_STUDY_JSON",
    "ORDER",
    "ORDER_OBSERVABLES",
    "QM_SCHEMA",
    "SCHEMA_V1",
    "SCHEMA_V2",
    "SPECTRUM",
    "THERMO",
    "_PublicError",
    "_bundle",
    "_bundle_context",
    "_curve",
    "_directory",
    "_thermo_curve",
    "list_studies_data",
    "main",
    "order_curve_data",
    "order_summary_data",
    "paired_comparison_data",
    "qm_results_data",
    "sampling_diagnostics_data",
    "seed_summary_data",
    "server",
    "structure_factor_data",
    "study_conditions_data",
    "zao_conformer_summary_data",
]

if __name__ == "__main__":
    main()
