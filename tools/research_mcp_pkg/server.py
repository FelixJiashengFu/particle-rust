"""FastMCP server wiring and stdio CLI entrypoint for HIVE research bundles."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from research_mcp_pkg.curves import _thermo_curve, order_curve_data, structure_factor_data
from research_mcp_pkg.diagnostics import order_summary_data, sampling_diagnostics_data
from research_mcp_pkg.io import _directory
from research_mcp_pkg.paired import paired_comparison_data
from research_mcp_pkg.projections import qm_results_data
from research_mcp_pkg.studies import list_studies_data, seed_summary_data, study_conditions_data
from research_mcp_pkg.zao import zao_conformer_summary_data

CLI_DESCRIPTION = (
    "Serve completed HIVE research, sweep, lab, and zao bundles over read-only MCP stdio (macOS/Linux)."
)


def _register_discovery_tools(mcp: Any, root: int, read_only: Any) -> None:
    @mcp.tool(annotations=read_only)
    def list_studies(offset: int = 0, limit: int = 10) -> dict[str, object]:
        """List research, sweep, lab, and zao studies with seeds, kind, units, and OpenMM status, and name skipped folders with a reason. Limit 1..50."""
        return list_studies_data(root, offset=offset, limit=limit)

    @mcp.tool(annotations=read_only)
    def sampling_diagnostics(
        study: str, column: str | None = None, offset: int = 0, limit: int = 50
    ) -> dict[str, object]:
        """Return per-seed or paginated per-condition sampling errors and replica checks, or unavailable status. Limit 1..50."""
        return sampling_diagnostics_data(root, study, column=column, offset=offset, limit=limit)

    @mcp.tool(annotations=read_only)
    def study_conditions(
        study: str,
        offset: int = 0,
        limit: int = 20,
        param_filters: dict[str, int | float | dict[str, int | float]] | None = None,
        equilibration_status: str | list[str] | None = None,
        caveat_filter: dict[str, bool] | None = None,
        observables: list[str] | None = None,
        sort_by: str | None = None,
        sort_order: str = "asc",
    ) -> dict[str, object]:
        """Return paginated condition parameters, rigor metadata, power diagnostics, and observable summaries with optional filters, sorting, and observable projection. Limit 1..50."""
        return study_conditions_data(
            root,
            study,
            offset=offset,
            limit=limit,
            param_filters=param_filters,
            equilibration_status=equilibration_status,
            caveat_filter=caveat_filter,
            observables=observables,
            sort_by=sort_by,
            sort_order=sort_order,
        )

    @mcp.tool(annotations=read_only)
    def paired_comparison(
        study: str,
        baseline: int,
        candidate: int | None = None,
        metric: str | None = None,
        candidates: list[int] | None = None,
        all_conditions: bool = False,
        metrics: list[str] | None = None,
        p_adjust: str = "holm",
    ) -> dict[str, object]:
        """Compare conditions by matched seed with 95% CIs, paired t-tests, sign tests, Holm/BH adjustments, power diagnostics, and caveats, or unavailable status."""
        return paired_comparison_data(
            root,
            study,
            baseline,
            candidate,
            metric,
            candidates=candidates,
            all_conditions=all_conditions,
            metrics=metrics,
            p_adjust=p_adjust,
        )


def _register_curve_tools(mcp: Any, root: int, read_only: Any) -> None:
    @mcp.tool(annotations=read_only)
    def thermo_curve(
        study: str,
        seed: int,
        offset: int = 0,
        limit: int = 20,
        condition: int | None = None,
        min_step: int | None = None,
        max_step: int | None = None,
        min_time: float | None = None,
        max_time: float | None = None,
        stride: int = 1,
        columns: list[str] | None = None,
    ) -> dict[str, object]:
        """Read thermodynamic time-series rows for research, sweep, or lab bundles with optional step/time windowing, striding, and column projection. Limit 1..50."""
        return _thermo_curve(
            root,
            study,
            seed,
            offset,
            limit,
            condition=condition,
            min_step=min_step,
            max_step=max_step,
            min_time=min_time,
            max_time=max_time,
            stride=stride,
            columns=columns,
        )

    @mcp.tool(annotations=read_only)
    def order_curve(
        study: str,
        seed: int,
        offset: int = 0,
        limit: int = 20,
        condition: int | None = None,
        min_step: int | None = None,
        max_step: int | None = None,
        min_time: float | None = None,
        max_time: float | None = None,
        stride: int = 1,
        columns: list[str] | None = None,
    ) -> dict[str, object]:
        """Read bond-order time series for research or sweep bundles with optional step/time windowing, striding, and column projection. Limit 1..50."""
        return order_curve_data(
            root,
            study,
            seed,
            offset=offset,
            limit=limit,
            condition=condition,
            min_step=min_step,
            max_step=max_step,
            min_time=min_time,
            max_time=max_time,
            stride=stride,
            columns=columns,
        )

    @mcp.tool(annotations=read_only)
    def structure_factor(
        study: str,
        seed: int | None = None,
        offset: int = 0,
        limit: int = 20,
        condition: int | None = None,
        min_k: float | None = None,
        max_k: float | None = None,
        min_step: int | None = None,
        max_step: int | None = None,
        stride: int = 1,
        columns: list[str] | None = None,
    ) -> dict[str, object]:
        """Read S(k) for research or sweep bundles or modes.csv for lab bundles with optional wavevector/step windowing, striding, and column projection. Limit 1..50."""
        return structure_factor_data(
            root,
            study,
            seed=seed,
            offset=offset,
            limit=limit,
            condition=condition,
            min_k=min_k,
            max_k=max_k,
            min_step=min_step,
            max_step=max_step,
            stride=stride,
            columns=columns,
        )


def _register_summary_tools(mcp: Any, root: int, read_only: Any) -> None:
    @mcp.tool(annotations=read_only)
    def seed_summary(study: str, seed: int, condition: int | None = None) -> dict[str, object]:
        """Read allowlisted provenance, summary stats, caveats, or lab equilibration for one seed."""
        return seed_summary_data(root, study, seed, condition=condition)

    @mcp.tool(annotations=read_only)
    def qm_results(
        study: str,
        tool: str | None = None,
        seed: int | None = None,
        offset: int = 0,
        limit: int = 20,
        condition: int | None = None,
    ) -> dict[str, object]:
        """Read validated, paginated hive-qm/1 records attached to a study bundle. Limit 1..50."""
        return qm_results_data(
            root, study, tool=tool, seed=seed, condition=condition, offset=offset, limit=limit
        )

    @mcp.tool(annotations=read_only)
    def order_summary(study: str, condition: int | None = None) -> dict[str, object]:
        """Read bond-order summary for research or sweep bundles, or unavailable status."""
        return order_summary_data(root, study, condition=condition)

    @mcp.tool(annotations=read_only)
    def zao_conformer_summary(study: str) -> dict[str, object]:
        """Read allowlisted ZAO molecule metadata, conformer energies, and embedding dims, or unavailable status."""
        return zao_conformer_summary_data(root, study)


def server(root: int) -> Any:
    # https://pypi.org/project/mcp/1.30.0/ (FastMCP v1)
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    read_only = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    mcp = FastMCP("Particle/Dance Research", log_level="WARNING")
    _register_discovery_tools(mcp, root, read_only)
    _register_curve_tools(mcp, root, read_only)
    _register_summary_tools(mcp, root, read_only)
    return mcp


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=CLI_DESCRIPTION)
    cli.add_argument("--root", type=Path, required=True, help="dedicated parent of result bundles")
    args = cli.parse_args(argv)
    try:
        with _directory(args.root) as root_fd:
            server(root_fd).run(transport="stdio")
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
