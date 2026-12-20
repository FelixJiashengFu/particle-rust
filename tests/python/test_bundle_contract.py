"""Unit tests for hive-study/2 sweep bundle contract and report_html compatibility."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import _paths  # noqa: F401
from bundle_contract import collect_bundle_files, required_v2_files, validate_manifest_v2
from research import sha256, verify


class SweepBundleContractTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _build_sweep(self, folder: Path, *, with_report_html: bool, write_html_file: bool) -> dict:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "sweep_summary.json").write_text(
            json.dumps({"name": "Sweep", "conditions": []}), encoding="utf-8"
        )
        (folder / "sweep_table.csv").write_text("condition_index,n_seeds\n0,1\n", encoding="utf-8")
        (folder / "run_c000_s1.json").write_text(json.dumps({"provenance": {"seed": 1}}), encoding="utf-8")
        (folder / "run_c000_s1_thermo.csv").write_text(
            "step,time,potential_energy\n0,0,-1.0\n", encoding="utf-8"
        )
        (folder / "ro-crate-metadata.json").write_text(
            json.dumps({"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": []}),
            encoding="utf-8",
        )
        if write_html_file:
            (folder / "index.html").write_text("<!doctype html><html></html>\n", encoding="utf-8")
        artifacts: dict[str, object] = {
            "sweep_summary": "sweep_summary.json",
            "sweep_table": "sweep_table.csv",
            "diagnostics": None,
            "ro_crate": "ro-crate-metadata.json",
        }
        if with_report_html:
            artifacts["report_html"] = "index.html"
        manifest = {
            "schema": "hive-study/2",
            "study_kind": "sweep",
            "name": "Sweep",
            "backend": "cpu",
            "seeds": [1],
            "steps": 10,
            "units": "reduced",
            "binary_version": "0.12.1",
            "parameter_axes": [],
            "conditions": [
                {
                    "condition_index": 0,
                    "params": {},
                    "run_files": ["run_c000_s1.json"],
                    "thermo_files": ["run_c000_s1_thermo.csv"],
                }
            ],
            "artifacts": artifacts,
            "diagnostics": {"status": "unavailable", "file": None},
            "openmm_passed": None,
        }
        (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        lines = [f"{sha256(path)}  {relpath}\n" for relpath, path in collect_bundle_files(folder)]
        (folder / "SHA256SUMS.txt").write_text("".join(lines), encoding="ascii")
        return manifest

    @staticmethod
    def _check_file(folder: Path):
        def _check(name: str, _limit: int) -> None:
            if not (folder / name).is_file():
                raise ValueError(f"missing {name}")

        return _check

    def test_legacy_sweep_without_index_html_passes(self) -> None:
        legacy_dir = self.root / "legacy-sweep"
        manifest = self._build_sweep(legacy_dir, with_report_html=False, write_html_file=False)
        self.assertNotIn("index.html", required_v2_files("sweep", manifest))
        validate_manifest_v2(manifest, check_file=self._check_file(legacy_dir))
        self.assertEqual(verify(legacy_dir), 6)

    def test_sweep_with_report_html_validates_index_html(self) -> None:
        modern_dir = self.root / "modern-sweep"
        manifest = self._build_sweep(modern_dir, with_report_html=True, write_html_file=True)
        self.assertIn("index.html", required_v2_files("sweep", manifest))
        validate_manifest_v2(manifest, check_file=self._check_file(modern_dir))
        self.assertEqual(verify(modern_dir), 7)

    def test_sweep_declaring_report_html_fails_when_index_html_missing(self) -> None:
        broken_dir = self.root / "broken-sweep"
        manifest = self._build_sweep(broken_dir, with_report_html=True, write_html_file=False)
        with self.assertRaises(ValueError):
            validate_manifest_v2(manifest, check_file=self._check_file(broken_dir))
        with self.assertRaises(ValueError):
            verify(broken_dir)

    def test_sweep_with_xyz_files_validates_and_preserves_metadata(self) -> None:
        xyz_dir = self.root / "xyz-sweep"
        manifest = self._build_sweep(xyz_dir, with_report_html=True, write_html_file=True)
        (xyz_dir / "run_c000_s1.xyz.gz").write_bytes(b"fake-xyz-payload")
        manifest["conditions"][0]["xyz_files"] = ["run_c000_s1.xyz.gz"]
        (xyz_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        lines = [f"{sha256(path)}  {relpath}\n" for relpath, path in collect_bundle_files(xyz_dir)]
        (xyz_dir / "SHA256SUMS.txt").write_text("".join(lines), encoding="ascii")

        _, conditions = validate_manifest_v2(manifest, check_file=self._check_file(xyz_dir))
        self.assertEqual(conditions[0]["xyz_files"], ["run_c000_s1.xyz.gz"])
        self.assertEqual(verify(xyz_dir), 8)

    def test_sweep_xyz_files_rejects_unsafe_length_mismatch_and_missing(self) -> None:
        xyz_dir = self.root / "bad-xyz-sweep"
        manifest = self._build_sweep(xyz_dir, with_report_html=False, write_html_file=False)

        for bad_xyz in (
            ["../escape.xyz.gz"],
            ["sub/run_c000_s1.xyz.gz"],
            [],
            ["run_c000_s1.xyz.gz", "run_c000_s2.xyz.gz"],
            "run_c000_s1.xyz.gz",
        ):
            bad_manifest = json.loads(json.dumps(manifest))
            bad_manifest["conditions"][0]["xyz_files"] = bad_xyz
            with self.assertRaises(ValueError, msg=f"expected rejection for {bad_xyz!r}"):
                validate_manifest_v2(bad_manifest, check_file=self._check_file(xyz_dir))

        missing_manifest = json.loads(json.dumps(manifest))
        missing_manifest["conditions"][0]["xyz_files"] = ["run_c000_s1.xyz.gz"]
        with self.assertRaises(ValueError):
            validate_manifest_v2(missing_manifest, check_file=self._check_file(xyz_dir))


class LabBundleContractTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _build_lab(
        self,
        folder: Path,
        *,
        declare_thermo_trace: bool = True,
        write_thermo_trace: bool = True,
        declare_sites: bool = True,
        write_sites: bool = True,
    ) -> dict:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "study.json").write_text(json.dumps({"name": "Lab"}), encoding="utf-8")
        (folder / "summary.csv").write_text("condition,value,metric\n0,4,angle_rms_deg\n", encoding="utf-8")
        (folder / "samples.csv").write_text(
            "condition,value,seed,step,time,centers,fitted,angle_rms_deg,potential_per_site\n"
            "0,4,17,10,0.1,10,10,5.0,-1.0\n",
            encoding="utf-8",
        )
        (folder / "modes.csv").write_text("condition,seed,step,h,k,l,kx,ky,kz,s_k\n", encoding="utf-8")
        (folder / "index.html").write_text("<!doctype html><html></html>\n", encoding="utf-8")
        (folder / "ro-crate-metadata.json").write_text(
            json.dumps({"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": []}),
            encoding="utf-8",
        )
        if write_thermo_trace:
            (folder / "thermo_trace.csv").write_text(
                "condition,value,seed,step,time,temperature,potential_per_site\n0,4,17,10,0.1,1.0,-1.0\n",
                encoding="utf-8",
            )
        if write_sites:
            (folder / "sites.csv").write_text(
                "condition,seed,step,id,type,x,y,z\n0,17,10,0,0,0,0,0\n",
                encoding="utf-8",
            )
        artifacts: dict[str, object] = {
            "study_json": "study.json",
            "summary_csv": "summary.csv",
            "samples_csv": "samples.csv",
            "modes_csv": "modes.csv",
            "report_html": "index.html",
            "diagnostics": None,
            "ro_crate": "ro-crate-metadata.json",
        }
        if declare_thermo_trace:
            artifacts["thermo_trace_csv"] = "thermo_trace.csv"
        if declare_sites:
            artifacts["sites_csv"] = "sites.csv"
        manifest = {
            "schema": "hive-study/2",
            "study_kind": "lab",
            "name": "Lab",
            "backend": "cpu",
            "seeds": [17],
            "steps": 10,
            "units": "reduced",
            "binary_version": "0.12.1",
            "parameter_axes": [],
            "conditions": [{"condition_index": 0, "params": {}}],
            "artifacts": artifacts,
            "diagnostics": {"status": "unavailable", "file": None},
            "openmm_passed": None,
        }
        (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return manifest

    @staticmethod
    def _check_file(folder: Path):
        def _check(name: str, _limit: int) -> None:
            if not (folder / name).is_file():
                raise ValueError(f"missing {name}")

        return _check

    def test_lab_validates_declared_thermo_trace_and_sites_and_exposes_meta(self) -> None:
        lab_dir = self.root / "modern-lab"
        manifest = self._build_lab(lab_dir)
        meta, _ = validate_manifest_v2(manifest, check_file=self._check_file(lab_dir))
        self.assertEqual(meta.get("thermo_trace_csv"), "thermo_trace.csv")

    def test_lab_fails_when_declared_thermo_trace_missing(self) -> None:
        lab_dir = self.root / "missing-trace"
        manifest = self._build_lab(lab_dir, declare_thermo_trace=True, write_thermo_trace=False)
        with self.assertRaises(ValueError):
            validate_manifest_v2(manifest, check_file=self._check_file(lab_dir))

    def test_lab_fails_when_declared_sites_missing(self) -> None:
        lab_dir = self.root / "missing-sites"
        manifest = self._build_lab(lab_dir, declare_sites=True, write_sites=False)
        with self.assertRaises(ValueError):
            validate_manifest_v2(manifest, check_file=self._check_file(lab_dir))

    def test_lab_rejects_unsafe_thermo_trace_or_sites_filenames(self) -> None:
        lab_dir = self.root / "unsafe-lab"
        manifest = self._build_lab(lab_dir)
        for key in ("thermo_trace_csv", "sites_csv"):
            bad = json.loads(json.dumps(manifest))
            bad["artifacts"][key] = "../escape.csv"
            with self.assertRaises(ValueError):
                validate_manifest_v2(bad, check_file=self._check_file(lab_dir))

    def test_legacy_lab_without_thermo_trace_or_sites_in_manifest_passes(self) -> None:
        lab_dir = self.root / "legacy-lab"
        manifest = self._build_lab(
            lab_dir,
            declare_thermo_trace=False,
            write_thermo_trace=False,
            declare_sites=False,
            write_sites=False,
        )
        meta, _ = validate_manifest_v2(manifest, check_file=self._check_file(lab_dir))
        self.assertNotIn("thermo_trace_csv", meta)


if __name__ == "__main__":
    unittest.main()
