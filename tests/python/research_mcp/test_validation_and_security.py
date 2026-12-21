"""Security, symlink/hardlink rejection, CSV species header, and sweep observable validation tests."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from fixtures import make_lab_bundle, make_sweep_bundle, make_v1_bundle, make_zao_bundle  # noqa: E402


@unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors and O_NOFOLLOW")
class ResearchMCPValidationSecurityTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "studies"
        self.root.mkdir()
        self.v1 = make_v1_bundle(self.root, "a-research")
        self.sweep = make_sweep_bundle(self.root, "b-sweep", with_diagnostics=False)
        self.lab = make_lab_bundle(self.root, "d-lab")
        self.zao = make_zao_bundle(self.root, "e-zao")

    def test_security_rejects_symlinks_hardlinks_and_malformed_v2(self) -> None:
        from research_mcp import _bundle, _directory, paired_comparison_data

        # Symlinked study directory rejected
        (self.root / "symlink-sweep").symlink_to(self.sweep)
        with _directory(self.root) as root_fd:
            with self.assertRaises(ValueError):
                with _bundle(root_fd, "symlink-sweep"):
                    self.fail("symlink directory was followed")

            # Symlinked and hardlinked run file inside v2 sweep rejected
            run_file = self.sweep / "run_c000_s17.json"
            outside = self.root.parent / "outside_run.json"
            run_file.rename(outside)
            for action in (run_file.symlink_to, run_file.hardlink_to):
                action(outside)
                with self.assertRaises(ValueError):
                    with _bundle(root_fd, "b-sweep"):
                        self.fail("linked run file was followed")
                run_file.unlink()
            outside.rename(run_file)

            # Path traversal in artifacts rejected
            bad_dir = make_sweep_bundle(self.root, "bad-manifest")
            manifest = json.loads((bad_dir / "manifest.json").read_text(encoding="utf-8"))
            manifest["artifacts"]["sweep_summary"] = "../outside.json"
            (bad_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                with _bundle(root_fd, "bad-manifest"):
                    self.fail("path traversal in manifest accepted")

            # Symlinked and hardlinked ZAO artifact rejected via dir_fd/O_NOFOLLOW
            mol_file = self.zao / "molecule.json"
            outside_mol = self.root.parent / "outside_mol.json"
            mol_file.rename(outside_mol)
            for action in (mol_file.symlink_to, mol_file.hardlink_to):
                action(outside_mol)
                with self.assertRaises(ValueError):
                    with _bundle(root_fd, "e-zao"):
                        self.fail("linked ZAO artifact was followed")
                mol_file.unlink()
            outside_mol.rename(mol_file)

            # Strict unit and step isolation between physical ZAO and reduced MD/lab bundles
            for bad_name, mutator in (
                ("zao-reduced", lambda m: m.update(units="reduced")),
                ("zao-steps", lambda m: m.update(steps=10)),
                ("zao-bad-length", lambda m: m.update(length_unit="nm")),
                ("zao-bad-energy", lambda m: m.update(energy_unit="eV")),
                ("zao-bad-backend", lambda m: m.update(backend="cpu")),
            ):
                bad_zao = make_zao_bundle(self.root, bad_name)
                manifest = json.loads((bad_zao / "manifest.json").read_text(encoding="utf-8"))
                mutator(manifest)
                (bad_zao / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaises(ValueError):
                    with _bundle(root_fd, bad_name):
                        self.fail(f"invalid ZAO manifest accepted: {bad_name}")

            for bad_name, mutator in (
                ("sweep-physical", lambda m: m.update(units="physical")),
                ("sweep-zero-steps", lambda m: m.update(steps=0)),
                ("sweep-length-unit", lambda m: m.update(length_unit="angstrom")),
            ):
                bad_sweep = make_sweep_bundle(self.root, bad_name)
                manifest = json.loads((bad_sweep / "manifest.json").read_text(encoding="utf-8"))
                mutator(manifest)
                (bad_sweep / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaises(ValueError):
                    with _bundle(root_fd, bad_name):
                        self.fail(f"invalid sweep manifest accepted: {bad_name}")

            # Invalid metric name rejected
            with self.assertRaises(ValueError):
                paired_comparison_data(root_fd, "d-lab", 0, 1, "seed")
            with self.assertRaises(ValueError):
                paired_comparison_data(root_fd, "b-sweep", 0, 0, "statistics.thermo.potential.mean")

    def test_thermo_curve_species_headers_and_validation(self) -> None:
        from research_mcp import _directory, _thermo_curve

        thermo = self.v1 / "seed-7.csv"
        with _directory(self.root) as root_fd:
            # Single-species export with both *_msqv and *_count
            thermo.write_text(
                "# provenance comment\n"
                "step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure,A_msqv,A_count\n"
                "0,0.0,1.2,-2.4,-1.2,0.8,2.4,0.5,2.4,216\n",
                encoding="utf-8",
            )
            res = _thermo_curve(root_fd, "a-research", 7, 0, 10)
            self.assertEqual(res["rows"][0]["A_msqv"], 2.4)
            self.assertEqual(res["rows"][0]["A_count"], 216)
            self.assertIs(type(res["rows"][0]["A_count"]), int)

            # Multi-species and non-alphanumeric / formula-neutralized headers matching sanitize_csv_header
            thermo.write_text(
                "step,time,Host-Guest_msqv,Na+_msqv,col_-1+1_msqv,col_@SUM(A1)_msqv,"
                "Host-Guest_count,Na+_count,col_-1+1_count,col_@SUM(A1)_count\n"
                "0,0.0,1.1,2.2,3.3,4.4,10,20,0,5\n",
                encoding="utf-8",
            )
            res = _thermo_curve(root_fd, "a-research", 7, 0, 10)
            row = res["rows"][0]
            self.assertEqual(row["Host-Guest_msqv"], 1.1)
            self.assertEqual(row["Na+_msqv"], 2.2)
            self.assertEqual(row["col_-1+1_msqv"], 3.3)
            self.assertEqual(row["col_@SUM(A1)_msqv"], 4.4)
            self.assertEqual(row["Host-Guest_count"], 10)
            self.assertEqual(row["Na+_count"], 20)
            self.assertEqual(row["col_-1+1_count"], 0)
            self.assertEqual(row["col_@SUM(A1)_count"], 5)

            # Legacy CSVs with only THERMO columns or only *_msqv columns remain valid
            thermo.write_text("step,time,temperature\n0,0.0,1.0\n", encoding="utf-8")
            self.assertEqual(_thermo_curve(root_fd, "a-research", 7, 0, 10)["rows"][0]["temperature"], 1.0)
            thermo.write_text("step,time,A_msqv\n0,0.0,2.5\n", encoding="utf-8")
            self.assertEqual(_thermo_curve(root_fd, "a-research", 7, 0, 10)["rows"][0]["A_msqv"], 2.5)

            # Exact 64-character prefix is accepted
            max_prefix = "s" * 64
            thermo.write_text(
                f"step,time,{max_prefix}_msqv,{max_prefix}_count\n0,0.0,1.5,3\n",
                encoding="utf-8",
            )
            row = _thermo_curve(root_fd, "a-research", 7, 0, 10)["rows"][0]
            self.assertEqual(row[f"{max_prefix}_msqv"], 1.5)
            self.assertEqual(row[f"{max_prefix}_count"], 3)

            # Invalid headers must raise masked ValueError
            bad_headers = [
                "unknown_col",
                "A_other",
                "_msqv",
                "_count",
                '"A""B_msqv"',
                "A'B_count",
                '"A,B_msqv"',
                "A B_msqv",
                "A\tB_msqv",
                '"A\nB_msqv"',
                "A\x1fB_count",
                "A\x7fB_msqv",
                "A\x00B_msqv",
                "=A_msqv",
                "+A_msqv",
                "-A_msqv",
                "@A_msqv",
                "=1+1_count",
                f"{'x' * 65}_msqv",
                f"{'x' * 65}_count",
            ]
            for header in bad_headers:
                thermo.write_text(f"step,time,{header}\n0,0.0,1\n", encoding="utf-8")
                with self.assertRaisesRegex(
                    ValueError, "unavailable study, invalid bundle or unknown seed", msg=header
                ):
                    _thermo_curve(root_fd, "a-research", 7, 0, 10)

            # Invalid *_count values (must be non-negative ASCII integers)
            for bad_count in ("-1", "1.5", "1.0", "+1", " 1", "NaN", "Infinity", "abc", ""):
                thermo.write_text(f"step,time,A_count\n0,0.0,{bad_count}\n", encoding="utf-8")
                with self.assertRaisesRegex(
                    ValueError, "unavailable study, invalid bundle or unknown seed", msg=bad_count
                ):
                    _thermo_curve(root_fd, "a-research", 7, 0, 10)

            # Restore minimal fixture
            thermo.write_text("step,time,temperature\n0,0,1\n", encoding="utf-8")

    def test_sweep_observables_allow_null_std_and_sem(self) -> None:
        from research_mcp import (
            _directory,
            list_studies_data,
            paired_comparison_data,
            study_conditions_data,
        )

        # Single-seed sweep (matches default resolve_seeds = [42], EnsembleStats std=None, sem=None)
        make_sweep_bundle(self.root, "f-single-seed-sweep", seeds=[42])

        # Multi-seed sweep with a partial-sample (n=1) observable alongside a full (n=3) observable
        partial_obs = {
            idx: {
                "statistics.thermo.potential.mean": dict(
                    n=3, mean=mean_val, std=1.0, sem=0.5, min=mean_val - 1.0, max=mean_val + 1.0
                ),
                "statistics.order.psi6.mean": dict(n=1, mean=0.75, std=None, sem=None, min=0.75, max=0.75),
            }
            for idx, mean_val in ((0, 20.0), (1, 22.0), (2, 25.0))
        }
        make_sweep_bundle(
            self.root, "g-partial-sample-sweep", seeds=[17, 42, 73], observables_by_cond=partial_obs
        )

        # Minimal sweep fixture omitting n, min, and max while std and sem are null
        minimal_obs = {
            idx: {"statistics.thermo.potential.mean": dict(mean=10.0 + idx, std=None, sem=None)}
            for idx in (0, 1, 2)
        }
        make_sweep_bundle(self.root, "h-minimal-null-sweep", seeds=[42], observables_by_cond=minimal_obs)

        with _directory(self.root) as root_fd:
            listed = list_studies_data(root_fd, offset=0, limit=20)
            by_name = {s["study"]: s for s in listed["studies"]}
            self.assertEqual(by_name["f-single-seed-sweep"]["seeds"], [42])

            single = study_conditions_data(root_fd, "f-single-seed-sweep", offset=0, limit=10)
            self.assertEqual(single["total_conditions"], 3)
            cond0 = single["conditions"][0]
            self.assertEqual(cond0["n_seeds"], 1)
            obs0 = cond0["observables"]["statistics.thermo.potential.mean"]
            self.assertEqual(obs0["n"], 1)
            self.assertEqual(obs0["mean"], 10.0)
            self.assertIsNone(obs0["std"])
            self.assertIsNone(obs0["sem"])
            self.assertEqual(obs0["min"], 10.0)
            self.assertEqual(obs0["max"], 10.0)

            # paired_comparison still requires at least 2 seeds
            with self.assertRaises(ValueError):
                paired_comparison_data(
                    root_fd, "f-single-seed-sweep", 0, 1, "statistics.thermo.potential.mean"
                )

            # Multi-seed sweep preserves numeric std/sem on n=3 and null std/sem on n=1
            partial = study_conditions_data(root_fd, "g-partial-sample-sweep", offset=0, limit=10)
            p_obs = partial["conditions"][0]["observables"]
            self.assertEqual(p_obs["statistics.thermo.potential.mean"]["std"], 1.0)
            self.assertEqual(p_obs["statistics.thermo.potential.mean"]["sem"], 0.5)
            self.assertEqual(p_obs["statistics.order.psi6.mean"]["n"], 1)
            self.assertEqual(p_obs["statistics.order.psi6.mean"]["mean"], 0.75)
            self.assertIsNone(p_obs["statistics.order.psi6.mean"]["std"])
            self.assertIsNone(p_obs["statistics.order.psi6.mean"]["sem"])

            # Minimal fixture omits n, min, max cleanly
            minimal = study_conditions_data(root_fd, "h-minimal-null-sweep", offset=0, limit=10)
            self.assertEqual(
                minimal["conditions"][0]["observables"]["statistics.thermo.potential.mean"],
                dict(mean=10.0, std=None, sem=None),
            )

    def test_sweep_observables_reject_invalid_std_sem_and_null_required_fields(self) -> None:
        from research_mcp import _directory, study_conditions_data

        bad_sweep = make_sweep_bundle(self.root, "bad-obs-sweep", seeds=[42])
        summary_path = bad_sweep / "sweep_summary.json"
        base_summary = json.loads(summary_path.read_text(encoding="utf-8"))

        def write_obs(obs_entry: dict[str, Any]) -> None:
            doc = json.loads(json.dumps(base_summary))
            doc["conditions"][0]["observables"]["statistics.thermo.potential.mean"] = obs_entry
            summary_path.write_text(json.dumps(doc), encoding="utf-8")

        invalid_std_sem_values: list[Any] = [
            True,
            False,
            "0.5",
            float("nan"),
            float("inf"),
            float("-inf"),
            [],
            {},
        ]
        with _directory(self.root) as root_fd:
            for field in ("std", "sem"):
                for bad_val in invalid_std_sem_values:
                    entry: dict[str, Any] = dict(n=1, mean=10.0, std=None, sem=None, min=10.0, max=10.0)
                    entry[field] = bad_val
                    write_obs(entry)
                    with self.assertRaisesRegex(
                        ValueError,
                        "unavailable study, invalid bundle or unknown seed",
                        msg=f"{field}={bad_val!r}",
                    ):
                        study_conditions_data(root_fd, "bad-obs-sweep", offset=0, limit=10)

            for required_field in ("mean", "min", "max", "n"):
                entry = dict(n=1, mean=10.0, std=None, sem=None, min=10.0, max=10.0)
                entry[required_field] = None
                write_obs(entry)
                with self.assertRaisesRegex(
                    ValueError,
                    "unavailable study, invalid bundle or unknown seed",
                    msg=f"{required_field}=None",
                ):
                    study_conditions_data(root_fd, "bad-obs-sweep", offset=0, limit=10)

    def test_lab_curve_csvs_fail_closed_on_malformed_rows(self) -> None:
        from research_mcp import _directory, _thermo_curve, structure_factor_data

        rich_lab = make_lab_bundle(self.root, "d-lab-rich", rich=True)
        samples_path = rich_lab / "samples.csv"
        modes_path = rich_lab / "modes.csv"
        samples_hdr = "condition,value,seed,step,time,centers,fitted,angle_rms_deg,potential_per_site\n"
        valid_sample_0 = "0,4,17,10,0.1,10,10,5.0,-1.0\n"
        valid_sample_1 = "0,4,17,20,0.2,10,10,7.0,-1.0\n"
        modes_hdr = "condition,seed,step,h,k,l,kx,ky,kz,s_k\n"
        valid_mode_0 = "0,17,20,-1,0,0,-0.5,0.0,0.0,1.25\n"
        valid_mode_1 = "0,17,20,0,1,0,0.0,0.5,0.0,2.50\n"
        masked = "unavailable study, invalid bundle or unknown seed"

        bad_sample_rows = [
            ("truncated", "0,4,17,10,0.1\n"),
            ("blank", "\n"),
            ("extra_col", "0,4,17,10,0.1,10,10,5.0,-1.0,extra\n"),
            ("empty_cond", ",4,17,10,0.1,10,10,5.0,-1.0\n"),
            ("neg_cond", "-1,4,17,10,0.1,10,10,5.0,-1.0\n"),
            ("non_ascii_cond", "١,4,17,10,0.1,10,10,5.0,-1.0\n"),
            ("long_cond", f"{'0' * 33},4,17,10,0.1,10,10,5.0,-1.0\n"),
            ("empty_seed", "0,4,,10,0.1,10,10,5.0,-1.0\n"),
            ("neg_seed", "0,4,-17,10,0.1,10,10,5.0,-1.0\n"),
            ("non_ascii_seed", "0,4,١٧,10,0.1,10,10,5.0,-1.0\n"),
            ("long_seed", f"0,4,{'1' * 33},10,0.1,10,10,5.0,-1.0\n"),
            ("bad_seed_non_matching_cond", "1,65,bad,10,0.1,10,10,1.5,-1.5\n"),
        ]
        bad_mode_rows = [
            ("truncated", "0,17,20,-1,0\n"),
            ("blank", "\n"),
            ("extra_col", "0,17,20,-1,0,0,-0.5,0.0,0.0,1.25,extra\n"),
            ("empty_cond", ",17,20,-1,0,0,-0.5,0.0,0.0,1.25\n"),
            ("neg_cond", "-1,17,20,-1,0,0,-0.5,0.0,0.0,1.25\n"),
            ("non_ascii_cond", "١,17,20,-1,0,0,-0.5,0.0,0.0,1.25\n"),
            ("long_cond", f"{'0' * 33},17,20,-1,0,0,-0.5,0.0,0.0,1.25\n"),
            ("empty_seed", "0,,20,-1,0,0,-0.5,0.0,0.0,1.25\n"),
            ("neg_seed", "0,-17,20,-1,0,0,-0.5,0.0,0.0,1.25\n"),
            ("non_ascii_seed", "0,١٧,20,-1,0,0,-0.5,0.0,0.0,1.25\n"),
            ("long_seed", f"0,{'1' * 33},20,-1,0,0,-0.5,0.0,0.0,1.25\n"),
            ("bad_seed_non_matching_cond", "1,bad,20,-2,1,0,-1.0,0.5,0.0,3.75\n"),
        ]

        with _directory(self.root) as root_fd:
            for label, bad_row in bad_sample_rows:
                samples_path.write_text(samples_hdr + bad_row + valid_sample_0, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, masked, msg=f"samples:{label}"):
                    _thermo_curve(root_fd, "d-lab-rich", 17, 0, 10, condition=0)

            # Full-file row counting for total_rows/matched_rows scans trailing rows too, so a malformed
            # trailing row fails closed immediately even on page 1.
            samples_path.write_text(
                samples_hdr + valid_sample_0 + valid_sample_1 + "0,4,bad,30,0.3,10,10,8.0,-1.0\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, masked):
                _thermo_curve(root_fd, "d-lab-rich", 17, 0, 1, condition=0)

            samples_path.write_text(samples_hdr + valid_sample_0 + valid_sample_1, encoding="utf-8")
            page1 = _thermo_curve(root_fd, "d-lab-rich", 17, 0, 1, condition=0)
            self.assertEqual([r["step"] for r in page1["rows"]], [10])
            self.assertEqual(page1["total_rows"], 2)
            self.assertEqual(page1["matched_rows"], 2)
            self.assertEqual(page1["next_offset"], 1)

            for label, bad_row in bad_mode_rows:
                modes_path.write_text(modes_hdr + bad_row + valid_mode_0 + valid_mode_1, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, masked, msg=f"modes-filtered:{label}"):
                    structure_factor_data(root_fd, "d-lab-rich", seed=17, offset=0, limit=10, condition=0)
                with self.assertRaisesRegex(
                    ValueError, masked, msg=f"modes-unfiltered-before-offset:{label}"
                ):
                    structure_factor_data(
                        root_fd, "d-lab-rich", seed=None, offset=1, limit=10, condition=None
                    )

            # Full-file counting for modes.csv fails closed on trailing malformed rows even on page 1.
            modes_path.write_text(
                modes_hdr + valid_mode_0 + valid_mode_1 + "0,bad,20,1,0,0,0.5,0.0,0.0,3.0\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, masked):
                structure_factor_data(root_fd, "d-lab-rich", seed=None, offset=0, limit=1, condition=None)

            modes_path.write_text(modes_hdr + valid_mode_0 + valid_mode_1, encoding="utf-8")
            mpage1 = structure_factor_data(
                root_fd, "d-lab-rich", seed=None, offset=0, limit=1, condition=None
            )
            self.assertEqual(len(mpage1["rows"]), 1)
            self.assertEqual(mpage1["total_rows"], 2)
            self.assertEqual(mpage1["matched_rows"], 2)
            self.assertEqual(mpage1["next_offset"], 1)


if __name__ == "__main__":
    unittest.main()
