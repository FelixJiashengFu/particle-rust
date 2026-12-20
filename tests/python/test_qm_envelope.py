"""Tests for shared hive-qm/1 envelope, CLI output flags, bundle attachment, HTML cards, and MCP queries."""

import importlib
import io
import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import _paths
import bundle_contract
import molecular_qm
import qm_envelope
import quantum_morse
import research
from _bundle_fixtures import (
    make_sealed_lab_bundle,
    make_sealed_sweep_bundle,
    make_sealed_zao_bundle,
)
from _bundle_fixtures import (
    make_sealed_research_bundle as _make_sealed_research_bundle,
)

FIXTURES = _paths.REPO_ROOT / "tests" / "fixtures"
ALL_14_QM_TOOLS = (
    "molecular_qm",
    "periodic_xtb",
    "qm_aimd",
    "qm_embedding",
    "qm_engine",
    "qm_ir",
    "qm_neb",
    "qm_nmr",
    "qm_orbitals",
    "qm_raman",
    "qm_relax",
    "qm_ts",
    "qm_uvvis",
    "quantum_morse",
)


class QmEnvelopeParserAndContractTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_all_14_qm_scripts_expose_shared_output_flags_and_build_envelope(self):
        for tool_name in ALL_14_QM_TOOLS:
            with self.subTest(tool=tool_name):
                mod = importlib.import_module(tool_name)
                cli = mod.command() if hasattr(mod, "command") else mod.parser()
                option_strings = {opt for action in cli._actions for opt in action.option_strings}
                for flag in ("--out-json", "--study-dir", "--seed", "--condition", "--label"):
                    self.assertIn(flag, option_strings, f"{tool_name} missing {flag}")

                script_path = _paths.TOOLS_DIR / f"{tool_name}.py"
                dummy_input = self.root / f"{tool_name}.xyz"
                dummy_input.write_text("2\nH2\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
                if tool_name == "periodic_xtb":
                    args = cli.parse_args(
                        [
                            str(dummy_input),
                            "--steps",
                            "0",
                            "--atomic-number",
                            "H=1",
                            "--angstrom-per-unit",
                            "1.0",
                            "--seed",
                            "17",
                            "--label",
                            "check1",
                        ]
                    )
                    raw: object = [
                        {
                            "step": 0,
                            "tblite_version": "0.8.0",
                            "method": "GFN2-xTB",
                            "energy_ev": -31.5,
                            "force_component_rmse_ev_per_angstrom": 0.02,
                            "max_force_error_ev_per_angstrom": 0.05,
                        }
                    ]
                elif tool_name == "quantum_morse":
                    args = cli.parse_args(
                        [
                            "--angstrom-per-unit",
                            "1.0",
                            "--ev-per-energy-unit",
                            "1.0",
                            "--label",
                            "fit1",
                        ]
                    )
                    args.pair = "H-H"
                    raw = {
                        "source": {"pyscf_version": "2.15.1", "basis": "cc-pvdz", "method": "singlet FCI"},
                        "fit": {
                            "depth_ev": 4.5,
                            "equilibrium_angstrom": 0.74,
                            "train_rmse_ev": 0.001,
                            "holdout_rmse_ev": 0.002,
                            "max_abs_error_ev": 0.005,
                        },
                    }
                else:
                    raw = {
                        "pyscf_version": "2.15.1",
                        "method": "pbe",
                        "basis": "sto-3g",
                        "conv_tol": 1e-10,
                        "dft_grid_level": 3,
                        "total_energy_eh": -1.12,
                        "max_force_eh_per_bohr": 0.001,
                    }
                    argv = [str(dummy_input), "--method", "pbe", "--basis", "sto-3g", "--label", "smoke"]
                    if tool_name == "qm_neb":
                        argv.insert(1, str(dummy_input))
                    elif tool_name == "qm_embedding":
                        charges_csv = self.root / "charges.csv"
                        charges_csv.write_text(
                            "id,charge_e,x_angstrom,y_angstrom,z_angstrom\n10,0.5,0,0,3\n", encoding="utf-8"
                        )
                        argv += ["--charges", str(charges_csv)]
                    elif tool_name in ("qm_aimd", "qm_orbitals", "qm_relax"):
                        argv += ["--out", str(self.root / f"{tool_name}-out")]
                        if tool_name == "qm_aimd":
                            argv += ["--steps", "1"]
                    args = cli.parse_args(argv)

                env = qm_envelope.build_envelope(tool_name, script_path, args, raw)
                self.assertEqual(env["schema"], "hive-qm/1")
                self.assertEqual(env["tool"], tool_name)
                self.assertEqual(env["script_sha256"], research.sha256(script_path))
                self.assertRegex(env["input"]["sha256"], r"^[0-9a-f]{64}$")
                self.assertIn("solver", env)
                self.assertIn("summary", env)
                self.assertIn("payload", env)
                if tool_name == "periodic_xtb":
                    self.assertIsInstance(env["payload"]["frames"], list)
                    self.assertAlmostEqual(env["summary"]["energy_ev"], -31.5)
                    self.assertAlmostEqual(env["summary"]["force_component_rmse_ev_per_angstrom"], 0.02)
                    self.assertAlmostEqual(env["summary"]["max_force_error_ev_per_angstrom"], 0.05)

    def test_out_json_atomic_write_and_refuse_overwrite(self):
        out_json = self.root / "nested" / "morse.json"
        csv_path = self.root / "curve.csv"
        csv_path.write_text(
            "r_angstrom,interaction_ev\n"
            + "".join(
                f"{r:.4f},{quantum_morse.morse(r, 3.2, 1.4, 1.15):.8f}\n"
                for r in [0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.8, 2.2, 2.7, 3.4]
            ),
            encoding="utf-8",
        )
        cli = quantum_morse.parser()
        args = cli.parse_args(
            [
                "--csv",
                str(csv_path),
                "--pair",
                "A-B",
                "--angstrom-per-unit",
                "1.0",
                "--ev-per-energy-unit",
                "1.0",
                "--out-json",
                str(out_json),
            ]
        )
        env = qm_envelope.run_qm_cli(
            cli,
            quantum_morse.report,
            tool="quantum_morse",
            script_path=_paths.TOOLS_DIR / "quantum_morse.py",
            args=args,
        )
        self.assertTrue(out_json.is_file())
        loaded = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(loaded["schema"], "hive-qm/1")
        self.assertEqual(loaded["tool"], "quantum_morse")
        self.assertEqual(loaded["input"]["sha256"], research.sha256(csv_path))
        self.assertAlmostEqual(loaded["summary"]["depth_ev"], 3.2, places=4)
        self.assertEqual(loaded, env)

        # Running again with the same --out-json must refuse to overwrite.
        with self.assertRaises(SystemExit) as ctx:
            with redirect_stdout(io.StringIO()):
                qm_envelope.run_qm_cli(
                    cli,
                    quantum_morse.report,
                    tool="quantum_morse",
                    script_path=_paths.TOOLS_DIR / "quantum_morse.py",
                    args=args,
                )
        self.assertNotEqual(ctx.exception.code, 0)

    def test_stdout_default_emits_hive_qm_envelope(self):
        csv_path = self.root / "curve.csv"
        csv_path.write_text(
            "r_angstrom,interaction_ev\n"
            + "".join(
                f"{r:.4f},{quantum_morse.morse(r, 3.2, 1.4, 1.15):.8f}\n"
                for r in [0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.8, 2.2, 2.7, 3.4]
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [
                sys.executable,
                str(_paths.TOOLS_DIR / "quantum_morse.py"),
                "--csv",
                str(csv_path),
                "--pair",
                "A-B",
                "--angstrom-per-unit",
                "1.0",
                "--ev-per-energy-unit",
                "1.0",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        doc = json.loads(proc.stdout)
        self.assertEqual(doc["schema"], "hive-qm/1")
        self.assertEqual(doc["tool"], "quantum_morse")
        self.assertEqual(doc["input"]["file"], "curve.csv")
        self.assertEqual(doc["input"]["sha256"], research.sha256(csv_path))
        self.assertIn("hive_fragment", doc["payload"])

    @unittest.skipUnless(find_spec("pyscf"), "requires PySCF")
    def test_molecular_qm_cli_and_study_dir_attachment_v2_and_v1(self):
        for schema, name in (("hive-study/2", "study-v2"), ("hive-research/1", "study-v1")):
            with self.subTest(schema=schema):
                bundle = _make_sealed_research_bundle(self.root, name, schema=schema)
                before_html = (bundle / "index.html").read_text(encoding="utf-8")
                self.assertNotIn("Quantum chemistry checks", before_html)

                proc = subprocess.run(
                    [
                        sys.executable,
                        str(_paths.TOOLS_DIR / "molecular_qm.py"),
                        str(FIXTURES / "qm-water.xyz"),
                        "--method",
                        "pbe",
                        "--basis",
                        "sto-3g",
                        "--study-dir",
                        str(bundle),
                        "--seed",
                        "17",
                        "--label",
                        "water",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(proc.stdout.strip(), "")

                # Verify bundle integrity & RO-Crate sealing.
                research.verify(bundle)
                qm_file = bundle / "seed-17-qm-molecular_qm-water.json"
                self.assertTrue(qm_file.is_file())
                qm_doc = json.loads(qm_file.read_text(encoding="utf-8"))
                self.assertEqual(qm_doc["schema"], "hive-qm/1")
                self.assertEqual(qm_doc["tool"], "molecular_qm")
                self.assertEqual(qm_doc["input"]["seed"], 17)
                self.assertEqual(qm_doc["input"]["study_schema"], schema)
                self.assertEqual(qm_doc["solver"]["conv_tol"], 1e-10)
                self.assertEqual(qm_doc["solver"]["dft_grid_level"], 3)
                self.assertIn("total_energy_eh", qm_doc["summary"])
                self.assertIn("max_force_eh_per_bohr", qm_doc["summary"])

                # Duplicate attachment with same seed+label must fail without overwriting.
                dup = subprocess.run(
                    [
                        sys.executable,
                        str(_paths.TOOLS_DIR / "molecular_qm.py"),
                        str(FIXTURES / "qm-water.xyz"),
                        "--method",
                        "pbe",
                        "--basis",
                        "sto-3g",
                        "--study-dir",
                        str(bundle),
                        "--seed",
                        "17",
                        "--label",
                        "water",
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(dup.returncode, 0)
                self.assertIn("already exists", dup.stderr)

                # HTML report now includes QM card and keeps strict CSP.
                after_html = (bundle / "index.html").read_text(encoding="utf-8")
                self.assertIn("Quantum chemistry checks", after_html)
                self.assertIn("molecular_qm · Seed 17 · water", after_html)
                self.assertIn('href="seed-17-qm-molecular_qm-water.json"', after_html)
                self.assertIn("default-src 'none'; style-src 'unsafe-inline'", after_html)

                # MCP tools expose qm_count, qm_tools, seed_summary qm_results, and qm_results().
                if os.name == "posix":
                    from research_mcp import _directory, list_studies_data, qm_results_data, server

                    with _directory(self.root) as root_fd:
                        listed = list_studies_data(root_fd, limit=10)
                        by_name = {s["study"]: s for s in listed["studies"]}
                        self.assertEqual(by_name[name]["qm_count"], 1)
                        self.assertEqual(by_name[name]["qm_tools"], ["molecular_qm"])

                        res = qm_results_data(root_fd, name, tool="molecular_qm", seed=17)
                        self.assertEqual(res["total"], 1)
                        self.assertIsNone(res["next_offset"])
                        rec = res["results"][0]
                        self.assertEqual(rec["schema"], "hive-qm/1")
                        self.assertEqual(rec["tool"], "molecular_qm")
                        self.assertEqual(rec["solver"]["conv_tol"], 1e-10)
                        self.assertEqual(rec["solver"]["dft_grid_level"], 3)
                        self.assertNotIn("payload", rec)

                        mcp = server(root_fd)
                        seed_fn = mcp._tool_manager._tools["seed_summary"].fn
                        s17 = seed_fn(name, 17)
                        self.assertEqual(len(s17["qm_results"]), 1)
                        self.assertEqual(s17["qm_results"][0]["file"], qm_file.name)
                        s42 = seed_fn(name, 42)
                        self.assertEqual(s42["qm_results"], [])

    @unittest.skipUnless(find_spec("tblite"), "requires tblite")
    def test_periodic_xtb_cli_wraps_frames_and_attaches_to_bundle(self):
        bundle = _make_sealed_research_bundle(self.root, "xtb-study")
        proc = subprocess.run(
            [
                sys.executable,
                str(_paths.TOOLS_DIR / "periodic_xtb.py"),
                str(FIXTURES / "qm-si8.xyz"),
                "--steps",
                "0",
                "1",
                "--atomic-number",
                "Si=14",
                "--angstrom-per-unit",
                "1",
                "--study-dir",
                str(bundle),
                "--seed",
                "42",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "")
        research.verify(bundle)
        qm_file = bundle / "seed-42-qm-periodic_xtb.json"
        doc = json.loads(qm_file.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema"], "hive-qm/1")
        self.assertEqual(doc["tool"], "periodic_xtb")
        self.assertEqual(len(doc["payload"]["frames"]), 2)
        self.assertEqual(doc["summary"]["frame_count"], 2)
        self.assertIn("energy_ev", doc["summary"])

    def test_mcp_rejects_symlinked_or_hardlinked_qm_file(self):
        if os.name != "posix":
            self.skipTest("POSIX dir_fd/O_NOFOLLOW test")
        from research_mcp import _directory, qm_results_data

        bundle = _make_sealed_research_bundle(self.root, "sec-study")
        env = qm_envelope.build_envelope(
            "molecular_qm",
            _paths.TOOLS_DIR / "molecular_qm.py",
            molecular_qm.parser().parse_args([str(FIXTURES / "qm-water.xyz"), "--basis", "sto-3g"]),
            {"pyscf_version": "2.15.1", "method": "hf", "basis": "sto-3g", "total_energy_eh": -74.9},
        )
        qm_path = research.attach_qm_result(bundle, env, seed=17, label="sec")
        outside = self.root / "outside.json"
        qm_path.rename(outside)
        for link_op in (qm_path.symlink_to, qm_path.hardlink_to):
            link_op(outside)
            try:
                with _directory(self.root) as root_fd:
                    with self.assertRaises(ValueError):
                        qm_results_data(root_fd, "sec-study")
            finally:
                qm_path.unlink()

    def test_nmr_reference_values_accepts_hive_qm_envelope(self):
        import qm_nmr

        wrapped = {
            "schema": "hive-qm/1",
            "tool": "qm_nmr",
            "payload": {
                "method": "hf",
                "basis": "sto-3g",
                "gauge": "GIAO",
                "sites": [{"id": 1, "element": "H", "isotropic_ppm": 32.5}],
            },
        }
        self.assertEqual(qm_nmr.reference_values(wrapped, [1], "hf", "sto-3g"), {"H": 32.5})

    def test_qm_artifact_filename_and_condition_validation(self):
        self.assertEqual(
            qm_envelope.qm_artifact_filename("periodic_xtb", seed=17, label="singlepoint"),
            "seed-17-qm-periodic_xtb-singlepoint.json",
        )
        self.assertEqual(
            qm_envelope.qm_artifact_filename("periodic_xtb", seed=17, condition=0, label="singlepoint"),
            "cond-0-seed-17-qm-periodic_xtb-singlepoint.json",
        )
        self.assertEqual(
            qm_envelope.qm_artifact_filename("periodic_xtb", seed=17, condition=1, label="singlepoint"),
            "cond-1-seed-17-qm-periodic_xtb-singlepoint.json",
        )
        self.assertEqual(
            qm_envelope.qm_artifact_filename("periodic_xtb", condition=2),
            "cond-2-qm-periodic_xtb.json",
        )
        for bad_cond in (-1, True, False, 1_000_000, "0"):
            with self.assertRaises(ValueError):
                qm_envelope.qm_artifact_filename("periodic_xtb", seed=17, condition=bad_cond)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            qm_envelope.qm_artifact_filename("a" * 60, seed=17, condition=123456, label="b" * 60)

        cli = molecular_qm.parser()
        args = cli.parse_args(
            [str(FIXTURES / "qm-water.xyz"), "--basis", "sto-3g", "--seed", "17", "--condition", "1"]
        )
        env = qm_envelope.build_envelope(
            "molecular_qm",
            _paths.TOOLS_DIR / "molecular_qm.py",
            args,
            {"pyscf_version": "2.15.1", "method": "hf", "basis": "sto-3g", "total_energy_eh": -74.9},
        )
        self.assertEqual(env["input"]["condition"], 1)
        self.assertEqual(env["input"]["seed"], 17)

    def test_multi_condition_attachment_sweep_lab_v1_and_zao(self):
        base_args = molecular_qm.parser().parse_args([str(FIXTURES / "qm-water.xyz"), "--basis", "sto-3g"])
        env = qm_envelope.build_envelope(
            "molecular_qm",
            _paths.TOOLS_DIR / "molecular_qm.py",
            base_args,
            {"pyscf_version": "2.15.1", "method": "hf", "basis": "sto-3g", "total_energy_eh": -74.9},
        )
        for kind, builder in (("sweep", make_sealed_sweep_bundle), ("lab", make_sealed_lab_bundle)):
            with self.subTest(kind=kind):
                bundle = builder(self.root, f"cond-{kind}")
                for cond_idx in (0, 1):
                    schema = research.preflight_qm_attachment(
                        bundle, "molecular_qm", seed=17, condition=cond_idx, label="singlepoint"
                    )
                    self.assertEqual(schema, "hive-study/2")
                    path = research.attach_qm_result(
                        bundle, env, seed=17, condition=cond_idx, label="singlepoint"
                    )
                    self.assertEqual(path.name, f"cond-{cond_idx}-seed-17-qm-molecular_qm-singlepoint.json")
                    doc = json.loads(path.read_text(encoding="utf-8"))
                    self.assertEqual(doc["input"]["condition"], cond_idx)
                    self.assertEqual(doc["input"]["seed"], 17)

                research.verify(bundle)
                manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual([e["condition"] for e in manifest["qm_results"]], [0, 1])

                # Duplicate for the same (condition, seed, tool, label) fails in both preflight and attach.
                with self.assertRaises(ValueError):
                    research.preflight_qm_attachment(
                        bundle, "molecular_qm", seed=17, condition=0, label="singlepoint"
                    )
                with self.assertRaises(ValueError):
                    research.attach_qm_result(bundle, env, seed=17, condition=0, label="singlepoint")

                # Unknown, negative, and boolean conditions fail before writing.
                for bad in (99, -1, True):
                    with self.assertRaises(ValueError):
                        research.preflight_qm_attachment(
                            bundle, "molecular_qm", seed=17, condition=bad, label="other"
                        )
                    with self.assertRaises(ValueError):
                        research.attach_qm_result(bundle, env, seed=17, condition=bad, label="other")

        # Legacy hive-research/1 and zao bundles reject non-zero condition values.
        v1_bundle = _make_sealed_research_bundle(self.root, "legacy-v1-cond", schema="hive-research/1")
        zao_bundle = make_sealed_zao_bundle(self.root, "zao-cond")
        for bundle in (v1_bundle, zao_bundle):
            with self.assertRaises(ValueError):
                research.preflight_qm_attachment(bundle, "molecular_qm", seed=17, condition=1, label="bad")
            with self.assertRaises(ValueError):
                research.attach_qm_result(bundle, env, seed=17, condition=1, label="bad")
            path = research.attach_qm_result(bundle, env, seed=17, condition=None, label="ok")
            self.assertEqual(path.name, "seed-17-qm-molecular_qm-ok.json")
            research.verify(bundle)

        # Contract validator preserves optional condition and rejects unknown/bool values.
        valid_desc = {
            "file": "cond-1-seed-17-qm-molecular_qm.json",
            "schema": "hive-qm/1",
            "tool": "molecular_qm",
            "method": "hf",
            "basis": "sto-3g",
            "seed": 17,
            "condition": 1,
            "label": None,
            "summary": {},
        }
        validated = bundle_contract.validate_qm_results([valid_desc], [17], condition_indices={0, 1})
        self.assertEqual(validated[0]["condition"], 1)
        for bad_cond in (2, -1, True):
            with self.assertRaises(ValueError):
                bundle_contract.validate_qm_results(
                    [{**valid_desc, "condition": bad_cond}], [17], condition_indices={0, 1}
                )


if __name__ == "__main__":
    unittest.main()
