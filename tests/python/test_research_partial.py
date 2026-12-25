"""A research study keeps its finished seeds when a later step fails."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import _paths
from bundle_staging import staged_study

BIN = os.environ.get("HIVE_BIN")
DEPS = all(find_spec(name) for name in ("pymbar", "freud", "gsd", "rocrate"))


class StagedStudyTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / "study"
        self.partial = self.root / "study.partial"

    def test_success_renames_the_folder(self) -> None:
        with staged_study(self.out, [7], []) as stage:
            (stage / "seed-7.json").write_text("{}", encoding="utf-8")
        self.assertEqual([p.name for p in self.root.iterdir()], ["study"])
        self.assertTrue((self.out / "seed-7.json").is_file())

    def test_failure_before_the_first_seed_leaves_nothing(self) -> None:
        with self.assertRaisesRegex(KeyError, "config"):
            with staged_study(self.out, [7, 8], []):
                raise KeyError("config")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_failure_keeps_the_finished_seeds(self) -> None:
        cases = (([7], "seed 8: disk full"), ([7, 8], "after the last seed: disk full"))
        for finished, message in cases:
            with self.subTest(finished=finished):
                with self.assertRaisesRegex(ValueError, message) as caught:
                    with staged_study(self.out, [7, 8], finished) as stage:
                        (stage / "seed-7.json").write_text("{}", encoding="utf-8")
                        raise OSError("disk full")
                self.assertIn(str(self.partial), str(caught.exception))
                self.assertTrue((self.partial / "seed-7.json").is_file())
                self.assertFalse(self.out.exists())
                with self.assertRaisesRegex(ValueError, "unfinished study"):
                    with staged_study(self.out, [7, 8], []):
                        self.fail("the kept folder must not be used again")
                (self.partial / "seed-7.json").unlink()
                self.partial.rmdir()

    def test_an_interruption_keeps_the_finished_seeds(self) -> None:
        with self.assertRaisesRegex(ValueError, "seed 8: KeyboardInterrupt"):
            with staged_study(self.out, [7, 8], [7]):
                raise KeyboardInterrupt
        self.assertTrue(self.partial.is_dir())

    @unittest.skipUnless(DEPS and BIN and os.name == "posix", "requires HIVE_BIN and the research tools")
    def test_command_line_keeps_the_first_seed_when_the_second_fails(self) -> None:
        assert BIN is not None
        fake = self.root / "hive"
        fake.write_text(
            f'#!/bin/sh\ncase "$*" in *"--seed 42"*) echo "GPU lost" >&2; exit 1;; esac\n'
            f'exec "{Path(BIN).resolve()}" "$@"\n',
            encoding="utf-8",
        )
        fake.chmod(0o755)
        command = [sys.executable, str(_paths.TOOLS_DIR / "research.py"), "run"]
        command += [str(_paths.TOOLS_DIR / "examples" / "shifted-lj.yml"), "--out", str(self.out)]
        command += ["--binary", str(fake), "--seeds", "17", "42", "73", "--steps", "40"]
        command += ["--thermo-every", "2", "--xyz-every", "10", "--cutoff", "1.7"]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("seed 42: run failed (1): GPU lost", result.stderr)
        self.assertIn(f"seed(s) 17 are kept in {self.partial}", result.stderr)
        self.assertFalse(self.out.exists())
        kept = {path.name for path in self.partial.iterdir()}
        self.assertLessEqual({"config.yml", "seed-17.json", "seed-17.csv", "seed-17.xyz.gz"}, kept)


if __name__ == "__main__":
    unittest.main()
