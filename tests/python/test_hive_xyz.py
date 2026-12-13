import gzip
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import _paths  # noqa: F401
import hive_xyz
from hive_xyz import (
    MAX_LINE_BYTES,
    MAX_PARTICLE_COUNT,
    MAX_TRAJECTORY_BYTES,
    frames,
)


def _sample_frame(step=0, time=0.0, count=1):
    header = (
        f"{count}\n"
        f'Lattice="10 0 0 0 10 0 0 0 10" pbc="T T T" '
        f"Step={step} Time={time:.8f} "
        f"Properties=id:I:1:species:S:1:unwrapped_pos:R:3:velo:R:3\n"
    )
    rows = "".join(f"{i} A 1.0 2.0 3.0 0.1 0.2 0.3\n" for i in range(count))
    return header + rows


class HiveXyzLimitTests(unittest.TestCase):
    def test_default_limit_constants_match_rust(self):
        self.assertEqual(MAX_TRAJECTORY_BYTES, 256 * 1024 * 1024)
        self.assertEqual(MAX_PARTICLE_COUNT, 1_000_000)
        self.assertEqual(MAX_LINE_BYTES, 1024 * 1024)

    def test_reads_plain_gzip_and_magic_byte_gzip(self):
        payload = (_sample_frame(0, 0.0) + _sample_frame(1, 0.5)).encode("utf-8")
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            plain = root / "traj.xyz"
            plain.write_bytes(payload)

            gz_ext = root / "traj.xyz.gz"
            with gzip.open(gz_ext, "wb") as fh:
                fh.write(payload)

            gz_magic = root / "traj_compressed.xyz"
            with gzip.open(gz_magic, "wb") as fh:
                fh.write(payload)

            for path in (plain, gz_ext, gz_magic):
                with self.subTest(path=path.name):
                    loaded = list(frames(path, ("unwrapped_pos", "velo")))
                    self.assertEqual([f.step for f in loaded], [0, 1])
                    self.assertEqual(len(loaded[0].ids), 1)

    def test_gzipped_payload_exceeding_max_bytes_is_rejected(self):
        payload = (_sample_frame(0, 0.0, count=2) + _sample_frame(1, 0.5, count=2)).encode("utf-8")
        with tempfile.TemporaryDirectory() as tmpdir:
            gz_path = Path(tmpdir) / "bomb.xyz.gz"
            with gzip.open(gz_path, "wb") as fh:
                fh.write(payload)

            # Exact byte budget succeeds.
            loaded = list(frames(gz_path, ("unwrapped_pos", "velo"), max_bytes=len(payload)))
            self.assertEqual(len(loaded), 2)

            # One byte below payload size fails.
            with self.assertRaisesRegex(ValueError, "exceeds maximum allowed size"):
                list(frames(gz_path, ("unwrapped_pos", "velo"), max_bytes=len(payload) - 1))

    def test_plain_payload_exceeding_max_bytes_is_rejected(self):
        payload = _sample_frame(0, 0.0, count=2).encode("utf-8")
        with tempfile.TemporaryDirectory() as tmpdir:
            plain_path = Path(tmpdir) / "plain.xyz"
            plain_path.write_bytes(payload)

            with self.assertRaisesRegex(ValueError, "exceeds maximum allowed size"):
                list(frames(plain_path, ("unwrapped_pos", "velo"), max_bytes=len(payload) - 1))

    def test_oversized_line_without_newline_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Default MAX_LINE_BYTES cap on a single line without newline.
            oversized = root / "oversized.xyz.gz"
            with gzip.open(oversized, "wb") as fh:
                fh.write(b" " * (MAX_LINE_BYTES + 16))
            with self.assertRaisesRegex(ValueError, "line exceeds maximum length"):
                list(frames(oversized, ("unwrapped_pos",)))

            # Oversized header line with custom max_line_bytes.
            oversized_header = root / "oversized_header.xyz"
            oversized_header.write_text("1\n" + ("x" * 200) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line exceeds maximum length"):
                list(frames(oversized_header, ("unwrapped_pos",), max_line_bytes=100))

            # Oversized particle row with custom max_line_bytes.
            oversized_row = root / "oversized_row.xyz"
            oversized_row.write_text(
                '1\nLattice="10 0 0 0 10 0 0 0 10" pbc="T T T" '
                "Step=0 Time=0.0 Properties=id:I:1:species:S:1:unwrapped_pos:R:3\n" + ("1 " * 120) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "line exceeds maximum length"):
                list(frames(oversized_row, ("unwrapped_pos",), max_line_bytes=160))

    def test_particle_count_exceeding_limit_is_rejected_before_reading_rows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Exceeds default MAX_PARTICLE_COUNT without any following rows.
            huge_default = root / "huge_default.xyz"
            huge_default.write_text(f"{MAX_PARTICLE_COUNT + 1}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "particle count .* exceeds maximum allowed"):
                list(frames(huge_default, ("unwrapped_pos",)))

            # Exceeds custom max_particles.
            huge_custom = root / "huge_custom.xyz"
            huge_custom.write_text(_sample_frame(0, 0.0, count=5), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "particle count 5 exceeds maximum allowed 4"):
                list(frames(huge_custom, ("unwrapped_pos", "velo"), max_particles=4))

    def test_invalid_reader_limits_raise_value_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "empty.xyz"
            path.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid reader limits"):
                list(frames(path, ("unwrapped_pos",), max_bytes=0))
            with self.assertRaisesRegex(ValueError, "invalid reader limits"):
                list(frames(path, ("unwrapped_pos",), max_particles=0))
            with self.assertRaisesRegex(ValueError, "invalid reader limits"):
                list(frames(path, ("unwrapped_pos",), max_line_bytes=0))

    def test_cli_surfaces_clean_error_for_oversized_line(self):
        tool = Path(hive_xyz.__file__).resolve().parent / "tracer_dynamics.py"
        with tempfile.TemporaryDirectory() as tmpdir:
            bad = Path(tmpdir) / "oversized.xyz.gz"
            with gzip.open(bad, "wb") as fh:
                fh.write(b" " * (MAX_LINE_BYTES + 64) + b"x\n")
            proc = subprocess.run(
                [sys.executable, str(tool), str(bad), "--species", "A"],
                capture_output=True,
                text=True,
                timeout=30,
            )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("tracer_dynamics.py: error:", proc.stderr)
        self.assertNotIn("invalid literal for int()", proc.stderr)


if __name__ == "__main__":
    unittest.main()
