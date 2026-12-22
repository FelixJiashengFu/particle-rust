"""Exercises version rollover, both language gates, and signed-off archive contents."""

import hashlib
import io
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

from check_archives import FILES, PLATFORMS, validate
from checks import EDITIONS, check_pdf, check_sources, titles, version
from render import DOCS, render


def archives(root, tag, invalid):
    for platform in PLATFORMS:
        name = f"Particle-Dance-{tag}-{platform}"
        entries = {f"{name}/docs/{f}": (root / f).read_bytes() for f in FILES}
        if platform == invalid:
            entries[f"{name}/docs/{FILES[0]}"] = b"stale"
        if platform.startswith("windows"):
            with zipfile.ZipFile(root / f"{name}.zip", "w") as archive:
                for key, data in entries.items():
                    archive.writestr(key, data)
        else:
            with tarfile.open(root / f"{name}.tar.gz", "w:gz") as archive:
                for key, data in entries.items():
                    info = tarfile.TarInfo(key)
                    info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))


class GuideTests(unittest.TestCase):
    def setUp(self):
        self.source = {k: (DOCS / file).read_text(encoding="utf-8") for k, file in EDITIONS.items()}

    def test_new_tag_refreshes_cover_headings_and_every_folio(self):
        tag = "v90.12.34"
        editions = titles(self.source, tag)
        pdf = render(editions, tag)
        check_pdf(pdf, editions, tag)
        with self.assertRaisesRegex(ValueError, "metadata"):
            check_pdf(pdf, titles(self.source, version()), version())

    def test_untranslated_controls_or_missing_task_cannot_pass(self):
        sources = titles(self.source, version())
        for lang in sources:
            for label in ["--landscape", "particle-mbar", "particle-frames", "01_morse_liquids"]:
                with self.subTest(lang=lang, label=label):
                    altered = {**sources, lang: sources[lang].replace(label, "omitted")}
                    with self.assertRaisesRegex(ValueError, "Update"):
                        check_sources(altered, version())
        with self.assertRaisesRegex(ValueError, "hierarchy"):
            check_sources({**sources, "en": sources["en"] + "\n### Only English\n"}, version())

    def test_archive_mismatch_blocks_publication(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            for name in FILES:
                (path / name).write_bytes(b"approved")
            digest = hashlib.sha256(b"approved").hexdigest()
            archives(path, version(), None)
            validate(version(), path, path, digest)
            with self.assertRaisesRegex(ValueError, "hash"):
                validate(version(), path, path, "stale")
            for platform in PLATFORMS:
                archives(path, version(), platform)
                with self.assertRaisesRegex(ValueError, "Stale"):
                    validate(version(), path, path, digest)


if __name__ == "__main__":
    unittest.main()
