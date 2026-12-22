"""Build both synchronized source editions and a verified, offline user guide."""

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

from checks import EDITIONS, PDF, check_pdf, check_sources, require, titles, version
from render import DOCS, render


def write(path, data):
    if path.is_file() and path.read_bytes() == data:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    temp = Path(f.name)
    try:
        temp.chmod(0o644)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", help="require an exact match with the workspace version")
    parser.add_argument("--out-dir", type=Path, default=DOCS)
    parser.add_argument(
        "--verify-only", action="store_true", help="check an existing edition without writing"
    )
    args = parser.parse_args()
    tag = version()
    require(args.tag in (None, tag), f"Tag {args.tag} does not match {tag}")
    folder = args.out_dir
    source_dir = folder if args.verify_only else DOCS
    sources = {lang: (source_dir / name).read_text("utf-8") for lang, name in EDITIONS.items()}
    if not args.verify_only:
        sources = titles(sources, tag)
    check_sources(sources, tag)
    pdf = (folder / PDF).read_bytes() if args.verify_only else render(sources, tag)
    check_pdf(pdf, sources, tag)
    if not args.verify_only:
        folder.mkdir(parents=True, exist_ok=True)
        for lang, name in EDITIONS.items():
            write(folder / name, sources[lang].encode("utf-8"))
        write(folder / PDF, pdf)
    print(f"{hashlib.sha256(pdf).hexdigest()}  {folder / PDF}")


if __name__ == "__main__":
    main()
