"""Verify all four release packages carry the exact approved edition, without extracting them."""

import argparse
import hashlib
import tarfile
import zipfile
from pathlib import Path

PLATFORMS = ("linux-x86_64", "macos-aarch64", "macos-x86_64", "windows-x86_64")
FILES = ("Particle-Dance-User-Guide.pdf", "USER-GUIDE.en.md", "USER-GUIDE.zh-CN.md")


def validate(tag, guide, archives, digest):
    reference = {name: (guide / name).read_bytes() for name in FILES}
    if hashlib.sha256(reference[FILES[0]]).hexdigest() != digest:
        raise ValueError("Incorrect standalone PDF hash")
    for platform in PLATFORMS:
        folder = f"Particle-Dance-{tag}-{platform}"
        win = platform.startswith("windows-")
        path = archives / (folder + (".zip" if win else ".tar.gz"))
        with zipfile.ZipFile(path) if win else tarfile.open(path, "r:gz") as archive:
            members = archive.infolist() if win else archive.getmembers()
            for name, expected in reference.items():
                suffix = f"{folder}/docs/{name}"
                selected = [
                    m
                    for m in members
                    if (m.filename if win else m.name).replace("\\", "/").removeprefix("./") == suffix
                ]
                if len(selected) != 1:
                    raise ValueError(f"{path} must have exactly one {suffix}")
                member = selected[0]
                if not win and not member.isfile():
                    raise ValueError(f"{suffix} must be a file")
                with archive.open(member) if win else archive.extractfile(member) as stream:
                    if stream.read(len(expected) + 1) != expected:
                        raise ValueError(f"Stale guide in {path}: {name}")
        print("Verified PDF and both Markdown editions in", path.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tag", required=True)
    cli.add_argument("--guide", type=Path, required=True)
    cli.add_argument("--archives", type=Path, required=True)
    cli.add_argument("--digest", required=True)
    validate(**vars(cli.parse_args()))
