"""Check the version, bilingual documentation coverage and rendered PDF."""

import io
import re
import tomllib
import unicodedata

from pypdf import PdfReader
from render import ROOT

APP = ROOT / "crates/hive-app/src"
EDITIONS = {"zh": "USER-GUIDE.zh-CN.md", "en": "USER-GUIDE.en.md"}
PDF = "Particle-Dance-User-Guide.pdf"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compact(text):
    return re.sub(r"[\s\u200b\u00ad\ufeff]", "", unicodedata.normalize("NFC", text))


def version():
    cargo = tomllib.loads((ROOT / "Cargo.toml").read_text("utf-8"))
    return "v" + cargo["workspace"]["package"]["version"]


def inventory():
    def read(path):
        return (APP / path).read_text("utf-8")

    cmd_block = read("cli/mod.rs").split("pub enum Command {", 1)[1].split("\n}", 1)[0]
    commands = [
        re.sub(r"(?<!^)([A-Z])", r"-\1", s).lower()
        for s in re.findall(r"^    ([A-Z]\w+)\s*[(,]", cmd_block, re.M)
    ]
    args = re.findall(r"^\s*pub (\w+):", read("cli/gui.rs"), re.M)
    flags = ["--" + a.replace("_", "-") for a in args if a != "file"]
    tools = read("umbrella/tools.rs")
    tasks = re.findall(r"Self::([A-Z]\w*)", tools.split("const ALL:", 1)[1].split("];", 1)[0])
    labels = {
        k: {"en": en, "zh": zh}
        for k, en, zh in re.findall(
            r'Self::(\w+)\s*=>\s*tr\(\s*l,\s*"([^"]+)",\s*"([^"]+)"',
            tools + read("umbrella/tools/landscape.rs"),
        )
    }
    scripts = list(tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["scripts"])
    presets = sorted(p.stem for p in (ROOT / "presets").glob("*.yml"))
    require(
        len(commands) >= 19
        and len(flags) >= 20
        and len(tasks) >= 13
        and len(scripts) >= 10
        and len(presets) >= 27,
        "Source inventory changed, audit the guide checks",
    )
    require(set(tasks) <= labels.keys(), "Document both language labels for new tasks")
    return commands, flags, [labels[k] for k in tasks], scripts, presets


def check_sources(sources, tag):
    commands, flags, tasks, scripts, presets = inventory()
    shape, chapters = {}, {}
    for lang, source in sources.items():
        require(source.startswith(f"# Particle/Dance {tag} "), f"Wrong edition title in {lang}")
        shape[lang] = re.findall(r"^(#{2,4}) ", source, re.M)
        chapters[lang] = re.findall(r"^## (.+?)\s*$", source, re.M)
        require(len(chapters[lang]) >= 16, f"Missing chapters in {lang}")
        words = compact(source)
        missing = [t for t in flags + scripts + presets + [x[lang] for x in tasks] if compact(t) not in words]
        missing.extend(
            cmd
            for cmd in commands
            if not re.search(r"(?<![a-z0-9_-])" + re.escape(cmd) + r"(?![a-z0-9_-])", source)
        )
        require(not missing, f"Update {EDITIONS[lang]} for these interfaces: {missing}")
        fences = source.count(chr(96) * 3)
        require(fences >= 60 and fences % 2 == 0, f"Missing or unclosed command examples in {lang}")
        require(source.count("![") >= 7, f"Missing illustrated procedures in {lang}")
    require(shape["zh"] == shape["en"], "The heading hierarchy must match across the two guides")
    return chapters


def check_pdf(data, sources, tag):
    chapters = check_sources(sources, tag)
    reader = PdfReader(io.BytesIO(data), strict=True)
    require(not reader.is_encrypted and tag in reader.metadata.title, "Wrong PDF metadata")
    pages = [p.extract_text() for p in reader.pages]
    require(len(pages) >= 45, "Unexpectedly short PDF")
    require(all(tag in s for s in pages), "Missing edition on the cover or a running header")
    require("分子模拟" in pages[0] and "User guide" in pages[0], "Incomplete bilingual cover")
    sections = [
        (q.title, reader.get_destination_page_number(q)) for q in reader.outline if not isinstance(q, list)
    ]
    require(
        [q[0] for q in sections] == ["目录 / Contents", "中文使用指南", "English user guide"],
        "Missing bilingual PDF bookmarks",
    )
    parts = [q[1] for q in sections] + [len(pages)]
    require(
        parts[0] == 1 and parts[2] - parts[1] >= 18 and parts[3] - parts[2] >= 18, "Unexpected section sizes"
    )
    contents = compact("".join(pages[1 : parts[1]]))
    targets = {
        entry.get_object().get("/Dest")
        for i in range(1, parts[1])
        for entry in reader.pages[i].get("/Annots", [])
    }
    _, _, tasks, scripts, presets = inventory()
    destinations = reader.named_destinations
    for i, lang in enumerate(EDITIONS, 1):
        body = compact("".join(pages[parts[i] : parts[i + 1]]))
        for j, name in enumerate(chapters[lang], 1):
            dest = f"{lang}-{j}"
            require(dest in targets and dest in destinations, f"Missing contents link {dest}")
            page = reader.get_destination_page_number(destinations[dest])
            require(
                parts[i] <= page < parts[i + 1]
                and compact(name) in compact(pages[page])
                and compact(name) in contents,
                f"Incorrect chapter destination {dest}: {name}",
            )
        required = presets + scripts + [x[lang] for x in tasks]
        required += list(set(re.findall(r"--[a-z][a-z0-9-]*", sources[lang])))
        required += [
            "WHAM",
            "PyMBAR",
            "MDTraj",
            "MDAnalysis",
            "DeePMD",
            "OpenMM",
            "frame,time_ps,x,y,weight",
            "window,step,cv,center,kappa",
        ]
        missing = sorted(s for s in required if compact(s) not in body)
        require(not missing, f"Missing from the rendered {lang} guide: {missing}")
    print(
        f"Verified {tag}, {len(pages)} pages, Chinese p.{parts[1] + 1}, English p.{parts[2] + 1}, "
        f"{len(chapters['zh'])} chapter pairs, {len(tasks)} research tasks, {len(presets)} presets."
    )


def titles(sources, tag):
    """Refresh the edition marker, never change historical results in the body."""
    editions = {}
    for lang, s in sources.items():
        editions[lang], count = re.subn(
            r"\A# Particle/Dance v[0-9][A-Za-z0-9.+-]* ", f"# Particle/Dance {tag} ", s
        )
        require(count == 1, f"Missing versioned heading in {lang}")
    return editions
