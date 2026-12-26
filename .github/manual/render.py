"""Convert the two guides to printable Typst without evaluating Markdown as code."""

import csv
import gzip
import html
import json
import math
import tempfile
import unicodedata
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

import typst
from markdown_it import MarkdownIt
from markdown_it.tree import SyntaxTreeNode
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOCS = ROOT / "docs"
FONTS = ROOT / "crates/hive-app/assets/fonts"
REPO = "https://github.com/FelixJiashengFu/particle-rust-dance"
PARSER = MarkdownIt("commonmark", {"html": False}).enable("table")


def string(value):
    return json.dumps(value, ensure_ascii=False)


def text(value):
    return "#text(" + string(value) + ")"


def width(s):
    return sum(2 if unicodedata.east_asian_width(c) in "FW" else 1 for c in s)


def plain(node):
    return "".join(x.content for x in node.walk() if x.type in {"text", "code_inline"})


def local_path(url):
    target = (DOCS / unquote(urlsplit(url).path)).resolve()
    if not target.is_relative_to(ROOT) or not target.is_file():
        raise ValueError(f"Missing or out-of-tree guide resource: {url}")
    return target


def href(url, tag):
    parts = urlsplit(url)
    if parts.scheme == "https":
        return url
    if parts.scheme or parts.netloc:
        raise ValueError(f"Not a supported guide link: {url}")
    rel = local_path(url).relative_to(ROOT).as_posix()
    suffix = f"#{parts.fragment}" if parts.fragment else ""
    return f"{REPO}/blob/{tag}/{quote(rel)}{suffix}"


def inline(node, tag, header=False):
    pieces = []
    for item in node.children:
        kind = item.type
        if kind == "text":
            pieces.append(text(item.content))
        elif kind == "code_inline":
            s = item.content
            pieces.append(text(s) if header else "#cmd(" + string(s) + ")")
        elif kind in ("strong", "em"):
            pieces.append(f"#{'emph' if kind == 'em' else 'strong'}[{inline(item, tag, header)}]")
        elif kind == "link":
            target = href(item.attrs["href"], tag)
            pieces.append(f"#ext({string(target)},[{inline(item, tag, header)}])")
        elif kind in ("softbreak", "hardbreak"):
            pieces.append(" " if kind == "softbreak" else "#linebreak()")
        else:
            raise ValueError(f"Unrecognized inline node {kind} in {node.map}")
    return "".join(pieces)


def table(node, tag):
    rows = [r.children for group in node.children for r in group.children]
    n = len(rows[0])
    first = [plain(cell) for cell in rows[0]]
    if n == 2:
        # Flags and file names must remain readable on the narrower column.
        lengths = sorted(width(plain(r[0])) for r in rows)
        long_first = max(lengths) >= 29 or "ID" in first[0] or len(rows) > 24
        widths = (35, 65) if long_first else (29, 71)
    elif n == 3:
        lengths = [sum(width(plain(r[i])) for r in rows) for i in range(n)]
        widths = (26, 34, 40) if max(lengths) < 2 * max(1, min(lengths)) else (23, 34, 43)
    elif n == 4:
        widths = (22, 26, 26, 26)
    else:
        raise ValueError(f"Split the {n}-column table under {first} into narrower tables")
    cells = []
    for i, row in enumerate(rows):
        if len(row) != n:
            raise ValueError("Unbalanced table")
        for cell in row:
            cells.append("[" + inline(cell.children[0], tag, header=i == 0) + "]")
    return "#tab((" + ",".join(f"{k}%" for k in widths) + "),(" + ",\n".join(cells) + "))"


def picture(item, temp):
    path = local_path(item.attrs["src"])
    with Image.open(path) as im:
        ratio = im.width / im.height
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            path = temp / (path.stem + ".png")
            im.convert("RGB").save(path)
    if not item.content:
        raise ValueError("Guide images need a caption")
    src = "/" + path.relative_to(ROOT).as_posix()
    return f"#picture({string(src)},{string(item.content)},{min(99, round(59 * ratio))})"


def block(node, tag, temp):
    kind = node.type
    if kind == "paragraph":
        item = node.children[0]
        if len(item.children) == 1 and item.children[0].type == "image":
            return picture(item.children[0], temp)
        return inline(item, tag)
    if kind in ("fence", "code_block"):
        content = node.content.expandtabs(4).rstrip("\n")
        columns = max(map(width, content.splitlines()), default=1)
        if columns > 108:
            raise ValueError(f"Wrap long example in the source ({columns} columns): {content[:160]}")
        size = min(8.8, math.floor(7700 / columns) / 10)
        return f"#code({string(content)}, {size})"
    if kind == "table":
        return table(node, tag)
    if kind in ("bullet_list", "ordered_list"):
        start = int(node.attrs.get("start", 1))
        name = f"enum(start:{start}," if kind == "ordered_list" else "list("
        cells = [
            "[" + "\n\n".join(block(part, tag, temp) for part in entry.children) + "]"
            for entry in node.children
        ]
        return "#" + name + ",\n".join(cells) + ")"
    if kind == "blockquote":
        return (
            "#block(width:100%,inset:9pt,fill:mist)["
            + "\n\n".join(block(child, tag, temp) for child in node.children)
            + "]"
        )
    if kind == "hr":
        return "#rule()"
    raise ValueError(f"Unsupported Markdown element {kind} at {node.map}")


def cover_art(temp):
    """The dot field is derived from the shipped paired torsion observations."""
    bins = [[0] * 36 for _ in range(36)]
    with gzip.open(ROOT / "tools/examples/landscape/rotors.csv.gz", "rt", encoding="ascii") as raw:
        for row in csv.DictReader(raw):
            x, y = (int((float(row[k]) + 180) % 360 / 10) for k in "xy")
            bins[35 - y][x] += 1
    if sum(map(sum, bins)) != 36000:
        raise ValueError("Update the sample count and cover caption together")
    high = math.log1p(max(map(max, bins)))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 550">']
    for y, values in enumerate(bins):
        for x, n in enumerate(values):
            t = math.log1p(n) / high
            a, b = ((47, 85, 115), (73, 223, 210)) if t < 0.72 else ((73, 223, 210), (254, 220, 123))
            f = t / 0.72 if t < 0.72 else (t - 0.72) / 0.28
            fill = "#" + "".join(f"{round(lo + (hi - lo) * f):02x}" for lo, hi in zip(a, b))
            svg.append(
                f'<circle cx="{11 + x * 19.35:.2f}" cy="{11 + y * 15.05:.2f}" r="{1 + t**1.8 * 6.3:.2f}" fill="{html.escape(fill)}"/>'
            )
    path = temp / "field.svg"
    path.write_text("\n".join(svg + ["</svg>"]), encoding="ascii")
    return f'#cover(image("/{path.relative_to(ROOT).as_posix()}",width:172mm,alt:"Coupled rotors · 双转子平衡分布"))'


def convert(source, lang, tag, temp):
    tree = SyntaxTreeNode(PARSER.parse(source))
    titles, parts = [], []
    for node in tree.children:
        if node.type != "heading":
            parts.append(block(node, tag, temp))
            continue
        level = int(node.tag[1:])
        title = plain(node)
        if level == 1:
            part = "中文使用指南" if lang == "zh" else "English user guide"
            parts += [
                f'#set text(lang:"{lang}",size:{"11.0" if lang == "zh" else "10.8"}pt)',
                f'#start-part("{lang}",[{text(part)}])',
            ]
        elif level == 2:
            titles.append(title)
            n = len(titles)
            if title[:1].isdigit() and ("presets" in title or "预设" in title):
                parts.append("#pagebreak(weak:true)")
            parts.append(f'#chapter({n},"{lang}",[#heading(level:2)[{text(title)}] <{lang}-{n}>])')
        else:
            if title == "科研工作区常见问题":
                parts.append("#pagebreak(weak:true)")
            parts.append(f"#heading(level:{level})[{text(title)}]")
    return titles, "\n\n".join(parts)


def render(sources, tag):
    with tempfile.TemporaryDirectory(dir=HERE) as work:
        temp = Path(work)
        template = (HERE / "layout.typ").read_text(encoding="utf-8")
        titles_zh, zh = convert(sources["zh"], "zh", tag, temp)
        titles_en, en = convert(sources["en"], "en", tag, temp)
        entries = ",\n".join(f"({string(a)},{string(b)})" for a, b in zip(titles_zh, titles_en, strict=True))
        text_source = "\n\n".join([template, cover_art(temp), "#contents((" + entries + "))", zh, en])
        try:
            pdf, warnings = typst.compile_with_warnings(
                text_source.encode(),
                root=str(ROOT),
                sys_inputs={"tag": tag},
                font_paths=[str(FONTS)],
                ignore_system_fonts=True,
                timestamp=946684800,
            )
        except typst.TypstError as exc:
            raise ValueError(exc.diagnostic[:3500]) from exc
        if warnings:
            raise ValueError("\n".join(w.diagnostic for w in warnings)[:3500])
        return pdf
