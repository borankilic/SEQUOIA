import argparse
import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "guide"
REPO = "https://github.com/borankilic/SEQUOIA/blob/main/"
PAGES = [
    "README.md",
    "01-installation.md",
    "02-first-steps.md",
    "03-building-a-setup.md",
    "04-parts-and-library.md",
    "05-results.md",
    "analyses/build-check.md",
    "analyses/beam.md",
    "analyses/rate-counts.md",
    "analyses/gaussian.md",
    "analyses/monte-carlo.md",
    "analyses/photon-counts.md",
    "analyses/chsh.md",
    "analyses/sweeps.md",
    "analyses/compare.md",
    "07-command-line.md",
    "08-models-and-limits.md",
]
CHROME = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome",
    "chromium",
    "chrome",
]

CSS = """
@page { size: A4; margin: 18mm 17mm 20mm 17mm;
  @bottom-center { content: counter(page); font: 9pt "Helvetica Neue", Arial, sans-serif; color: #555; } }
@page :first { @bottom-center { content: none; } }
html { font: 10.5pt/1.45 "Helvetica Neue", Arial, sans-serif; color: #111; }
body { margin: 0; }
h1 { font-size: 20pt; margin: 0 0 10pt; }
h2 { font-size: 13.5pt; margin: 16pt 0 6pt; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; }
h1, h2, h3 { break-after: avoid; }
p, li { orphans: 3; widows: 3; }
section.page { break-before: page; }
a { color: #1d4ed8; text-decoration: none; }
code { font: 9pt Menlo, Consolas, monospace; background: #f3f3f3; padding: 0 2px; }
pre { background: #f6f6f6; padding: 7pt 9pt; font-size: 8.6pt; white-space: pre-wrap; break-inside: avoid; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-size: 9.2pt; break-inside: auto; }
tr { break-inside: avoid; }
th, td { border-bottom: 1px solid #d4d4d4; padding: 3pt 5pt; text-align: left; vertical-align: top; }
th { border-bottom: 1.5px solid #888; }
img { max-width: 100%; max-height: 125mm; border: 1px solid #d4d4d4; display: block; margin: 6pt auto; break-inside: avoid; }
p:has(> img:only-child) { break-inside: avoid; }
.cover { height: 240mm; display: flex; flex-direction: column; justify-content: center; }
.cover h1 { font-size: 30pt; margin-bottom: 4pt; }
.cover .sub { font-size: 13pt; color: #333; }
.cover .meta { margin-top: 24pt; font-size: 10pt; color: #555; }
.cover img { margin: 24pt 0 0; }
.toc ul { list-style: none; padding-left: 0; } .toc ul ul { padding-left: 18pt; } .toc li { margin: 3pt 0; }
"""


def page_id(rel: str) -> str:
    return "p-" + re.sub(r"[^a-z0-9]+", "-", rel.lower().removesuffix(".md")).strip("-")


def rewrite(body: str, rel: str) -> str:
    base = (GUIDE / rel).parent

    def img(m):
        target = (base / m.group(2)).resolve()
        return f'{m.group(1)}"{target.as_uri()}"'

    def link(m):
        href = m.group(2)
        if re.match(r"^[a-z]+:", href) or href.startswith("#"):
            return m.group(0)
        path, _, anchor = href.partition("#")
        target = (base / path).resolve()
        try:
            inside = target.relative_to(GUIDE).as_posix()
        except ValueError:
            inside = None
        if inside in PAGES:
            return f'{m.group(1)}"#{anchor or page_id(inside)}"'
        if inside is not None and target.is_dir():
            return f'{m.group(1)}"#{page_id("05-results.md")}"'
        return f'{m.group(1)}"{REPO}{target.relative_to(ROOT).as_posix()}' + (
            f"#{anchor}" if anchor else ""
        ) + '"'

    body = re.sub(r'(<img[^>]*\bsrc=)"([^"]+)"', img, body)
    return re.sub(r'(<a[^>]*\bhref=)"([^"]+)"', link, body)


def build_html() -> str:
    md = markdown.Markdown(
        extensions=["tables", "fenced_code", "toc", "sane_lists"],
        extension_configs={"toc": {"slugify": lambda v, sep: re.sub(r"[^\w\- ]", "", v.lower()).strip().replace(" ", sep)}},
    )
    sections = []
    toc = []
    for rel in PAGES:
        text = (GUIDE / rel).read_text(encoding="utf-8")
        if rel == "README.md":
            text = re.sub(r"(?s)\nThe same pages are collected.*?\n\n", "\n\n", text)
            text = re.sub(r"(?s)## Contents.*?(?=## Abbreviations)", "", text)
        md.reset()
        body = rewrite(md.convert(text), rel)
        title = text.splitlines()[0].lstrip("# ").strip()
        if rel == "analyses/build-check.md":
            toc.append("<li>6. Analyses<ul>")
        if rel != "README.md":
            toc.append(f'<li><a href="#{page_id(rel)}">{html.escape(title)}</a></li>')
        if rel == "analyses/compare.md":
            toc.append("</ul></li>")
        sections.append(f'<section class="page" id="{page_id(rel)}">{body}</section>')
    hero = (ROOT / "docs/img/guide/main_window.png").as_uri()
    cover = (
        '<div class="cover"><h1>SEQUOIA</h1>'
        '<div class="sub">User guide: a simulator for quantum-optics lab setups</div>'
        f'<img src="{hero}" alt="SEQUOIA main window">'
        f'<div class="meta">github.com/borankilic/SEQUOIA</div></div>'
        f'<section class="page toc"><h1>Contents</h1><ul>{"".join(toc)}</ul></section>'
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f"<title>SEQUOIA user guide</title><style>{CSS}</style></head><body>"
        + cover
        + "".join(sections)
        + "</body></html>"
    )


def chrome() -> str:
    for name in CHROME:
        found = shutil.which(name) or (name if Path(name).exists() else None)
        if found:
            return found
    sys.exit("Chrome or Chromium is needed to print the PDF")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the user guide PDF from docs/guide")
    parser.add_argument("--out", default=str(ROOT / "docs" / "SEQUOIA_User_Guide.pdf"))
    parser.add_argument("--html", help="also keep the intermediate HTML here")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(args.html) if args.html else Path(tmp) / "guide.html"
        page.write_text(build_html(), encoding="utf-8")
        subprocess.run(
            [
                chrome(),
                "--headless",
                "--disable-gpu",
                "--no-pdf-header-footer",
                "--allow-file-access-from-files",
                f"--print-to-pdf={Path(args.out).resolve()}",
                page.resolve().as_uri(),
            ],
            check=True,
            capture_output=True,
        )
    print(args.out)


if __name__ == "__main__":
    main()
