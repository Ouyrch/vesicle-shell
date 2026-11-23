"""Render a markdown document to a print-ready HTML page (A4, Chinese-safe fonts).

    python tools/md_to_html.py docs/DEPLOYMENT_GUIDE.md

Then print it to PDF from any Chromium browser (Ctrl+P -> Save as PDF), or with:
    msedge --headless --disable-gpu --print-to-pdf=out.pdf file:///.../doc.html

Kept deliberately small: the docs are ours, so a plain converter with tables and fenced
code support is enough, and there is no build step to forget.
"""

from __future__ import annotations

import argparse
import pathlib

import markdown

CSS = """
:root{--ink:#1a1c1e;--muted:#5c666e;--line:#d7dde2;--accent:#b8860b}
*{box-sizing:border-box}
body{margin:0 auto;padding:28px 40px 60px;max-width:820px;color:var(--ink);
     font:14.5px/1.7 "Microsoft YaHei","Segoe UI",system-ui,sans-serif}
h1{font-size:24px;margin:0 0 14px;line-height:1.35}
h2{font-size:18px;margin:26px 0 10px;padding-bottom:5px;border-bottom:1px solid var(--line)}
h3{font-size:15px;margin:18px 0 6px}
p{margin:8px 0}
ul,ol{margin:8px 0 12px;padding-left:24px}
li{margin:3px 0}
table{border-collapse:collapse;width:100%;margin:10px 0 14px;font-size:13.5px}
th,td{border:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}
th{background:#f4f6f8;font-weight:600}
code{background:#f2f4f6;padding:1px 5px;border-radius:3px;font-size:12.8px}
pre{background:#f6f8fa;border:1px solid var(--line);border-radius:4px;padding:10px 12px;
    overflow-x:auto;font-size:12.5px;line-height:1.55}
pre code{background:none;padding:0}
blockquote{border-left:3px solid var(--accent);background:#fbf8ef;margin:12px 0;padding:8px 14px}
hr{border:0;border-top:1px solid var(--line);margin:22px 0}
@media print{
  body{padding:0;font-size:10.2pt;max-width:none}
  h1{font-size:17pt} h2{font-size:13pt;page-break-after:avoid} h3{font-size:11pt}
  table{page-break-inside:avoid;font-size:9pt} pre{page-break-inside:avoid;font-size:8.6pt}
}
"""

TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>{title}</title>
<style>{css}</style></head><body>
{body}
</body></html>
"""


def convert(source: pathlib.Path, target: pathlib.Path) -> None:
    text = source.read_text(encoding="utf-8")
    html = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "sane_lists", "toc"],
        output_format="html5",
    )
    title = source.stem
    for line in text.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
            break
    target.write_text(TEMPLATE.format(title=title, css=CSS, body=html), encoding="utf-8")
    print(f"{source} -> {target} ({target.stat().st_size/1024:.1f} KB)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=pathlib.Path)
    parser.add_argument("-o", "--out", type=pathlib.Path, default=None)
    args = parser.parse_args()
    target = args.out or args.source.with_suffix(".html")
    convert(args.source, target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
