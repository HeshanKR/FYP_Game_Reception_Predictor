#!/usr/bin/env python3
"""
nb_to_md.py: convert Jupyter notebooks (.ipynb) to one self-contained .md file.

What goes into the .md file, in notebook order:
  * Markdown cells: text exactly as written.
  * Raw cells: as a text code block.
  * Code cells: source with its In [n] label.
  * Printed output (stream): code block.
  * Tables and text results (text/plain): code block. Pandas DataFrames are
    written as their plain-text table, which every Markdown preview renders.
  * Charts and images (PNG, JPEG, GIF, SVG): embedded as base64 data URIs,
    so no separate image files are needed. The text line that Jupyter prints
    under a chart (e.g. "<Figure size 1400x500 with 2 Axes>") is kept.
  * Interactive HTML with no plain-text version (e.g. Plotly): raw HTML.
  * Markdown and LaTeX outputs: written inline.
  * Error tracebacks: code block.

After writing, the script checks that every non-empty line of the notebook
(source, markdown, printed output, text results) appears in the .md file, and
reports the result. A line reported as missing means the .md file is not
complete; please send that notebook back so the script can be fixed.

Usage:
    python nb_to_md.py nb1v3.ipynb
    python nb_to_md.py *.ipynb

Each NAME.ipynb produces NAME.md in the same folder. Standard library only.
"""

import base64
import json
import re
import sys
from pathlib import Path

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
IMAGE_TYPES = ("image/png", "image/jpeg", "image/gif")


def join_text(value):
    """Notebook text fields are a string or a list of strings."""
    if isinstance(value, list):
        return "".join(value)
    return value or ""


def fenced(text, lang=""):
    """Wrap text in a code fence longer than any backtick run inside it."""
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{lang}\n{text.rstrip()}\n{fence}\n"


def image_block(mime, b64, alt):
    return f"![{alt}](data:{mime};base64,{b64})\n"


def render_display(out, cell_no):
    """Render one execute_result or display_data output."""
    data = out.get("data", {})
    alt = f"cell {cell_no} output"
    plain = join_text(data.get("text/plain", "")).rstrip()

    # Charts and images: embedded, followed by the text line Jupyter prints.
    for mime in IMAGE_TYPES:
        if mime in data:
            b64 = join_text(data[mime]).replace("\n", "")
            extra = fenced(plain) if plain else ""
            return image_block(mime, b64, alt) + "\n" + extra

    if "image/svg+xml" in data:
        svg = join_text(data["image/svg+xml"]).strip()
        b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
        extra = fenced(plain) if plain else ""
        return image_block("image/svg+xml", b64, alt) + "\n" + extra

    # Tables and text results: plain text, readable in any preview.
    if plain:
        return fenced(plain)

    # Markdown and LaTeX written inline.
    for mime in ("text/markdown", "text/latex"):
        if mime in data:
            return join_text(data[mime]).rstrip() + "\n"

    # Interactive HTML with no plain-text version (e.g. Plotly).
    if "text/html" in data:
        return "\n" + join_text(data["text/html"]).strip() + "\n\n"

    # Figure data or anything else: show as text if possible.
    for mime in ("application/json", "text/plain"):
        if mime in data:
            return fenced(join_text(data[mime]).rstrip(), "json" if "json" in mime else "")

    return ""


def build_markdown(nb):
    kernel_lang = nb.get("metadata", {}).get("kernelspec", {}).get("language", "python")
    parts = []
    for cell_no, cell in enumerate(nb.get("cells", []), start=1):
        cell_type = cell.get("cell_type")
        source = join_text(cell.get("source"))

        if cell_type == "markdown":
            parts.append(source.rstrip() + "\n")

        elif cell_type == "raw":
            parts.append(fenced(source, "text"))

        elif cell_type == "code":
            count = cell.get("execution_count")
            label = f"In [{count if count is not None else ' '}]"
            parts.append(f"`{label}`\n\n" + fenced(source, kernel_lang))

            outputs = cell.get("outputs", [])
            if outputs:
                parts.append("**Output:**\n")

            for out in outputs:
                out_type = out.get("output_type")
                if out_type == "stream":
                    parts.append(fenced(ANSI_RE.sub("", join_text(out.get("text")))))
                elif out_type in ("execute_result", "display_data"):
                    rendered = render_display(out, cell_no)
                    if rendered:
                        parts.append(rendered)
                elif out_type == "error":
                    tb = "\n".join(out.get("traceback", []))
                    parts.append(fenced(ANSI_RE.sub("", tb)))
        parts.append("")
    return "\n".join(parts)


def check_complete(nb, md_text):
    """Return the lines of the notebook that do not appear in the .md text."""
    missing = []

    def check(text, where):
        for line in text.splitlines():
            stripped = line.strip()
            if stripped and stripped not in md_text:
                missing.append((where, stripped[:80]))

    for i, cell in enumerate(nb.get("cells", []), start=1):
        if cell.get("cell_type") in ("markdown", "code", "raw"):
            check(join_text(cell.get("source")), f"cell {i} source")
        for out in cell.get("outputs", []):
            if out.get("output_type") == "stream":
                check(join_text(out.get("text")), f"cell {i} output")
            elif out.get("output_type") in ("execute_result", "display_data"):
                check(join_text(out.get("data", {}).get("text/plain", "")), f"cell {i} output")
    return missing


def convert(nb_path: Path) -> Path:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    md_text = build_markdown(nb)
    md_path = nb_path.with_suffix(".md")
    md_path.write_text(md_text, encoding="utf-8")

    missing = check_complete(nb, md_text)
    if missing:
        print(f"  WARNING: {len(missing)} line(s) from {nb_path.name} not found in {md_path.name}:")
        for where, text in missing[:20]:
            print(f"    {where}: {text}")
    else:
        print(f"  Check passed: every line of {nb_path.name} is in {md_path.name}.")
    return md_path


def main(argv):
    if not argv:
        print(__doc__)
        return 1
    status = 0
    for arg in argv:
        path = Path(arg)
        if path.suffix != ".ipynb" or not path.exists():
            print(f"Skipping (not an existing .ipynb): {arg}")
            status = 1
            continue
        md = convert(path)
        print(f"Converted {path.name} -> {md.name}")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
