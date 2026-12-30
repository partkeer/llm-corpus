#!/usr/bin/env python3
"""Draw diagrams from manifest.json as SVG files.

    python visuals/draw.py template-and-loss-mask     # one diagram, by id
    python visuals/draw.py DT9 DH56                   # or by plan number
    python visuals/draw.py --all                      # every diagram that has been drawn before
    python visuals/draw.py --list                     # show every diagram and its status
    python visuals/draw.py DT9 --png check            # also save a PNG to look at, in the folder check/
    python visuals/draw.py DT9 --png check --grey     # and the same in grey: does it still make sense?
    python visuals/draw.py --overview                 # one sheet per track that shows every diagram, small

Plan numbers are DT1 to DT106 for the theory track and DH1 to DH102 for the hardware-engineering
track (PLAN-diagrams.md).

Each diagram is a function in the source file named in the manifest. The function has the diagram's id
as its name, with underscores for hyphens, and returns a finished Page (see common/diagram.py). The page
is checked before it is saved: if labels overlap or do not fit, nothing is written and the problems are
listed. Only Matplotlib is needed. Manim is not.
"""

import argparse
import importlib.util
import io
import json
import sys
import warnings
from itertools import groupby
from pathlib import Path

sys.dont_write_bytecode = True                  # leave no __pycache__ folders among the sources
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont     # Pillow, which comes with Matplotlib

from common.diagram import LayoutError
from common.palette import INK, MUTED

ROOT = Path(__file__).resolve().parent          # the visuals/ folder
MANIFEST = ROOT / "manifest.json"

warnings.filterwarnings("error", message="Glyph .* missing")     # a character the font does not have


def load(source):
    """Import a source file by its path."""
    spec = importlib.util.spec_from_file_location(Path(source).stem, ROOT / source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def finished_page(entry):
    """Run the diagram's function."""
    return getattr(load(entry["source"]), entry["id"].replace("-", "_"))()


def draw(entry, png=None, grey=False, force=False):
    page = finished_page(entry)
    problems = page.problems()
    if problems:
        print(f"{entry['number']} {entry['id']}: {len(problems)} problem(s)", *problems, sep="\n  - ")
        if not force:
            return False
    out = ROOT / entry["output"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page.svg(entry["id"]), encoding="utf-8", newline="\n")
    if png:
        png.mkdir(parents=True, exist_ok=True)
        picture = png / f"{entry['id']}.png"
        page.figure.savefig(picture, dpi=144)                         # twice the size it is shown at
        if grey:
            Image.open(picture).convert("L").save(png / f"{entry['id']}-grey.png")
    print(f"{entry['number']} {entry['id']}: {out.relative_to(ROOT).as_posix()}  "
          f"{page.width} x {page.height}  {out.stat().st_size / 1e3:.0f} KB")
    return True


def overview(entries, across=7, wide=370, gap=22):
    """One sheet per track that shows every finished diagram, small, under the name of its folder."""
    def folder(entry):
        return entry["note"].split("/")[1]

    font = Path(get_data_path()) / "fonts/ttf/DejaVuSansMono.ttf"
    small, large = (ImageFont.truetype(str(font), size) for size in (17, 26))
    for track in ("theory", "hardware-engineering"):
        words, pictures, y = [], [], gap
        done = [e for e in entries if e["status"] == "done" and e["note"].startswith(track)]
        for name, group in groupby(sorted(done, key=folder), folder):
            words.append((gap, y + 8, name.replace("-", " "), large, INK))
            y += 50
            group = list(group)
            for start in range(0, len(group), across):
                row = []
                for i, entry in enumerate(group[start:start + across]):
                    x, file = gap + i * (wide + gap), io.BytesIO()
                    finished_page(entry).figure.savefig(file, format="png", dpi=144)
                    picture = Image.open(file).convert("RGB")
                    row.append((x, y + gap, picture.resize((wide, wide * picture.height // picture.width))))
                    words.append((x, y, f"{entry['number']}  {entry['id']}", small, MUTED))
                pictures += row
                y += 2 * gap + max(picture.height for _, _, picture in row)
        sheet = Image.new("RGB", (gap + across * (wide + gap), y), "black")
        pen = ImageDraw.Draw(sheet)
        for x, top, text, size, color in words:
            pen.text((x, top), text, font=size, fill=color)
        for x, top, picture in pictures:
            sheet.paste(picture, (x, top))
        out = ROOT / f"diagrams/overview-{track}.png"
        # 256 colours make the file a third of the size. MAXCOVERAGE and kmeans keep rare colours, such as the text's.
        sheet.quantize(256, Image.Quantize.MAXCOVERAGE, kmeans=1, dither=Image.Dither.NONE).save(out, optimize=True)
        print(f"{out.relative_to(ROOT).as_posix()}  {len(done)} diagrams  {out.stat().st_size / 1e6:.1f} MB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ids", nargs="*", help="diagram ids or plan numbers (DT9, DH56) from manifest.json")
    parser.add_argument("--all", action="store_true", help="draw every diagram that is not still planned")
    parser.add_argument("--list", action="store_true", help="list plan numbers, ids, status and notes, then exit")
    parser.add_argument("--png", type=Path, metavar="FOLDER", help="also save a PNG of each diagram in this folder")
    parser.add_argument("--grey", action="store_true", help="with --png, save a second PNG in shades of grey")
    parser.add_argument("--force", action="store_true", help="save the file even if the layout has problems")
    parser.add_argument("--overview", action="store_true", help="make one sheet per track that shows every diagram")
    args = parser.parse_args()

    entries = json.loads(MANIFEST.read_text(encoding="utf-8"))["diagrams"]
    if args.list:
        for e in entries:
            print(f"{e['number']:6s} {e['id']:42s} {e['kind']:6s} tier {e['tier']}  {e['status']:8s} {e['note']}")
        return
    if args.overview:
        return overview(entries)
    by_id = {e["id"]: e for e in entries}
    by_number = {e["number"]: e["id"] for e in entries}
    ids = [by_number.get(i.upper(), i) for i in args.ids]       # a plan number such as DT9 stands for its id
    unknown = [i for i in ids if i not in by_id]
    if unknown:
        sys.exit(f"Unknown diagram id(s): {', '.join(unknown)}. Use --list to see the valid ones.")
    not_drawn = [i for i in ids if not (ROOT / by_id[i]["source"]).exists()]
    if not_drawn:
        sys.exit(f"No source file yet for: {', '.join(not_drawn)}.")
    # --all skips planned entries, which are listed in the manifest before their source exists.
    chosen = [e for e in entries if e["status"] != "planned"] if args.all else [by_id[i] for i in ids]
    if not chosen:
        parser.error("give one or more ids, or --all")
    results = []
    for entry in chosen:
        try:
            results.append(draw(entry, args.png, args.grey, args.force))
        except LayoutError as error:                             # a label that does not fit its box
            print(f"{entry['number']} {entry['id']}: {error}")
            results.append(False)
    if not all(results):
        sys.exit(f"{results.count(False)} of {len(results)} not finished.")


if __name__ == "__main__":
    main()
