#!/usr/bin/env python3
"""Render animations from manifest.json into looping GIFs.

    python animations/render.py kv-caching-with-vs-without     # one animation, by id
    python animations/render.py H1 T4                          # or by plan number
    python animations/render.py --all                          # every animation that has been built
    python animations/render.py --list                         # show what exists
    python animations/render.py <id> --draft                   # quick low-resolution check

Plan numbers are H1 to H34 for the hardware-engineering track (PLAN-hardware.md) and T1 to T38
for the theory track (PLAN-theory.md).

Pipeline: Manim renders a lossless video into a temporary folder, ffmpeg turns it into a GIF
with its own colour palette, and gifsicle (if installed) shrinks the result. Only the GIF is
kept, so the repository never fills up with Manim's media files.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent          # the animations/ folder
MANIFEST = ROOT / "manifest.json"

GIF_WIDTH = 800        # pixels; 16:9, so 800 x 450
GIF_FPS = 20           # 20 fps is exactly 5 hundredths of a second per frame, which GIF can store
RENDER_SCALE = 2       # render at twice the GIF size, then downscale for sharper text


def background_colour():
    """Read the BG colour from common/style.py so the two files cannot drift apart."""
    match = re.search(r'^BG\s*=\s*"#([0-9A-Fa-f]{6})"', (ROOT / "common" / "style.py").read_text(), re.M)
    return match.group(1)


def run(cmd, **kw):
    result = subprocess.run(cmd, **kw)
    if result.returncode != 0:
        sys.exit(f"Command failed: {' '.join(map(str, cmd))}")


def render(entry, draft=False, keep_mp4=False):
    source, scene, gif = ROOT / entry["source"], entry["scene"], ROOT / entry["gif"]
    scale = 1 if draft else RENDER_SCALE
    width, height = GIF_WIDTH * scale, GIF_WIDTH * scale * 9 // 16
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=f"{ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")

    with tempfile.TemporaryDirectory(prefix="corpus-manim-") as tmp:
        # Render to a lossless, transparent MOV. A normal MP4 adds faint compression noise to
        # every frame, which stops the GIF from reusing unchanged pixels and more than doubles its size.
        run([sys.executable, "-m", "manim", "render", "--media_dir", tmp, "-r", f"{width},{height}",
             "--fps", str(GIF_FPS), "--disable_caching", "--progress_bar", "none", "-v", "WARNING",
             "--format", "mov", "--transparent", "-o", "scene", str(source), scene], env=env)
        mov = next(Path(tmp).rglob("scene.mov"))

        gif.parent.mkdir(parents=True, exist_ok=True)
        backdrop = f"color=c=0x{background_colour()}:s={width}x{height}:r={GIF_FPS}"
        filters = (f"[0][1]overlay=shortest=1,fps={GIF_FPS},scale={GIF_WIDTH}:-1:flags=lanczos,split[a][b];"
                   "[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle")
        run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", backdrop, "-i", str(mov),
             "-filter_complex", filters, "-loop", "0", str(gif)])   # -loop 0 means repeat forever
        if shutil.which("gifsicle"):
            run(["gifsicle", "-O3", "--batch", str(gif)])
        if keep_mp4:
            run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", backdrop, "-i", str(mov),
                 "-filter_complex", "[0][1]overlay=shortest=1,format=yuv420p", str(gif.with_suffix(".mp4"))])

    print(f"{entry['number']} {entry['id']}: {gif.relative_to(ROOT)}  {gif.stat().st_size / 1e6:.2f} MB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ids", nargs="*", help="animation ids or plan numbers (H1, T4) from manifest.json")
    parser.add_argument("--all", action="store_true", help="render every animation that is not still planned")
    parser.add_argument("--list", action="store_true", help="list plan numbers, ids, status and notes, then exit")
    parser.add_argument("--draft", action="store_true", help="render at GIF size without supersampling")
    parser.add_argument("--keep-mp4", action="store_true", help="also keep the MP4 next to the GIF")
    args = parser.parse_args()

    entries = json.loads(MANIFEST.read_text())["animations"]
    if args.list:
        for e in entries:
            print(f"{e['number']:4s} {e['id']:45s} {e['status']:8s} {e['note']}")
        return
    by_id = {e["id"]: e for e in entries}
    by_number = {e["number"]: e["id"] for e in entries}
    ids = [by_number.get(i.upper(), i) for i in args.ids]       # a plan number such as H1 stands for its id
    unknown = [i for i in ids if i not in by_id]
    if unknown:
        sys.exit(f"Unknown animation id(s): {', '.join(unknown)}. Use --list to see the valid ones.")
    not_built = [i for i in ids if by_id[i]["status"] == "planned"]
    if not_built:
        sys.exit(f"Not built yet (status is planned): {', '.join(not_built)}.")
    # --all skips planned entries, which are listed in the manifest before their source exists.
    chosen = [e for e in entries if e["status"] != "planned"] if args.all else [by_id[i] for i in ids]
    if not chosen:
        parser.error("give one or more ids, or --all")
    for entry in chosen:
        render(entry, draft=args.draft, keep_mp4=args.keep_mp4)


if __name__ == "__main__":
    main()
