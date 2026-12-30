"""Diagrams for hardware-engineering/03-gpu-kernels/cuda-execution-model.md."""

import math

from common.diagram import *

LANES = 32                   # threads in a warp


def warp_divergence():
    """DH37: which lanes of a warp work on each instruction, through an if and its else."""
    # Half the lanes take each side, three instructions a side, as in the note's code. Which half is made up.
    taken = [c == "#" for c in "##...#.###..#.#..##.#...##.#.##."]
    lanes_then, len_then, len_else = sum(taken), 3, 3
    useful = lanes_then * len_then + (LANES - lanes_then) * len_else
    assert (lanes_then, useful, (len_then + len_else) * LANES) == (16, 96, 192)

    page = Page(height=346)
    left, cell, row = 124, 17, 22
    everyone = [True] * LANES
    idle = tint(MUTED, 0.3)
    page.text(MARGIN, 58, "lane", SMALL, MUTED)
    for lane in (0, 8, 16, 24, 31):
        page.text(left + cell * (lane + 0.5), 58, str(lane), SMALL, MUTED, "center")
    page.key(left, 24, [(PRIMARY, "working"), (MUTED, "masked off, still paid for")])
    page.text(WIDTH - MARGIN, 24, "one row per instruction", SMALL, MUTED, "right")

    y = 74
    for name, working, count in (("before", everyone, 2), ("if side", taken, len_then),
                                 ("else side", [not t for t in taken], len_else), ("after", everyone, 2)):
        grid = page.grid(left, y, [[PRIMARY if w else idle for w in working]] * count, cell, row)
        split = working is not everyone
        page.text(MARGIN, grid.cy, name, BODY)
        page.text(grid.x2 + 16, grid.cy, f"{sum(working) / LANES:.0%} used", BODY, HOT if split else MUTED)
        y = grid.y2 + 12
    return page


def latency_hiding():
    """DH38: one warp and then thirteen, each with 16 cycles of arithmetic and a 400-cycle wait."""
    WORK, WAIT, WARPS = 16, 400, 13
    PERIOD = WORK + WAIT
    assert PERIOD == WARPS * LANES == 416 and WARPS * WORK == 208

    page = Page(height=544)
    left, row = 112, 20
    scale = (WIDTH - MARGIN - left) / PERIOD
    waiting = tint(MUTED, 0.3)

    y = 24
    for name, count in (("one warp", 1), ("thirteen warps", WARPS)):
        page.text(MARGIN, y, name, BODY)
        page.text(WIDTH - MARGIN, y, f"SM busy for {count * WORK} of {PERIOD} cycles", BODY, HOT, "right")
        y += 20
        for warp in range(count):
            start = warp * WORK
            # Shown once the pattern has settled, so a warp is also waiting before its turn.
            page.box(left, y, PERIOD * scale, row - 2, None, None, waiting, radius=0)
            page.box(left + start * scale, y, WORK * scale, row - 2, None, None, PRIMARY, radius=0)
            page.text(MARGIN, y + row / 2 - 1, f"warp {warp}", SMALL, MUTED)
            y += row
        if count == 1:
            page.text(left + (WORK + WAIT / 2) * scale, y - row / 2 - 1, f"waiting {WAIT} cycles for memory",
                      SMALL, INK, "center")
        # What the SM is doing at each moment: the warp it is serving, or nothing.
        y += 10
        page.text(MARGIN, y + 14, "SM serves", SMALL, INK)
        page.box(left, y, PERIOD * scale, 28, color=tint(MUTED, 0.6), radius=0, width=1)
        for warp, block in enumerate(page.lane(left, y, 28, [(w * WORK, (w + 1) * WORK, "", HOT)
                                                             for w in range(count)], scale)):
            page.text(*block.middle, str(warp), SMALL, BG, "center")
        page.text(left + (count * WORK + PERIOD) / 2 * scale, y + 14, "nothing to do", SMALL, MUTED, "center")
        y += 66
    page.axis(left, y - 28, PERIOD * scale, (0, PERIOD), [0, 100, 208, 300, 416], "time (cycles)")
    return page


def occupancy_limits():
    """DH39: how much of each per-SM resource the note's three kernels use once no more blocks fit."""
    LIMITS = {"shared memory": 228, "registers": 65_536, "warp slots": 64}      # one H100 SM
    kernels = [(32, 8, 12), (256, 64, 0), (128, 32, 0)]                         # threads, registers, shared KB

    page = Page(height=394)
    left, row = 164, 26
    full = 520                                                                  # pixels for 100% of a resource
    y, found = 24, []
    for threads, registers, shared in kernels:
        warps = math.ceil(threads / LANES)
        each = {"shared memory": shared, "registers": warps * LANES * registers, "warp slots": warps}
        blocks = min(LIMITS[name] // need for name, need in each.items() if need)
        found.append((blocks, round(blocks * warps / 64 * 100)))
        page.text(MARGIN, y, f"{blocks} blocks fit", BODY)
        page.text(left, y, f"each: {threads} threads, {registers} registers per thread"
                  + (f", {shared} KB shared" if shared else ""), SMALL, MUTED)
        page.text(WIDTH - MARGIN, y, f"occupancy {found[-1][1]}%", BODY, INK, "right")
        y += 18
        for name, need in each.items():
            used = blocks * need / LIMITS[name]
            color = HOT if used == 1 else PRIMARY
            page.text(MARGIN, y + 10, name, SMALL, INK if used == 1 else MUTED)
            page.box(left, y, full, 20, None, None, tint(INK, 0.06), radius=0)
            if need:
                page.box(left, y, full * used, 20, None, None, color, radius=0)
                one = full * need / LIMITS[name]                                # the part one block takes
                if one > 4:
                    page.rules([((left + one * b, y), (left + one * b, y + 20)) for b in range(1, blocks)], BG, 1.5)
            page.box(left, y, full, 20, None, tint(MUTED, 0.6), radius=0, width=1)
            value = f"{used:.0%}"
            page.text(left + full + 16, y + 10, value + (" full" if used == 1 else ""), SMALL,
                      HOT if used == 1 else MUTED)
            y += row
        y += 34
    assert found == [(19, 30), (4, 50), (16, 100)]
    return page
