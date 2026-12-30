"""Diagrams for hardware-engineering/03-gpu-kernels/tiling-for-matrix-multiplication.md."""

from common.diagram import *


def what_tiling_buys():
    """DH40: Boehm's nine measurements as bars, with the gain from reusing registers marked."""
    steps = [("naive", 309), ("coalesced reads", 1_987), ("block tiles", 2_980),
             ("thread tiles, one dimension", 8_475), ("thread tiles, two dimensions", 15_972),
             ("vectorised access", 18_237), ("tile sizes by search", 19_721), ("warp tiles", 21_779),
             ("cuBLAS", 23_250)]
    register_reuse = (8_475, 15_972)

    page = Page(height=376)
    left, height, row = 276, 24, 36
    scale = (WIDTH - MARGIN - left - 64) / 23_250               # pixels per GFLOP/s, with room for the value
    page.text(left, 24, "GFLOP/s", SMALL, MUTED)
    y, before = 42, 0
    for name, speed in steps:
        gained = speed in register_reuse
        page.text(left - 14, y + height / 2, name, SMALL, INK if gained else MUTED, "right")
        if gained:                                              # the speed so far, then what this step adds
            parts = [(before, "", PRIMARY), (speed - before, f"+{speed - before:,}", HOT)]
        else:
            parts = [(speed, "", MUTED if name == "cuBLAS" else PRIMARY)]
        end = page.bar(left, y, height, parts, scale)[-1].x2
        page.text(end + 10, y + height / 2, f"{speed:,}", SMALL, INK)
        y, before = y + row, speed
    return page
