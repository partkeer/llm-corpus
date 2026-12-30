"""Diagrams for hardware-engineering/02-inference-optimisation/pruning-and-sparsity.md."""

from common.diagram import *


def bytes_per_weight():
    """DH21: what a pruned 16-bit matrix takes per original weight, split into values and positions."""
    dense16, dense4 = 2.0, 0.5
    page = Page(height=356)
    start, high = 160, 28
    scale = (WIDTH - MARGIN - 56 - start) / dense16          # pixels per byte
    limits = [start + dense * scale for dense in (dense4, dense16)]
    page.text(MARGIN, 24, "bytes per weight", SMALL, MUTED)
    page.text(limits[0], 24, "dense 4-bit: 0.5", SMALL, INK, "center")
    page.text(WIDTH - MARGIN, 24, "dense 16-bit: 2.0", SMALL, INK, "right")
    for x in limits:
        page.line([(x, 38), (x, 340)], INK, dashed=True)

    y = 52
    totals = []
    for zeros in (0.5, 0.75, 0.9):
        # As in the note's code: each kept value takes 2 bytes. Its position takes 2 more, or the map takes one bit
        # for every original weight.
        values = 2 * (1 - zeros)
        page.text(MARGIN, y + 8, f"{zeros:.0%} zeros", BODY)
        for name, positions in (("position list", values), ("bitmap", 1 / 8)):
            y += high + 4 if name == "bitmap" else 24
            page.text(MARGIN, y + high / 2, name, SMALL, MUTED)
            bars = page.bar(start, y, high, [(values, "", PRIMARY), (positions, "", HOT)], scale)
            for bar, part, size in zip(bars, ("values", "positions"), (values, positions)):
                label = next((t for t in (f"{part} {size:.1f}", f"{size:.1f}") if text_width(t) + 16 <= bar.w), "")
                page.text(bar.x + 8, bar.cy, label, SMALL, BG)
            total = values + positions
            if total > dense4:
                page.line([(limits[0], y), (limits[0], y + high)], BG, width=2, dashed=True)      # seen on the bar
            totals.append(f"{total:.3f}")
            page.text(max(bars[1].x2, limits[0] if total < dense4 else 0) + 10, y + high / 2, totals[-1])
        y += high + 16
    assert totals == ["2.000", "1.125", "1.000", "0.625", "0.400", "0.325"]          # as printed in the note
    return page
