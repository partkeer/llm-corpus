"""Diagrams for theory/02-architecture/normalisation-and-residuals.md."""

import numpy as np

from common.diagram import *


def layernorm_vs_batchnorm():
    """DT14: the same table of numbers twice, with the ones each method averages together in yellow."""
    # Example 2 is the worked vector of the note. The other rows were made up.
    values = np.array([[1, 2, -1, 0], [3, -4, 0, 0], [-2, 1, 2, 1], [0, 3, 1, -3]])
    row, column = 1, 1
    results = [f"mean {part.mean():.2f}\nσ {part.std():.2f}".replace("-", "−")
               for part in (values[row], values[:, column])]
    assert results[0] == "mean −0.25\nσ 2.49"            # as in the note's worked example

    page = Page(height=378)
    cell_w, cell_h, labels, top = 54, 44, 84, 116
    second = WIDTH - MARGIN - labels - 4 * cell_w          # x of the right-hand panel
    for x, name, meaning, chosen in (
            (MARGIN, "LayerNorm", "one example, all features", lambda r, c: r == row),
            (second, "batch normalisation", "one feature, all examples", lambda r, c: c == column)):
        page.text(x, 32, name, BODY)
        page.text(x, 56, meaning, SMALL, MUTED)
        colors = [[HOT if chosen(r, c) else tint(PRIMARY, 0.25) for c in range(4)] for r in range(4)]
        grid = page.grid(x + labels, top, colors, cell_w, cell_h)
        for r in range(4):
            page.text(x, grid.cell(r, 0).cy, f"example {r + 1}", SMALL, MUTED)
            for c in range(4):
                page.text(*grid.cell(r, c).middle, str(values[r, c]).replace("-", "−"), BODY,
                          ink_on(colors[r][c]), "center")
        page.text(x, top - 16, "feature", SMALL, MUTED)
        for c in range(4):
            page.text(grid.cell(0, c).cx, top - 16, str(c + 1), SMALL, MUTED, "center")
        if name == "LayerNorm":
            y = grid.cell(row, 0).cy
            page.arrow([(grid.x2 + 4, y), (grid.x2 + 30, y)], HOT, 2.5)
            page.text(grid.x2 + 38, y, results[0], SMALL, HOT)
        else:
            x = grid.cell(0, column).cx
            page.arrow([(x, grid.y2 + 4), (x, grid.y2 + 30)], HOT, 2.5)
            page.text(x, grid.y2 + 50, results[1], SMALL, HOT, "center")
    return page


def pre_norm_vs_post_norm():
    """DT15: two layers of each design, with the shortcut drawn as one thick line down the page."""
    page = Page(height=614)
    top, step, down = 96, 108, 44                          # the first branch, the gap between branches, dot to plus
    branch, block_w = 136, 130                             # where a block starts, measured from the shortcut
    blocks = ["attention", "feed-forward"] * 2             # two layers of two blocks
    end = top + step * len(blocks)
    for trunk, name, pre in ((70, "post-norm (2017)", False), (510, "pre-norm (modern)", True)):
        page.text(trunk - 46, 32, name, BODY)
        page.text(trunk, 62, "input", SMALL, MUTED, "center")
        # The boxes that sit on the shortcut, and the thick line between them.
        stops = [(end - 7, "final norm", 96)] if pre else [
            (top + step * i + down + 21, "norm", 60) for i in range(len(blocks))]
        start = 74
        for y, label, w in stops:
            box = page.box(trunk - w / 2, y, w, 28, label, INK, tint(INK, 0.2), SMALL)
            page.line([(trunk, start), box.top], HOT, 5)
            start = box.y2
        page.arrow([(trunk, start), (trunk, end + 50)], HOT, 5, head=14)
        page.text(trunk, end + 64, "output", SMALL, MUTED, "center")
        for i, label in enumerate(blocks):
            y = top + step * i
            block = page.box(trunk + branch, y - 16, block_w, 32, label, PRIMARY, tint(PRIMARY, 0.14), SMALL)
            page.dot(trunk, y, HOT, 5)
            if pre:                                        # normalise the block's own copy
                norm = page.box(trunk + 38, y - 14, 60, 28, "norm", INK, tint(INK, 0.2), SMALL)
                page.arrow([(trunk + 5, y), norm.left])
                page.arrow([norm.right, block.left])
            else:
                page.arrow([(trunk + 5, y), block.left])
            page.arrow([block.bottom, (block.cx, y + down), (trunk + 12, y + down)])
            page.plus(trunk, y + down, INK)
    for i in range(2):
        y = top + 2 * step * i
        page.bracket(y - 16, y + 2 * step - 32, 366, f"layer {i + 1}", "right")
    return page
