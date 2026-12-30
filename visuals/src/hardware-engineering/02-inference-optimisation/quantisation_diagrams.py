"""Diagrams for hardware-engineering/02-inference-optimisation/quantisation.md."""

import numpy as np

from common.diagram import *

LEVELS = 7          # 4 bits, symmetric: whole numbers from -7 to 7


def _round(weights, scale):
    """The weights after rounding to a whole number of steps, as in the note's worked example."""
    return np.clip(np.round(weights / scale), -LEVELS, LEVELS) * scale


def scale_granularity():
    """DH19: one table of weights rounded with one scale, with one per row and with one per group of two."""
    # Made up for this picture: small weights and one large one.
    weights = np.array([[0.4, -0.7, 0.2, 0.9],
                        [-0.5, 0.3, 0.8, -0.2],
                        [0.3, 8.0, -0.4, 0.5],
                        [0.7, -0.2, 0.5, -0.9],
                        [-0.3, 0.6, -0.8, 0.2]])
    rows, columns = weights.shape

    def redness(error):
        return tint(BAD, 0.06 + error)

    page = Page(height=352)
    top, cell_h = 74, 38
    for panel, (name, high, wide) in zip(page.columns(3), (("one scale for all", rows, columns),
                                                           ("one scale per row", 1, columns),
                                                           ("one scale per group", 1, 2))):
        errors = []
        cell_w = panel.w / columns
        for r in range(0, rows, high):
            for c in range(0, columns, wide):
                values = weights[r:r + high, c:c + wide]
                error = np.abs(values - _round(values, np.abs(values).max() / LEVELS))
                errors.append(error)
                # The cells fill a frame that is a little smaller than their place, so that frames stay apart.
                frame = Box(panel.x + c * cell_w + 3, top + r * cell_h + 3, wide * cell_w - 6, high * cell_h - 6)
                grid = page.grid(*frame[:2], [[redness(e) for e in row] for row in error],
                                 frame.w / wide, frame.h / high)
                for place, value in np.ndenumerate(values):
                    cell, large = grid.cell(*place), value == weights.max()
                    page.text(*cell.middle, f"{value:.1f}", SMALL, HOT if large else INK, "center")
                    if large:
                        page.box(cell.x + 4, cell.y + 4, cell.w - 8, cell.h - 8, color=HOT, radius=3)
                page.box(*frame, color=INK, width=2, radius=0)
        page.text(panel.cx, 24, name, BODY, INK, "center")
        page.text(panel.cx, 48, f"{len(errors)} scale{'s' * (len(errors) > 1)} to store", SMALL, MUTED, "center")
        mean = np.concatenate([e.ravel() for e in errors]).mean()
        page.text(panel.cx, top + rows * cell_h + 19, f"average error {mean:.2f}", SMALL, INK, "center")

    # The key to the shading.
    x, y, w = 361, 318, 180
    page.text(x - 14, y, "error of one weight:  0", SMALL, MUTED, "right")
    for i in range(6):
        page.box(x + i * w / 6, y - 8, w / 6, 16, None, None, redness(i / 10), radius=0)
    page.text(x + w + 14, y, "0.5 or more", SMALL, MUTED)
    return page


def three_ways_to_protect():
    """DH20: one table of weights and the inputs it meets, as LLM.int8, GPTQ and AWQ treat it."""
    # Made up for this picture. The third input is the outlier, and its weights are small.
    inputs = [1, 2, 9, 1, 2, 1]
    weights = np.random.default_rng(4).uniform(0.15, 0.75, (5, 6))
    weights[:, 2] = [0.12, 0.3, 0.2, 0.26, 0.16]
    special, factor = 2, 3
    rows, columns = weights.shape
    cell, wide, apart = 28, 28 * columns, 38
    first = 100
    between = (WIDTH - MARGIN - first - 3 * wide - apart) / 2             # from one panel to the next
    strip_y, grid_y = 74, 138
    foot = grid_y + rows * cell
    page = Page(height=340)

    page.text(MARGIN, strip_y + cell / 2, "inputs", SMALL, MUTED)
    page.text(MARGIN, (grid_y + foot) / 2, "weights", SMALL, MUTED)

    def table(x, which, colors, inputs=inputs, weights=weights):
        """Some of the inputs, above the columns of weights they multiply. A brighter cell is a larger weight."""
        page.box(x, strip_y, len(which) * cell, cell, None, None, tint(INK, 0.1), radius=0)
        for i, c in enumerate(which):
            page.text(x + (i + 0.5) * cell, strip_y + cell / 2, f"{inputs[c]:.0f}", SMALL, INK, "center")
        page.grid(x, grid_y, [[shade(row[c], 0, 1, colors[c]) for c in which] for row in weights], cell, cell)

    def frame(x, y, h):
        page.box(x, y, cell, h, color=HOT, width=2.5, radius=0)

    def note(left, right, y, text, color=MUTED):
        page.text((left + right) / 2, y, text, SMALL, color, "center")

    # LLM.int8: the outlier's column is lifted out and stays in 16 bits.
    x = first
    page.text(x, 24, "LLM.int8: set aside", BODY)
    place, lifted = x + special * cell, x + wide + apart - cell
    blue, grey = [PRIMARY] * columns, [MUTED] * columns
    for y, h in ((strip_y, cell), (grid_y, foot - grid_y)):
        page.box(place + 3, y + 1, cell - 6, h - 2, color=tint(MUTED, 0.7), radius=0, dashed=True)
    table(x, range(special), blue)
    table(place + cell, range(special + 1, columns), blue)
    table(lifted, [special], grey)
    frame(lifted, strip_y, cell)
    frame(lifted, grid_y, foot - grid_y)
    note(x, x + wide, grid_y - 14, "8 bits")
    note(lifted, lifted + cell, grid_y - 14, "16 bits", HOT)
    note(lifted, lifted + cell, foot + 42, "kept apart", HOT)

    # GPTQ: columns are rounded in turn, and each error is passed on to those that are left.
    x += wide + apart + between
    page.text(x, 24, "GPTQ: correct", BODY)
    turn = x + (special + 1) * cell                                       # where the unrounded columns start
    table(x, range(columns), blue[:special + 1] + grey[special + 1:])
    frame(turn - cell, grid_y, foot - grid_y)
    for c in range(special + 1, columns):
        end = x + (c + 0.5) * cell
        page.arrow([(turn - cell / 2, foot + 2), (turn - cell / 2, foot + 24), (end, foot + 24), (end, foot + 3)],
                   HOT, 2)
    note(x, turn, grid_y - 14, "rounded")
    note(turn, x + wide, grid_y - 14, "not yet")
    note(x, x + wide, foot + 42, "error passed on", HOT)

    # AWQ: the important column is scaled up, its input is scaled down, and then everything is rounded.
    x += wide + between
    page.text(x, 24, "AWQ: rescale", BODY)
    factors = np.where(np.arange(columns) == special, factor, 1)
    table(x, range(columns), blue, inputs / factors, weights * factors)
    place = x + special * cell
    frame(place, strip_y, cell)
    frame(place, grid_y, foot - grid_y)
    note(place, place + cell, strip_y - 14, f"÷ {factor}", HOT)
    note(place, place + cell, grid_y - 14, f"× {factor}", HOT)
    note(x, x + wide, foot + 42, "larger, then rounded", HOT)
    return page
