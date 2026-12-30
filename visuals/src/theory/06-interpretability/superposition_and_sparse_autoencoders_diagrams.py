"""Diagrams for theory/06-interpretability/superposition-and-sparse-autoencoders.md."""

import numpy as np

from common.diagram import *


def sparse_autoencoder():
    """DT73: a small dense vector goes through a wide layer with few entries on, and is rebuilt from them."""
    # A made-up case: three latents are on, and the activation is their directions added up, plus a little noise.
    rng = np.random.default_rng(3)
    width, latents = 8, 24
    codes = np.zeros(latents)
    codes[[4, 13, 18]] = 0.9, 1.2, 0.7
    directions = rng.normal(size=(latents, width))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    rebuilt = codes @ directions
    activation = rebuilt + rng.normal(size=width) * 0.08

    page = Page(height=470)
    middle, cell_w, cell_h, gap = 236, 40, 14, 20

    def vector(x, values, color):
        """A vector as an upright row of cells: brighter means larger."""
        rows = [[color(v)] for v in values]
        return page.grid(x - cell_w / 2, middle - len(values) * cell_h / 2, rows, cell_w, cell_h)

    def layer(start, end, name, note):
        """The weights between two vectors, as a funnel that joins their full lengths."""
        page.shape([(start.x2 + gap, start.y), (end.x - gap, end.y), (end.x - gap, end.y2),
                    (start.x2 + gap, start.y2)], tint(PRIMARY, 0.6), tint(PRIMARY, 0.1))
        page.text((start.x2 + end.x) / 2, middle - 10, name, BODY, INK, "center")
        page.text((start.x2 + end.x) / 2, middle + 13, note, SMALL, MUTED, "center")

    dense = lambda v: shade(v, activation.min(), activation.max())
    first = vector(70, activation, dense)
    wide = vector(WIDTH / 2, codes, lambda v: HOT if v else None)
    last = vector(WIDTH - 70, rebuilt, dense)
    layer(first, wide, "encoder", "linear, then ReLU")
    layer(wide, last, "decoder", "linear")

    for box, name in ((first, "input x"), (wide, "latents f"), (last, "rebuilt x̂")):
        page.text(box.cx, box.y - 16, name, SMALL, INK, "center")
    page.text(wide.cx, 26, "loss: use few latents", BODY, VIOLET, "center")
    page.arrow([(first.cx, first.y2 + 8), (first.cx, 440), (last.cx, 440), (last.cx, last.y2 + 8)], VIOLET, both=True)
    page.text(wide.cx, 440, "loss: rebuild well", BODY, VIOLET, "center", backed=True)
    return page


def rebuilt_but_not_found():
    """DT74: the note's two runs side by side: how well each rebuilds its input, and which true features it finds."""
    # Training takes too long to repeat here. These come from running the note's script with one extra line, which
    # prints the true features whose cosine with their closest dictionary direction is above 0.9.
    features = 40
    runs = (("penalty 0.03", 0.997, {17, 25, 34}), ("penalty 0.40", 0.870, set(range(features)) - {30}))
    assert [len(found) for _, _, found in runs] == [3, 39]      # the counts the note prints

    page = Page(height=350)
    across, cell_h = 10, 30
    for column, (name, explained, found) in zip(page.columns(2, gap=48), runs):
        page.text(column.x, 32, name, BODY)
        page.text(column.x, 72, "variance explained", SMALL, MUTED)
        page.text(column.x2, 72, f"{explained:.3f}", BODY, PRIMARY, "right")
        page.bar(column.x, 88, 28, [(explained, "", PRIMARY)], column.w)
        page.box(column.x, 88, column.w, 28, color=MUTED, radius=0)      # the full length is 1, a perfect rebuild

        page.text(column.x, 160, "true features found", SMALL, MUTED)
        page.text(column.x2, 160, f"{len(found)} of {features}", BODY, HOT, "right")
        cells = [[HOT if row + i in found else None for i in range(across)] for row in range(0, features, across)]
        page.grid(column.x, 176, cells, column.w / across, cell_h)
    page.text(WIDTH / 2, 324, "one square = one true feature", SMALL, MUTED, "center")
    return page
