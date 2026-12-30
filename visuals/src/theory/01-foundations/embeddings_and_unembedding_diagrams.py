"""Diagrams for theory/01-foundations/embeddings-and-unembedding.md."""

import numpy as np

from common.diagram import *


def softmax_bottleneck():
    """DT5: a large grid of scores as the product of two grids that share the narrow width D.

    The numbers are random, but the large grid really is the product of the two small ones.
    """
    CONTEXTS, TOKENS, D, CELL = 13, 26, 3, 20
    rng = np.random.default_rng(4)
    contexts, tokens = rng.normal(size=(CONTEXTS, D)), rng.normal(size=(D, TOKENS))
    scores = contexts @ tokens
    assert np.linalg.matrix_rank(scores) == D

    page = Page(height=452)

    def table(x, y, values):
        """A grid shaded by value, on a scale that fits its own numbers."""
        reach = np.quantile(abs(values), 0.9)
        return page.grid(x, y, [[shade(v, -reach, reach) for v in row] for row in values], CELL, CELL)

    left = WIDTH - MARGIN - TOKENS * CELL                  # where the score grid starts
    product = table(left, 144, scores)
    tall = table(left - 48 - D * CELL, product.y, contexts)          # its rows line up with the rows of scores
    wide = table(product.x, product.y - 48 - D * CELL, tokens)       # and its columns with the columns

    # The width that both small grids share, on the two sides of the empty corner.
    page.bracket(tall.x, tall.x2, tall.y - 8, "width D", "above", HOT, BODY)
    page.bracket(wide.y, wide.y2, wide.x - 8, "width D", "left", HOT, BODY)

    # One score: the row and the column that make it, and the cell where they cross.
    row, column = 5, 16
    page.box(tall.x, tall.y + row * CELL, tall.w, CELL, color=INK, radius=0, width=2)
    page.box(wide.x + column * CELL, wide.y, CELL, wide.h, color=INK, radius=0, width=2)
    page.box(*product.cell(row, column), color=INK, radius=0, width=2)

    page.text(tall.x - 14, tall.cy, "one row\nper context", SMALL, MUTED, "right")
    page.text(wide.x, wide.y - 14, "one column per token", SMALL, MUTED)
    page.text(product.x, product.y2 + 20, "scores: every context × every token", BODY)
    return page


def logit_lens():
    """DT6: the model's final step borrowed after earlier layers, and the best guesses it reads off there.

    The guesses are made up to show the progression the note describes.
    """
    ANSWER = "cold"
    stages = [("first layers", "nonsense", ["ption", ");", "wards"]),
              ("more layers", "right part of speech", ["good", "new", "big"]),
              ("more layers", "close", ["warm", "cool", ANSWER]),
              ("last layers", "the answer", [ANSWER, "cool", "warm"])]
    STREAM, PITCH = 130, 92                                # x of the running vector, and the step from stage to stage

    page = Page(height=448)
    page.text(MARGIN, 28, "The opposite of hot is", BODY)
    page.text(486, 28, "top three guesses", BODY)
    page.arrow([(STREAM, 42), (STREAM, 64)], PRIMARY, 2.5)
    for i, (layers, verdict, guesses) in enumerate(stages):
        last = i == len(stages) - 1
        box = page.box(STREAM - 70, 64 + i * PITCH, 140, 36, layers, PRIMARY, tint(PRIMARY, 0.14))
        tap = box.y2 + 28                                  # where the vector is read after these layers
        read = page.box(252, tap - 24, 178, 48, "final normalise\n+ unembedding", MUTED, dashed=not last,
                        fill=tint(MUTED, 0.14) if last else None)
        if last:
            page.arrow([box.bottom, (STREAM, tap), read.left], PRIMARY, 4, head=12)
        else:
            page.line([box.bottom, (STREAM, box.y + PITCH)], PRIMARY, 4)
            page.arrow([(STREAM, tap), read.left], dashed=True)
            page.dot(STREAM, tap, PRIMARY, 6)
        cells = page.strip(486, tap - 17, 34, [(g, HOT if g == ANSWER else MUTED, 94) for g in guesses], 4, BODY)
        page.arrow([read.right, (cells[0].x - 2, tap)])
        page.text(cells[0].x, tap - 30, verdict, SMALL, MUTED)
    return page
