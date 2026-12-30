"""Diagrams for theory/02-architecture/positional-encoding.md."""

import math

from common.diagram import *


def where_position_enters():
    """DT12: one attention layer, with the three places where position information can be put in."""
    page = Page(height=584)
    value, query, key = 225, 315, 405                      # x of the three paths through the layer
    scoring = (query + key) / 2                            # x of what queries and keys make together
    notes = 500                                            # x of the names on the right
    blue = tint(PRIMARY, 0.14)

    def enters(y, edge, name, meaning):
        """One of the three entry points: its name on the right and an arrow into the flow."""
        page.text(notes, y - 11, name, BODY, HOT)
        page.text(notes, y + 11, meaning, SMALL, MUTED)
        page.arrow([(notes - 12, y), (edge, y)], HOT, 2.5)

    # Before the first layer.
    token = page.box(query - 80, 24, 160, 36, "token vector")
    added = page.plus(query, 104, HOT)
    page.arrow([token.bottom, added.top])
    enters(104, added.x2, "sinusoidal, learned", "add a position vector")
    page.text(MARGIN, 93, "absolute", BODY)
    page.text(MARGIN, 115, "once", SMALL, MUTED)

    # One layer, with the edges of the others behind it.
    layer = Box(150, 150, 610, 362)
    for back in (16, 8):
        page.box(layer.x + back, layer.y + back, layer.w, layer.h, color=tint(MUTED, 0.6), fill=BG)
    page.box(*layer, fill=BG)
    page.text(layer.x2 - 16, layer.y2 - 20, "× L layers", BODY, INK, "right")
    page.text(MARGIN, 320, "relative", BODY)
    page.text(MARGIN, 342, "every layer", SMALL, MUTED)

    # The three projections.
    bus, top = 176, 200
    page.line([added.bottom, (query, bus)])
    page.line([(value, bus), (key, bus)])
    q, k, v = [page.box(x - 35, top, 70, 32, name, PRIMARY, blue, SMALL)
               for x, name in ((query, "query"), (key, "key"), (value, "value"))]
    for box in (q, k, v):
        page.arrow([(box.cx, bus), box.top])

    # Queries and keys: rotate, score, subtract, softmax.
    rotate = page.box(q.x, 260, k.x2 - q.x, 32, "rotate", HOT, tint(HOT, 0.14), SMALL)
    enters(rotate.cy, rotate.x2, "RoPE", "turn queries and keys")
    scores = page.box(q.x, 320, rotate.w, 32, "scores", PRIMARY, blue, SMALL)
    for box in (q, k):
        page.arrow([box.bottom, (box.cx, rotate.y)])
        page.arrow([(box.cx, rotate.y2), (box.cx, scores.y)])
    page.dot(scoring, 380, HOT, 11, hollow=True)           # a minus sign in a circle
    page.line([(scoring - 5.5, 380), (scoring + 5.5, 380)], INK, 2)
    enters(380, scoring + 11, "ALiBi", "subtract a distance penalty")
    softmax = page.box(q.x, 408, rotate.w, 32, "softmax", PRIMARY, blue, SMALL)
    page.line([scores.bottom, (scoring, 369)])
    page.arrow([(scoring, 391), softmax.top])

    # The weights blend the values.
    blend = page.box(v.x, 468, k.x2 - v.x, 32, "weighted average of values", PRIMARY, blue, SMALL)
    page.arrow([softmax.bottom, (scoring, blend.y)])
    page.arrow([v.bottom, (value, blend.y)])
    page.arrow([blend.bottom, (query, 548)])
    page.text(query, 562, "next layer", SMALL, MUTED, "center")
    return page


def alibi_penalty():
    """DT13: what the ALiBi penalty leaves of each attention weight, for the steepest and shallowest slopes."""
    tokens, cell, left, gap = 10, 31, 112, 44
    slopes = [2 ** -(i + 1) for i in range(8)]             # 1/2, 1/4, ..., 1/256
    assert (slopes[0], slopes[-1]) == (1 / 2, 1 / 256)
    marked = [1, 4, 7, 10]                                 # the tokens that get a number

    page = Page(height=472)
    top = 80
    for i, (name, slope, places) in enumerate((("steepest head: m = 1/2", slopes[0], 1),
                                               ("shallowest: m = 1/256", slopes[-1], 3))):
        x = left + i * (tokens * cell + gap)
        page.text(x, 32, name, BODY)
        # A penalty of m times the distance multiplies the weight by exp(-m × distance) before rescaling.
        grid = page.grid(x, top, [[shade(math.exp(-slope * (r - c))) if c <= r else None for c in range(tokens)]
                                  for r in range(tokens)], cell, cell)
        page.box(x, grid.y2 - cell, grid.w, cell, color=HOT, radius=0, width=2.5)
        for t in marked:
            across = grid.cell(0, t - 1).cx
            penalty = slope * (tokens - t)
            page.text(across, top - 14, str(t), SMALL, MUTED, "center")
            page.text(across, grid.y2 + 22, f"{penalty:.{places}f}" if penalty else "0", SMALL, HOT, "center")
            page.text(across, grid.y2 + 48, f"{math.exp(-penalty):.0%}", SMALL, INK, "center")
            if i == 0:
                page.text(x - 10, grid.cell(t - 1, 0).cy, str(t), SMALL, MUTED, "right")
    page.text(MARGIN, top - 14, "looks at", SMALL, MUTED)
    page.text(MARGIN, top + cell / 2, "token", SMALL, MUTED)
    page.text(MARGIN, grid.y2 + 22, "penalty", SMALL, HOT)
    page.text(MARGIN, grid.y2 + 48, "kept", SMALL, INK)
    return page
