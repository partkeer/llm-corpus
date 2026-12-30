"""Diagrams for theory/03-training/embedding-model-training.md."""

import numpy as np

from common.diagram import *


def alignment_and_uniformity():
    """DT50: eight pairs of texts on a circle: all at one point, spread out regardless of pairs, and both right."""
    pairs, chosen = 8, 4
    turn = 360 / (2 * pairs)
    # The angle of each text, in degrees, as (first of the pair, second of the pair).
    one_point = np.full((pairs, 2), 67.5)
    places = np.random.default_rng(5).permutation(2 * pairs).reshape(pairs, 2) * turn
    spread = np.array([(i * 2 * turn - 5, i * 2 * turn + 5) for i in range(pairs)]) - 112.5

    page = Page(height=364)
    radius = 100
    panels = [("all at one point", one_point, True, False), ("pairs ignored", places, False, True),
              ("both", spread, True, True)]
    for column, (title, angles, close, even) in zip(page.columns(3), panels):
        page.text(column.cx, 30, title, BODY, INK, "center")
        middle = column.cx, 172
        page.circle(*middle, radius, color=tint(MUTED, 0.7))
        for i in sorted(range(pairs), key=lambda i: i == chosen):          # the yellow pair goes on top
            color = HOT if i == chosen else PRIMARY
            a, b = [(middle[0] + radius * math.cos(math.radians(t)), middle[1] - radius * math.sin(math.radians(t)))
                    for t in angles[i]]
            if angles is one_point and i != chosen:                       # a wider dot, seen as a ring round the pair
                page.circle(*a, 11, color=None, fill=color)
                continue
            if a != b:
                page.line([a, b], color if i == chosen else tint(PRIMARY, 0.4), 2.5 if i == chosen else 1.2)
            for x, y in (a, b):
                page.circle(x, y, 7, color=BG, fill=color, width=1)
        for y, label, right in ((306, "pairs together", close), (332, "spread out", even)):
            (page.tick if right else page.cross)(column.cx - 66, y)
            page.text(column.cx - 48, y, label, SMALL, INK if right else MUTED)
    page.text(page.columns(3)[0].cx + 14, 112, "all 16 texts", SMALL, INK, "center")
    return page


def matryoshka_prefixes():
    """DT51: one vector whose first 8, 16 and 32 numbers each have their own loss, then a search that uses it twice."""
    page = Page(height=486)
    x, cell, first = MARGIN, 10, 8
    page.text(x, 30, "training", BODY)

    # The vector: 32 numbers to scale, a gap, and the last few.
    top, end = 56, x + 44 * cell
    rows = [(8, "first 8"), (16, "first 16"), (32, "first 32"), (2048, "all 2048")]
    page.box(x - 1, top - 6, first * cell, 204, color=None, fill=tint(HOT, 0.16), radius=3)
    for i in [*range(32), *range(36, 44)]:
        color = HOT if i < first else PRIMARY
        page.box(x + i * cell, top, cell - 2, 24, color=None, fill=color, radius=1)
    page.text(x + 34 * cell - 1, top + 12, "...", BODY, MUTED, "center")

    # One span, one loss for each prefix.
    total = page.box(690, 146, 86, 40, "total", INK)
    for i, (count, label) in enumerate(rows):
        y = 106 + i * 40
        stop = end - 2 if count == 2048 else x + count * cell - 2
        page.line([(x, y), (stop, y)], PRIMARY, 2.5)
        for at in (x, stop):
            page.line([(at, y - 6), (at, y + 6)], PRIMARY, 2.5)
        page.text(stop + 12, y, label)
        loss = page.box(584, y - 14, 60, 28, "loss", size=SMALL)
        page.arrow([(stop + 24 + text_width(label), y), (loss.x - 4, y)])
        page.line([(loss.x2, y), (667, y)])
    page.line([(667, 106), (667, 226)])
    page.arrow([(667, total.cy), (total.x - 4, total.cy)])

    # Search: every document by its prefix, then the shortlist by its full vector.
    page.line([(x, 272), (776, 272)], tint(MUTED, 0.5), 1)
    page.text(x, 298, "search", BODY)
    texts, kept, ranked = "abcdefgh", "cfh", "fhc"
    prefix, full, base = 48, 200, 334

    def document(left, y, name, length, color=INK):
        page.text(left, y, name, SMALL, color)
        page.box(left + 18, y - 5, prefix, 10, color=None, fill=HOT if color == INK else tint(HOT, 0.45), radius=1)
        if length > prefix:
            page.box(left + 20 + prefix, y - 5, length - prefix - 2, 10, color=None, fill=PRIMARY, radius=1)

    for i, name in enumerate(texts):
        document(x, base + i * 18, name, prefix, INK if name in kept else MUTED)
    middle = base + 3.5 * 18
    for left, names in ((238, kept), (558, ranked)):
        for i, name in enumerate(names):
            document(left, middle + (i - 1) * 26, name, full)
    page.arrow([(110, middle), (222, middle)])
    page.text(166, middle - 18, "shortlist", align="center")
    page.arrow([(470, middle), (542, middle)])
    page.text(506, middle - 18, "re-rank", align="center")
    return page
