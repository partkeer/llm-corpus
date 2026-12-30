"""Diagrams for theory/02-architecture/self-attention.md."""

import math

from common.diagram import *


def _weights(score, tokens=6):
    """A causal attention table: softmax over score(row, column) for this token and the earlier ones."""
    rows = []
    for r in range(tokens):
        e = [math.exp(score(r, c)) for c in range(r + 1)]
        rows.append([v / sum(e) for v in e] + [None] * (tokens - r - 1))
    return rows


def multi_head_split_join():
    """DT10: one vector of width 512, read by eight heads of size 64 whose outputs are joined again."""
    width, heads = 512, 8                                  # the 2017 base model
    size = width // heads
    assert size == 64
    # A made-up pattern for each head: how strongly token r attends to token c.
    patterns = [
        lambda r, c: 5 * (c == r - 1),                     # the token before
        lambda r, c: 5 * (c == 0),                         # the first token
        lambda r, c: -0.9 * (r - c),                       # recent tokens, fading
        lambda r, c: 5 * (c == r),                         # itself
        lambda r, c: 0,                                    # everything equally
        lambda r, c: 5 * (c == 2),                         # one particular token
        lambda r, c: 5 * (c == r - 3),                     # three tokens back
        lambda r, c: 4 * ((r - c) % 2 == 0),               # every other token
    ]
    followed = 2                                           # the head drawn in yellow

    page = Page(height=440)
    blue = tint(PRIMARY, 0.14)
    share = (WIDTH - 2 * MARGIN) / heads                   # 64 numbers wide, at the scale of the long bars

    def whole(y, label):
        return page.box(MARGIN, y, share * heads, 34, label, PRIMARY, blue, radius=0)

    # Every head reads the whole vector.
    start = whole(24, "one token's vector: 512 numbers")
    bus, top = start.y2 + 30, start.y2 + 56
    page.line([start.bottom, (start.cx, bus)])
    page.text(start.cx + 14, start.y2 + 15, "every head reads all of it", SMALL, MUTED)
    centres = [MARGIN + share * (i + 0.5) for i in range(heads)]
    page.line([(centres[0], bus), (centres[-1], bus)])

    joined = top + 142
    for i, (x, pattern) in enumerate(zip(centres, patterns)):
        hot = i == followed
        line, thick = (HOT, 2.5) if hot else (MUTED, 1.5)
        page.arrow([(x, bus), (x, top)])
        head = page.box(x - 39, top, 78, 106, color=HOT if hot else PRIMARY, width=thick)
        page.text(x, top + 17, f"head {i + 1}", SMALL, HOT if hot else INK, "center")
        page.grid(x - 30, top + 34, [[None if v is None else shade(v) for v in row] for row in _weights(pattern)],
                  10, 10)
        page.arrow([head.bottom, (x, joined)], line, thick)
        page.box(x - share / 2, joined, share, 34, str(size), PRIMARY, blue, radius=0)
    # The followed head's share again, on top of its neighbours.
    page.box(centres[followed] - share / 2, joined, share, 34, None, HOT, radius=0, width=2.5)

    projection = page.box(WIDTH / 2 - 100, joined + 62, 200, 36, "output projection")
    page.arrow([(WIDTH / 2, joined + 34), projection.top])
    page.arrow([projection.bottom, (WIDTH / 2, projection.y2 + 28)])
    whole(projection.y2 + 28, "512 numbers again")
    page.text(MARGIN, joined + 52, f"placed end to end: {heads} × {size} = {width}", SMALL, MUTED)
    return page


def mha_gqa_mqa():
    """DT11: eight query heads with eight, two and one key and value heads, and what each puts in the cache."""
    queries, side, gap = 8, 36, 8                          # query heads, and the size and spacing of the squares
    variants = [("multi-head (MHA)", 8, "full"), ("grouped-query (GQA)", 2, "1/4"), ("multi-query (MQA)", 1, "1/8")]
    page = Page(height=456)
    right = WIDTH - MARGIN - queries * side                # where the cache is drawn
    page.text(MARGIN, 32, "queries (Q)", SMALL, PRIMARY)
    page.text(MARGIN + text_width("queries (Q)   "), 32, "keys and values (KV)", SMALL, HOT)
    page.text(right, 32, "cached for each token", SMALL, HOT)
    for i, (name, shared, size) in enumerate(variants):
        assert size == ("full" if shared == queries else f"1/{queries // shared}")
        y = 68 + 134 * i
        page.text(MARGIN, y, name, BODY)
        xs = [MARGIN + q * (side + gap) for q in range(queries)]
        q_row = [page.box(x, y + 18, side, 28, "Q", PRIMARY, tint(PRIMARY, 0.14), SMALL) for x in xs]
        group = queries // shared
        for g in range(shared):
            members = q_row[g * group:(g + 1) * group]
            middle = (members[0].x + members[-1].x2) / 2
            kv = page.box(middle - side / 2, y + 72, side, 28, "KV", HOT, tint(HOT, 0.14), SMALL)
            bus = y + 59
            page.line([kv.top, (middle, bus)])
            page.line([(members[0].cx, bus), (members[-1].cx, bus)])
            for m in members:
                page.line([(m.cx, bus), m.bottom])
            # The same square again, packed into the cache.
            page.box(right + g * side, y + 72, side, 28, "KV", HOT, tint(HOT, 0.14), SMALL, radius=0)
        page.arrow([(xs[-1] + side + 16, y + 86), (right - 16, y + 86)])
        page.text(right, y + 54, size, BODY)
    return page
