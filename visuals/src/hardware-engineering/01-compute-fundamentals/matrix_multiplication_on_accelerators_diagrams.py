"""Diagrams for hardware-engineering/01-compute-fundamentals/matrix-multiplication-on-accelerators.md."""

from common.diagram import *


def _layer_operations(tokens):
    """The note's count of the operations in one layer: projections, scores and mixing, feed-forward, the rest."""
    d, d_ff, heads, kv_heads, head_dim = 4096, 14336, 32, 8, 128
    kv = kv_heads * head_dim
    return (2 * tokens * d * (d + kv + kv + d), 2 * 2 * heads * tokens * tokens * head_dim,
            2 * tokens * d * d_ff * 3, tokens * (2 * 8 * d + 6 * d_ff + heads * 5 * tokens))


def where_the_arithmetic_goes():
    """DH2: the shares of one layer's arithmetic, for one token and for a prompt of 4,096."""
    page = Page(height=370)
    full, tall = WIDTH - 2 * MARGIN, 86              # both bars fill the page, because they show shares
    y = 24
    for tokens, name, printed in ((1, "one token", (19.2, 0.0, 80.7, 0.03)),
                                  (4096, "a prompt of 4,096 tokens", (16.6, 13.3, 69.9, 0.16))):
        counts = _layer_operations(tokens)
        shares = [100 * c / sum(counts) for c in counts]
        assert [round(s, 1) for s in shares[:3]] + [round(shares[3], 2)] == list(printed)
        projections, scores, feed_forward, rest = shares
        page.text(MARGIN, y, name, BODY)

        parts = [(projections, f"attention\nprojections\n{projections:.1f}%", PRIMARY),
                 (scores, f"attention\nscores and\nmixing\n{scores:.1f}%" if scores > 1 else "", tint(PRIMARY, 0.75)),
                 (feed_forward, f"feed-forward block\n{feed_forward:.1f}%", HOT),
                 (rest, "", INK)]
        boxes = page.bar(MARGIN, y + 20, tall, parts, full / 100)

        # Below: everything but the last sliver is matrix multiplication.
        under, end = boxes[0].y2 + 12, WIDTH - MARGIN
        page.bracket(MARGIN, end - 12, under)
        page.text(MARGIN, under + 17, f"matrix multiplication {100 - rest:.2f}%", SMALL, INK)
        page.line([(end - 0.75, boxes[0].y2), (end - 0.75, under + 6)], INK)
        page.text(end, under + 17, f"everything else {rest:.2f}%", SMALL, INK, "right")
        y += 188
    return page


def cpu_and_gpu_levels():
    """DH3: the same piece of a matrix on its way to the arithmetic, on a CPU and on a GPU. Not to scale."""
    page = Page(height=476)
    wide, tops, bottoms = 292, (52, 194, 318, 410), (164, 288, 380, 452)      # one box per level of memory
    left, right = MARGIN, WIDTH - MARGIN - wide
    # On each level: its name, what the piece is called there, and how far apart the two lines of text are.
    for x, machine, levels, unit in (
            (left, "on a CPU", (("system\nmemory", "block", 32), ("level-2 cache", "packed block", 22),
                                ("vector registers", "vectors", 22)), "vector instruction"),
            (right, "on a GPU", (("HBM", "tile", 22), ("shared memory", "loaded tile", 22),
                                 ("registers", "fragments", 22)), "tensor core")):
        page.text(x, 26, machine, BODY)
        boxes = [page.box(x, top, wide, bottom - top, color=PRIMARY, fill=tint(PRIMARY, 0.14))
                 for top, bottom in zip(tops, bottoms[:3])]
        for box, (name, piece, apart) in zip(boxes, levels):
            page.text(x + 16, box.cy - 11, name, BODY)
            page.text(x + 16, box.cy - 11 + apart, piece, SMALL, HOT)

        # The whole matrix, cut into pieces, with one of them marked. Then a copy of it, then a part of that.
        middle = x + 210
        matrix = page.grid(middle - 65, tops[0] + 16, [[None] * 5] * 3 + [[None, None, HOT, None, None]], 26, 20)
        copy = page.grid(middle - 42, boxes[1].cy - 32, [[HOT] * 6] * 4, 14, 16)
        part = page.grid(middle - 28, boxes[2].cy - 16, [[HOT] * 4] * 2, 14, 16)
        for start, end in ((matrix, copy), (copy, part)):
            page.arrow([(middle, start.y2), (middle, end.y - 1)], HOT, 2.5)
        engine = page.box(x, tops[3], wide, bottoms[3] - tops[3], unit, color=INK)
        page.arrow([(middle, part.y2), (middle, engine.y)], HOT, 2.5)

    # The three steps, which both machines share.
    for y, step in ((boxes[0].cy, "1\ncut to fit"), (boxes[1].cy, "2\ncopy close"),
                    ((tops[2] + bottoms[3]) / 2, "3\nmultiply with\na small,\nfast unit")):
        page.text(WIDTH / 2, y, step, BODY, INK, "center")
    return page
