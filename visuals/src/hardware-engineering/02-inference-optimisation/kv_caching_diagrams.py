"""Diagrams for hardware-engineering/02-inference-optimisation/kv-caching.md."""

from common.diagram import *


def cache_size_box():
    """DH18: the cache as a box of layers, heads and tokens, with the slice of one token pulled out."""
    # The note's worked example, for a LLaMA-style 7B model.
    layers, heads, head_size, number = 32, 32, 128, 2
    per_token = 2 * number * layers * heads * head_size
    chat = per_token * 4096 / 2 ** 30                    # in units of 2^30 bytes, as the note counts here
    weights = 13
    assert (per_token, chat, 32 * chat) == (524_288, 2, 64)

    page = Page(height=418)
    top, high = 58, 128                                  # the front of the box: four pixels per layer
    away = (44, -30)                                     # how far the heads run into the page

    def block(x, w, color, slices):
        """A box seen from the front and a little from the right and above."""
        dx, dy = away
        front = [(x, top), (x + w, top), (x + w, top + high), (x, top + high)]
        page.shape([front[0], front[1], (x + w + dx, top + dy), (x + dx, top + dy)], color, tint(color, 0.35), 1.2)
        page.shape([front[1], front[2], (x + w + dx, top + high + dy), (x + w + dx, top + dy)],
                   color, tint(color, 0.45), 1.2)
        page.shape(front, color, tint(color, 0.2), 1.2)
        for i in range(1, slices):
            edge = x + w * i / slices
            page.line([(edge, top + high), (edge, top), (edge + dx, top + dy)], tint(color, 0.6), 1)

    left, slices, thick = 112, 26, 10
    block(left, slices * thick, VIOLET, slices)
    token = left + slices * thick + 22
    block(token, thick, HOT, 1)
    page.bracket(top, top + high, left - 10, "32 layers", "left")
    page.text(left + 2, top - 18, "32 heads", SMALL, MUTED, "right")
    page.bracket(left, token + thick, top + high + 10, "one slice for every token", "below")

    # The same slice, seen face on: a cell for every head of every layer.
    cell, gap = 3.75, 16
    keys = WIDTH - MARGIN - 2 * heads * cell - gap
    page.arrow([(token + thick + away[0] + 8, top + high / 2), (keys - 10, top + high / 2)], HOT)
    for x, name in ((keys, "keys"), (keys + heads * cell + gap, "values")):
        page.text(x + heads * cell / 2, top - 14, name, BODY, INK, "center")
        grid = page.grid(x, top, [[tint(HOT, 0.75)] * heads] * layers, cell, high / layers)
        page.text(grid.cx, grid.y2 + 17, "32 heads", SMALL, MUTED, "center")
    middle = (keys + WIDTH - MARGIN) / 2
    page.text(middle, top + high + 41, "a cell: 128 numbers × 2 bytes", SMALL, MUTED, "center")
    page.text(middle, top + high + 66, f"one token: {per_token:,} bytes", BODY, HOT, "center")

    # What the slices add up to.
    start, y = 336, 288
    scale = (WIDTH - MARGIN - 62 - start) / (32 * chat)
    for name, value, color in (("1 conversation of 4,096 tokens", chat, VIOLET),
                               ("32 such conversations", 32 * chat, VIOLET), ("the model's weights", weights, PRIMARY)):
        page.text(MARGIN, y + 14, name, BODY)
        bar, = page.bar(start, y, 28, [(value, "", color)], scale)
        page.text(bar.x2 + 10, bar.cy, f"{value:g} GB", BODY)
        y += 40
    return page
