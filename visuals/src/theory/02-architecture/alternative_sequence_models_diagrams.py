"""Diagrams for theory/02-architecture/alternative-sequence-models.md."""

import numpy as np

from common.diagram import *


def diffusion_canvas_mask():
    """DT27: which tokens the history and the canvas can read, as one attention grid."""
    history, canvas, cell = 12, 8, 22                  # cells: each one stands for 32 tokens
    assert canvas * 32 == 256
    size = history + canvas
    page = Page(height=542)
    page.text(MARGIN, 24, "one row per reader, one column per token it could read", SMALL, MUTED)
    colors = [[PRIMARY if column <= row or row >= history else None for column in range(size)] for row in range(size)]
    for row in range(history, size):
        colors[row][history:] = [HOT] * canvas
    grid = page.grid(MARGIN, 82, colors, cell, cell)
    edge = grid.cell(history, history)                 # the first cell of the canvas, in both directions
    page.line([(edge.x, grid.y), (edge.x, grid.y2)], INK, 1.5)
    page.line([(grid.x, edge.y), (grid.x2, edge.y)], INK, 1.5)
    page.bracket(grid.x, edge.x - 3, grid.y - 8, "history", "above")
    page.bracket(edge.x + 3, grid.x2, grid.y - 8, "canvas", "above")
    side = grid.x2 + 10
    for start, end, name, reads, kept, color in (
            (grid.y, edge.y - 3, "history", "reads only what came before", "cached and reused", PRIMARY),
            (edge.y + 3, grid.y2, "canvas, 256 tokens", "reads both ways", "computed again at every step", HOT)):
        page.bracket(start, end, side, side="right")
        middle = (start + end) / 2
        page.text(side + 14, middle - 26, name, BODY)
        page.text(side + 14, middle, reads, SMALL, color)
        page.text(side + 14, middle + 24, kept, SMALL, MUTED)
    return page


def fixed_state_capacity():
    """DT28: what attention and a recurrent state store as text grows, and what a fixed state still recalls."""
    # Part 2 of the note's code: numbers stored per layer.
    lengths, per_token, state = [1_000, 32_000, 128_000, 1_000_000], 2 * 8 * 128, 16 * 128 * 128
    assert [n * per_token for n in lengths] == [2_048_000, 65_536_000, 262_144_000, 2_048_000_000]
    assert state == 262_144
    # Part 3, with the same seed. Part 1 draws 10,000 numbers before it.
    rng, d, trials = np.random.default_rng(0), 64, 20
    rng.normal(size=10_000)
    pairs, recall = [8, 32, 64, 256, 1024], []
    for n in pairs:
        hits = 0
        for _ in range(trials):
            keys = rng.normal(size=(n, d)) / np.sqrt(d)
            values = rng.normal(size=(n, d))
            out = keys @ (values.T @ keys).T
            hits += np.mean(np.argmax(out @ values.T, axis=1) == np.arange(n))
        recall.append(hits / trials)
    assert [f"{r:.1%}" for r in recall] == ["100.0%", "99.8%", "98.8%", "66.6%", "9.0%"]

    page = Page(height=440)
    top, wide, tall = 82, 260, 290
    left = page.plot(110, top, wide, tall, (1_000, 1_000_000), (1e5, 1e10), xlog=True, ylog=True,
                     xticks={1_000: "1,000", 32_000: "32,000", 1_000_000: "1 million"},
                     yticks={1e5: "100,000", 1e7: "10 million", 1e9: "1 billion"},
                     xlabel="tokens read (log scale)", ylabel="numbers stored (log scale)")
    left.line(lengths, [n * per_token for n in lengths], MUTED)
    left.points(lengths, [n * per_token for n in lengths], MUTED)
    left.line(lengths, [state] * 4)
    left.points(lengths, [state] * 4)
    page.text(*left.at(50_000, 5e8), "attention cache", SMALL, MUTED, "right")
    page.text(*left.at(31_600, 6e5), "fixed state 262,144", SMALL, PRIMARY, "center")

    right = page.plot(490, top, wide, tall, (8, 1024), (0, 1), xlog=True, xticks=pairs,
                      yticks={0: "0%", 0.5: "50%", 1: "100%"}, xlabel="pairs stored (log scale)",
                      ylabel="pairs recalled correctly")
    right.vline(d)
    right.line(pairs[:3], recall[:3])
    right.line(pairs[2:], recall[2:], HOT)
    right.points(pairs[:3], recall[:3])
    right.points(pairs[3:], recall[3:], HOT)
    page.text(*right.at(280, recall[3]), " 66.6%", SMALL, HOT)
    page.text(*right.at(860, recall[4]), "9.0%", SMALL, HOT, "right")
    page.text(*right.at(56, 0.3), "key length\n64", SMALL, MUTED, "right")
    for plot, name in ((left, "what is stored"), (right, "what comes back")):
        page.text(plot.box.x - 10, 26, name, BODY)
    return page
