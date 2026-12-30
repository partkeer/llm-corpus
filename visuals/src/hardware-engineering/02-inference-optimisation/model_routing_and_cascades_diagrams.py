"""Diagrams for hardware-engineering/02-inference-optimisation/model-routing-and-cascades.md."""

import numpy as np

from common.diagram import *


def router_or_cascade():
    """DH32: the same hard request on its way through a router and through a cascade."""
    page = Page(height=424)
    widths, high = [122, 122, 122, 122, 90], 42
    gap = (WIDTH - 2 * MARGIN - sum(widths)) / (len(widths) - 1)
    columns = [MARGIN + sum(widths[:i]) + i * gap for i in range(len(widths))]
    off = tint(MUTED, 0.7)                       # the way that this request does not take

    def box(column, y, label, color, taken=True):
        return page.box(columns[column], y, widths[column], high, label, color if taken else off,
                        tint(color, 0.14) if taken else None, SMALL, INK if taken else MUTED, dashed=not taken)

    def go(*points, taken=True):
        page.arrow(points, PRIMARY if taken else off, 2.5 if taken else 1.5, dashed=not taken)

    # The router: one decision, then one model.
    y = 84
    page.text(MARGIN, 24, "router", BODY)
    page.text(MARGIN + 74, 24, "one model runs", SMALL, MUTED)
    request, router = box(0, y, "hard request", MUTED), box(1, y, "router", HOT)
    large, small = box(3, y, "large model", PRIMARY), box(3, y + 66, "small model", MUTED, taken=False)
    answer = box(4, y, "answer", MUTED)
    page.text(router.cx, y - 16, "sees only the request", SMALL, HOT, "center")
    page.text(small.cx, small.y2 + 18, "if it looks easy", SMALL, MUTED, "center")
    go(request.right, router.left)
    turn = columns[2] + widths[2] / 2
    go(router.right, (turn, router.cy), (turn, small.cy), small.left, taken=False)
    go(router.right, large.left)
    go(small.right, (answer.cx, small.cy), answer.bottom, taken=False)
    go(large.right, answer.left)

    # The cascade: the small model first, then the decision.
    y = 316
    page.text(MARGIN, y - 60, "cascade", BODY)
    page.text(MARGIN + 82, y - 60, "both models run", SMALL, MUTED)
    request, small = box(0, y, "hard request", MUTED), box(1, y, "small model", PRIMARY)
    check, large, answer = box(2, y, "answer check", HOT), box(3, y, "large model", PRIMARY), box(4, y, "answer", MUTED)
    page.text(check.cx, y - 16, "sees a first answer", SMALL, HOT, "center")
    page.text(small.cx, small.y2 + 18, "wasted attempt", SMALL, BAD, "center")
    go(check.bottom, (check.cx, y + 84), (answer.cx, y + 84), answer.bottom, taken=False)
    page.text(large.cx, y + 66, "if it is good enough", SMALL, MUTED, "center")
    for a, b in ((request, small), (small, check), (check, large), (large, answer)):
        go(a.right, b.left)
    return page


def early_exit_in_a_batch():
    """DH33: a batch of eight sequences that are ready to stop at different layers. The depths are made up."""
    layers, ready = 12, [4, 6, 3, 5, 12, 4, 7, 3]          # the layer after which each sequence could stop
    slowest = ready.index(layers)
    useful, total = sum(ready), layers * len(ready)
    average = useful / len(ready)
    assert average == 5.5 and (total - useful, total) == (52, 96)

    page = Page(height=392)
    left, top, cell_w, cell_h = 108, 52, 64, 23
    wasted = tint(MUTED, 0.38)
    rows = [[wasted if layer > n else HOT if i == slowest else PRIMARY for i, n in enumerate(ready)]
            for layer in range(layers, 0, -1)]
    grid = page.grid(left, top, rows, cell_w, cell_h)
    for i, n in enumerate(ready):
        page.text(grid.cell(0, i).cx, grid.y2 + 17, f"{i + 1}", SMALL, HOT if i == slowest else MUTED, "center")
        if n < layers:
            page.tick(*grid.cell(layers - n - 1, i).middle, size=11)
    page.text(grid.cx, grid.y2 + 42, "sequences in the batch", SMALL, MUTED, "center")
    for layer in (1, layers):
        page.text(left - 12, grid.cell(layers - layer, 0).cy, f"layer {layer}", SMALL, MUTED, "right")

    page.text(grid.cell(0, slowest).cx, top - 16, "needs every layer", SMALL, HOT, "center")
    page.text(*grid.cell(3, 0).middle, "wasted", SMALL, INK, "center")
    page.text(*grid.cell(layers - 2, 0).middle, "needed", SMALL, ink_on(PRIMARY), "center")
    page.bracket(grid.y, grid.y2, grid.x2 + 14, f"all {layers} layers\nrun for all", "right", INK)
    return page


def better_than_random():
    """DH34: every strategy in the note's simulation, against a random mix of the two models at the same cost."""
    # The note's simulation, with the same seed and the draws in the same order.
    rng, n = np.random.default_rng(0), 20_000
    difficulty = rng.uniform(0, 1, n)
    small_ok = rng.uniform(size=n) < np.clip(1.05 - 1.10 * difficulty, 0, 1)
    large_ok = rng.uniform(size=n) < np.clip(1.00 - 0.35 * difficulty, 0, 1)
    low, high = small_ok.mean(), large_ok.mean()
    results = []                                 # accuracy, cost and gain over random mixing

    def add(use_large, small_first=False):
        accuracy = np.where(use_large, large_ok, small_ok).mean()
        cost = (use_large * 15.0 + (~use_large | small_first) * 1.0).mean()
        results.append((100 * accuracy, cost, 100 * (accuracy - low - (cost - 1) / 14 * (high - low))))

    add(np.zeros(n, bool))
    add(np.ones(n, bool))
    for noise in (0.1, 0.4, 2.0):
        guess = difficulty + rng.normal(0, noise, n)
        add(guess > np.quantile(guess, 0.6))
    for noise in (0.3, 1.0):
        score = small_ok + rng.normal(0, noise, n)
        add(score < np.quantile(score, 0.4), small_first=True)
    add(~small_ok & large_ok)
    assert [f"{a:.1f} {c:.2f} {g:+.1f}" for a, c, g in results[2:]] == [
        "71.4 6.60 +8.5", "67.8 6.60 +5.0", "63.8 6.60 +0.9", "80.2 7.00 +16.5", "71.0 7.00 +7.2", "88.2 6.36 +25.9"]
    assert (f"{100 * low:.1f}", f"{100 * high:.1f}") == ("49.9", "82.3")

    page = Page(height=500)
    plot = page.plot(64, 50, 700, 386, (0, 16), (45, 92), xticks=[0, 1, 5, 10, 15],
                     yticks={v: f"{v}%" for v in (50, 60, 70, 80, 90)},
                     xlabel="cost per request (small model = 1)", ylabel="correct answers")
    plot.line([1, 15], [100 * low, 100 * high], HOT, 3)
    page.text(*plot.at(10.3, 66.5), "random mix of the two", SMALL, HOT)
    for (accuracy, cost, _), name, side, dx, dy in ((results[0], "always small", "left", 12, 14),
                                                    (results[1], "always large", "center", 0, -18)):
        x, y = plot.at(cost, accuracy)
        page.dot(x, y, INK, 6)
        page.text(x + dx, y + dy, name, SMALL, INK, side)
    looks = [("good router", PRIMARY, "right"), ("mediocre router", PRIMARY, "right"),
             ("poor router", PRIMARY, "right"), ("good cascade", VIOLET, "left"), ("weak cascade", VIOLET, "left"),
             ("perfect choice", MUTED, "left")]
    for (accuracy, cost, gain), (name, color, side) in zip(results[2:], looks):
        x, y = plot.at(cost, accuracy)
        page.dot(x, y, color, 6)
        if side == "left":                       # two lines, to stay clear of the yellow line
            page.text(x + 13, y + 9, f"{name}\n{gain:+.1f}", SMALL, color)
        else:
            page.text(x - 13, y - (6 if name == "poor router" else 0), f"{name} {gain:+.1f}", SMALL, color, side)
    return page
