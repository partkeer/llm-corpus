"""Diagrams for hardware-engineering/02-inference-optimisation/speculative-decoding.md."""

from common.diagram import *


def accept_or_resample():
    """DH29: the note's two distributions side by side: what is accepted, what is rejected and what fills the gap."""
    large, draft = [0.50, 0.30, 0.15, 0.05], [0.30, 0.40, 0.10, 0.20]        # p and q in the note's code
    overlap = [min(p, q) for p, q in zip(large, draft)]
    missing = [max(0, p - q) for p, q in zip(large, draft)]                  # what the draft under-weighted
    surplus = [max(0, q - p) for p, q in zip(large, draft)]
    assert round(sum(overlap), 9) == 0.75 and [round(v, 9) for v in missing] == [0.20, 0, 0.05, 0]
    assert round(sum(missing), 9) == round(sum(surplus), 9) == 0.25

    page = Page(height=364)
    base, scale, thick, pitch = 294, 480, 56, 140        # scale: pixels per unit of probability
    for i, (both, extra, gap) in enumerate(zip(overlap, surplus, missing)):
        x = MARGIN + i * pitch
        for left, side, rest in ((x, "draft", extra), (x + thick + 3, "large", gap)):
            top = page.column(left, base, thick, [(both, "", PRIMARY)], scale)[0].y
            if rest and side == "large":
                top = page.box(left, top - rest * scale, thick, rest * scale, f"{rest:.2f}", None, HOT, SMALL,
                               radius=0).y
            elif rest:
                top -= rest * scale
                page.box(left + 0.75, top, thick - 1.5, rest * scale, f"{rest:.2f}", BAD, tint(BAD, 0.14), SMALL,
                         radius=0)
            page.text(left + thick / 2, top - 14, f"{both + rest:.2f}", SMALL, INK, "center")
            page.text(left + thick / 2, base + 17, side, SMALL, MUTED, "center")
        page.text(x + thick + 1.5, base + 40, f"token {i}", BODY, INK, "center")
    page.line([(MARGIN, base), (MARGIN + 3 * pitch + 2 * thick + 3, base)])

    # The three kinds of area, with their sums over the four tokens. What is rejected is drawn again.
    x, y, step = 612, 68, 84
    for color, fill, name, values, meaning in ((PRIMARY, PRIMARY, "accepted", overlap, "the overlap"),
                                               (BAD, tint(BAD, 0.14), "rejected", surplus, "draft too high"),
                                               (HOT, HOT, "redrawn", missing, "draft too low")):
        page.box(x, y - 8, 16, 16, color=color, fill=fill, radius=0)
        page.text(x + 28, y, f"{name} {sum(values):.2f}", BODY, color)
        page.text(x + 28, y + 23, meaning, SMALL, MUTED)
        y += step
    page.arrow([(x + 8, y - 2 * step + 16), (x + 8, y - step - 14)], HOT, 2)
    return page


def speed_up_curve():
    """DH30: the note's formula for the speed-up, drawn for a cheap and an expensive draft model."""
    length = 5                                   # drafted tokens per round

    def speed_up(rate, cost):                    # (1 - a^6) / (1 - a) is written as a sum, so that a = 1 works too
        return sum(rate ** i for i in range(length + 1)) / (length * cost + 1)

    models = [("cheap draft", "each step costs 5%", 0.05, PRIMARY, ["1.57", "2.35", "3.75"]),
              ("expensive draft", "each step costs 30%", 0.3, VIOLET, ["0.79", "1.18", "1.87"])]
    page = Page(height=440)
    plot = page.plot(64, 50, 540, 326, (0, 1), (0, 5), xticks=[0, 0.2, 0.4, 0.6, 0.8, 1], yticks=[0, 1, 2, 3, 4, 5],
                     xlabel="acceptance rate", ylabel="speed-up (times)")
    plot.area([0, 1], [0, 0], [1, 1], BAD, 0.14)
    plot.hline(1, MUTED)
    page.text(*plot.at(0.985, 0.2), "slower than not drafting", SMALL, tint(BAD, 0.9), "right")
    for name, price, cost, color, printed in models:
        plot.curve(lambda rate: speed_up(rate, cost), 0, 1, color)
        assert [f"{speed_up(rate, cost):.2f}" for rate in (0.5, 0.7, 0.9)] == printed
        for rate, value in zip((0.5, 0.7, 0.9), printed):
            x, y = plot.at(rate, speed_up(rate, cost))
            page.dot(x, y, color)
            if value == "0.79":                  # below the curve, clear of the dashed line
                page.text(x + 6, y + 18, value, SMALL, color)
            else:
                page.text(x, y - 18, value, SMALL, color, "right")
        page.text(plot.box.x2 + 12, plot.at(1, speed_up(1, cost))[1] + 8, f"{name}\n{price}", SMALL, color)

        low, high = 0.0, 1.0                     # the rate at which the speed-up is exactly 1, by halving
        for _ in range(40):
            middle = (low + high) / 2
            low, high = (middle, high) if speed_up(middle, cost) < 1 else (low, middle)
        x, y = plot.at(low, 1)
        page.dot(x, y, HOT, 6)
        place = (x + 10, y + 20, "left") if color == VIOLET else (x + 12, y - 26, "center")
        page.text(*place[:2], f"break-even at {low:.2f}", SMALL, HOT, place[2])
    return page


def draft_tree():
    """DH31: seven drafted tokens as a tree, and the attention mask that keeps the branches apart.

    The words were made up for this picture. Tokens are numbered level by level, as they sit in the input.
    """
    words = ["sat", "is", "on", "down", "asleep", "the", "a"]
    parent = [None, None, 0, 0, 1, 2, 2]
    level = [0, 0, 1, 1, 1, 2, 2]
    height = [1.25, 3, 0.5, 2, 3, 0, 1]          # in rows of the tree, counted from the top
    prompt = ["The", "cat"]
    survives = {0, 2, 5}                         # The cat sat on the

    def seen(token):                             # the token itself and everything above it in the tree
        return [] if token is None else [*seen(parent[token]), token]

    page = Page(height=316)
    top, cell = 84, 28
    wide, high, gap, pitch = 76, 34, 26, (7 * cell - 34) / 3
    page.text(MARGIN, 28, "the drafted tokens", BODY)
    start = page.box(MARGIN, top + 1.25 * pitch, 74, high, "The cat", MUTED, tint(MUTED, 0.14), SMALL)
    boxes = []
    for i, word in enumerate(words):
        color = HOT if i in survives else PRIMARY
        boxes.append(page.box(start.x2 + gap + level[i] * (wide + gap), top + height[i] * pitch, wide, high,
                              f"{i + 1} {word}", color, tint(color, 0.14), SMALL))
    for i in sorted(range(len(words)), key=lambda i: i in survives):          # the surviving branch goes on top
        a, b = start if parent[i] is None else boxes[parent[i]], boxes[i]
        turn = a.x2 + 10
        page.arrow([a.right, (turn, a.cy), (turn, b.cy), b.left] if a.cy != b.cy else [a.right, b.left],
                   HOT if i in survives else PRIMARY, 2.5 if i in survives else 1.5, corner=5, head=8)

    page.text(boxes[-1].x2, top - 16, "the branch that survives", SMALL, HOT, "right")

    left = WIDTH - MARGIN - cell * (len(prompt) + len(words))
    page.text(left - 84, 28, "what each one may see", BODY)
    rows = [[tint(MUTED, 0.5)] * len(prompt) + [(HOT if i in survives else PRIMARY) if c in seen(i) else None
                                     for c in range(len(words))] for i in range(len(words))]
    mask = page.grid(left, top, rows, cell, cell)
    page.text(left + cell, top - 16, "prompt", SMALL, MUTED, "center")
    for i, word in enumerate(words):
        color = HOT if i in survives else INK
        page.text(mask.cell(0, i + 2).cx, top - 16, f"{i + 1}", SMALL, color, "center")
        page.text(left - 84, mask.cell(i, 0).cy, f"{i + 1} {word}", SMALL, color)
    return page
