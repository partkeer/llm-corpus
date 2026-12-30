"""Diagrams for theory/02-architecture/feed-forward-and-activations.md."""

import math

from common.diagram import *


def _relu(x):
    return max(0.0, x)


def _gelu(x):
    return x * 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _swish(x):
    return x / (1 + math.exp(-x))


def activation_curves():
    """DT16: ReLU, GELU and Swish on one pair of axes, with the dip below zero enlarged."""
    curves = [("ReLU", _relu, INK), ("GELU", _gelu, PRIMARY), ("Swish", _swish, VIOLET)]
    table = {-3: (0, -0.004, -0.142), -1: (0, -0.159, -0.269), 0: (0, 0, 0), 1: (1, 0.841, 0.731),
             3: (3, 2.996, 2.858)}                         # the note's table
    for x, row in table.items():
        assert [round(f(x), 3) for _, f, _ in curves] == list(row)

    page = Page(height=524)
    whole, unit = (-3, 3), (WIDTH - MARGIN - 64) / 6       # one unit is as long upwards as it is across
    plot = page.plot(64, 44, 6 * unit, 3.5 * unit, whole, (-0.5, 3), xticks=[-3, -2, -1, 0, 1, 2, 3],
                     yticks=[0, 1, 2, 3], xlabel="input", ylabel="output")

    # The dip, framed on the curves and again as an enlargement in the empty corner.
    (left, high), (right, low) = plot.at(-3, 0.06), plot.at(0, -0.33)
    frame = page.box(104, 52, 300, 280, color=HOT, fill=BG)
    page.line([(frame.x, frame.y2), (left, high)], HOT, 1.2)
    page.line([(frame.x2, frame.y2), (right, high)], HOT, 1.2)
    page.box(left, high, right - left, low - high, color=HOT, radius=0)
    dip = page.plot(166, 76, 222, 216, (-3, 0), (-0.33, 0.03), xticks=[-3, -2, -1, 0],
                    yticks=[0, -0.1, -0.2, -0.3])
    dip.vline(-1)

    for name, f, color in curves:
        for panel, end, xs in ((plot, 3, list(table)), (dip, 0, [-3, -1, 0])):
            panel.line([-3, 0, 3][:2 if end == 0 else 3], [0, 0, 3], color) if f is _relu else \
                panel.curve(f, -3, end, color)
            panel.points(xs, [f(x) for x in xs], color)
    page.text(*dip.at(-2.9, -0.095), "GELU −0.159", SMALL, PRIMARY)
    page.text(*dip.at(-2.9, -0.295), "Swish −0.269", SMALL, VIOLET)

    page.text(*plot.at(1.4, 0.98), "at x = 1", SMALL, MUTED)
    for i, (name, f, color) in enumerate(curves):
        page.text(*plot.at(1.4, 0.77 - 0.19 * i), f"{name:5} {f(1):.3f}", SMALL, color)
    page.text(*plot.at(0.12, -0.2), "sharp corner", SMALL, INK)
    return page


def swiglu_two_branches():
    """DT17: the classic feed-forward layer beside SwiGLU, with every width drawn to scale."""
    cell, narrow = 22, 3                                   # D is drawn as three cells
    wide, gated = 4 * narrow, 8 * narrow // 3
    # Both designs hold the same number of weights: two matrices against three.
    assert 2 * narrow * wide == 3 * narrow * gated == 8 * narrow ** 2
    # Made-up values between 0 and 1. The result on the right is gate times content, entry by entry.
    x_in, x_out, x_gated = [0.7, 0.35, 0.9], [0.55, 0.8, 0.4], [0.75, 0.45, 0.6]
    before = [0.6, 0.15, 0.9, 0.3, 0.1, 0.4, 0.5, 0.15, 0.25, 0.8, 0.1, 0.65]
    after = [v if v > 0.2 else 0 for v in before]          # the darkest entries stand for negative ones
    raw = [0.85, 0.2, 0.65, 0.15, 0.95, 0.4, 0.2, 0.75]
    gates = [0.9, 0.05, 0.6, 0, 1, 0.25, 0.05, 0.75]
    content = [0.8, 0.95, 0.6, 0.85, 0.9, 1, 0.75, 0.9]
    result = [g * c for g, c in zip(gates, content)]

    page = Page(height=520)
    rows = {"in": 60, "wide": 154, "act": 202, "gates": 254, "times": 314, "product": 350, "out": 444}

    def vector(cx, y, values, color=PRIMARY):
        return page.grid(cx - cell * len(values) / 2, y, [[shade(v, color=color) for v in values]], cell, cell)

    def matrix(a, b, name, at, color=PRIMARY):
        """A matrix, drawn as the funnel between the vector it reads and the one it makes."""
        page.shape([(a.x, a.y2), (a.x2, a.y2), (b.x2, b.y), (b.x, b.y)], None, glass(color, 0.14))
        page.text(at, (a.y2 + b.y) / 2 + (12 if b.w > a.w else -12), name, SMALL, INK, "center")

    # Classic: widen, activate, narrow.
    cx = MARGIN + wide * cell / 2
    page.text(MARGIN, 30, "classic", BODY)
    start, hidden = vector(cx, rows["in"], x_in), vector(cx, rows["wide"], before)
    matrix(start, hidden, "W₁", cx)
    relu = page.box(cx - 44, rows["act"], 88, 28, "ReLU", PRIMARY, tint(PRIMARY, 0.14), SMALL)
    active, end = vector(cx, rows["product"], after), vector(cx, rows["out"], x_out)
    page.arrow([hidden.bottom, relu.top])
    page.arrow([relu.bottom, active.top])
    matrix(active, end, "W₂", cx)
    page.text(hidden.x, hidden.y2 + 16, "4D", SMALL, MUTED)
    page.text(cx, 498, "2 matrices: 8D² weights", SMALL, INK, "center")

    # SwiGLU: two branches, multiplied together.
    side = gated * cell
    right, left = WIDTH - MARGIN - side / 2, WIDTH - MARGIN - 1.5 * side - 30
    mid = (left + right) / 2
    page.text(left - side / 2, 30, "SwiGLU", BODY)
    start = vector(mid, rows["in"], x_in)
    w, v = vector(left, rows["wide"], raw, HOT), vector(right, rows["wide"], content)
    matrix(start, w, "W", left + 30, HOT)
    matrix(start, v, "V", right - 30)
    swish = page.box(left - 44, rows["act"], 88, 28, "Swish", HOT, tint(HOT, 0.14), SMALL)
    gate = vector(left, rows["gates"], gates, HOT)
    page.arrow([w.bottom, swish.top], HOT)
    page.arrow([swish.bottom, gate.top], HOT)
    page.arrow([gate.bottom, (left, rows["times"]), (mid - 12, rows["times"])], HOT, 2.5)
    page.arrow([v.bottom, (right, rows["times"]), (mid + 12, rows["times"])], PRIMARY)
    page.dot(mid, rows["times"], HOT, 11, hollow=True)     # a multiplication sign in a circle
    page.cross(mid, rows["times"], INK, 9)
    product, end = vector(mid, rows["product"], result), vector(mid, rows["out"], x_gated)
    page.arrow([(mid, rows["times"] + 11), product.top])
    matrix(product, end, "W₂", mid)
    page.text(w.x, w.y2 + 16, "8/3 D", SMALL, MUTED)
    page.text(v.x2, v.y2 + 16, "8/3 D", SMALL, MUTED, "right")
    page.text(left - 12, gate.y2 + 18, "gates", SMALL, HOT, "right")
    page.text(right + 12, gate.y2 + 18, "content", SMALL, PRIMARY)
    page.text(mid, 498, "3 matrices: 8D² weights", SMALL, INK, "center")
    for middle in (cx, mid):
        page.text(middle + narrow * cell / 2 + 10, rows["in"] + cell / 2, "D", SMALL, MUTED)
        page.text(middle + narrow * cell / 2 + 10, rows["out"] + cell / 2, "D", SMALL, MUTED)
    return page
