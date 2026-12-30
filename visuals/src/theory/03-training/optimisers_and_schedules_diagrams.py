"""Diagrams for theory/03-training/optimisers-and-schedules.md."""

import math

import numpy as np

from common.diagram import *


def _rate(step, peak=3.0, warmup=2000, total=100_000, floor=0.1):
    """The learning rate from the note's lr_at, in units of 0.0001."""
    if step < warmup:
        return peak * step / warmup
    cosine = 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))
    return peak * (floor + (1 - floor) * cosine)


def warmup_and_cosine():
    """DT39: the learning rate over a whole run, with the warm-up enlarged."""
    assert [f"{_rate(s):.2f}" for s in (0, 1000, 2000, 51_000, 100_000)] == ["0.00", "1.50", "3.00", "1.65", "0.30"]
    warm, middle, end = 2000, 51_000, 100_000
    early, late = (warm + middle) / 2, (middle + end) / 2          # the middle half of the decay
    assert f"{(_rate(early) - _rate(late)) / (_rate(warm) - _rate(end)):.0%}" == "71%"

    page = Page(height=446)
    plot = page.plot(52, 46, 690, 330, (0, end), (0, 3.1), xticks=[0, 25_000, 50_000, 75_000, end],
                     yticks=[0, 1, 2, 3], xlabel="training step", ylabel="learning rate (× 10⁻⁴)")
    plot.area([0, warm], [0, 0], [3.1, 3.1], VIOLET, 0.35)
    plot.area([warm, end], [0, 0], [3.1, 3.1], PRIMARY, 0.07)
    after, y = plot.at(warm, 0.75)
    page.line([(after, y), (after + 14, y)], VIOLET)
    page.text(after + 20, y, "warm-up", BODY, VIOLET)
    plot.curve(_rate, 0, warm, VIOLET, 3)
    plot.curve(_rate, warm, early, PRIMARY, 3)
    plot.curve(_rate, early, late, HOT, 3)
    plot.curve(_rate, late, end, PRIMARY, 3)
    plot.points([warm, middle, end], [_rate(warm), _rate(middle), _rate(end)], INK)
    for step, name, dx, dy in ((middle, "1.65", -12, 12), (end, "0.3", -4, -16)):
        x, y = plot.at(step, _rate(step))
        page.text(x + dx, y + dy, name, align="right")
    for step, name, color in ((14_000, "slow", PRIMARY), (36_000, "fast", HOT), (88_000, "slow", PRIMARY)):
        x, y = plot.at(step, _rate(step))
        page.text(x - 6, y + 22, name, BODY, color, "right")
    page.text(plot.at(middle, 0)[0], y + 22, "cosine decay", BODY, PRIMARY, "center")

    # The first 4,000 steps, enlarged, in the empty corner.
    page.box(434, 58, 296, 146, None, tint(MUTED, 0.6), BG)
    page.text(582, 76, "the first 4,000 steps", SMALL, MUTED, "center")
    zoom = page.plot(466, 98, 236, 72, (0, 4000), (0, 3.1), xticks=[0, 1000, 2000, 4000], yticks=[0, 3])
    zoom.area([0, warm], [0, 0], [3.1, 3.1], VIOLET, 0.35)
    zoom.curve(_rate, 0, warm, VIOLET, 3)
    zoom.curve(_rate, warm, 4000, PRIMARY, 3)
    zoom.points([1000, warm], [_rate(1000), _rate(warm)], INK)
    page.text(zoom.at(1000, 0)[0] + 10, zoom.at(0, 1.0)[1], "1.5")
    return page


def gradient_clipping():
    """DT40: a step taken on a steep wall of the loss surface, at full length and clipped."""
    page = Page(height=424)
    frame = Box(MARGIN + 24, MARGIN, WIDTH - 2 * MARGIN - 24, 356)
    lean = math.radians(-14)                               # the tilt of the wall
    low, start = (450, 290), np.array([616, 190])          # the bottom of the valley, and the weights now

    def loss(x, y):
        """A made-up surface: a wide, shallow valley with a steep wall on its right."""
        across = (x - start[0]) * math.cos(lean) + (y - start[1]) * math.sin(lean)
        return 7e-5 * ((x - low[0]) ** 2 + 1.5 * (y - low[1]) ** 2) + 40 / (1 + np.exp(-across / 9))

    # Contours at equal steps of loss, so that lines close together mean a steep slope.
    xs, ys = np.linspace(frame.x, frame.x2, 189), np.linspace(frame.y, frame.y2, 95)
    levels = range(1, 60, 2)
    contours = Figure().subplots().contour(xs, ys, loss(*np.meshgrid(xs, ys)), levels)
    for level, lines in zip(levels, contours.allsegs):
        for points in filter(len, lines):                  # a level that the surface never reaches has no points
            page.line([tuple(p) for p in points], tint(PRIMARY, 0.3 + 0.5 * min(level / 40, 1)), 1.2)
    page.box(*frame, color=tint(MUTED, 0.6), radius=0)
    page.text(frame.cx, frame.y2 + 20, "one weight", SMALL, MUTED, "center")
    page.text(frame.x - 18, frame.cy, "another weight", SMALL, MUTED, "center", angle=90)

    # Downhill at the weights, worked out from the surface itself.
    slope = np.array([loss(start[0] + 1, start[1]) - loss(start[0] - 1, start[1]),
                      loss(start[0], start[1] + 1) - loss(start[0], start[1] - 1)]) / 2
    raw = -480 * slope                                     # the step for a learning rate chosen for this picture
    length, threshold = np.linalg.norm(raw), 76
    page.circle(*start, threshold, color=INK, dashed=True)
    page.arrow([tuple(start), tuple(start + raw)], BAD, 2.5, head=12)
    page.arrow([tuple(start), tuple(start + raw * threshold / length)], HOT, 5, head=16)
    page.dot(*start, INK, 6)
    page.dot(*low, PRIMARY, 5)
    page.line([(504, 50), (564, 50)], PRIMARY)             # from its name to the wall
    for x, y, name, color in ((130, 268, "raw step", BAD), (412, 176, "clipped step", HOT), (640, 190, "now", INK),
                              (650, 104, "threshold", INK), (398, 50, "steep wall", PRIMARY),
                              (low[0] - 53, low[1] + 24, "lowest loss", PRIMARY)):
        page.text(x, y, name, BODY, color, backed=True)
    return page
