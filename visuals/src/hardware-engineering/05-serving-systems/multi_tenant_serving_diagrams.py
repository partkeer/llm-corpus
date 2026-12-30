"""Diagrams for hardware-engineering/05-serving-systems/multi-tenant-serving.md."""

from collections import OrderedDict

import numpy as np

from common.diagram import *


def _share_that_waited():
    """Part B of the note's code, with the same seed, for every number of models from 1 to 6."""
    rng = np.random.default_rng(0)
    for size in [(512, 512)] + 3 * [(512, 16)] + 3 * [(16, 512)] + [(6, 512)]:
        rng.standard_normal(size)              # part A draws these first
    trace = rng.choice(6, size=2000, p=[0.40, 0.25, 0.15, 0.10, 0.06, 0.04])
    waited = []
    for capacity in range(1, 7):
        loaded, loads = OrderedDict(), 0
        for model in trace:
            if model in loaded:
                loaded.move_to_end(model)
            else:
                loads += 1
                if len(loaded) >= capacity:
                    loaded.popitem(last=False)
                loaded[model] = True
        waited.append(loads / len(trace))
    return waited


def swap_loads():
    """DH85: how many requests wait for a load, for each number of models kept loaded."""
    waited = _share_that_waited()
    assert [f"{waited[n - 1]:.1%}" for n in (1, 2, 3, 4, 6)] == ["73.6%", "51.1%", "32.6%", "17.3%", "0.3%"]

    page = Page(height=430)
    plot = page.plot(76, 58, 700, 270, (0.4, 6.6), (0, 0.86), yticks={v / 100: f"{v}%" for v in (0, 20, 40, 60, 80)},
                     ylabel="requests that waited for a model to load")
    colors = [HOT if n == 4 else PRIMARY for n in range(1, 7)]
    for n, share, color in zip(range(1, 7), waited, colors):
        bar, = plot.bars([n], [share], color, 64)
        page.text(bar.cx, bar.y - 16, f"{share:.1%}", BODY, color, "center")
        for i in range(6):                     # the six models, with the loaded ones filled
            page.box(bar.cx - 41 + i * 14, plot.box.y2 + 14, 11, 11, None, MUTED if i < n else tint(MUTED, 0.6),
                     MUTED if i < n else None, radius=2, width=1)
        page.text(bar.cx, plot.box.y2 + 46, str(n), BODY, INK, "center")
        if n == 4:
            page.text(bar.cx, bar.y - 40, "1 request in 6", SMALL, HOT, "center")
    page.text(plot.box.cx, plot.box.y2 + 80, "models kept loaded, out of six in use", SMALL, MUTED, "center")
    return page


def sharing_one_gpu():
    """DH86: two models on one GPU, under four ways of sharing it."""
    page = Page(height=488)
    left, wide = 140, 146                      # the first panel, and the width of each
    step = (WIDTH - MARGIN - left - wide) / 3
    rows = {"processors": (70, 110), "bandwidth": (200, 64), "memory": (284, 90)}      # top and height
    for name, (y, h) in rows.items():
        page.text(MARGIN, y + h / 2, name.replace("bandwidth", "memory\nbandwidth"), BODY)
    page.text(MARGIN, 426, "A crashes", BODY)

    methods = [("time-slicing", "models take turns"), ("HAMi", "turns, with a cap"), ("MPS", "side by side"),
               ("MIG", "cut in hardware")]
    for i, (method, how) in enumerate(methods):
        x = left + i * step
        turns, hardware = i < 2, i == 3
        page.text(x, 24, method, BODY)
        page.text(x, 46, how, SMALL, MUTED)

        def patch(name, points, color, label=None):
            """A shape in one of the rows. Points are shares of its width and, from the bottom, of its height."""
            y, h = rows[name]
            page.shape([(x + a * wide, y + h - b * h) for a, b in points], BG, color)
            if label:
                page.text(x + label[0] * wide, y + h - label[1] * h, label[2], SMALL, ink_on(color), "center")

        def block(name, start, end, low, high, color, label=None):
            """A plain rectangle in one of the rows."""
            patch(name, [(start, low), (end, low), (end, high), (start, high)], color,
                  label and ((start + end) / 2, (low + high) / 2, label))

        for y, h in rows.values():
            page.box(x, y, wide, h, None, None, tint(INK, 0.06), radius=0)
        if turns:                              # one model at a time has the processors and the bandwidth
            for turn in range(4):
                color, name, busy = ((PRIMARY, "A", 0.42), (VIOLET, "B", 0.30))[turn % 2]
                block("processors", turn / 4, turn / 4 + 0.235, 0, busy, color, name)
                block("bandwidth", turn / 4, turn / 4 + 0.235, 0, 0.9, color, name)
            page.text(x + wide / 2, rows["processors"][0] + 30, "idle", SMALL, MUTED, "center")
        else:
            block("processors", 0, 1, 0, 0.42, PRIMARY, "A")
            block("processors", 0, 1, 0.5, 0.80, VIOLET, "B")
        if method == "MPS":                    # both read at once, and nothing fixes how much each one gets
            edge = [(k / 40, 0.5 + 0.17 * math.sin(k / 40 * 17) * math.cos(k / 40 * 6)) for k in range(41)]
            patch("bandwidth", [(0, 0), *edge, (1, 0)], PRIMARY, (0.5, 0.16, "A"))
            patch("bandwidth", [(0, 1), *edge, (1, 1)], VIOLET, (0.5, 0.84, "B"))
        if hardware:
            block("bandwidth", 0, 1, 0, 0.5, PRIMARY, "A")
            block("bandwidth", 0, 1, 0.5, 1, VIOLET, "B")
        # Model A asks for more and more memory. A cap stops it.
        most = 0.5 if i else 0.7
        patch("memory", [(0, 0), (0, 0.32), (0.25, 0.32), ((most - 0.32) / 0.6 + 0.25, most), (1, most), (1, 0)],
              PRIMARY, (0.5, 0.16, "A"))
        block("memory", 0, 1, 0.7, 1, VIOLET, "B")

        walls = [[], ["memory"], ["processors", "memory"], ["processors", "bandwidth", "memory"]][i]
        for name in walls:
            y, h = rows[name]
            page.line([(x, y + h / 2), (x + wide, y + h / 2)], HOT, 3.5, dashed=not hardware)
        if method == "MPS":
            page.cross(x + 8, 426)
            page.text(x + 24, 426, "B stops too", SMALL, BAD)
        else:
            page.tick(x + 8, 426)
            page.text(x + 24, 426, "B runs on", SMALL, GOOD)

    page.text(MARGIN, 388, "time", SMALL, MUTED)
    page.arrow([(MARGIN + 42, 388), (MARGIN + 100, 388)])
    page.line([(left, 464), (left + 49, 464)], HOT, 3.5, dashed=True)
    page.text(left + 60, 464, "limit set in software", SMALL, HOT)
    page.line([(left + 2 * step, 464), (left + 2 * step + 49, 464)], HOT, 3.5)
    page.text(left + 2 * step + 60, 464, "cut in the hardware", SMALL, HOT)
    return page
