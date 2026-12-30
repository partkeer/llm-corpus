"""Diagrams for theory/03-training/catastrophic-forgetting.md."""

import numpy as np

from common.diagram import *

# A made-up model with two weights. The loss of each task is a bowl, and the region that suits the task is the
# oval where that loss is below 1. An oval is its centre, its two half-widths and its tilt in degrees.
OLD = (300, 292), (280, 84), 0
NEW = (590, 205), (196, 92), 60
START = np.array([150.0, 292.0])


def _bowl(centre, half_widths, tilt):
    """The centre of an oval and the matrix M for which its edge is (w - centre) M (w - centre) = 1."""
    turn = math.radians(tilt)
    axes = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
    return np.array(centre, float), axes @ np.diag(1 / np.square(half_widths, dtype=float)) @ axes.T


def _loss(task, w):
    """The loss of a task. Squaring the bowl gives it a flat floor and steep walls."""
    centre, bowl = _bowl(*task)
    return ((w - centre) @ bowl @ (w - centre)) ** 2


def _slope(task, w):
    centre, bowl = _bowl(*task)
    return 4 * ((w - centre) @ bowl @ (w - centre)) * bowl @ (w - centre)


def _descend(slope, steps=1500, rate=60, longest=2):
    """Gradient descent from the old solution, in steps short enough to draw. Returns every point on the way."""
    path = [START]
    for _ in range(steps):
        step = rate * slope(path[-1])
        path.append(path[-1] - step * min(1, longest / max(np.linalg.norm(step), 1e-9)))
    return np.array(path)


def _edge(task):
    """Points round the edge of an oval."""
    (x, y), (a, b), tilt = task
    turn = math.radians(tilt)
    return [(x + a * math.cos(t) * math.cos(turn) - b * math.sin(t) * math.sin(turn),
             y + a * math.cos(t) * math.sin(turn) + b * math.sin(t) * math.cos(turn))
            for t in np.linspace(0, 2 * math.pi, 180, endpoint=False)]


def weight_space_paths():
    """DT49: where four methods end up on the same map of weight space, starting from the old solution."""
    stiffness = 4 * np.diag(_bowl(*OLD)[1])              # EWC: stiff where the old bowl is steep
    paths = {"plain fine-tuning": _descend(lambda w: _slope(NEW, w)),
             "replay": _descend(lambda w: _slope(NEW, w) + _slope(OLD, w)),
             "EWC": _descend(lambda w: _slope(NEW, w) + stiffness * (w - START)),
             "freeze and add": None}
    ends = {name: path[-1] for name, path in paths.items() if path is not None}
    assert _loss(NEW, ends["plain fine-tuning"]) < 1 < _loss(OLD, ends["plain fine-tuning"])
    assert all(_loss(task, ends[name]) < 1 for task in (OLD, NEW) for name in ("replay", "EWC"))

    both = [np.array(p) for task, other in ((OLD, NEW), (NEW, OLD)) for p in _edge(task) if _loss(other, p) <= 1]
    middle = np.mean(both, axis=0)
    both.sort(key=lambda p: math.atan2(p[1] - middle[1], p[0] - middle[0]))

    page = Page(height=532)
    left, right = page.columns(2, gap=24)
    scale, tall = left.w / 800, 206
    for i, (name, path) in enumerate(paths.items()):
        x, y = (left, right)[i % 2].x, 46 + 258 * (i // 2)

        def at(point):
            return x + point[0] * scale, y + 4 + point[1] * scale

        page.text(x, y - 18, name, BODY)
        page.box(x, y, left.w, tall, color=tint(MUTED, 0.6), width=1)
        page.shape([at(p) for p in _edge(OLD)], VIOLET, glass(VIOLET, 0.16))
        page.shape([at(p) for p in _edge(NEW)], PRIMARY, glass(PRIMARY, 0.16))
        page.shape([at(p) for p in both], HOT, tint(HOT, 0.4))
        start = at(START)
        if path is None:
            page.arrow([start, (start[0], y + 64)], INK, 2.5, dashed=True)
            page.text(x + 14, y + 36, "new weights,\noff this map", SMALL, INK)
        else:
            keep = [at(p) for p in path if math.dist(p, path[-1]) > 1]
            if name == "EWC":                              # the spring, from the old solution to the new one
                far = at(path[-1])
                coils = [(start[0] + (far[0] - start[0]) * t, start[1] + (far[1] - start[1]) * t)
                         for t in np.linspace(0.12, 0.88, 25)]
                coils = [(a, b + (5 if k % 2 else -5)) for k, (a, b) in enumerate(coils)]
                page.line([start, *coils, far], MUTED)
            page.arrow([*keep[::4], at(path[-1])], INK, 2.5, corner=0)
        page.dot(*start, INK, 5)
        if i == 0:
            page.text(start[0], start[1] + 18, "start", SMALL, INK, "center")
            page.text(x + 14, y + 86, "suits old", SMALL, VIOLET)
            page.text(x + left.w - 14, y + 26, "suits new", SMALL, PRIMARY, "right")
            under = at(middle)[0], y + tall - 16
            page.line([at(middle), (under[0], under[1] - 11)], HOT)
            page.text(*under, "suits both", SMALL, HOT, "center")
    return page
