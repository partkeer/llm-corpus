"""Diagrams for theory/07-evaluation/benchmarks-and-their-failure-modes.md."""

import numpy as np

from common.diagram import *


def wrong_keys_ceiling():
    """DT84: four pairs of models, true and measured accuracy, when 5% of the answer keys are wrong."""
    # Block 4 of the note's output: true accuracies, measured accuracies and the measured gap, in percent.
    pairs = [((63.8, 75.9), (61.2, 72.5), 11.3), ((85.3, 91.8), (81.3, 87.2), 6.0),
             ((95.7, 97.9), (90.9, 92.9), 2.0), ((99.0, 99.6), (94.1, 94.6), 0.5)]
    wrong, ceiling = 0.05, 95
    for true, measured, gap in pairs:
        # A right answer scores unless the key is wrong. A wrong one matches a wrong key one time in three.
        expected = [(1 - wrong) * t + wrong * (100 - t) / 3 for t in true]
        assert all(abs(e - m) < 0.15 for e, m in zip(expected, measured))
        assert abs(measured[1] - measured[0] - gap) < 0.11

    page = Page(height=412)
    row, top = 70, 54
    plot = page.plot(136, top, 500, row * len(pairs), (60, 100), (len(pairs), 0),
                     xticks={v: f"{v}%" for v in range(60, 101, 10)}, xlabel="accuracy")
    left, right = plot.at(ceiling, 0)[0], plot.at(100, 0)[0]
    page.box(left, top, right - left, plot.box.h, color=None, fill=tint(HOT, 0.16), radius=0)
    page.line([(left, top - 8), (left, plot.box.y2)], HOT, 2.5)
    page.text(left, 30, f"ceiling {ceiling}%", BODY, HOT, "center")
    page.text(WIDTH - MARGIN, 30, "gap in points", SMALL, MUTED, "right")
    for i, (true, measured, gap) in enumerate(pairs):
        for values, at, color, apart in ((true, i + 0.34, MUTED, true[1] - true[0]),
                                         (measured, i + 0.66, PRIMARY, gap)):
            plot.line(values, (at, at), color, 3)
            plot.points(values, (at, at), color, 5)
            page.text(WIDTH - MARGIN, plot.at(60, at)[1], f"{apart:.1f}", BODY, color, "right")
        page.text(MARGIN, plot.at(60, i + 0.5)[1], f"pair {i + 1}", BODY)
    page.text(plot.at(pairs[0][0][1], 0)[0] + 14, plot.at(60, 0.34)[1], "true", SMALL, MUTED)
    page.text(plot.at(pairs[0][1][1], 0)[0] + 14, plot.at(60, 0.66)[1], "measured", SMALL, PRIMARY)
    return page


def score_intervals():
    """DT85: one model scored on 100, 500, 2,000 and 10,000 questions, with the 95% interval of each score."""
    # Block 1 of the note's code, with its seed.
    rng = np.random.default_rng(0)

    def p_correct(difficulty):
        return 1 / (1 + np.exp(-1.7 * (0.8 - difficulty)))

    truth = 100 * p_correct(rng.normal(size=200_000)).mean()
    results = []
    for n in (100, 500, 2000, 10000):
        difficulty = rng.normal(size=n)
        right = 100 * (rng.random(n) < p_correct(difficulty))
        reach = 1.96 * right.std(ddof=1) / np.sqrt(n)
        results.append((n, right.mean(), right.mean() - reach, right.mean() + reach))
    assert f"{truth:.1f}" == "71.3"
    assert [f"{low:.1f} {score:.1f} {high:.1f}" for _, score, low, high in results] == [
        "63.2 72.0 80.8", "70.6 74.4 78.2", "69.2 71.2 73.2", "70.9 71.8 72.7"]

    page = Page(height=348)
    row, top = 54, 54
    plot = page.plot(176, top, 480, row * len(results), (60, 85), (len(results), 0),
                     xticks={v: f"{v}%" for v in range(60, 86, 5)}, xlabel="accuracy")
    page.text(plot.at(truth, 0)[0], 30, f"true accuracy {truth:.1f}%", SMALL, INK, "center")
    page.text(MARGIN, 30, "questions", SMALL, MUTED)
    page.text(WIDTH - MARGIN, 30, "95% interval", SMALL, MUTED, "right")
    plot.vline(truth, INK)
    for i, (n, score, low, high) in enumerate(results):
        color, y = PRIMARY if i else HOT, i + 0.5
        plot.interval((low, y), (high, y), color, 3, 7)
        plot.points([score], [y], color, 6)
        page.text(MARGIN, plot.at(60, y)[1], f"{n:,}", BODY)
        page.text(WIDTH - MARGIN, plot.at(60, y)[1], f"{high - low:.0f} points", SMALL, color, "right")
    return page
