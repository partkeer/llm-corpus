"""Diagrams for theory/07-evaluation/evaluating-rag-and-agents.md."""
from functools import cache
from math import comb

import numpy as np

from common.diagram import *


@cache
def _simulation():
    """Blocks 2 and 3 of the worked example in the note, with its random numbers in the same order."""
    rng = np.random.default_rng(0)
    found = rng.random(1000) < 0.80
    correct = np.where(found, rng.random(1000) < 0.90, rng.random(1000) < 0.15)
    wins = rng.binomial(8, rng.beta(1.2, 0.6, 60))
    return found, correct, wins


def retrieval_by_answer():
    """DT90: the four pairs of retrieval result and answer result, and which stage each one blames."""
    found, correct, _ = _simulation()
    count = {(f, c): int((found == f)[correct == c].sum()) for f in (True, False) for c in (True, False)}
    assert f"{correct.mean():.1%} {found.mean():.1%}" == "74.3% 78.8%"
    assert f"{count[True, True] / found.sum():.1%} {count[False, True] / (~found).sum():.1%}" == "89.1% 19.3%"
    assert f"{count[False, False] / (~correct).sum():.0%}" == "67%"

    page = Page(height=356)
    left, top, w, h, gap = 176, 72, 292, 120, 16
    for column, (words, mark) in enumerate((("answer correct", page.tick), ("answer wrong", page.cross))):
        x = left + column * (w + gap)
        mark(x + 8, 40)
        page.text(x + 26, 40, words, BODY)
    for row, (words, mark) in enumerate((("passage\nfound", page.tick), ("passage\nmissed", page.cross))):
        y = top + row * (h + gap) + h / 2
        mark(32, y)
        page.text(50, y, words, BODY)
    cells = {(True, True): ("working as designed", "nothing to fix", MUTED),
             (True, False): ("generation problem", "fix the prompt or model", PRIMARY),
             (False, True): ("answered from memory", "right by luck, no source", HOT),
             (False, False): ("retrieval problem", "fix the search", PRIMARY)}
    for (f, c), (name, action, color) in cells.items():
        x, y = left + (not c) * (w + gap), top + (not f) * (h + gap)
        page.box(x, y, w, h, color=color, fill=None if color == MUTED else tint(color, 0.14),
                 width=2.5 if color == HOT else 1.5)
        page.text(x + 20, y + 30, name, BODY, HOT if color == HOT else INK)
        page.text(x + 20, y + 58, action, SMALL)
        page.text(x + 20, y + 90, f"{count[f, c]} of 1,000 questions", SMALL)
    return page


def three_answer_checks():
    """DT91: one answer checked against three things, and three answers that each fail one of the checks."""
    page = Page(height=470)
    left, w, gap = 220, 168, 26
    xs = [left + i * (w + gap) for i in range(3)]
    answer = page.box(left, 144, 3 * w + 2 * gap, 44, "the answer", PRIMARY, tint(PRIMARY, 0.14))
    checks = (("retrieved\npassages", "faithful?"), ("the truth", "correct?"), ("the question", "relevant?"))
    for x, (against, check) in zip(xs, checks):
        thing = page.box(x, 24, w, 54, against)
        page.arrow([(x + 40, answer.y), (x + 40, thing.y2)], INK, both=True)
        page.text(x + 56, (thing.y2 + answer.y) / 2, check, SMALL)
    page.text(MARGIN, thing.cy, "compared with", SMALL, MUTED)

    for row, words in enumerate(("answered\nfrom memory", "source is\nout of date", "answers another\nquestion")):
        y = 250 + 76 * row
        page.line([(MARGIN, y - 38), (776, y - 38)], width=1)
        page.text(MARGIN, y, words, SMALL)
        for column, x in enumerate(xs):
            if row == column:
                page.box(x + 18, y - 22, 88, 44, color=HOT, fill=tint(HOT, 0.14), width=2)
                page.cross(x + 40, y)
                page.text(x + 58, y, "no", SMALL, HOT)
            else:
                page.tick(x + 40, y)
                page.text(x + 58, y, "yes", SMALL, MUTED)
    return page


def any_against_all():
    """DT92: the chance that any of k attempts succeeds, and that all of them do, on the note's 60 tasks."""
    *_, wins = _simulation()
    attempts = range(1, 9)
    average = wins.mean() / 8
    # The estimators in the note's code: k of the 8 recorded trials, picked at random.
    any_of = [100 * (1 - np.mean([comb(8 - c, k) / comb(8, k) for c in wins])) for k in attempts]
    all_of = [100 * np.mean([comb(c, k) / comb(8, k) for c in wins]) for k in attempts]
    equal = [100 * average ** k for k in attempts]
    marked = (1, 2, 4, 8)
    assert [[f"{line[k - 1]:.1f}" for k in marked] for line in (any_of, all_of, equal)] == [
        ["72.3", "82.8", "87.9", "91.7"], ["72.3", "61.8", "49.0", "35.0"], ["72.3", "52.3", "27.3", "7.5"]]

    page = Page(height=440)
    plot = page.plot(76, 60, 480, 304, (0, 8.15), (0, 100), xticks=marked, yticks=(0, 25, 50, 75, 100),
                     xlabel="attempts at the same task, k", ylabel="chance (%)")
    plot.line(attempts, equal, MUTED, 2, dashed=True)
    for values, color in ((any_of, PRIMARY), (all_of, HOT)):
        plot.line(attempts, values, color)
        plot.points(marked, [values[k - 1] for k in marked], color)
    plot.points([1], [any_of[0]], INK, 5.5)
    page.text(plot.at(1, 0)[0] + 8, plot.at(1, any_of[0])[1] - 24, f"{any_of[0]:.1f}%", SMALL, INK, "right")
    for values, name, note, color in ((any_of, "any attempt succeeds", "pass@k", PRIMARY),
                                      (all_of, "all attempts succeed", "pass^k", HOT),
                                      (equal, "if all tasks were\nequally hard", None, MUTED)):
        y = plot.at(8, values[-1])[1]
        page.text(578, y - (0 if note else 24), f"{values[-1]:.1f}%" + (f"  {note}" if note else ""), BODY, color)
        page.text(578, y + (24 if note else 8), name, SMALL, MUTED if color == MUTED else INK)
    return page


def accuracy_against_cost():
    """DT93: five agents by cost and success, and the edge made by those that no other agent beats."""
    # The invented agents of block 5: name, share of tasks solved (%), dollars per task.
    agents = (("small model", 52, 0.04), ("small model,\nup to 3 tries", 71, 0.11), ("large model", 74, 0.60),
              ("large model +\nplanner + critic", 73, 2.90), ("large model,\nup to 5 tries", 83, 2.40))
    beaten = [any(s2 >= s and c2 <= c and (s2, c2) != (s, c) for _, s2, c2 in agents) for _, s, c in agents]
    assert beaten == [False, False, False, True, False]

    page = Page(height=460)
    plot = page.plot(76, 60, 690, 320, (0.02, 10), (40, 90), xlog=True,
                     xticks={0.03: "$0.03", 0.1: "$0.10", 0.3: "$0.30", 1: "$1", 3: "$3", 10: "$10"},
                     yticks=(40, 50, 60, 70, 80, 90), xlabel="cost per task (log scale)", ylabel="tasks solved (%)")
    # The edge: the best success rate that each amount of money can buy.
    edge = sorted((c, s) for (_, s, c), lost in zip(agents, beaten) if not lost)
    xs, ys = [edge[0][0]], [plot.ylim[0]]
    for cost, success in edge:
        xs += [cost, cost]
        ys += [ys[-1], success]
    xs, ys = xs[1:] + [plot.xlim[1]], ys[1:] + [ys[-1]]
    plot.area(xs, [plot.ylim[0]] * len(xs), ys, MUTED, 0.1)
    plot.line(xs, ys, HOT)
    page.text(*plot.at(1.5, 52), "not worth considering", BODY, INK, "center")
    places = ((-6, -22, "left"), (-14, -14, "right"), (-14, -12, "right"), (-6, 38, "left"), (-14, -14, "right"))
    for (name, success, cost), lost, (dx, dy, align) in zip(agents, beaten, places):
        x, y = plot.at(cost, success)
        page.dot(x, y, MUTED if lost else PRIMARY, 6.5, hollow=lost)
        page.text(x + dx, y + dy, name, SMALL, MUTED if lost else INK, align)
    return page
