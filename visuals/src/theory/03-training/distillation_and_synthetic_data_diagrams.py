"""Diagrams for theory/03-training/distillation-and-synthetic-data.md."""

import numpy as np

from common.diagram import *


def _softmax(scores, temperature):
    """The note's softmax: raw scores to probabilities, softened by a temperature."""
    e = np.exp(np.array(scores) / temperature)
    return e / e.sum()


def teacher_and_student():
    """DT47: the student is compared with two targets, the teacher's soft answer and the true label."""
    teacher_scores = [9.0, 5.0, 4.0, -2.0]                 # from the note: cat, dog, fox, car
    student_scores = [5.0, 3.0, 1.5, 0.0]                  # made up: a student part of the way through training
    assert _softmax(teacher_scores, 4).round(3).tolist() == [0.582, 0.214, 0.167, 0.037]

    page = Page(height=456)
    chart, tall, pitch = 322, 56, 34                       # left edge of the charts, height of 100%, bar spacing
    middle = 232                                           # the input, the student and the average are on this line

    def answer(base, title, values, color, named=False):
        """A small bar chart of four probabilities. Returns its box."""
        page.text(chart, base - tall - 14, title, SMALL, color if color == HOT else INK)
        page.line([(chart, base), (chart + 4 * pitch, base)])
        for i, (value, name) in enumerate(zip(values, ("cat", "dog", "fox", "car"))):
            page.box(chart + i * pitch + 5, base - value * tall, pitch - 10, value * tall, None, None, color, radius=0)
            if named:
                page.text(chart + (i + 0.5) * pitch, base + 14, name, SMALL, MUTED, "center")
        return Box(chart, base - tall, 4 * pitch, tall)

    soft_target = answer(100, "teacher, T = 4", _softmax(teacher_scores, 4), HOT)
    soft = answer(200, "student, T = 4", _softmax(student_scores, 4), PRIMARY, named=True)
    plain = answer(320, "student, T = 1", _softmax(student_scores, 1), PRIMARY)
    label = answer(420, "true label", [1, 0, 0, 0], HOT, named=True)

    # From the input through the two models.
    source = page.box(MARGIN, middle - 26, 80, 52, "input")
    teacher = page.box(148, soft_target.cy - 26, 120, 52, "teacher\n(frozen)")
    student = page.box(148, middle - 26, 120, 52, "student", PRIMARY, tint(PRIMARY, 0.14))
    page.arrow([source.right, student.left])
    page.arrow([source.top, (source.cx, teacher.cy), teacher.left])
    page.arrow([teacher.right, (chart - 6, teacher.cy)])
    for output in (soft, plain):
        page.arrow([student.right, (292, middle), (292, output.cy), (chart - 6, output.cy)], PRIMARY)

    # Each target is compared with one of the student's answers, and the two losses are averaged.
    average = page.box(664, middle - 28, 112, 56, "weighted\naverage")
    for upper, lower, colors, end in ((soft_target, soft, (HOT, PRIMARY), average.top),
                                      (plain, label, (PRIMARY, HOT), average.bottom)):
        compare = page.box(506, (upper.cy + lower.cy) / 2 - 20, 104, 40, "compare")
        page.arrow([(upper.x2 + 8, upper.cy), (compare.cx, upper.cy), compare.top], colors[0])
        page.arrow([(lower.x2 + 8, lower.cy), (compare.cx, lower.cy), compare.bottom], colors[1])
        page.arrow([compare.right, (average.cx, compare.cy), end])
    page.text((compare.x2 + average.cx) / 2, soft_target.cy + 32, "× T²", BODY, INK, "center")
    return page


def _generations(kept, last, size=1000, seed=0):
    """A small simulation of model collapse. Returns the original shares and one list of shares per generation.

    There are 40 kinds of text, from common to rare. Each generation is trained on `size` texts and learns
    exactly how often each kind occurs in them. All of them are sampled from the generation before, apart from
    the share `kept`, which is drawn from the original data. A kind that is missing from a sample has a share
    of zero from then on, unless the original data bring it back.

    The seed is not a lucky one. Over 500 runs, generations 5, 20 and 50 had lost 4.6, 13.4 and 21.1 kinds on
    average with nothing kept, and 2.6, 3.4 and 3.4 with a tenth kept.
    """
    rng = np.random.default_rng(seed)
    original = np.exp(-np.arange(40) / 10)
    original /= original.sum()
    shares, old = [original], round(kept * size)
    for _ in range(last):
        shares.append((rng.multinomial(size - old, shares[-1]) + rng.multinomial(old, original)) / size)
    return shares


def model_collapse():
    """DT48: which kinds of text survive when each model learns from the last one's output."""
    shown = (0, 5, 20, 50)
    page = Page(height=456)
    left, gap, top_share = 66, 22, 0.2
    wide = (WIDTH - MARGIN - left - gap * (len(shown) - 1)) / len(shown)
    page.text(WIDTH - MARGIN, 32, "share of each of 40 kinds of text", SMALL, MUTED, "right")
    rows = (("trained on model output only", 0), ("the same, with 10% original data", 0.1))
    for row, (name, kept) in enumerate(rows):
        shares = _generations(kept, shown[-1])
        y = 88 + 220 * row
        page.text(MARGIN, y - 56, name, BODY)
        for i, generation in enumerate(shown):
            x = left + i * (wide + gap)
            plot = page.plot(x, y, wide, 100, (-0.5, 39.5), (0, top_share),
                             yticks={0: "0%", 0.1: "10%", 0.2: "20%"} if i == 0 else ())
            now = shares[generation]
            assert now.max() < top_share
            plot.bars(np.flatnonzero(now), now[now > 0], PRIMARY, width=wide / 40 - 0.8)
            plot.line(range(40), shares[0], INK, 1.5, dashed=True)
            page.text(x, y - 20, f"generation {generation}" if generation else "original", SMALL, INK)
            gone = np.flatnonzero(now == 0)
            for kind in gone:                              # a yellow mark under the axis for every kind that is gone
                at = plot.at(kind, 0)
                page.box(at[0] - 1.7, at[1] + 5, 3.4, 9, None, None, HOT, radius=0)
            if generation:
                page.text(x + wide, y + 129, f"{len(gone)} missing", SMALL, HOT, "right")
            else:
                page.text(x, y + 117, "common", SMALL, MUTED)
                page.text(x + wide, y + 117, "rare", SMALL, MUTED, "right")
    return page
