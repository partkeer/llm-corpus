"""Diagrams for theory/05-capabilities/in-context-learning-and-prompting.md."""

import numpy as np

from common.diagram import *


def where_learning_lives():
    """DT57: one model before, during and after it sees examples, fine-tuned (top) or prompted (bottom)."""
    page = Page(height=544)
    wide, tall = 126, 124                                  # the size of the model, which is drawn six times
    columns = [168, 406, 644]                              # its left edge before, during and after
    rows = [88, 334]                                       # its top edge for fine-tuning and for prompting
    rng = np.random.default_rng(3)
    old, new = rng.uniform(0.15, 0.75, (2, 2, 6)), rng.uniform(0.15, 0.95, (2, 2, 6))

    def model(x, y, weights, color, dots=None):
        """Two layers of weights (cells) with the activations they produce above them (dots)."""
        frame = page.box(x, y, wide, tall)
        for layer, top in enumerate((frame.y + 86, frame.y + 32)):
            page.grid(x + 12, top, [[shade(v, color=color) for v in row] for row in weights[layer]], 17, 12)
            for i in range(6):
                page.dot(x + 20.5 + 17 * i, top - 13, dots or tint(MUTED, 0.45), 5, hollow=not dots)
        return frame

    # Time runs along the top.
    for x, name in zip(columns, ("before", "with the examples", "afterwards")):
        page.text(x + wide / 2, 24, name, BODY, INK, "center")
    for a, b, half in ((0, 1, 28), (1, 2, 82)):
        ends = (columns[a] + wide / 2 + half + 8, columns[b] + wide / 2 - (82 if b == 1 else 48) - 8)
        page.arrow([(ends[0], 24), (ends[1], 24)])

    for y, name, how in zip(rows, ("fine-tuning", "in-context\nlearning"), ("many steps", "one pass")):
        page.text(MARGIN, y + tall / 2 - 12, name, BODY)
        page.text(MARGIN, y + tall / 2 + (12 if "\n" not in name else 22), how, SMALL, MUTED)

    # Fine-tuning: the error is used to adjust the weights, again and again.
    top, bottom = rows
    model(columns[0], top, old, PRIMARY)
    during = model(columns[1], top, (old + new) / 2, PRIMARY, MUTED)
    after = model(columns[2], top, new, HOT)
    page.arrow([during.top, (during.cx, top - 22), (during.x2 + 24, top - 22), (during.x2 + 24, top + 44),
                (during.x2, top + 44)])
    page.text(during.x2 + 32, top + 12, "adjust,\nrepeat", SMALL, MUTED)
    page.text(after.cx, after.y2 + 21, "weights changed", SMALL, HOT, "center")

    # In-context learning: the same weights throughout, and activations that last for one request.
    before = model(columns[0], bottom, old, PRIMARY)
    during_prompt = model(columns[1], bottom, old, PRIMARY, HOT)
    after = model(columns[2], bottom, old, PRIMARY)
    page.arrow([during_prompt.top, (during_prompt.cx, bottom - 26)])
    page.text(during_prompt.cx, bottom - 38, "answer", SMALL, INK, "center")
    page.text(during_prompt.x2 + 10, bottom + 19, "activations", SMALL, HOT)
    page.text(after.cx, after.y2 + 21, "same weights", SMALL, PRIMARY, "center")
    page.text(after.cx, after.y2 + 41, "activations gone", SMALL, MUTED, "center")

    for frame, words, high in ((during, "examples", 28), (during_prompt, "examples,\na question", 46)):
        given = page.box(frame.x + 10, frame.y2 + 26, wide - 20, high, words, size=SMALL)
        page.arrow([given.top, frame.bottom])
    page.text(before.cx, before.y2 + 21, "weights", SMALL, PRIMARY, "center")
    page.text(before.cx, top + tall + 21, "weights", SMALL, PRIMARY, "center")
    return page


def _simulated_errors():
    """The mean squared errors of the note's "In code", from the same random numbers.

    Only the query's row of the attention layer is worked out, which gives the same answer much sooner.
    """
    rng, d = np.random.default_rng(0), 8

    def error(shots):
        """The squared error on one fresh task with a hidden rule."""
        rule, inputs, query = rng.normal(size=d), rng.normal(size=(shots, d)), rng.normal(size=d)
        guess = (inputs @ query) @ (inputs @ rule) / max(shots, 1)      # each label, weighted by similarity
        return (guess - rule @ query) ** 2

    error(32)                                              # the note first tries a single prompt of 32 examples
    return {shots: np.mean([error(shots) for _ in range(2000)]) for shots in (0, 4, 16, 64, 256, 1024)}


def error_against_examples():
    """DT58: the error of a layer whose weights are fixed, as its prompt grows."""
    errors = _simulated_errors()
    printed = ["8.075", "17.330", "4.327", "1.039", "0.265", "0.070"]
    assert [f"{v:.3f}" for v in errors.values()] == printed
    none, *errors = errors.values()
    shots = [4, 16, 64, 256, 1024]

    page = Page(height=410)
    plot = page.plot(76, 50, 690, 290, (2.6, 1600), (0.03, 40), xticks=shots, yticks={0.1: "0.1", 1: "1", 10: "10"},
                     xlabel="examples in the prompt (log scale)", ylabel="mean squared error (log scale)",
                     xlog=True, ylog=True)
    plot.hline(none)
    page.text(plot.box.x2, plot.at(4, none)[1] - 16, f"no examples: {printed[0]}", SMALL, MUTED, "right")

    # The line through the results, and the one result that is worse than having no examples.
    plot.line(shots, errors)
    plot.points(shots[1:], errors[1:])
    plot.points(shots[:1], errors[:1], HOT, 6)
    for x, y, value in list(zip(shots, errors, printed[1:]))[1:]:
        page.text(plot.at(x, y)[0] + 10, plot.at(x, y)[1] - 14, value, SMALL)
    x, y = plot.at(shots[0], errors[0])
    page.text(x + 16, y - 8, f"{printed[1]}: worse than no examples", SMALL, HOT)
    page.text(*plot.at(7, 0.75), "the same weights\nat every point", SMALL, PRIMARY)
    return page
