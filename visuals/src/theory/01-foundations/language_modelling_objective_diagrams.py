"""Diagrams for theory/01-foundations/language-modelling-objective.md."""

import numpy as np

from common.diagram import *


def surprise_curve():
    """DT3: the loss at one position against the probability the model gave to the correct token."""
    table = {1.0: "0", 0.5: "0.69", 0.1: "2.30", 0.01: "4.61"}         # the note's table
    assert all(f"{abs(-np.log(p)):.2f}" == f"{float(loss):.2f}" for p, loss in table.items())
    guess = 1 / 50_000                                                 # a uniform guess over the vocabulary
    untrained = -np.log(guess)
    assert f"{untrained:.2f}" == "10.82"

    page = Page(height=386)
    plot = page.plot(64, 52, 700, 272, (0, 1), (0, 12), xticks=[0, 0.1, 0.25, 0.5, 0.75, 1], yticks=[0, 3, 6, 9, 12],
                     xlabel="probability given to the correct token, p", ylabel="loss, −ln p (nats)")
    plot.hline(untrained)
    gentle, steep = np.geomspace(0.1, 1, 80), np.geomspace(np.exp(-12), 0.1, 160)
    plot.line(gentle, -np.log(gentle))
    plot.line(steep, -np.log(steep), HOT, 3)

    for p, loss in table.items():
        color = PRIMARY if p > 0.1 else HOT
        plot.points([p], [-np.log(p)], color)
        x, y = plot.at(p, -np.log(p))
        page.text(*((x, y - 20, loss, BODY, color, "center") if p > 0.1 else (x + 14, y - 8, loss, BODY, color)))
        if p == 0.01:
            page.text(x + 14 + text_width(loss + " ", BODY), y - 8, "at p = 0.01", SMALL, MUTED)
    plot.points([guess], [untrained], HOT)
    page.text(plot.box.x + 20, plot.at(0, untrained)[1] + 20, f"{untrained:.1f}", BODY, HOT)
    page.text(plot.box.x + 20 + text_width("10.8 ", BODY), plot.at(0, untrained)[1] + 20,
              "untrained: an even guess over 50,000 tokens", SMALL, MUTED)
    page.text(plot.box.x + 20, plot.at(0, 7)[1], "steep", BODY, HOT)
    page.text(plot.at(0.3, 0)[0], plot.at(0, 2.1)[1], "gentle", BODY, PRIMARY)
    return page


def teacher_forcing():
    """DT4: the token that goes in after a mistake, in training and in generation.

    The sentence is the note's. The mistake and the words after it are made up.
    """
    text = ["The", "cat", "sat", "on", "the", "mat"]
    drifted = ["The", "cat", "sat", "in", "a", "box"]
    wrong = 2                                              # the position whose prediction is the mistake
    LEFT, W, H = 164, 88, 34                               # where the first position starts, and the size of a token
    gap = (WIDTH - MARGIN - LEFT - 5 * W) / 4

    page = Page(height=408)

    def lane(top, name, reads, predicts, source, after, note, own_words):
        """Five positions: the token that goes in below, the model's prediction above."""
        page.text(MARGIN, top, name, BODY)
        inputs, outputs = [], []
        for i in range(5):
            x = LEFT + i * (W + gap)
            off = predicts[i] != text[i + 1]
            color = BAD if off else PRIMARY
            outputs.append(page.box(x, top + 28, W, H, predicts[i], color, tint(color, 0.14)))
            color = HOT if i == wrong + 1 else BAD if reads[i] != text[i] else PRIMARY
            inputs.append(page.box(x, top + 98, W, H, reads[i], color, tint(color, 0.14)))
            page.arrow([inputs[i].top, outputs[i].bottom])
            if own_words and i:                            # the last prediction becomes this input
                middle, here = x - gap / 2, HOT if i == wrong + 1 else MUTED
                page.arrow([outputs[i - 1].right, (middle, outputs[0].cy), (middle, inputs[0].cy), inputs[i].left],
                           here, 2.5 if here == HOT else 1.5)
        page.cross(outputs[wrong].x2 - 16, outputs[wrong].cy)
        page.text(MARGIN, outputs[0].cy, "predicts", SMALL, MUTED)
        page.text(MARGIN, inputs[0].cy, source, SMALL, MUTED)
        rest = span(outputs[wrong + 1], outputs[-1])
        page.bracket(rest.x, rest.x2, top + 18, *after)
        page.text(inputs[wrong + 1].cx, inputs[0].y2 + 18, note, SMALL, HOT, "center")

    lane(32, "training", text, ["cat", "sat", "in", "the", "mat"], "reads the text",
         ("back on track", "above", GOOD), "true token goes in", False)
    lane(232, "generation", drifted, drifted[1:], "reads own words",
         ("drifts away", "above", BAD), "mistake goes in", True)
    return page
