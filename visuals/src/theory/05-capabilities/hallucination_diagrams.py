"""Diagrams for theory/05-capabilities/hallucination.md."""

import numpy as np

from common.diagram import *


def known_entity_switch():
    """DT66: one small circuit in three cases; a made-up answer is the off-switch firing without facts."""
    page = Page(height=424)
    name, known, default, output = 24, 200, 436, 586             # the left edge of each column
    width = 110                                                 # of the two parts of the circuit
    for x, w, label in ((name, 140, "question about"), (known, width, "\"known\nentity\""),
                        (default, width, "refusal by\ndefault"), (output, 190, "output")):
        page.text(x + w / 2, 40, label, BODY, INK, "center")

    def part(x, y, on, height=44):
        """A part of the circuit: solid and blue when it is on, dashed and empty when it is off."""
        return page.box(x, y, width, height, "on" if on else "off", PRIMARY if on else MUTED,
                        tint(PRIMARY, 0.3) if on else None, text_color=INK if on else MUTED, dashed=not on)

    cases = [("an unknown\nname", False, False, "I don't know", GOOD),
             ("a known\nname", True, True, "right answer", GOOD),
             ("a familiar\nname", True, False, "made-up answer", BAD)]
    for row, (who, recognised, facts, answer, verdict) in enumerate(cases):
        y = 80 + row * 118
        subject = page.box(name, y, 140, 86, who)
        feature = part(known, y, recognised)
        refusal = part(default, y, not recognised)
        store = page.box(default, y + 54, width, 32, "facts" if facts else "no facts", PRIMARY if facts else MUTED,
                         tint(PRIMARY, 0.3) if facts else None, SMALL, INK if facts else MUTED, dashed=not facts)
        reply = page.box(output, y, 190, 86, None, verdict, tint(verdict, 0.14))
        page.text(reply.cx, y + 30, answer, BODY, INK, "center")
        (page.tick if verdict == GOOD else page.cross)(reply.cx, y + 60)
        page.arrow([(subject.x2, feature.cy), feature.left])
        # The off-switch: a line that ends in a bar, because it stops what it points at.
        if recognised:
            color = PRIMARY if facts else HOT
            page.line([feature.right, (refusal.x - 8, refusal.cy)], color, 3)
            page.line([(refusal.x - 8, y + 10), (refusal.x - 8, y + 34)], color, 4)
            page.text((feature.x2 + refusal.x - 8) / 2, y + 8, "switches off", SMALL, color, "center")
        # What the output is made from.
        source = store if facts else refusal
        if facts or not recognised:
            page.arrow([source.right, (reply.x, source.cy)], PRIMARY, 2.5)
    return page


def guess_or_abstain():
    """DT67: the score for each confidence threshold, with and without a penalty for wrong answers."""
    # Parts 1 and 2 of the note's code draw from one generator, so part 1 has to be repeated here.
    rng = np.random.default_rng(0)
    popularity = 1 / np.arange(1, 50_001)
    popularity /= popularity.sum()
    rng.choice(50_000, size=60_000, p=popularity)
    rng.choice(50_000, size=200_000, p=popularity)
    conf = rng.beta(0.6, 0.6, size=10_000)
    right = rng.random(10_000) < conf

    def score(threshold, penalty):
        answer = conf >= threshold
        return ((right & answer).sum() - penalty * (~right & answer).sum()) / len(conf)

    chosen = [0, 0.25, 0.5, 0.75, 0.9]
    free, costly = [[score(t, penalty) for t in chosen] for penalty in (0, 3)]
    # The numbers printed in the note.
    assert [f"{v:.3f}" for v in free] == ["0.498", "0.470", "0.402", "0.287", "0.170"]
    assert [f"{v:.3f}" for v in costly] == ["-1.009", "-0.162", "0.112", "0.206", "0.155"]

    page = Page(height=460)
    plot = page.plot(76, 64, 680, 330, (0, 1), (-1.1, 0.75), xticks={t: f"{t:.0%}" for t in (0, 0.25, 0.5, 0.75, 1)},
                     yticks=[-1, -0.5, 0, 0.5], xlabel="answer only when at least this confident",
                     ylabel="average score per question")
    plot.hline(0)
    steps = np.linspace(0, 1, 101)
    for penalty, values, color in ((0, free, PRIMARY), (3, costly, VIOLET)):
        plot.line(steps, [score(t, penalty) for t in steps], color)
        plot.points(chosen, values, color)
        best = int(np.argmax(values))
        plot.points([chosen[best]], [values[best]], HOT, 7)
    page.text(*plot.at(0.02, 0.62), f"best: always answer, {free[0]:.3f}", SMALL, HOT)
    page.text(*plot.at(0.75, -0.17), f"best: hold back\nbelow 75%, {costly[3]:.3f}", SMALL, HOT, "center")
    page.text(*plot.at(0.02, 0.36), "wrong answers cost nothing", SMALL, PRIMARY)
    page.text(*plot.at(0.17, -0.5), "wrong answers cost 3 points", SMALL, VIOLET)
    page.text(plot.at(0, 0)[0] + 12, plot.at(0, costly[0])[1], f"{costly[0]:.3f}", SMALL, VIOLET)
    return page
