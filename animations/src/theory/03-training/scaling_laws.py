"""Scaling laws: for one compute budget, loss is lowest when the two loss terms are about equal.

ChinchillaBudgetSplit: the note's worked example as a slider. The fitted formula is
L = 1.8172 + 482.01 / N^0.3478 + 2085.43 / D^0.3658, with N parameters and D training tokens.
At Gopher's setting (280 billion parameters, 300 billion tokens) the model-size term is 0.050 and
the data term 0.132, a predicted loss of 2.00. At Chinchilla's (70 billion, 1.4 trillion) they are
0.081 and 0.075, a loss of 1.97, at 20 tokens per parameter. Every figure is recomputed and
checked below.

The slider moves along a straight line between the two models on logarithmic axes. Compute, about
6 x N x D, is close to constant along it but not exactly: 5.0e23 for Gopher and 5.9e23 for
Chinchilla, using the sizes in the note's table. The points between the two models are computed
from the same formula and are not in the note.

Embedded in theory/03-training/scaling-laws.md
Render with:  python animations/render.py chinchilla-budget-split
"""

import numpy as np

from common.style import *

E_LOSS, A_COEF, ALPHA, B_COEF, BETA = 1.8172, 482.01, 0.3478, 2085.43, 0.3658
GOPHER, CHINCHILLA = (280e9, 300e9), (70e9, 1.4e12)


def split(s):
    """Parameters and tokens at slider position s: 0 is Gopher, 1 is Chinchilla."""
    return (GOPHER[0] * (CHINCHILLA[0] / GOPHER[0]) ** s, GOPHER[1] * (CHINCHILLA[1] / GOPHER[1]) ** s)


def terms(s):
    n, d = split(s)
    return A_COEF / n ** ALPHA, B_COEF / d ** BETA


def loss(s):
    return E_LOSS + sum(terms(s))


assert [f"{v:.3f}" for v in terms(0)] == ["0.050", "0.132"] and f"{loss(0):.2f}" == "2.00"     # the note's table
assert [f"{v:.3f}" for v in terms(1)] == ["0.081", "0.075"] and f"{loss(1):.2f}" == "1.97"
assert round(CHINCHILLA[1] / CHINCHILLA[0]) == 20
assert all(loss(a) > loss(b) for a, b in zip(np.linspace(0, 0.95, 20), np.linspace(0.05, 1, 20)))   # loss falls all the way along

TRACK_X, TRACK_Y = (-4.6, 4.6), 2.0
BAR_X, BAR_FULL, BAR_H = -2.7, 44.0, 0.5                       # a term of 0.1 is drawn 4.4 units long
MODEL_Y, DATA_Y, SUM_Y, READ_Y = -0.35, -1.2, -2.3, 0.75


def short(value):
    return f"{value / 1e12:.1f}T" if value >= 0.9995e12 else f"{value / 1e9:.0f}B"


def knob_x(s):
    return TRACK_X[0] + (TRACK_X[1] - TRACK_X[0]) * s


class ChinchillaBudgetSplit(LoopScene):
    def construct(self):
        track = Line([TRACK_X[0], TRACK_Y, 0], [TRACK_X[1], TRACK_Y, 0], color=MUTED, stroke_width=4)
        stops = VGroup(*[Line([x, TRACK_Y - 0.14, 0], [x, TRACK_Y + 0.14, 0], color=MUTED, stroke_width=3) for x in TRACK_X])
        ends = VGroup(T("Gopher", size=SIZE_LABEL).next_to(stops[0], DOWN, buff=0.15),
                      T("Chinchilla", size=SIZE_LABEL).next_to(stops[1], DOWN, buff=0.15))
        hints = VGroup(T("bigger model", size=SIZE_SMALL, color=PRIMARY).next_to(stops[0], UP, buff=0.4),
                       T("more data", size=SIZE_SMALL, color=VIOLET).next_to(stops[1], UP, buff=0.4))
        head = T("one compute budget, split two ways", size=SIZE_SMALL, color=MUTED).move_to([0, TRACK_Y + 0.68, 0])
        knob = Dot([knob_x(0), TRACK_Y, 0], radius=0.16, color=HOT)

        def readout(s):
            n, d = split(s)
            parts = VGroup(T("parameters", size=SIZE_SMALL, color=MUTED), T(short(n), size=SIZE_BODY, color=PRIMARY),
                           T("tokens", size=SIZE_SMALL, color=MUTED), T(short(d), size=SIZE_BODY, color=VIOLET),
                           T("tokens per parameter", size=SIZE_SMALL, color=MUTED), T(f"{d / n:.0f}" if d / n >= 9.95 else f"{d / n:.1f}", size=SIZE_BODY, color=INK))
            for x, name, value in ((-6.3, parts[0], parts[1]), (-1.9, parts[2], parts[3]), (1.5, parts[4], parts[5])):
                name.move_to([x, READ_Y, 0], aligned_edge=LEFT)
                value.next_to(name, RIGHT, buff=0.22)
            return parts

        def bars(s):
            m, d = terms(s)
            model = Rectangle(width=m * BAR_FULL, height=BAR_H, stroke_width=0).set_fill(PRIMARY, 1.0).move_to([BAR_X, MODEL_Y, 0], aligned_edge=LEFT)
            data = Rectangle(width=d * BAR_FULL, height=BAR_H, stroke_width=0).set_fill(VIOLET, 1.0).move_to([BAR_X, DATA_Y, 0], aligned_edge=LEFT)
            return VGroup(model, data, T(f"{m:.3f}", size=SIZE_LABEL).next_to(model, RIGHT, buff=0.2), T(f"{d:.3f}", size=SIZE_LABEL).next_to(data, RIGHT, buff=0.2))

        def total(s, colour=INK):
            m, d = terms(s)
            line = VGroup(T("predicted loss  =  1.817", size=SIZE_LABEL, color=MUTED), T(f"+ {m:.3f}", size=SIZE_LABEL, color=PRIMARY),
                          T(f"+ {d:.3f}", size=SIZE_LABEL, color=VIOLET), T("=", size=SIZE_LABEL, color=MUTED), T(f"{loss(s):.2f}", size=SIZE_TITLE, color=colour))
            return line.arrange(RIGHT, buff=0.22).move_to([0, SUM_Y, 0])

        names = VGroup(T("model-size term", size=SIZE_SMALL, color=PRIMARY).move_to([BAR_X - 0.25, MODEL_Y, 0], aligned_edge=RIGHT),
                       T("data term", size=SIZE_SMALL, color=VIOLET).move_to([BAR_X - 0.25, DATA_Y, 0], aligned_edge=RIGHT))
        base = Line([BAR_X, MODEL_Y + 0.5, 0], [BAR_X, DATA_Y - 0.5, 0], color=MUTED, stroke_width=2)
        opening = VGroup(readout(0), bars(0), total(0))
        self.add(track, stops, ends, hints, head, knob, names, base, opening)
        self.mark_loop_start()

        s = ValueTracker(0)
        live = VGroup(readout(0), bars(0), total(0))
        live[0].add_updater(lambda m: m.become(readout(s.get_value())))
        live[1].add_updater(lambda m: m.become(bars(s.get_value())))
        live[2].add_updater(lambda m: m.become(total(s.get_value())))
        knob.add_updater(lambda m: m.move_to([knob_x(s.get_value()), TRACK_Y, 0]))
        opening.set_opacity(0)
        self.add(live)
        self.wait(0.5)

        # ---- 1. Gopher: a big model on too little data ----
        self.say("Gopher: a huge model, about 1 token per parameter")
        self.wait(1.4)
        self.say("Its data term is over twice its model-size term", BAD)
        self.play(Indicate(names[1], color=BAD, scale_factor=1.1), run_time=0.8)
        self.wait(1.0)

        # ---- 2. Trade parameters for tokens ----
        self.say("Spend the same budget on a smaller model, more data")
        self.play(s.animate.set_value(1), run_time=4.5, rate_func=smooth)
        self.wait(0.4)

        # ---- 3. Chinchilla: balanced ----
        self.say("At 20 tokens per parameter the terms balance", HOT)
        level = DashedLine([BAR_X + terms(1)[0] * BAR_FULL, MODEL_Y + 0.42, 0], [BAR_X + terms(1)[0] * BAR_FULL, DATA_Y - 0.42, 0],
                           color=HOT, stroke_width=2.5, dash_length=0.08)
        ring = SurroundingRectangle(live[0][5], color=HOT, buff=0.12, stroke_width=3)
        self.play(Create(level), Create(ring), run_time=0.6)
        self.wait(1.4)
        self.say("A model four times smaller, and a lower loss", GOOD)
        for m in live:
            m.clear_updaters()
        self.play(Indicate(live[2][4], color=GOOD, scale_factor=1.25), run_time=0.9)
        self.wait(1.8)

        # ---- Slide back so that the loop closes ----
        for m, build in zip(live, (readout, bars, total)):
            m.add_updater(lambda mob, build=build: mob.become(build(s.get_value())))
        self.play(s.animate.set_value(0), FadeOut(level), FadeOut(ring), run_time=1.0)
        for m in live:
            m.clear_updaters()
        knob.clear_updaters()
        self.loop_back(hold=0.2, run_time=0.6)
