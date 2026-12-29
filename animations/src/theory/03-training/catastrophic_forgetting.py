"""Catastrophic forgetting: training on a new task alone damages the old one; replay avoids it.

ForgettingAndReplay: the note's minimal demonstration, drawn as loss curves. A model of 20
weights learns task A (5 examples) until its loss is 0.000. It is then trained on task B (5
other examples) alone: B's loss falls to 0.000 while A's climbs to 0.214. The run is rewound and
repeated with A's examples mixed in, and both losses end at 0.000.

The curves are produced by running the note's code with a record kept after every step. The end
values are checked against the three lines the note prints. Each phase is 2,000 steps; the curves
show the first 500, by which point every loss has reached its final value to three decimal places.
Nearly all of the change happens in the first 50 steps, so the time axis is stretched at the
start (distance along it grows with the square root of the step number) and its ticks are
labelled. Task B's loss during the first phase, before B has been introduced, is left out.

Embedded in theory/03-training/catastrophic-forgetting.md
Render with:  python animations/render.py forgetting-and-replay
"""

import numpy as np

from common.style import *

SHOWN = 500                                                     # steps of each phase that are drawn


def run_note_code():
    """The note's demonstration, with the losses on both tasks recorded after every step."""
    rng = np.random.default_rng(0)
    d = 20
    XA, yA = rng.normal(size=(5, d)), rng.normal(size=5)
    XB, yB = rng.normal(size=(5, d)), rng.normal(size=5)

    def loss(w, X, y):
        return ((X @ w - y) ** 2).mean()

    def train(w, X, y, steps=2000, lr=0.01):
        trace = [(loss(w, XA, yA), loss(w, XB, yB))]
        for _ in range(steps):
            w = w - lr * 2 * X.T @ (X @ w - y) / len(y)
            trace.append((loss(w, XA, yA), loss(w, XB, yB)))
        return w, np.array(trace)

    w_a, first = train(np.zeros(d), XA, yA)
    _, alone = train(w_a, XB, yB)
    _, mixed = train(w_a, np.vstack([XA, XB]), np.concatenate([yA, yB]))
    return first, alone, mixed


FIRST, ALONE, MIXED = run_note_code()
assert f"{FIRST[-1, 0]:.3f}" == "0.000"                                         # after A
assert [f"{v:.3f}" for v in ALONE[-1]] == ["0.214", "0.000"]                    # then B only
assert [f"{v:.3f}" for v in MIXED[-1]] == ["0.000", "0.000"]                    # then B + replay
for trace in (FIRST[:, :1], ALONE, MIXED):                                      # the part drawn ends where the full run ends
    assert np.allclose(trace[SHOWN], trace[-1], atol=5e-4)

X_START, X_MID, X_END, Y_ZERO, Y_UNIT = -5.6, -0.6, 4.4, -1.85, 2.1            # loss 1 is 2.2 units tall
A_COLOUR, B_COLOUR = PRIMARY, VIOLET


def step_x(step, x_from, x_to):
    """Where a training step sits on the stretched time axis of one phase."""
    return x_from + (x_to - x_from) * np.sqrt(step / SHOWN)


def curve(values, x_from, x_to, colour, width=4.5):
    xs = [step_x(k, x_from, x_to) for k in range(SHOWN + 1)]
    points = [np.array([x, Y_ZERO + v * Y_UNIT, 0]) for x, v in zip(xs, values[:SHOWN + 1])]
    return VMobject(stroke_color=colour, stroke_width=width).set_points_as_corners(points)


class ForgettingAndReplay(LoopScene):
    def construct(self):
        y_axis = Line([X_START, Y_ZERO, 0], [X_START, Y_ZERO + 2.05 * Y_UNIT, 0], color=MUTED, stroke_width=2)
        x_axis = Line([X_START, Y_ZERO, 0], [X_END, Y_ZERO, 0], color=MUTED, stroke_width=2)
        ticks = VGroup()
        for v in (0, 1, 2):
            y = Y_ZERO + v * Y_UNIT
            ticks.add(Line([X_START - 0.1, y, 0], [X_START, y, 0], color=MUTED, stroke_width=2),
                      T(f"{v}", size=SIZE_SMALL, color=MUTED).move_to([X_START - 0.32, y, 0]))
        y_name = T("loss", size=SIZE_SMALL, color=MUTED).move_to([X_START - 0.75, Y_ZERO + 1.5 * Y_UNIT, 0])
        divider = DashedLine([X_MID, Y_ZERO, 0], [X_MID, Y_ZERO + 2.05 * Y_UNIT, 0], color=MUTED, stroke_width=1.5, dash_length=0.08)
        top = Y_ZERO + 2.05 * Y_UNIT + 0.3
        phase_1 = T("1. train on task A", size=SIZE_SMALL).move_to([(X_START + X_MID) / 2, top, 0])
        phase_2 = T("2. train on task B only", size=SIZE_SMALL).move_to([(X_MID + X_END) / 2, top, 0])
        steps = T("training steps in each phase", size=SIZE_SMALL, color=MUTED).move_to([(X_START + X_END) / 2, Y_ZERO - 0.72, 0])
        for x_from, x_to in ((X_START, X_MID), (X_MID, X_END)):
            for k in (10, 50, 200, 500):
                x = step_x(k, x_from, x_to)
                mark = T(f"{k}", size=SIZE_SMALL, color=MUTED).move_to([x, Y_ZERO - 0.3, 0])
                if k == 500:
                    mark.align_to([x, 0, 0], RIGHT)
                ticks.add(Line([x, Y_ZERO, 0], [x, Y_ZERO - 0.1, 0], color=MUTED, stroke_width=2), mark)
        key = VGroup(T("task A", size=SIZE_LABEL, color=A_COLOUR), T("task B", size=SIZE_LABEL, color=B_COLOUR)).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        key.move_to([X_END + 0.5, top - 0.5, 0], aligned_edge=LEFT)
        phase_2.set_opacity(0.35)
        self.add(y_axis, x_axis, ticks, y_name, divider, phase_1, phase_2, steps, key)
        self.mark_loop_start()
        self.wait(0.5)

        def end_value(value, colour, dy=0.0, x=X_END):
            return T(f"{value:.3f}", size=SIZE_LABEL, color=colour).move_to([x + 0.25, Y_ZERO + value * Y_UNIT + dy, 0], aligned_edge=LEFT)

        # ---- 1. Learn task A ----
        self.say("A model with 20 weights learns task A")
        a_first = curve(FIRST[:, 0], X_START, X_MID, A_COLOUR)
        self.play(Create(a_first, rate_func=linear), run_time=1.8)
        a_done = T("A: 0.000", size=SIZE_SMALL, color=A_COLOUR).next_to([X_MID, Y_ZERO, 0], UL, buff=0.14)
        self.play(FadeIn(a_done), run_time=0.3)
        self.wait(0.5)

        # ---- 2. Then task B alone ----
        self.say("Then it trains on task B alone")
        a_alone = curve(ALONE[:, 0], X_MID, X_END, A_COLOUR)
        b_alone = curve(ALONE[:, 1], X_MID, X_END, B_COLOUR)
        self.play(phase_2.animate.set_opacity(1.0), run_time=0.3)
        self.play(Create(a_alone, rate_func=linear), Create(b_alone, rate_func=linear), run_time=2.2)
        a_bad, b_end = end_value(ALONE[-1, 0], BAD, 0.08), end_value(ALONE[-1, 1], B_COLOUR, -0.02)
        self.play(FadeIn(a_bad), FadeIn(b_end), run_time=0.4)
        self.say("B is learnt, but task A is damaged: 0.214", BAD)
        self.play(Indicate(a_bad, color=BAD, scale_factor=1.25), a_alone.animate.set_stroke(BAD), run_time=0.9)
        self.wait(1.2)

        # ---- 3. Rewind and mix A's examples in ----
        self.say("Rewind. This time, mix A's examples in")
        phase_2b = T("2. train on B and A mixed", size=SIZE_SMALL, color=GOOD).move_to(phase_2)
        assert phase_2b.get_left()[0] > X_MID + 0.1 and phase_2b.get_right()[0] < X_END + 0.4
        self.play(a_alone.animate.set_stroke(opacity=0.3), b_alone.animate.set_stroke(opacity=0.25), FadeOut(a_bad), FadeOut(b_end),
                  phase_2.animate.set_opacity(0), FadeIn(phase_2b), run_time=0.8)
        a_mixed = curve(MIXED[:, 0], X_MID, X_END, A_COLOUR)
        b_mixed = curve(MIXED[:, 1], X_MID, X_END, B_COLOUR)
        self.play(Create(a_mixed, rate_func=linear), Create(b_mixed, rate_func=linear), run_time=2.2)
        both = VGroup(T("A: 0.000", size=SIZE_LABEL, color=A_COLOUR), T("B: 0.000", size=SIZE_LABEL, color=B_COLOUR)).arrange(DOWN, buff=0.14, aligned_edge=LEFT)
        both.move_to([X_END + 0.25, Y_ZERO + 0.45, 0], aligned_edge=LEFT)
        assert both.get_right()[0] < 7.0
        self.play(FadeIn(both), run_time=0.4)
        self.say("Both fit: there was room for both all along", GOOD)
        self.loop_back(hold=2.6)
