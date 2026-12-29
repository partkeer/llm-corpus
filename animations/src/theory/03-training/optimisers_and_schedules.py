"""Adam gives every weight its own step size by dividing out the size of its gradient.

AdamPerWeightSteps: two weights both start at 1.0. One has a gradient of 100, the other a gradient
of 0.001, and the learning rate is 0.01. Plain gradient descent multiplies the rate by the gradient:
the first weight leaps by 1.0, far off the chart, and the second moves by 0.00001, too little to
see. Adam divides each gradient by that weight's own typical gradient size first, so both weights
step by exactly the learning rate, 0.01.

The example is the last part of the note's code ("All three in code"), which prints [0.01 0.01].
The plain-descent steps are not printed in the note; they are the rate times each gradient.

Embedded in theory/03-training/optimisers-and-schedules.md
Render with:  python animations/render.py adam-per-weight-steps
"""

import numpy as np

from common.style import *


def note_example():
    """The note's adamw_step on its two weights, with weight decay off."""
    def adamw_step(w, grad, m, v, t, lr, b1=0.9, b2=0.95, eps=1e-8, wd=0.1):
        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * grad**2
        m_hat, v_hat = m / (1 - b1**t), v / (1 - b2**t)
        w = w - lr * m_hat / (np.sqrt(v_hat) + eps)
        w = w - lr * wd * w
        return w, m, v

    w = np.array([1.0, 1.0]); m = v = np.zeros(2)
    grad = np.array([100.0, 0.001])
    w1, m, v = adamw_step(w, grad, m, v, t=1, lr=0.01, wd=0.0)
    assert list((w - w1).round(4)) == [0.01, 0.01]                      # the note's output
    plain = 0.01 * grad
    assert np.allclose(plain, [1.0, 0.00001])
    return w - w1, plain


ADAM, PLAIN = note_example()

X_ONE, PER_HUNDREDTH = 3.6, 1.45              # where the value 1.00 sits, and the width of 0.01 on the number line
LOW, HIGH = 0.95, 1.01
ROWS = {"A": 1.45, "B": -1.35}
NAME_X = -6.6


def x_of(value):
    return X_ONE + (value - 1.0) * 100 * PER_HUNDREDTH


class AdamPerWeightSteps(LoopScene):
    def construct(self):
        # ---- Opening picture: two weights at 1.00, each on its own number line ----
        rate = T("learning rate = 0.01", size=SIZE_LABEL, color=MUTED).move_to([0, 3.2, 0])
        opening, dots = VGroup(rate), {}
        for key, gradient in (("A", "100"), ("B", "0.001")):
            y = ROWS[key]
            opening.add(Line([x_of(LOW) - 0.3, y, 0], [x_of(HIGH) + 0.3, y, 0], color=MUTED, stroke_width=2))
            for k in range(int(round((HIGH - LOW) * 100)) + 1):
                value = LOW + k / 100
                opening.add(Line([x_of(value), y - 0.1, 0], [x_of(value), y + 0.1, 0], color=MUTED, stroke_width=2),
                            T(f"{value:.2f}", size=SIZE_SMALL, color=MUTED).move_to([x_of(value), y - 0.4, 0]))
            opening.add(T(f"weight {key}", size=SIZE_LABEL).move_to([NAME_X, y + 0.2, 0], aligned_edge=LEFT),
                        T(f"gradient {gradient}", size=SIZE_SMALL, color=HOT).move_to([NAME_X, y - 0.25, 0],
                                                                                    aligned_edge=LEFT))
            opening.add(Circle(radius=0.17, color=MUTED, stroke_width=2).move_to([x_of(1.0), y, 0]))
            dots[key] = Dot([x_of(1.0), y, 0], radius=0.14, color=PRIMARY)
        self.add(opening, *dots.values())
        self.mark_loop_start()
        self.wait(0.7)

        def working(key, text, colour=INK):
            return T(text, size=SIZE_LABEL, color=colour).move_to([x_of(0.98), ROWS[key] + 0.75, 0])

        # ---- 1. Plain gradient descent ----
        self.say("Plain descent: step = rate × gradient")
        sums = VGroup(working("A", "0.01 × 100 = 1.0"), working("B", "0.01 × 0.001 = 0.00001"))
        self.play(FadeIn(sums, shift=0.1 * DOWN), run_time=0.4)
        self.wait(0.9)
        leap = Arrow([x_of(1.0) - 0.2, ROWS["A"], 0], [x_of(LOW) - 0.9, ROWS["A"], 0], buff=0, color=BAD, stroke_width=5,
                     max_tip_length_to_length_ratio=0.04)
        leap_name = T("lands at 0.00, far off the chart", size=SIZE_SMALL, color=BAD).move_to(
            [x_of(0.975), ROWS["A"] + 0.3, 0])
        stuck = T("too small to see", size=SIZE_SMALL, color=BAD).move_to([x_of(1.0) - 0.3, ROWS["B"] + 0.3, 0],
                                                                         aligned_edge=RIGHT)
        self.play(GrowArrow(leap), dots["A"].animate.move_to([x_of(LOW) - 0.9, ROWS["A"], 0]).set_opacity(0),
                  sums[0].animate.set_color(BAD), run_time=0.6)
        self.play(FadeIn(leap_name), run_time=0.3)
        self.play(Indicate(dots["B"], color=BAD, scale_factor=1.25), FadeIn(stuck), sums[1].animate.set_color(BAD),
                  run_time=0.6)
        self.wait(0.6)
        self.say("One rate cannot suit both weights", color=BAD)
        self.wait(1.5)

        # ---- 2. Adam ----
        self.say("Adam divides by each gradient's usual size")
        new_sums = VGroup(working("A", "0.01 × 100 / 100 = 0.01"), working("B", "0.01 × 0.001 / 0.001 = 0.01"))
        self.play(FadeOut(leap), FadeOut(leap_name), FadeOut(stuck), FadeOut(sums),
                  dots["A"].animate.move_to([x_of(1.0), ROWS["A"], 0]).set_opacity(1), run_time=0.5)
        self.play(FadeIn(new_sums, shift=0.1 * DOWN), run_time=0.4)
        self.wait(1.2)
        steps = VGroup()
        for key, step in zip(("A", "B"), ADAM):
            y = ROWS[key]
            steps.add(Arrow([x_of(1.0), y + 0.32, 0], [x_of(1.0 - step), y + 0.32, 0], buff=0.05, color=GOOD, stroke_width=4,
                            max_tip_length_to_length_ratio=0.2))
        self.play(*[dots[key].animate.move_to([x_of(1.0 - step), ROWS[key], 0]).set_color(GOOD)
                    for key, step in zip(("A", "B"), ADAM)], *[GrowArrow(a) for a in steps],
                  new_sums.animate.set_color(GOOD), run_time=0.7)
        self.wait(0.6)
        self.say("Both step by exactly the learning rate", color=GOOD)
        self.loop_back(hold=2.6)
