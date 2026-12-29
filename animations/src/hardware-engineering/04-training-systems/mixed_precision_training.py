"""Loss scaling: lift a tiny gradient into the range that 16 bits can store.

LossScalingUnderflow: values are laid out by size on a logarithmic line, once for 32 bits and
once for 16 bits. A 16-bit float stores nothing smaller than about 0.00000006, so the note's
gradient of 0.00000002 becomes exactly 0. With loss scaling the gradient is made 1,024 times
larger first, which puts it inside the 16-bit range. Afterwards it is divided by 1,024 in
32 bits and the original value is recovered. The numbers are those of the note's NumPy check.

Embedded in hardware-engineering/04-training-systems/mixed-precision-training.md
Render with:  python animations/render.py loss-scaling-underflow
"""

import math

from common.style import *

LEFT_X, AXIS_L, AXIS_R = -6.95, -6.6, 6.6
LOW, HIGH = -10, 6                                   # powers of ten at the two ends of the line
Y32, Y16, BAND_H, AXIS_Y = 1.85, -0.45, 0.55, -1.75
SMALLEST, LARGEST = 6e-8, 65504                      # limits of a 16-bit float
GRADIENT, SCALE = 2e-8, 1024


def lx(value):
    return AXIS_L + (math.log10(value) - LOW) * (AXIS_R - AXIS_L) / (HIGH - LOW)


def power_of_ten(n):
    base = T("10", size=SIZE_LABEL, color=MUTED)
    exponent = T(str(n), size=SIZE_SMALL, color=MUTED).next_to(base, RIGHT, buff=0.03).shift(0.13 * UP)
    return VGroup(base, exponent)


def band(left, right, y, colour, opacity):
    return (Rectangle(width=right - left, height=BAND_H, stroke_width=0, fill_color=colour, fill_opacity=opacity)
            .move_to([(left + right) / 2, y, 0]))


class LossScalingUnderflow(LoopScene):
    def construct(self):
        heading = T("values laid out by size: each mark is 10,000 times the one before",
                    size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, 3.55, 0], aligned_edge=LEFT)
        low, high = lx(SMALLEST), lx(LARGEST)
        static = VGroup(
            heading,
            T("32 bits", size=SIZE_LABEL).move_to([AXIS_R, Y32 + 0.55, 0], aligned_edge=RIGHT),
            band(AXIS_L, AXIS_R, Y32, GOOD, 0.42),
            T("every value on this line fits", size=SIZE_SMALL, color=INK).move_to([2.3, Y32, 0]),
            T("16 bits", size=SIZE_LABEL).move_to([AXIS_R, Y16 + 0.55, 0], aligned_edge=RIGHT),
            band(AXIS_L, low, Y16, BAD, 0.6), band(low, high, Y16, GOOD, 0.42), band(high, AXIS_R, Y16, BAD, 0.6),
            T("too small: becomes 0", size=SIZE_SMALL, color=BAD).move_to([AXIS_L, Y16 - 0.5, 0], aligned_edge=LEFT),
            T("fits", size=SIZE_SMALL, color=INK).move_to([2.3, Y16, 0]),
            T("too big: becomes infinity", size=SIZE_SMALL, color=BAD).move_to([AXIS_R, Y16 - 0.5, 0], aligned_edge=RIGHT),
            Line([AXIS_L, AXIS_Y, 0], [AXIS_R, AXIS_Y, 0], color=MUTED, stroke_width=1.5),
        )
        for n in (-8, -4, 0, 4):
            x = lx(10.0 ** n)
            static.add(Line([x, AXIS_Y, 0], [x, AXIS_Y + 0.12, 0], color=MUTED, stroke_width=1.5))
            mark = power_of_ten(n) if n else T("1", size=SIZE_LABEL, color=MUTED)
            static.add(mark.move_to([x, AXIS_Y - 0.33, 0]))
        self.add(static)
        self.mark_loop_start()
        self.wait(0.4)

        x_small, x_big = lx(GRADIENT), lx(GRADIENT * SCALE)

        def dot(x, y, colour):
            return Dot([x, y, 0], radius=0.14, color=colour).set_z_index(3)

        # ---- The gradient, and what 16 bits does to it ----
        self.say("A tiny gradient: 0.00000002")
        gradient = dot(x_small, Y32, PRIMARY)
        name = T("0.00000002", size=SIZE_SMALL).move_to([x_small, Y32 - 0.5, 0])
        self.play(FadeIn(gradient, scale=0.4), FadeIn(name), run_time=0.5)
        self.wait(0.5)

        self.say("In 16 bits it is below the smallest value: stored as 0", BAD)
        lost = dot(x_small, Y32, PRIMARY)
        self.play(lost.animate.move_to([x_small, Y16, 0]), run_time=0.8)
        zero = T("0", size=SIZE_TITLE, color=INK).move_to([x_small, Y16, 0]).set_z_index(3)
        self.play(FadeOut(lost, scale=0.3), FadeIn(zero, scale=1.6), run_time=0.5)
        self.wait(0.7)

        # ---- Scale up, pass through 16 bits, scale down ----
        self.say("Loss scaling: make every gradient 1,024 times larger")
        arrow_y = Y32 + 0.5
        arrow = Arrow([x_small + 0.1, arrow_y, 0], [x_big - 0.1, arrow_y, 0], color=HOT, stroke_width=4, buff=0,
                      max_tip_length_to_length_ratio=0.12)
        times = T("× 1,024", size=SIZE_SMALL, color=HOT).move_to([(x_small + x_big) / 2, arrow_y + 0.3, 0])
        scaled = dot(x_small, Y32, HOT)
        self.play(GrowArrow(arrow), FadeIn(times), scaled.animate.move_to([x_big, Y32, 0]), run_time=1.0)
        self.say("Now it fits in 16 bits", GOOD)
        self.play(scaled.animate.move_to([x_big, Y16, 0]), run_time=0.8)
        kept = T("0.00002", size=SIZE_SMALL, color=GOOD).move_to([x_big, Y16 - 0.5, 0])
        self.play(scaled.animate.set_color(GOOD), FadeIn(kept), run_time=0.4)
        self.wait(0.7)

        self.say("Divide by 1,024 afterwards, in 32 bits: recovered", GOOD)
        self.play(scaled.animate.move_to([x_big, Y32, 0]), run_time=0.7)
        back = Arrow([x_big - 0.1, arrow_y, 0], [x_small + 0.1, arrow_y, 0], color=GOOD, stroke_width=4, buff=0,
                     max_tip_length_to_length_ratio=0.12)
        divide = T("÷ 1,024", size=SIZE_SMALL, color=GOOD).move_to(times)
        self.play(FadeOut(arrow), FadeOut(times), GrowArrow(back), FadeIn(divide),
                  scaled.animate.move_to([x_small, Y32, 0]), run_time=1.0)
        self.play(FadeOut(gradient), name.animate.set_color(GOOD), run_time=0.3)
        self.loop_back(hold=2.4)
