"""Quantisation: weights snapping to a grid, and what one outlier does to that grid.

Uses the five weights and the outlier (20.0) from the note's worked example. The note's code
uses 8 bits (levels -127 to 127); here it is 4 bits (levels -7 to 7) so the grid can be drawn.

Embedded in hardware-engineering/02-inference-optimisation/quantisation.md
Render with:  python animations/render.py quantisation-grid-and-outlier
"""

import numpy as np

from common.style import *

WEIGHTS = [0.42, -1.27, 0.03, 0.88, -0.51]
OUTLIER = 20.0
TOP = 7                                     # 4 bits, symmetric: whole numbers from -7 to 7
AXIS_Y, HALF_W = 1.25, 6.0                  # height of the number line and half its length on screen
COL_X0, COL_DX = -2.55, 1.35                # table columns
ROW_W, ROW_Q = -1.1, -1.9                  # table rows: the weights, and what is stored


def minus(text):
    return text.replace("-", "−")           # a proper minus sign, the same width as a digit


def stored(values, step):
    return [int(np.clip(np.round(v / step), -TOP, TOP)) for v in values]


class QuantisationGridAndOutlier(LoopScene):
    def construct(self):
        step_fine = max(abs(w) for w in WEIGHTS) / TOP           # 1.27 / 7 = 0.18
        step_wide = OUTLIER / TOP                                # 20 / 7 = 2.86
        half_range = ValueTracker(1.5)                           # the number line shows -1.5 to 1.5 at first
        step = ValueTracker(step_fine)                           # size of one step of the grid
        snap = ValueTracker(0.0)                                 # 0: true values, 1: rounded to the grid

        def x_of(value):
            return value * HALF_W / half_range.get_value()

        def rounded(w):
            s = step.get_value()
            return float(np.clip(np.round(w / s), -TOP, TOP)) * s

        def shown(w):
            return (1 - snap.get_value()) * w + snap.get_value() * rounded(w)

        # ---- The opening picture: a number line with five weights, and the weights listed below ----
        heading = T("Quantising weights to 4 bits", size=SIZE_BODY, color=PRIMARY, weight=BOLD)
        heading.move_to([-6.45, 3.35, 0], aligned_edge=LEFT)
        axis = Line([-HALF_W - 0.4, AXIS_Y, 0], [HALF_W + 0.4, AXIS_Y, 0], color=MUTED, stroke_width=2)
        dots = VGroup(*[Dot([x_of(w), AXIS_Y, 0], radius=0.15, color=PRIMARY) for w in WEIGHTS])
        tags = VGroup(*[T(minus(f"{w:.2f}"), size=SIZE_LABEL, color=PRIMARY).move_to([x_of(w), AXIS_Y + 0.6, 0])
                        for w in WEIGHTS])
        row_w = T("weight", size=SIZE_LABEL, color=MUTED).move_to([-6.45, ROW_W, 0], aligned_edge=LEFT)
        row_q = T("stored as", size=SIZE_LABEL, color=MUTED).move_to([-6.45, ROW_Q, 0], aligned_edge=LEFT)
        values = VGroup(*[T(minus(f"{w:.2f}"), color=PRIMARY).move_to([COL_X0 + i * COL_DX, ROW_W, 0])
                          for i, w in enumerate(WEIGHTS)])
        boxes = VGroup(*[cell(1.1, 0.56, color=MUTED, stroke_width=1.5).move_to([COL_X0 + i * COL_DX, ROW_Q, 0])
                         for i in range(len(WEIGHTS))])
        self.add(heading, axis, dots, tags, row_w, row_q, values, boxes)
        self.mark_loop_start()
        self.wait(0.5)

        # Everything that follows the three trackers.
        rings, errors = VGroup(), VGroup()
        for dot, w in zip(dots, WEIGHTS):
            dot.add_updater(lambda m, w=w: m.move_to([x_of(shown(w)), AXIS_Y, 0]))
            ring = Circle(radius=0.15, color=PRIMARY, stroke_width=2).move_to(dot)
            ring.add_updater(lambda m, w=w: m.move_to([x_of(w), AXIS_Y, 0]))
            rings.add(ring)
            error = Line(color=BAD, stroke_width=7)              # the rounding error, drawn along the line
            error.add_updater(lambda m, w=w: m.set_points_as_corners(
                [[x_of(w), AXIS_Y, 0], [x_of(shown(w)), AXIS_Y, 0]]))
            errors.add(error)
        ticks, tick_labels = VGroup(), VGroup()
        for k in range(-TOP, TOP + 1):
            tick = Line(DOWN * 0.34, UP * 0.34, color=INK, stroke_width=3 if k == 0 else 2)
            tick.add_updater(lambda m, k=k: m.move_to([x_of(k * step.get_value()), AXIS_Y, 0]))
            tick.update()
            ticks.add(tick)
            if k in (-TOP, 0, TOP):
                label = T(minus(f"{k:+d}" if k else "0"), size=SIZE_LABEL, color=INK)
                label.add_updater(lambda m, k=k: m.move_to([x_of(k * step.get_value()), AXIS_Y - 0.68, 0]))
                label.update()
                tick_labels.add(label)

        def readout(value, color):
            return T(f"one step = {value:.2f}", size=SIZE_BODY, color=color).move_to([6.45, 3.35, 0], aligned_edge=RIGHT)

        def stored_row(numbers, color):
            return VGroup(*[label_in(boxes[i], minus(str(q)), color=color) for i, q in enumerate(numbers)])

        # ---- 1. A grid of 15 levels across the range of the weights; each weight snaps to the nearest ----
        self.say("4 bits give only 15 evenly spaced levels")
        step_text = readout(step_fine, INK)
        self.play(LaggedStart(*[GrowFromCenter(t) for t in ticks], lag_ratio=0.06), FadeIn(tick_labels),
                  FadeIn(step_text), run_time=1.2)
        self.add(errors, rings, dots)                            # dots on top of the errors and the ticks
        self.say("Each weight snaps to the nearest level")
        q_fine = stored_row(stored(WEIGHTS, step_fine), INK)
        self.play(snap.animate.set_value(1), run_time=1.0)
        self.play(LaggedStart(*[FadeIn(q, shift=0.15 * DOWN) for q in q_fine], lag_ratio=0.15), run_time=0.8)
        self.wait(1.2)

        # ---- 2. One outlier: the same 15 levels now have to reach 20 ----
        self.say("Now add one outlier, 20.0", BAD)
        col = COL_X0 + len(WEIGHTS) * COL_DX
        out_dot = Dot(radius=0.15, color=BAD)
        out_dot.add_updater(lambda m: m.move_to([x_of(OUTLIER), AXIS_Y, 0]))
        out_tag = T("20.0", size=SIZE_LABEL, color=BAD)
        out_tag.add_updater(lambda m: m.move_to([x_of(OUTLIER), AXIS_Y + 0.6, 0]))
        out_value = T("20.0", color=BAD).move_to([col, ROW_W, 0])
        out_box = cell(1.1, 0.56, color=MUTED, stroke_width=1.5).move_to([col, ROW_Q, 0])
        self.play(snap.animate.set_value(0), FadeOut(q_fine), FadeOut(tags), run_time=0.6)
        self.add(out_dot, out_tag)
        self.play(half_range.animate.set_value(22), FadeIn(out_value), FadeIn(out_box), run_time=1.4)
        self.wait(0.4)
        self.say("The 15 levels must stretch to reach it", BAD)
        wide_text = readout(step_wide, BAD)
        self.play(step.animate.set_value(step_wide), FadeOut(step_text), FadeIn(wide_text), run_time=1.4)
        self.say("All five ordinary weights now round to 0", BAD)
        q_wide = stored_row(stored(WEIGHTS, step_wide), BAD)
        q_out = label_in(out_box, str(stored([OUTLIER], step_wide)[0]), color=INK)
        self.play(snap.animate.set_value(1), FadeIn(q_wide), FadeIn(q_out), run_time=1.0)
        self.wait(1.5)

        # ---- 3. The fix: take the outlier out of the grid ----
        self.say("Fix: keep the outlier apart, at full precision", GOOD)
        kept = label_in(out_box, "16-bit", size=SIZE_SMALL, color=GOOD)
        self.play(snap.animate.set_value(0), FadeOut(q_wide), FadeOut(q_out), FadeIn(kept),
                  out_box.animate.set_stroke(GOOD, 2.5), out_value.animate.set_color(GOOD), run_time=0.7)
        fine_text = readout(step_fine, GOOD)
        self.play(half_range.animate.set_value(1.5), step.animate.set_value(step_fine),
                  FadeOut(wide_text), FadeIn(fine_text), run_time=1.6)
        self.remove(out_dot, out_tag)                            # the outlier is now far off to the right
        q_back = stored_row(stored(WEIGHTS, step_fine), GOOD)
        self.play(snap.animate.set_value(1), FadeIn(q_back), FadeIn(tags), run_time=1.0)
        self.say("The grid is fine again, and little is lost", GOOD)

        for mob in [*dots, *rings, *errors, *ticks, *tick_labels]:
            mob.clear_updaters()
        self.loop_back(hold=2.0)
