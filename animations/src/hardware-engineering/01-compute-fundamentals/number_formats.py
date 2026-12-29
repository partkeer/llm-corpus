"""Where floats sit on the number line: the same count in every power of two, so gaps double.

FloatSpacing: a float with 2 fraction bits, as in FP8 E5M2 from the note's table. Every interval
from one power of two to the next holds four values, so the gap is 0.25 from 1 to 2, 0.5 from
2 to 4, 1 from 4 to 8 and 2 from 8 to 16. Integers, drawn underneath, keep a gap of 1 throughout.
Two values are then rounded to the nearest float: 2.7 becomes 2.5 and 10.8 becomes 10. The second
is four times larger and its rounding error is four times larger.

Embedded in hardware-engineering/01-compute-fundamentals/number-formats.md
Render with:  python animations/render.py float-spacing
"""

from common.style import *

FRACTION_BITS = 2
PER_INTERVAL = 2 ** FRACTION_BITS                  # values in each power-of-two interval
POWERS = [1, 2, 4, 8, 16]
X1, SCALE = -5.4, 0.79                             # where the value 1 sits, and scene units per 1
FLOAT_Y, INT_Y, LEFT_X = 1.7, -1.15, -6.95


def vx(value):
    return X1 + (value - 1) * SCALE


def nice(value):
    return f"{value:g}"


class FloatSpacing(LoopScene):
    def construct(self):
        heading = T("an 8-bit float with 2 fraction bits (FP8 E5M2), between 1 and 16", size=SIZE_SMALL, color=MUTED)
        heading.move_to([LEFT_X, 3.55, 0], aligned_edge=LEFT)

        # ---- The float line: four values in every interval ----
        line = Line([vx(1) - 0.15, FLOAT_Y, 0], [vx(16) + 0.15, FLOAT_Y, 0], color=MUTED, stroke_width=2)
        intervals = list(zip(POWERS[:-1], POWERS[1:]))
        ticks = []                                  # one group of four ticks per interval
        for lo, hi in intervals:
            gap = (hi - lo) / PER_INTERVAL
            ticks.append(VGroup(*[Line([vx(lo + k * gap), FLOAT_Y - 0.3, 0], [vx(lo + k * gap), FLOAT_Y + 0.3, 0],
                                       color=PRIMARY, stroke_width=4.5) for k in range(PER_INTERVAL)]))
        last_tick = Line([vx(16), FLOAT_Y - 0.3, 0], [vx(16), FLOAT_Y + 0.3, 0], color=PRIMARY, stroke_width=4.5)
        numbers = VGroup(*[T(str(p), size=SIZE_LABEL).move_to([vx(p), FLOAT_Y - 0.68, 0]) for p in POWERS])
        float_name = T("floats", size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, FLOAT_Y, 0], aligned_edge=LEFT)
        gap_name = T("gap", size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, FLOAT_Y - 1.3, 0], aligned_edge=LEFT)

        self.add(heading, line, *ticks, last_tick, numbers, float_name, gap_name)
        self.mark_loop_start()
        self.wait(0.4)

        # ---- Walk up the intervals: always four values, the gap doubles ----
        def band(lo, hi):
            return (Rectangle(width=(hi - lo) * SCALE, height=0.8, stroke_color=HOT, stroke_width=2)
                    .set_fill(HOT, 0.12).move_to([vx((lo + hi) / 2), FLOAT_Y, 0]))

        def gap_label(lo, hi, colour=HOT):
            return T(nice((hi - lo) / PER_INTERVAL), size=SIZE_LABEL, color=colour).move_to(
                [vx((lo + hi) / 2), FLOAT_Y - 1.3, 0])

        captions = ["From 1 to 2: four values, 0.25 apart", "From 2 to 4: four values, 0.5 apart",
                    "From 4 to 8: four values, 1 apart", "From 8 to 16: four values, 2 apart"]
        highlight, gap_labels = None, []
        for i, (lo, hi) in enumerate(intervals):
            quick = i >= 2
            self.say(captions[i], run_time=0.35 if quick else 0.5)
            new_band, label = band(lo, hi), gap_label(lo, hi)
            moves = [FadeIn(new_band)] if highlight is None else [ReplacementTransform(highlight, new_band)]
            if i:
                moves += [ticks[i - 1].animate.set_color(PRIMARY), gap_labels[-1].animate.set_color(INK)]
            self.play(*moves, ticks[i].animate.set_color(HOT), run_time=0.5)
            self.play(LaggedStart(*[Indicate(t, color=HOT, scale_factor=1.5) for t in ticks[i]], lag_ratio=0.2),
                      FadeIn(label), run_time=0.7 if quick else 0.9)
            highlight = new_band
            gap_labels.append(label)
            self.wait(0.2 if quick else 0.4)
        self.say("Each doubling doubles the gap", HOT)
        self.play(FadeOut(highlight), ticks[-1].animate.set_color(PRIMARY), gap_labels[-1].animate.set_color(INK),
                  run_time=0.4)
        self.play(LaggedStart(*[Indicate(g, color=HOT, scale_factor=1.4) for g in gap_labels], lag_ratio=0.25),
                  run_time=1.0)

        # ---- Integers for contrast: one gap everywhere ----
        int_line = Line([vx(1) - 0.15, INT_Y, 0], [vx(16) + 0.15, INT_Y, 0], color=MUTED, stroke_width=2)
        int_ticks = VGroup(*[Line([vx(v), INT_Y - 0.24, 0], [vx(v), INT_Y + 0.24, 0], color=INK, stroke_width=3)
                             for v in range(1, 17)])
        int_numbers = VGroup(*[T(str(p), size=SIZE_LABEL, color=MUTED).move_to([vx(p), INT_Y - 0.6, 0]) for p in POWERS])
        int_name = T("integers", size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, INT_Y + 0.62, 0], aligned_edge=LEFT)
        int_gap_name = T("gap", size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, INT_Y - 1.2, 0], aligned_edge=LEFT)
        int_gaps = VGroup(*[T("1", size=SIZE_LABEL).move_to([vx((lo + hi) / 2), INT_Y - 1.2, 0]) for lo, hi in intervals])
        self.say("Integers keep the same gap everywhere")
        self.play(Create(int_line), FadeIn(int_name), run_time=0.4)
        self.play(LaggedStart(*[FadeIn(t, shift=0.1 * DOWN) for t in int_ticks], lag_ratio=0.05),
                  FadeIn(int_numbers), FadeIn(int_gap_name), FadeIn(int_gaps), run_time=1.0)
        self.wait(0.5)

        # ---- Rounding: a value between two floats moves to the nearer one ----
        def round_value(value, target, wording, error):
            ghost = Circle(radius=0.11, color=HOT, stroke_width=2.5).move_to([vx(value), FLOAT_Y, 0])
            dot = Dot([vx(value), FLOAT_Y, 0], radius=0.09, color=HOT).set_z_index(3)
            text = VGroup(T(wording, size=SIZE_SMALL, color=HOT), T(error, size=SIZE_SMALL, color=BAD))
            text.arrange(DOWN, buff=0.14).move_to([vx((value + target) / 2), FLOAT_Y + 1.05, 0])
            self.play(FadeIn(ghost, shift=0.3 * DOWN), FadeIn(dot, shift=0.3 * DOWN), FadeIn(text[0]), run_time=0.5)
            self.play(dot.animate.move_to([vx(target), FLOAT_Y, 0]), run_time=0.6)
            reach = Line([vx(value), FLOAT_Y + 0.42, 0], [vx(target), FLOAT_Y + 0.42, 0], color=BAD, stroke_width=4)
            self.play(Create(reach), FadeIn(text[1]), run_time=0.4)

        self.say("A value between two floats rounds to the nearer")
        round_value(2.7, 2.5, "2.7 becomes 2.5", "off by 0.2")
        self.wait(0.4)
        self.say("Four times larger: four times the rounding error", BAD)
        round_value(10.8, 10, "10.8 becomes 10", "off by 0.8")
        self.loop_back(hold=2.5)
