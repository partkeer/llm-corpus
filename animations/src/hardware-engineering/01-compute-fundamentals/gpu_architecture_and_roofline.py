"""The roofline of one GPU: a workload slides up the memory slope as its batch grows.

RooflineSlidingDot: the note's H100 figures. Peak arithmetic is 989 trillion operations per
second and memory bandwidth is 3.35 TB/s, so the knee sits at 989 / 3.35, about 295 operations
per byte. For a weight matrix, each weight loaded is used once per token in the batch, so
arithmetic intensity is roughly the batch size. A decode step at batch 1 uses about 0.3% of
the arithmetic. Raising the batch moves it up the slope to the knee. A 1,000-token prefill
starts on the flat roof.

Both axes are logarithmic, as roofline plots usually are.

Embedded in hardware-engineering/01-compute-fundamentals/gpu-architecture-and-roofline.md
Render with:  python animations/render.py roofline-sliding-dot
"""

import math

from common.style import *

PEAK, BANDWIDTH = 989.0, 3.35              # trillion operations per second, trillion bytes per second
KNEE = PEAK / BANDWIDTH                    # about 295 operations per byte
PROMPT = 1000                              # tokens in the prefill example

X0, Y0 = -5.7, -1.9                        # where the axes meet
UX, UY = 1.72, 1.35                        # scene units per factor of ten
X_START, X_END, Y_END = 0.5, 10_000, 1_800
PANEL_L, PANEL_R, BAR_W, BAR_H = 2.75, 6.85, 2.9, 0.3


def px(intensity):
    return X0 + (math.log10(intensity) - math.log10(X_START)) * UX


def py(ops):
    return Y0 + math.log10(ops) * UY


def on_roofline(intensity):
    """The most operations per second the chip can reach at this intensity."""
    return np.array([px(intensity), py(min(BANDWIDTH * intensity, PEAK)), 0])


def thousands(value):
    return f"{value:,}"


class RooflineSlidingDot(LoopScene):
    def construct(self):
        heading = T("the roofline of one NVIDIA H100", size=SIZE_SMALL, color=MUTED)
        heading.move_to([-6.85, 3.55, 0], aligned_edge=LEFT)

        # ---- Axes: both logarithmic ----
        x_axis = Line([X0, Y0, 0], [px(X_END) + 0.2, Y0, 0], color=MUTED, stroke_width=2)
        y_axis = Line([X0, Y0, 0], [X0, py(Y_END), 0], color=MUTED, stroke_width=2)
        ticks, tick_labels = VGroup(), VGroup()
        for v in (1, 10, 100, 1000, 10_000):
            ticks.add(Line([px(v), Y0, 0], [px(v), Y0 - 0.1, 0], color=MUTED, stroke_width=2))
            tick_labels.add(T(thousands(v), size=SIZE_SMALL, color=MUTED).move_to([px(v), Y0 - 0.33, 0]))
        for v in (1, 10, 100, 1000):
            ticks.add(Line([X0, py(v), 0], [X0 - 0.1, py(v), 0], color=MUTED, stroke_width=2))
            tick_labels.add(T(thousands(v), size=SIZE_SMALL, color=MUTED)
                            .move_to([X0 - 0.2, py(v), 0], aligned_edge=RIGHT))
        x_title = T("operations per byte moved (arithmetic intensity)", size=SIZE_SMALL, color=MUTED)
        x_title.move_to([(X0 + px(X_END)) / 2, Y0 - 0.75, 0])
        y_title = T("trillion operations per second", size=SIZE_SMALL, color=MUTED)
        y_title.move_to([-6.85, py(Y_END) + 0.3, 0], aligned_edge=LEFT)

        self.add(heading, x_axis, y_axis, ticks, tick_labels, x_title, y_title)
        self.mark_loop_start()
        self.wait(0.4)

        # ---- The two limits ----
        knee = on_roofline(KNEE)
        slope = Line(on_roofline(X_START), knee, color=BAD, stroke_width=5)
        angle = math.atan2(UY, UX)
        slope_label = T("memory bandwidth: 3.35 TB/s", size=SIZE_SMALL, color=BAD).rotate(angle)
        slope_label.move_to(slope.point_from_proportion(0.42) + 0.3 * np.array([math.sin(angle), -math.cos(angle), 0]))
        self.say("Memory bandwidth sets a sloped limit")
        self.play(Create(slope), run_time=1.1)
        self.play(FadeIn(slope_label), run_time=0.4)

        roof = Line(knee, [px(X_END), py(PEAK), 0], color=GOOD, stroke_width=5)
        ceiling = DashedLine([X0, py(PEAK), 0], knee, color=GOOD, stroke_width=1.5, dash_length=0.1).set_opacity(0.5)
        roof_label = T("peak arithmetic: 989 trillion ops/s", size=SIZE_SMALL, color=GOOD)
        roof_label.move_to([px(X_END), py(PEAK) + 0.3, 0], aligned_edge=RIGHT)
        self.say("Peak arithmetic sets a flat roof")
        self.play(Create(roof), FadeIn(ceiling), run_time=0.9)
        self.play(FadeIn(roof_label), run_time=0.4)

        drop = DashedLine(knee, [px(KNEE), Y0, 0], color=HOT, stroke_width=1.5, dash_length=0.1).set_opacity(0.7)
        knee_tick = T("295", size=SIZE_SMALL, color=HOT).move_to([px(KNEE), Y0 - 0.33, 0])
        bound_left = T("memory-bound", size=SIZE_LABEL, color=BAD).move_to([px(KNEE) - 1.35, Y0 + 0.75, 0])
        bound_right = T("compute-bound", size=SIZE_SMALL, color=GOOD).move_to([(px(KNEE) + px(X_END)) / 2 + 0.05, Y0 + 0.75, 0])
        self.say("They meet at 295 operations per byte")
        self.play(Create(drop), FadeIn(knee_tick), run_time=0.6)
        self.play(FadeIn(bound_left), FadeIn(bound_right), run_time=0.5)
        self.wait(0.6)

        # ---- A decode step at batch 1, with a panel that reads off the dot ----
        log_batch = ValueTracker(0.0)                      # log10 of the batch size, so the dot moves evenly

        def batch():
            return 10 ** log_batch.get_value()

        def used():
            return min(batch() / KNEE, 1.0)

        dot = Dot(on_roofline(1), radius=0.12, color=HOT).set_z_index(3)
        legend_dot = Dot(radius=0.1, color=HOT).move_to([PANEL_L + 0.1, 2.25, 0])
        legend = T("one decode step", size=SIZE_LABEL).next_to(legend_dot, RIGHT, buff=0.2)
        batch_label = T("batch size", size=SIZE_SMALL, color=MUTED).move_to([PANEL_L, 1.55, 0], aligned_edge=LEFT)
        batch_anchor = [PANEL_R, 1.55, 0]
        batch_count = counter(1, size=SIZE_BODY, color=HOT).move_to(batch_anchor, aligned_edge=RIGHT)

        def bar(y, title):
            name = T(title, size=SIZE_SMALL, color=MUTED).move_to([PANEL_L, y + 0.42, 0], aligned_edge=LEFT)
            frame = Rectangle(width=BAR_W, height=BAR_H, stroke_color=MUTED, stroke_width=1.5)
            frame.move_to([PANEL_L + BAR_W / 2, y, 0])
            return name, frame

        memory_name, memory_frame = bar(0.3, "memory bandwidth in use")
        memory_fill = Rectangle(width=BAR_W, height=BAR_H, stroke_width=0, fill_color=PRIMARY, fill_opacity=1)
        memory_fill.move_to(memory_frame)
        memory_pct = T("100%", size=SIZE_LABEL).move_to([PANEL_R, 0.3, 0], aligned_edge=RIGHT)
        arith_name, arith_frame = bar(-0.9, "arithmetic in use")

        def arith_fill_now():
            full = used() > 0.999
            width = max(BAR_W * used(), 0.03)
            return (Rectangle(width=width, height=BAR_H, stroke_width=0, fill_color=GOOD if full else PRIMARY,
                              fill_opacity=1).move_to([PANEL_L + width / 2, -0.9, 0]))

        def arith_pct_now():
            pct = 100 * used()
            text = f"{pct:.1f}%" if pct < 10 else f"{round(pct)}%"
            return (T(text, size=SIZE_LABEL, color=GOOD if pct > 99.9 else BAD)
                    .move_to([PANEL_R, -0.9, 0], aligned_edge=RIGHT))

        arith_fill, arith_pct = arith_fill_now(), arith_pct_now()
        panel = VGroup(legend_dot, legend, batch_label, batch_count, memory_name, memory_frame, memory_fill,
                       memory_pct, arith_name, arith_frame, arith_fill, arith_pct)

        self.say("Decode, batch 1: each weight is used once")
        self.play(FadeIn(dot, scale=2.5), FadeIn(panel), run_time=0.6)
        self.wait(0.5)

        gap = DashedLine(on_roofline(1) + 0.16 * UP, [px(1), py(PEAK), 0], color=BAD, stroke_width=2.5, dash_length=0.09)
        gap_label = T("idle arithmetic", size=SIZE_SMALL, color=BAD)
        gap_label.move_to([px(1) + 0.18, py(PEAK) - 0.55, 0], aligned_edge=LEFT)
        self.say("The arithmetic units wait for bytes: 99.7% idle", BAD)
        self.play(Create(gap), FadeIn(gap_label), run_time=0.6)
        self.play(Indicate(arith_pct, color=BAD, scale_factor=1.3), run_time=0.8)
        self.wait(0.3)

        # ---- Batching: the dot climbs the slope ----
        self.say("Batching reuses every weight that is loaded")
        self.play(FadeOut(gap_label), run_time=0.3)
        dot.add_updater(lambda m: m.move_to(on_roofline(batch())))
        batch_count.add_updater(lambda m: m.set_value(round(batch())).move_to(batch_anchor, aligned_edge=RIGHT))
        arith_fill.add_updater(lambda m: m.become(arith_fill_now()))
        arith_pct.add_updater(lambda m: m.become(arith_pct_now()))
        gap.add_updater(lambda m: m.become(
            DashedLine(on_roofline(batch()) + 0.16 * UP, [px(batch()), py(PEAK), 0], color=BAD, stroke_width=2.5,
                       dash_length=0.09) if used() < 0.9 else VMobject()))
        self.play(log_batch.animate.set_value(math.log10(KNEE)), run_time=4.2, rate_func=smooth)
        for mob in (dot, batch_count, arith_fill, arith_pct, gap):
            mob.clear_updaters()
        self.remove(gap)

        self.say("Batch 295: the whole chip is in use", GOOD)
        self.play(Flash(dot, color=HOT, flash_radius=0.3, line_length=0.18), Indicate(arith_pct, color=GOOD),
                  Indicate(knee_tick, color=HOT), run_time=0.8)
        self.wait(0.6)

        # ---- Prefill starts on the roof ----
        prefill = Dot(on_roofline(PROMPT), radius=0.12, color=PRIMARY).set_z_index(3)
        prefill_label = T("prefill", size=SIZE_SMALL, color=PRIMARY).next_to(prefill, DOWN, buff=0.16)
        self.say("Prefill: 1,000 prompt tokens at once, on the roof")
        self.play(FadeIn(prefill, scale=2.5), FadeIn(prefill_label), run_time=0.6)
        self.loop_back(hold=2.3)
