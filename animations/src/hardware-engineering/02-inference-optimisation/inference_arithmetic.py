"""The crossover batch size: where reading the weights stops being the bottleneck.

DecodeCrossoverBatch: one decode step of an 8-billion-parameter model at 16 bits on an H100,
counting the weights alone, as the note's formula does. Reading the 16 GB of weights takes a
fixed 4.8 ms. The arithmetic takes 0.016 ms per sequence. The step lasts as long as the taller
of the two bars. Up to a batch of about 295 the step time does not move, so every extra
sequence is nearly free and the total tokens per second climb. Past 295 arithmetic sets the
step time: the total stays flat and each user slows down.

Embedded in hardware-engineering/02-inference-optimisation/inference-arithmetic.md
Render with:  python animations/render.py decode-crossover-batch
"""

from common.style import *

PARAMETERS = 8e9
ARITHMETIC_RATE, BANDWIDTH = 990e12, 3.35e12          # H100 at 16 bits: operations per second, bytes per second
READ_MS = 1000 * PARAMETERS * 2 / BANDWIDTH           # 2 bytes per weight: 4.78 ms
ARITH_MS = 1000 * PARAMETERS * 2 / ARITHMETIC_RATE    # 2 operations per weight, per sequence: 0.016 ms
CROSSOVER = int(READ_MS / ARITH_MS)                   # 295: the last batch size where the read is still the longer bar

LEFT_X, BASE_Y, PER_MS = -6.95, -2.0, 0.45
AXIS_X, READ_X, ARITH_X, BAR_W = -6.2, -4.85, -2.6, 1.5
PANEL_L, PANEL_R = 0.45, 6.9


def step_ms(batch):
    return max(READ_MS, ARITH_MS * batch)


def thousands(value):
    if value < 1000:
        return str(round(value))
    return f"{round(value, -3 if value >= 10000 else -2):,.0f}"


class DecodeCrossoverBatch(LoopScene):
    def construct(self):
        heading = T("one decode step on an H100: 8-billion-parameter model, 16 bits, weights alone",
                    size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, 3.55, 0], aligned_edge=LEFT)

        def bar(x, ms, colour=PRIMARY):
            height = max(PER_MS * ms, 0.03)
            return (Rectangle(width=BAR_W, height=height, stroke_width=0, fill_color=colour, fill_opacity=0.95)
                    .move_to([x, BASE_Y + height / 2, 0]))

        axis = VGroup(Line([AXIS_X, BASE_Y, 0], [AXIS_X, BASE_Y + 10.6 * PER_MS, 0], color=MUTED, stroke_width=1.5),
                      Line([AXIS_X, BASE_Y, 0], [-1.5, BASE_Y, 0], color=MUTED, stroke_width=1.5))
        for ms in (0, 5, 10):
            y = BASE_Y + ms * PER_MS
            axis.add(Line([AXIS_X - 0.08, y, 0], [AXIS_X, y, 0], color=MUTED, stroke_width=1.5))
            axis.add(T(str(ms), size=SIZE_SMALL, color=MUTED).move_to([AXIS_X - 0.18, y, 0], aligned_edge=RIGHT))
        axis.add(T("milliseconds", size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, BASE_Y + 10.6 * PER_MS + 0.3, 0], aligned_edge=LEFT))
        read_bar = bar(READ_X, READ_MS)
        read_name = T("read weights", size=SIZE_SMALL, color=MUTED).move_to([READ_X, BASE_Y - 0.28, 0])
        read_value = T(f"{READ_MS:.1f} ms", size=SIZE_LABEL).move_to([READ_X, BASE_Y - 0.66, 0])
        arith_name = T("arithmetic", size=SIZE_SMALL, color=MUTED).move_to([ARITH_X, BASE_Y - 0.28, 0])

        rows = {"batch": 2.3, "step": 1.1, "total": -0.1, "each": -1.3}
        labels = VGroup(*[T(text, size=SIZE_LABEL, color=MUTED).move_to([PANEL_L, rows[key], 0], aligned_edge=LEFT)
                          for key, text in (("batch", "batch size"), ("step", "step time"),
                                            ("total", "total tokens per second"), ("each", "tokens per second per user"))])

        self.add(heading, axis, read_bar, read_name, read_value, arith_name, labels)
        self.mark_loop_start()
        self.wait(0.4)

        batch = ValueTracker(1.0)

        def b():
            return batch.get_value()

        def readout(key, text, colour=lambda: INK, size=SIZE_BODY):
            def build():
                return T(text(), size=size, color=colour()).move_to([PANEL_R, rows[key], 0], aligned_edge=RIGHT)
            return build(), build

        def past():
            return ARITH_MS * b() > READ_MS

        parts = [
            readout("batch", lambda: str(round(b())), lambda: HOT, SIZE_TITLE),
            readout("step", lambda: f"{step_ms(b()):.1f} ms", lambda: BAD if past() else INK),
            readout("total", lambda: thousands(1000 * b() / step_ms(b())), lambda: INK if past() else GOOD),
            readout("each", lambda: thousands(1000 / step_ms(b())), lambda: BAD if past() else INK),
            (bar(ARITH_X, ARITH_MS), lambda: bar(ARITH_X, ARITH_MS * b())),
        ]

        def arith_value_now():
            ms = ARITH_MS * b()
            text = f"{ms:.3f} ms" if ms < 0.1 else f"{ms:.1f} ms"
            return T(text, size=SIZE_LABEL).move_to([ARITH_X, BASE_Y - 0.66, 0])

        def step_line_now():
            y = BASE_Y + PER_MS * step_ms(b())
            line = DashedLine([AXIS_X, y, 0], [-1.45, y, 0], color=HOT, stroke_width=3, dash_length=0.1)
            return VGroup(line, T("step", size=SIZE_SMALL, color=HOT).move_to([-1.35, y, 0], aligned_edge=LEFT))

        parts += [(arith_value_now(), arith_value_now), (step_line_now(), step_line_now)]
        live = [mob for mob, _ in parts]
        live[-1].set_z_index(3)

        self.say("Batch 1: the step lasts as long as reading the weights")
        self.play(*[FadeIn(mob) for mob in live], run_time=0.6)
        self.wait(0.9)

        def follow():
            for mob, build in parts:
                mob.add_updater(lambda m, build=build: m.become(build()))
            live[-1].set_z_index(3)

        def freeze():
            for mob in live:
                mob.clear_updaters()

        self.say("More sequences: more arithmetic, the same read")
        follow()
        self.play(batch.animate.set_value(CROSSOVER), run_time=4.0, rate_func=smooth)
        freeze()
        self.say("Batch 295: the bars meet. Until here, extra users were free", GOOD)
        self.play(Indicate(live[0], color=HOT, scale_factor=1.2), Indicate(live[2], color=GOOD, scale_factor=1.15),
                  run_time=0.9)
        self.wait(0.7)

        self.say("Past it, arithmetic sets the step: every user slows down", BAD)
        follow()
        self.play(batch.animate.set_value(2 * CROSSOVER), run_time=3.0, rate_func=smooth)
        freeze()
        self.play(Indicate(live[3], color=BAD, scale_factor=1.2), run_time=0.8)
        self.loop_back(hold=2.3)
