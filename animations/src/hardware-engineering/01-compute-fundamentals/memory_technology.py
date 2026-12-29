"""One token needs one sweep over the weights, so memory bandwidth sets the speed limit.

MemorySweepPerToken: an 8-billion-parameter model at 16 bits, 16 GB of weights, held in three
memories from the note's table: a desktop with two channels of DDR5 (90 GB/s), an Apple M5 Max
(614 GB/s) and an NVIDIA H100 (3,350 GB/s). A bar fills as the weights are read, and each full
read makes one token. In 180 ms of real time, shown 50 times slower, the three make 1, 6 and
37 tokens. Dividing bandwidth by model size gives the note's ceilings: 6, 38 and 209 tokens
per second for one sequence.

Embedded in hardware-engineering/01-compute-fundamentals/memory-technology.md
Render with:  python animations/render.py memory-sweep-per-token
"""

from common.style import *

MODEL_GB, WINDOW_MS, SWEEP_SECONDS = 16, 180, 9.0
SYSTEMS = [("desktop, DDR5", 90), ("Apple M5 Max", 614), ("NVIDIA H100", 3350)]   # name, GB per second
LANE_Y = [1.7, 0.05, -1.6]
LEFT_X, BAR_L, BAR_W, BAR_H = -6.95, -3.75, 3.2, 0.7
TOKEN_X, TOKEN_PITCH, PER_ROW = 0.2, 0.31, 20


def sweeps(bandwidth, ms):
    return ms / 1000 * bandwidth / MODEL_GB


class MemorySweepPerToken(LoopScene):
    def construct(self):
        heading = T("an 8-billion-parameter model at 16 bits: 16 GB of weights, in three memories",
                    size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, 3.55, 0], aligned_edge=LEFT)
        static = VGroup(heading,
                        T("the 16 GB of weights", size=SIZE_SMALL, color=MUTED).move_to([BAR_L, 2.72, 0], aligned_edge=LEFT),
                        T("tokens made", size=SIZE_SMALL, color=MUTED).move_to([TOKEN_X - 0.12, 2.72, 0], aligned_edge=LEFT))
        for (name, bandwidth), y in zip(SYSTEMS, LANE_Y):
            static.add(T(name, size=SIZE_LABEL).move_to([LEFT_X, y + 0.18, 0], aligned_edge=LEFT),
                       T(f"{bandwidth:,} GB/s", size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, y - 0.2, 0], aligned_edge=LEFT),
                       Rectangle(width=BAR_W, height=BAR_H, stroke_color=MUTED, stroke_width=1.5)
                       .move_to([BAR_L + BAR_W / 2, y, 0]))
        self.add(static)
        self.mark_loop_start()
        self.wait(0.4)

        clock = ValueTracker(0.0)

        def clock_text():
            return T(f"real time: {round(clock.get_value())} ms", size=SIZE_LABEL, color=HOT).move_to([6.9, 3.0, 0], aligned_edge=RIGHT)

        timer = clock_text()
        slowed = T("(shown 50 times slower)", size=SIZE_SMALL, color=MUTED).move_to([6.9, 2.68, 0], aligned_edge=RIGHT)
        lanes = []
        for (name, bandwidth), y in zip(SYSTEMS, LANE_Y):
            total = int(sweeps(bandwidth, WINDOW_MS))
            fill = Rectangle(width=0.01, height=BAR_H - 0.06, stroke_width=0, fill_color=PRIMARY, fill_opacity=0.95)
            fill.move_to([BAR_L + 0.03, y, 0], aligned_edge=LEFT)
            tokens = VGroup(*[Square(0.24, stroke_width=0, fill_color=GOOD, fill_opacity=0)
                              .move_to([TOKEN_X + (n % PER_ROW) * TOKEN_PITCH, y + 0.17 - (n // PER_ROW) * TOKEN_PITCH, 0])
                              for n in range(total)])
            lanes.append((bandwidth, y, fill, tokens))

        def follow():
            timer.add_updater(lambda m: m.become(clock_text()))
            for bandwidth, y, fill, tokens in lanes:
                def update_fill(m, bandwidth=bandwidth, y=y):
                    done = sweeps(bandwidth, clock.get_value())
                    width = max((done - int(done)) * (BAR_W - 0.06), 0.01)
                    m.become(Rectangle(width=width, height=BAR_H - 0.06, stroke_width=0, fill_color=PRIMARY, fill_opacity=0.95)
                             .move_to([BAR_L + 0.03, y, 0], aligned_edge=LEFT))

                def update_tokens(group, bandwidth=bandwidth):
                    made = int(sweeps(bandwidth, clock.get_value()))
                    for n, square in enumerate(group):
                        square.set_fill(GOOD, opacity=1 if n < made else 0)

                fill.add_updater(update_fill)
                tokens.add_updater(update_tokens)

        def freeze():
            for mob in [timer] + [part for _, _, fill, tokens in lanes for part in (fill, tokens)]:
                mob.clear_updaters()

        self.say("To make one token, every weight is read from memory once")
        self.play(FadeIn(timer), FadeIn(slowed), *[FadeIn(fill) for _, _, fill, _ in lanes], run_time=0.3)
        self.add(*[tokens for _, _, _, tokens in lanes])
        half = WINDOW_MS / 2
        follow()
        self.play(clock.animate.set_value(half), run_time=SWEEP_SECONDS / 2, rate_func=linear)
        freeze()
        self.say("Faster memory finishes each read sooner: more tokens")
        follow()
        self.play(clock.animate.set_value(WINDOW_MS), run_time=SWEEP_SECONDS / 2, rate_func=linear)
        freeze()

        self.say("Ceiling: tokens per second = bandwidth / model size", GOOD)
        results = []
        for (name, bandwidth), y in zip(SYSTEMS, LANE_Y):
            rows = (int(sweeps(bandwidth, WINDOW_MS)) - 1) // PER_ROW
            results.append(T(f"{bandwidth:,} / {MODEL_GB} = {round(bandwidth / MODEL_GB)} tokens per second", size=SIZE_SMALL, color=GOOD)
                           .move_to([TOKEN_X - 0.12, y - 0.3 - rows * 0.2, 0], aligned_edge=LEFT))
        self.play(LaggedStart(*[FadeIn(r, shift=0.1 * UP) for r in results], lag_ratio=0.3), run_time=1.0)
        self.loop_back(hold=2.6)
