"""How often to save: too often wastes time saving, too rarely loses too much work.

YoungDalyInterval: the note's worked example, a job that fails about every 108 minutes and
takes 1 minute to save. Left: two hours of the job under three choices (save every 3, 15
and 60 minutes), with one failure at minute 86. Work is blue, saving is violet, and the work
done since the last completed save turns red when the failure hits. Right: the average time
lost, save time / interval + interval / (2 x time between failures), with its two parts.
The lowest point is at sqrt(2 x 1 x 108) = 14.7 minutes, where 13.6% of the time is lost.

Embedded in hardware-engineering/04-training-systems/checkpointing-and-fault-tolerance.md
Render with:  python animations/render.py young-daly-interval
"""

from common.style import *

SAVE, BETWEEN_FAILURES, TOTAL, FAIL = 1, 108, 120, 86          # minutes
INTERVALS = [3, 15, 60]
LANE_L, LANE_W, LANE_H = -6.75, 5.7, 0.4
LANE_Y = [2.1, 0.6, -0.9]
PLOT_X0, PLOT_Y0, PLOT_W, PLOT_H = 1.55, -1.7, 5.0, 4.0        # 60 minutes wide, 50% tall


def segments(interval):
    """The job's two hours as (start, end, kind) pieces; kind is work, save or lost."""
    pieces, t, failed = [], 0, False
    while t < TOTAL:
        work_end = min(t + interval, TOTAL)
        if not failed and t <= FAIL < work_end + SAVE:          # the failure lands before this save completes
            pieces.append((t, FAIL, "lost"))
            t, failed = FAIL, True
            continue
        pieces.append((t, work_end, "work"))
        if work_end < TOTAL:
            pieces.append((work_end, min(work_end + SAVE, TOTAL), "save"))
        t = work_end + SAVE
    return pieces


def lost_fraction(interval):
    return SAVE / interval + interval / (2 * BETWEEN_FAILURES)


class YoungDalyInterval(LoopScene):
    def construct(self):
        heading = T("a job that fails about every 108 minutes; saving its progress takes 1 minute",
                    size=SIZE_SMALL, color=MUTED).move_to([-6.95, 3.55, 0], aligned_edge=LEFT)
        self.add(heading)

        def lane_x(minute):
            return LANE_L + minute / TOTAL * LANE_W

        def plot(interval, percent):
            return [PLOT_X0 + interval / 60 * PLOT_W, PLOT_Y0 + percent / 50 * PLOT_H, 0]

        # ---- Static picture: empty timelines and empty axes ----
        for y, interval in zip(LANE_Y, INTERVALS):
            self.add(Rectangle(width=LANE_W + 0.04, height=LANE_H + 0.04, stroke_color=MUTED, stroke_width=1.5).move_to([LANE_L + LANE_W / 2, y, 0]),
                     T(f"save every {interval} min", size=SIZE_SMALL).move_to([LANE_L, y + 0.47, 0], aligned_edge=LEFT))
        for minute, text in ((0, "0"), (60, "1 hour"), (120, "2 hours")):
            self.add(Line([lane_x(minute), LANE_Y[2] - 0.75, 0], [lane_x(minute), LANE_Y[2] - 0.87, 0], stroke_color=MUTED, stroke_width=2),
                     T(text, size=SIZE_SMALL, color=MUTED).move_to([lane_x(minute), LANE_Y[2] - 1.1, 0]))
        self.add(Line(plot(0, 0), plot(60, 0), stroke_color=MUTED, stroke_width=2),
                 Line(plot(0, 0), plot(0, 50), stroke_color=MUTED, stroke_width=2),
                 T("time lost on average", size=SIZE_SMALL, color=MUTED).move_to([PLOT_X0 - 0.6, 2.75, 0], aligned_edge=LEFT),
                 T("minutes between saves", size=SIZE_SMALL, color=MUTED).move_to([PLOT_X0 + PLOT_W / 2, PLOT_Y0 - 0.72, 0]))
        for interval in (0, 15, 30, 45, 60):
            self.add(Line(plot(interval, 0), [plot(interval, 0)[0], PLOT_Y0 - 0.1, 0], stroke_color=MUTED, stroke_width=2),
                     T(str(interval), size=SIZE_SMALL, color=MUTED).move_to([plot(interval, 0)[0], PLOT_Y0 - 0.32, 0]))
        for percent in (25, 50):
            self.add(Line(plot(0, percent), [PLOT_X0 - 0.1, plot(0, percent)[1], 0], stroke_color=MUTED, stroke_width=2),
                     T(f"{percent}%", size=SIZE_SMALL, color=MUTED).move_to([PLOT_X0 - 0.18, plot(0, percent)[1], 0], aligned_edge=RIGHT))
        self.mark_loop_start()
        self.wait(0.4)

        # ---- Left: two hours of the job, three ways ----
        clock = ValueTracker(0)
        state = {"failed": False}
        plans = [segments(interval) for interval in INTERVALS]
        colours = {"work": PRIMARY, "save": VIOLET}

        def build():
            now, group = clock.get_value(), VGroup(Rectangle(width=0.01, height=0.01, stroke_width=0, fill_opacity=0).move_to([LANE_L, LANE_Y[0], 0]))
            for y, plan in zip(LANE_Y, plans):
                for start, end, kind in plan:
                    end = min(end, now)
                    if end - start < 0.05:
                        continue
                    colour = (BAD if state["failed"] else PRIMARY) if kind == "lost" else colours[kind]
                    group.add(Rectangle(width=lane_x(end) - lane_x(start), height=LANE_H, stroke_width=0, fill_color=colour, fill_opacity=0.95)
                              .move_to([(lane_x(start) + lane_x(end)) / 2, y, 0]))
            return group

        bars = build()
        bars.add_updater(lambda m: m.become(build()))
        self.add(bars)
        self.say("Three choices of how often to save the job's progress")
        self.play(clock.animate.set_value(FAIL), run_time=3.4, rate_func=linear)

        state["failed"] = True
        ticks = [Line([lane_x(FAIL), y + 0.33, 0], [lane_x(FAIL), y - 0.33, 0], stroke_color=BAD, stroke_width=5).set_z_index(3) for y in LANE_Y]
        failure = T("failure", size=SIZE_SMALL, color=BAD).move_to([lane_x(FAIL), LANE_Y[0] + 0.5, 0])
        self.add(*ticks, failure)
        self.say("A failure: the work since the last save is lost", BAD)
        self.wait(0.9)
        self.play(clock.animate.set_value(TOTAL), run_time=1.4, rate_func=linear)
        bars.clear_updaters()

        verdicts = []
        for y, plan, good in zip(LANE_Y, plans, (False, True, False)):
            saving = round(sum(end - start for start, end, kind in plan if kind == "save"))
            lost = round(sum(end - start for start, end, kind in plan if kind == "lost"))
            verdicts.append(T(f"{saving} min saving + {lost} min lost = {saving + lost}", size=SIZE_SMALL, color=GOOD if good else BAD)
                            .move_to([LANE_L, y - 0.47, 0], aligned_edge=LEFT))
        self.say("Too often wastes time saving. Too rarely loses more work")
        self.play(LaggedStart(*[FadeIn(v) for v in verdicts], lag_ratio=0.5), run_time=1.5)
        self.wait(0.6)

        # ---- Right: the average over many failures ----
        def curve(function, colour, width):
            xs = [2.05 + (60 - 2.05) * i / 120 for i in range(121)]
            return VMobject(stroke_color=colour, stroke_width=width).set_points_smoothly([plot(x, 100 * function(x)) for x in xs])

        save_cost = curve(lambda x: SAVE / x, VIOLET, 2.5)
        loss_cost = curve(lambda x: x / (2 * BETWEEN_FAILURES), BAD, 2.5)
        total = curve(lost_fraction, INK, 5)
        legend = [T(text, size=SIZE_SMALL, color=colour).move_to([PLOT_X0 + PLOT_W, 2.75 - 0.36 * i, 0], aligned_edge=RIGHT)
                  for i, (text, colour) in enumerate((("total", INK), ("time spent saving", VIOLET), ("work lost to failures", BAD)))]
        self.say("On average: time spent saving plus work lost to failures")
        self.play(Create(save_cost), Create(loss_cost), FadeIn(legend[1]), FadeIn(legend[2]), run_time=1.0)
        self.play(Create(total), FadeIn(legend[0]), run_time=1.0)

        best = (2 * SAVE * BETWEEN_FAILURES) ** 0.5
        dots = [Dot(plot(x, 100 * lost_fraction(x)), radius=0.1, color=colour).set_z_index(3)
                for x, colour in ((INTERVALS[0], BAD), (best, GOOD), (INTERVALS[2], BAD))]
        notes = [T(f"{round(100 * lost_fraction(INTERVALS[0]))}%", size=SIZE_SMALL, color=BAD).next_to(dots[0], RIGHT, buff=0.15),
                 T(f"{round(100 * lost_fraction(INTERVALS[2]))}%", size=SIZE_SMALL, color=BAD).next_to(dots[2], UP, buff=0.15).align_to([PLOT_X0 + PLOT_W + 0.1, 0, 0], RIGHT),
                 T(f"best: {best:.1f} min", size=SIZE_SMALL, color=GOOD).move_to([dots[1].get_x() - 0.3, dots[1].get_y() + 1.0, 0], aligned_edge=LEFT)]
        pointer = Line([dots[1].get_x(), dots[1].get_y() + 0.8, 0], [dots[1].get_x(), dots[1].get_y() + 0.16, 0], stroke_color=GOOD, stroke_width=2.5)
        self.play(*[FadeIn(d, scale=1.5) for d in dots], *[FadeIn(n) for n in notes], Create(pointer), run_time=0.7)
        self.say("Best interval = sqrt(2 × save time × time between failures)", GOOD)
        self.loop_back(hold=2.6)
