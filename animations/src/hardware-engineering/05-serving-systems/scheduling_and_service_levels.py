"""Waiting time against load: flat for a long while, then a wall.

QueueingKnee: one server with random arrivals and random service times, the textbook case in
the note. The mean wait is load / (1 - load) service times. The load steps through 50%, 80%,
90% and 95%, and the wait goes 1, 4, 9, 19. A dot traces the curve while the pile of work
ahead of a new request grows beside it.

Embedded in hardware-engineering/05-serving-systems/scheduling-and-service-levels.md
Render with:  python animations/render.py queueing-knee
"""

from common.style import *

LEFT_X = -6.95
GAUGE_W, GAUGE_Y = 5.3, 2.25
PLOT_L, PLOT_R, PLOT_B, PLOT_T, WAIT_MAX = 1.35, 6.6, -2.3, 2.6, 20
SERVER_X, QUEUE_Y, SQUARE, PITCH = -1.0, 0.55, 0.36, 0.44
STEPS = [(0.5, "At 50% load, a request waits one service time", INK),
         (0.8, "At 80% load: four service times", INK),
         (0.9, "At 90% load: nine", INK),
         (0.95, "At 95% load: nineteen", BAD)]


def wait_at(load):
    return load / (1 - load)


def px(load):
    return PLOT_L + (PLOT_R - PLOT_L) * load


def py(wait):
    return PLOT_B + (PLOT_T - PLOT_B) * wait / WAIT_MAX


def curve(start, stop, colour):
    loads = np.linspace(start, stop, 60)
    return VMobject(stroke_color=colour, stroke_width=4).set_points_as_corners([[px(r), py(wait_at(r)), 0] for r in loads])


class QueueingKnee(LoopScene):
    def construct(self):
        heading = T("one server, requests arriving at random: how long does a new one wait?",
                    size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, 3.55, 0], aligned_edge=LEFT)

        # ---- Left: the load, the queue, the wait ----
        gauge_name = T("load: share of time the server is busy", size=SIZE_SMALL, color=MUTED)
        gauge_name.move_to([LEFT_X, GAUGE_Y + 0.5, 0], aligned_edge=LEFT)
        gauge = Rectangle(width=GAUGE_W, height=0.38, stroke_color=MUTED, stroke_width=1.5)
        gauge.move_to([LEFT_X + GAUGE_W / 2, GAUGE_Y, 0])
        queue_name = T("work ahead of a new request", size=SIZE_SMALL, color=MUTED)
        queue_name.move_to([LEFT_X, QUEUE_Y + 0.75, 0], aligned_edge=LEFT)
        server = cell(1.25, 1.0, color=INK, stroke_width=2).move_to([SERVER_X, QUEUE_Y - 0.03, 0])
        server_name = T("server", size=SIZE_SMALL).move_to(server)
        wait_name = T("mean wait", size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, -1.25, 0], aligned_edge=LEFT)
        rule = T("wait = load / (1 - load)", size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, -2.45, 0], aligned_edge=LEFT)

        # ---- Right: the curve ----
        axes = VGroup(Line([PLOT_L, PLOT_B, 0], [PLOT_R, PLOT_B, 0], color=MUTED, stroke_width=1.5),
                      Line([PLOT_L, PLOT_B, 0], [PLOT_L, PLOT_T, 0], color=MUTED, stroke_width=1.5))
        for wait in (0, 5, 10, 15, 20):
            axes.add(Line([PLOT_L - 0.08, py(wait), 0], [PLOT_L, py(wait), 0], color=MUTED, stroke_width=1.5))
            axes.add(T(str(wait), size=SIZE_SMALL, color=MUTED).move_to([PLOT_L - 0.18, py(wait), 0], aligned_edge=RIGHT))
        for load, text in ((0, "0"), (0.5, "50%"), (1.0, "100%")):
            axes.add(Line([px(load), PLOT_B, 0], [px(load), PLOT_B - 0.08, 0], color=MUTED, stroke_width=1.5))
            axes.add(T(text, size=SIZE_SMALL, color=MUTED).move_to([px(load), PLOT_B - 0.32, 0]))
        axes.add(T("load", size=SIZE_SMALL, color=MUTED).move_to([px(0.25), PLOT_B - 0.32, 0]))
        axes.add(T("mean wait, in service times", size=SIZE_SMALL, color=MUTED).move_to([PLOT_L - 0.55, PLOT_T + 0.4, 0], aligned_edge=LEFT))
        wall = DashedLine([px(1), PLOT_B, 0], [px(1), PLOT_T, 0], color=MUTED, stroke_width=1.5, dash_length=0.08)

        self.add(heading, gauge_name, gauge, queue_name, server, server_name, wait_name, rule, axes, wall)
        self.mark_loop_start()
        self.wait(0.4)

        def place(i):
            """Position of the i-th square in the queue; the first stands next to the server."""
            row, col = divmod(i, 10)
            return [SERVER_X - 0.95 - col * PITCH, QUEUE_Y + 0.2 - row * PITCH, 0]

        dot = Dot([px(0), py(0), 0], radius=0.12, color=HOT).set_z_index(3)
        fill = Rectangle(width=0.02, height=0.38, stroke_width=0, fill_color=PRIMARY, fill_opacity=1)
        fill.move_to([LEFT_X, GAUGE_Y, 0], aligned_edge=LEFT)
        self.add(fill)
        previous, shown, load_text, wait_text = 0.0, 0, None, None
        for load, caption, colour in STEPS:
            wait = round(wait_at(load))
            self.say(caption, colour)
            new_fill = Rectangle(width=GAUGE_W * load, height=0.38, stroke_width=0, fill_color=PRIMARY, fill_opacity=1)
            new_fill.move_to([LEFT_X, GAUGE_Y, 0], aligned_edge=LEFT)
            new_load = T(f"{round(load * 100)}%", size=SIZE_BODY, color=colour)
            new_load.move_to([LEFT_X + GAUGE_W + 0.2, GAUGE_Y, 0], aligned_edge=LEFT)
            new_wait = T(f"{wait} × service time", size=SIZE_BODY, color=colour).move_to([LEFT_X, -1.75, 0], aligned_edge=LEFT)
            squares = [Square(SQUARE, stroke_width=0, fill_color=PRIMARY if colour == INK else BAD, fill_opacity=0.9)
                       .move_to(place(i)) for i in range(shown, wait)]
            piece = curve(previous, load, PRIMARY if colour == INK else BAD)
            swaps = [FadeIn(new_load), FadeIn(new_wait)]
            if load_text is not None:
                swaps += [FadeOut(load_text), FadeOut(wait_text)]
            else:
                swaps.append(FadeIn(dot))
            self.play(Transform(fill, new_fill), MoveAlongPath(dot, piece), Create(piece),
                      LaggedStart(*[FadeIn(s, shift=0.2 * RIGHT) for s in squares], lag_ratio=0.1),
                      *swaps, run_time=1.4)
            mark = Dot([px(load), py(wait_at(load)), 0], radius=0.07, color=INK).set_z_index(2)
            number = T(str(wait), size=SIZE_LABEL, color=colour)
            number.next_to(mark, UP if load < 0.6 else LEFT, buff=0.18)
            self.play(FadeIn(mark), FadeIn(number), run_time=0.3)
            self.wait(0.5)
            previous, shown, load_text, wait_text = load, wait, new_load, new_wait

        self.say("Waiting explodes near full load: leave headroom", BAD)
        self.play(Indicate(wall, color=BAD, scale_factor=1.0), run_time=0.8)
        self.loop_back(hold=2.4)
