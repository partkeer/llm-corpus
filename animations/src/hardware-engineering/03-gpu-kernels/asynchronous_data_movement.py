"""Loading the next tile while the current one is multiplied: one buffer against two.

AsyncLoadPipeline: the note's toy timeline with three tiles, where a load and a multiply each
take one unit. With one buffer they alternate and the kernel finishes at t = 6, with the tensor
cores busy half the time. With two buffers, two loads can be in flight at once and a load can
overlap a multiply, so the kernel finishes at t = 4 and the multiplies run back to back.

The schedule comes from the same two rules as the note's run() function: a load needs a free
buffer, and a multiply needs its tile to have arrived and the previous multiply to be done.

Embedded in hardware-engineering/03-gpu-kernels/asynchronous-data-movement.md
Render with:  python animations/render.py async-load-pipeline
"""

from common.style import *

TILES = 3
T0_X, UNIT, ROW_H, ROW_PITCH = -5.4, 2.0, 0.6, 0.72
LEFT_X, END_T = -6.95, 6


def tx(t):
    return T0_X + UNIT * t


def schedule(stages, tiles=TILES, load_time=1, compute_time=1):
    """The note's toy model. Returns, per tile: (load start, load end, multiply start, multiply end)."""
    load_done, compute_done, out = [], [], []
    for i in range(tiles):
        buffer_free = compute_done[i - stages] if i >= stages else 0
        issued = max(buffer_free, load_done[i - 1] - load_time if i else 0)
        load_done.append(issued + load_time)
        start = max(load_done[i], compute_done[i - 1] if i else 0)
        compute_done.append(start + compute_time)
        out.append((issued, load_done[i], start, compute_done[i]))
    return out


def piece(t, y, kind, text=None):
    """One unit of time in one row: a load, a tile waiting in its buffer, a multiply, or an idle gap."""
    colour = {"load": PRIMARY, "hold": PRIMARY, "multiply": GOOD, "idle": BAD}[kind]
    opacity = {"load": 0.95, "hold": 0.22, "multiply": 0.95, "idle": 0.14}[kind]
    rect = Rectangle(width=UNIT - 0.04, height=ROW_H, stroke_width=0, fill_color=colour, fill_opacity=opacity)
    rect.move_to([tx(t) + UNIT / 2, y, 0])
    label = None
    if text:
        ink = {"load": BG, "multiply": BG, "hold": PRIMARY, "idle": BAD}[kind]
        label = T(text, size=SIZE_SMALL, color=ink).move_to(rect)
    return rect, label


class AsyncLoadPipeline(LoopScene):
    def construct(self):
        heading = T("a tiled kernel's main loop: load a tile into shared memory, then multiply it",
                    size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, 3.55, 0], aligned_edge=LEFT)

        def timeline(title, top_y, buffers):
            """Row labels and empty tracks for one timeline. Returns its pieces grouped by time unit."""
            rows = [f"buffer {b}" for b in range(buffers)] + ["multiply"]
            ys = [top_y - 0.72 - ROW_PITCH * i for i in range(len(rows))]
            static = VGroup(T(title, size=SIZE_LABEL).move_to([LEFT_X, top_y, 0], aligned_edge=LEFT))
            for name, y in zip(rows, ys):
                static.add(T(name, size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, y, 0], aligned_edge=LEFT))
                static.add(Rectangle(width=UNIT * END_T, height=ROW_H, stroke_color=MUTED, stroke_width=1)
                           .set_stroke(opacity=0.3).move_to([tx(END_T / 2), y, 0]))
            plan = schedule(buffers)
            end = plan[-1][3]
            units = [[] for _ in range(end)]
            busy = set()
            for i, (l0, l1, m0, m1) in enumerate(plan):
                y = ys[i % buffers]
                for t in range(l0, l1):
                    units[t].append(piece(t, y, "load", f"load {i}"))
                for t in range(l1, m1):
                    units[t].append(piece(t, y, "hold", f"tile {i}" if t == l1 else None))
                for t in range(m0, m1):
                    units[t].append(piece(t, ys[-1], "multiply", f"multiply {i}"))
                    busy.add(t)
            idle = []
            for t in range(end):
                if t not in busy:
                    units[t].append(piece(t, ys[-1], "idle", "idle"))
                    idle.append(units[t][-1])
            return static, units, ys, end, idle

        static_a, units_a, ys_a, end_a, idle_a = timeline("one buffer", 2.9, 1)
        static_b, units_b, ys_b, end_b, idle_b = timeline("two buffers", 0.55, 2)

        axis_y = ys_b[-1] - 0.55
        axis = VGroup(Line([tx(0), axis_y, 0], [tx(END_T), axis_y, 0], color=MUTED, stroke_width=1.5))
        for t in range(END_T + 1):
            axis.add(Line([tx(t), axis_y, 0], [tx(t), axis_y - 0.1, 0], color=MUTED, stroke_width=1.5))
            axis.add(T(str(t), size=SIZE_SMALL, color=MUTED).move_to([tx(t), axis_y - 0.33, 0]))
        axis.add(T("time", size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, axis_y - 0.33, 0], aligned_edge=LEFT))

        self.add(heading, static_a, static_b, axis)
        self.mark_loop_start()
        self.wait(0.4)

        def play_timeline(units, ys, step_time):
            """Sweep a playhead across the timeline; each unit's pieces grow as it passes."""
            top, bottom = ys[0] + ROW_H / 2 + 0.08, ys[-1] - ROW_H / 2 - 0.08
            head = Line([tx(0), top, 0], [tx(0), bottom, 0], color=HOT, stroke_width=3).set_z_index(4)
            self.add(head)
            pending = []
            for pieces in units:
                self.play(*[GrowFromEdge(rect, LEFT) for rect, _ in pieces], *[FadeIn(lab) for lab in pending],
                          head.animate.shift(UNIT * RIGHT), run_time=step_time, rate_func=linear)
                pending = [lab for _, lab in pieces if lab is not None]
            self.play(*[FadeIn(lab) for lab in pending], FadeOut(head), run_time=0.3)

        def finish(end, ys, colour):
            top, bottom = ys[0] + ROW_H / 2 + 0.1, ys[-1] - ROW_H / 2 - 0.1
            return Line([tx(end), top, 0], [tx(end), bottom, 0], color=colour, stroke_width=3)

        # ---- One buffer: strictly alternating ----
        self.say("One buffer: load a tile, multiply it, repeat")
        play_timeline(units_a, ys_a, 0.55)
        busy_a = T("done at t = 6, tensor cores busy 50%", size=SIZE_SMALL, color=BAD)
        busy_a.move_to([tx(END_T), 2.9, 0], aligned_edge=RIGHT)
        self.say("The tensor cores sit idle during every load", BAD)
        self.play(*[Indicate(rect, color=BAD, scale_factor=1.06) for rect, _ in idle_a], FadeIn(busy_a), run_time=0.9)
        self.wait(0.4)

        # ---- Two buffers: loads overlap multiplies ----
        self.say("Two buffers: the next tile loads during a multiply")
        play_timeline(units_b, ys_b, 0.7)
        busy_b = T("done at t = 4, tensor cores busy 75%", size=SIZE_SMALL, color=GOOD)
        busy_b.move_to([tx(END_T), 0.55, 0], aligned_edge=RIGHT)
        saved = DoubleArrow([tx(end_b), ys_b[1], 0], [tx(end_a), ys_b[1], 0], buff=0.08, color=GOOD, stroke_width=3,
                            tip_length=0.2, max_tip_length_to_length_ratio=1)
        saved_text = T("2 units sooner", size=SIZE_LABEL, color=GOOD).move_to([tx((end_a + end_b) / 2), ys_b[0], 0])
        self.say("Multiplies run back to back: done at 4, not 6", GOOD)
        self.play(FadeIn(busy_b), Create(finish(end_a, ys_a, BAD)), Create(finish(end_b, ys_b, GOOD)), run_time=0.6)
        self.play(GrowFromCenter(saved), FadeIn(saved_text), run_time=0.6)
        self.loop_back(hold=2.5)
