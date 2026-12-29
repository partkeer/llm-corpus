"""The pipeline bubble: every stage waits at the start or the end of a step.

PipelineBubble: four GPUs hold four stages of a model. One training step is drawn three
times, with the batch cut into 4, 8 and 16 micro-batches. Each micro-batch goes forward down
the line, then backward. A stage is idle while it waits for the first micro-batch to reach it
and after its last one has left. That idle time, as a fraction of the useful time, is
(stages - 1) / micro-batches: 75%, 37.5% and 18.75%, the note's formula.

All three steps are drawn at the same width, because cutting a batch into more micro-batches
makes each one smaller and quicker.

Embedded in hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md
Render with:  python animations/render.py pipeline-bubble
"""

from common.style import *

STAGES = 4
LEFT_X, GRID_L, GRID_R = -6.95, -5.95, 6.9
ROW_H, ROW_PITCH = 0.3, 0.33


def schedule(m):
    """All forward, then all backward. Returns {(stage, slot): (kind, micro-batch)} and the number of slots."""
    slots = 2 * (m + STAGES - 1)
    grid = {}
    for s in range(STAGES):
        for j in range(m):
            grid[(s, s + j)] = ("forward", j)
            grid[(s, m + STAGES - 1 + j + (STAGES - 1 - s))] = ("backward", j)
        for t in range(slots):
            grid.setdefault((s, t), ("idle", None))
    return grid, slots


class PipelineBubble(LoopScene):
    def construct(self):
        heading = T("pipeline parallelism: 4 GPUs in a line, one training step from left to right",
                    size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, 3.55, 0], aligned_edge=LEFT)

        def block(title_y, m):
            grid, slots = schedule(m)
            width = (GRID_R - GRID_L) / slots
            ys = [title_y - 0.47 - s * ROW_PITCH for s in range(STAGES)]
            static = VGroup(T(f"{m} micro-batches", size=SIZE_LABEL).move_to([GRID_L, title_y, 0], aligned_edge=LEFT))
            for s, y in enumerate(ys):
                static.add(T(f"GPU {s + 1}", size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, y, 0], aligned_edge=LEFT))
                static.add(Rectangle(width=GRID_R - GRID_L, height=ROW_H, stroke_color=MUTED, stroke_width=1)
                           .set_stroke(opacity=0.3).move_to([(GRID_L + GRID_R) / 2, y, 0]))
            columns, idle = [[] for _ in range(slots)], []
            for (s, t), (kind, j) in sorted(grid.items()):
                colour, opacity = {"forward": (PRIMARY, 0.95), "backward": (VIOLET, 0.95), "idle": (BAD, 0.3)}[kind]
                rect = Rectangle(width=width - 0.03, height=ROW_H - 0.03, stroke_width=0, fill_color=colour,
                                 fill_opacity=opacity).move_to([GRID_L + (t + 0.5) * width, ys[s], 0])
                if kind == "idle":
                    idle.append(rect)
                else:
                    label = T(str(j + 1), size=SIZE_SMALL, color=BG).move_to(rect) if m <= 8 else None
                    columns[t].append((rect, label))
            return static, columns, idle, ys, width

        blocks = {m: block(y, m) for m, y in ((4, 2.95), (8, 1.05), (16, -0.85))}

        def key(colour, opacity, text, anchor):
            box = Rectangle(width=0.4, height=0.26, stroke_width=0, fill_color=colour, fill_opacity=opacity)
            box.move_to(anchor, aligned_edge=LEFT)
            return VGroup(box, T(text, size=SIZE_SMALL, color=MUTED).next_to(box, RIGHT, buff=0.15))

        legend = VGroup(key(PRIMARY, 0.95, "forward", [GRID_L, -2.68, 0]))
        legend.add(key(VIOLET, 0.95, "backward", legend.get_right() + 0.5 * RIGHT))
        legend.add(key(BAD, 0.3, "waiting", legend.get_right() + 0.5 * RIGHT))

        self.add(heading, legend, *[blocks[m][0] for m in blocks])
        self.mark_loop_start()
        self.wait(0.4)

        def sweep(m, step_time):
            """A playhead crosses the step; each slot's work appears as it passes."""
            _, columns, _, ys, width = blocks[m]
            top, bottom = ys[0] + ROW_H / 2 + 0.06, ys[-1] - ROW_H / 2 - 0.06
            head = Line([GRID_L, top, 0], [GRID_L, bottom, 0], color=HOT, stroke_width=3).set_z_index(4)
            self.add(head)
            pending = []
            for pieces in columns:
                self.play(*[GrowFromEdge(rect, LEFT) for rect, _ in pieces], *[FadeIn(lab) for lab in pending],
                          head.animate.shift(width * RIGHT), run_time=step_time, rate_func=linear)
                pending = [lab for _, lab in pieces if lab is not None]
            self.play(*[FadeIn(lab) for lab in pending], FadeOut(head), run_time=0.25)

        def bubble(m, colour, title_y):
            share = 100 * (STAGES - 1) / m
            text = T(f"bubble = {STAGES - 1} / {m} = {share:g}%", size=SIZE_LABEL, color=colour)
            text.move_to([GRID_R, title_y, 0], aligned_edge=RIGHT)
            self.play(LaggedStart(*[FadeIn(r) for r in blocks[m][2]], lag_ratio=0.02), FadeIn(text), run_time=0.7)

        self.say("4 micro-batches go forward down the line, then backward")
        sweep(4, 0.22)
        self.say("Each GPU waits at the start or the end: the bubble", BAD)
        bubble(4, BAD, 2.95)
        self.wait(0.6)

        self.say("8 micro-batches: smaller pieces, so less waiting")
        sweep(8, 0.09)
        bubble(8, INK, 1.05)
        self.wait(0.4)

        self.say("16 micro-batches: the bubble shrinks again")
        sweep(16, 0.05)
        bubble(16, GOOD, -0.85)
        self.wait(0.3)
        self.say("Bubble = (stages - 1) / micro-batches", GOOD)
        self.loop_back(hold=2.5)


# ---- Part 1 of the note: tensor parallelism ----

TP_TOP_Y, TP_LANES, TP_NODE = 2.15, [0.2, -1.6], (4.0, -0.7)
TP_COLOURS = [PRIMARY, VIOLET]


class TensorParallelSplit(LoopScene):
    """Tensor parallelism: cut the first matrix by columns and the second by rows.

    A feed-forward block computes Y = act(X A) B. A is cut into a left and a right half
    (columns), B into a top and a bottom half (rows), and each GPU takes one half of each.
    Each GPU then computes its own slice of the hidden units and a partial output without
    talking to the other. A single all-reduce adds the partial outputs into the same Y.

    Embedded in hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md
    Render with:  python animations/render.py tensor-parallel-split
    """

    def construct(self):
        heading = T("one feed-forward block, Y = act(X A) B, shared between two GPUs",
                    size=SIZE_SMALL, color=MUTED).move_to([-6.95, 3.55, 0], aligned_edge=LEFT)
        self.add(heading)

        def box(width, height, x, y, text, colour=MUTED, opacity=0.0):
            shape = Rectangle(width=width, height=height, stroke_color=colour, stroke_width=2.5, fill_color=colour, fill_opacity=opacity).move_to([x, y, 0])
            return shape, label_in(shape, text, size=SIZE_SMALL)

        def link(start, end):
            return Line(start.get_right(), end.get_left(), stroke_color=MUTED, stroke_width=2, buff=0.08).set_stroke(opacity=0.7)

        # ---- Top row: the block on one GPU ----
        y = TP_TOP_Y
        top = [box(0.8, 0.8, -4.3, y, "X"), box(2.2, 1.0, -2.2, y, "A"), box(1.0, 0.6, 0.0, y, "act"),
               box(1.0, 1.4, 1.9, y, "B"), box(0.8, 0.8, 3.9, y, "Y")]
        a_whole, b_whole, y_whole = top[1][0], top[3][0], top[4][0]
        top[1][1].next_to(a_whole, UP, buff=0.1)                # the cut lines will cross the middles of A and B
        top[3][1].next_to(b_whole, UP, buff=0.1)
        self.add(T("on one GPU", size=SIZE_SMALL, color=MUTED).move_to([-6.95, y, 0], aligned_edge=LEFT),
                 *[part for pair in top for part in pair], *[link(top[i][0], top[i + 1][0]) for i in range(4)])
        self.mark_loop_start()
        self.wait(0.4)
        self.say("A feed-forward block: two big matrices, A then B")
        self.play(Indicate(a_whole, color=HOT, scale_factor=1.08), Indicate(b_whole, color=HOT, scale_factor=1.08), run_time=0.9)
        self.wait(0.3)

        # ---- Cut ----
        self.say("Cut A by columns and B by rows: one half per GPU")
        cuts = [DashedLine(a_whole.get_top(), a_whole.get_bottom() + 0.12 * DOWN, stroke_color=HOT, stroke_width=3, dash_length=0.08),
                DashedLine(b_whole.get_left() + 0.12 * LEFT, b_whole.get_right() + 0.12 * RIGHT, stroke_color=HOT, stroke_width=3, dash_length=0.08)]
        a_halves = [Rectangle(width=1.1, height=1.0, stroke_width=0, fill_color=c, fill_opacity=0.55).move_to(a_whole.get_center() + 0.55 * d)
                    for c, d in zip(TP_COLOURS, (LEFT, RIGHT))]
        b_halves = [Rectangle(width=1.0, height=0.7, stroke_width=0, fill_color=c, fill_opacity=0.55).move_to(b_whole.get_center() + 0.35 * d)
                    for c, d in zip(TP_COLOURS, (UP, DOWN))]
        for half in a_halves + b_halves:
            half.set_z_index(-1)
        self.play(*[Create(c) for c in cuts], *[FadeIn(h) for h in a_halves + b_halves], run_time=0.8)
        self.wait(0.3)

        lanes = []
        for i, (y, colour) in enumerate(zip(TP_LANES, TP_COLOURS)):
            frame = cell(9.35, 1.5, radius=0.15, stroke_width=1.5).move_to([-2.075, y, 0])
            parts = [box(0.7, 0.7, -4.7, y, "X"), box(1.1, 1.0, -3.0, y, f"A{i + 1}", colour, 0.3), box(1.0, 0.6, -1.2, y, "act"),
                     box(1.0, 0.7, 0.5, y, f"B{i + 1}", colour, 0.3), box(0.7, 0.7, 1.95, y, f"Y{i + 1}", colour, 0.0)]
            links = [link(parts[k][0], parts[k + 1][0]) for k in range(4)]
            name = T(f"GPU {i + 1}", size=SIZE_SMALL, color=colour).move_to([-6.55, y, 0], aligned_edge=LEFT)
            lanes.append({"frame": frame, "parts": parts, "links": links, "name": name, "y": y})
        node = Circle(radius=0.3, stroke_color=MUTED, stroke_width=2.5).move_to([*TP_NODE, 0])
        node_parts = [node, T("+", size=SIZE_LABEL).move_to(node),
                      T("all-reduce", size=SIZE_SMALL, color=MUTED).move_to([TP_NODE[0], TP_NODE[1] - 0.6, 0])]
        result, result_label = box(0.8, 0.8, 5.9, TP_NODE[1], "Y", MUTED, 0.0)
        joins = [Line(lane["parts"][4][0].get_right(), node.get_center(), stroke_color=MUTED, stroke_width=2, buff=0.34).set_stroke(opacity=0.7) for lane in lanes]
        joins.append(Line(node.get_right(), result.get_left(), stroke_color=MUTED, stroke_width=2, buff=0.08).set_stroke(opacity=0.7))

        shown = []
        for lane in lanes:                                      # everything in the lanes except the two halves, which fly down
            shown += [lane["frame"], lane["name"], *lane["links"]]
            shown += [part for k in (0, 2, 4) for part in lane["parts"][k]]
        self.play(*[FadeIn(m) for m in shown + node_parts + joins + [result, result_label]], run_time=0.6)
        flights = []
        for i, lane in enumerate(lanes):
            for half, k in ((a_halves[i], 1), (b_halves[i], 3)):
                flights.append(ReplacementTransform(half.copy().set_z_index(1), lane["parts"][k][0]))
        self.play(*flights, run_time=1.1)
        self.play(*[FadeIn(lane["parts"][k][1]) for lane in lanes for k in (1, 3)], run_time=0.3)
        self.wait(0.4)

        # ---- Each GPU alone ----
        self.say("Each GPU works alone on its half of the hidden units")
        runners = [Dot([-4.7, lane["y"], 0], radius=0.13, color=HOT).set_z_index(4) for lane in lanes]
        self.play(*[FadeIn(r) for r in runners], run_time=0.2)
        self.play(*[r.animate.move_to([1.95, lane["y"], 0]) for r, lane in zip(runners, lanes)], run_time=2.0, rate_func=linear)
        self.play(*[FadeOut(r) for r in runners],
                  *[lane["parts"][4][0].animate.set_fill(opacity=0.6) for lane in lanes], run_time=0.4)
        self.wait(0.4)

        # ---- One all-reduce ----
        self.say("One all-reduce adds the two partial outputs: the same Y", GOOD)
        partials = [Square(0.5, stroke_width=0, fill_color=c, fill_opacity=1).move_to(lane["parts"][4][0]).set_z_index(3)
                    for c, lane in zip(TP_COLOURS, lanes)]
        self.play(*[p.animate.move_to(node).scale(0.5) for p in partials], run_time=0.8)
        self.play(*[FadeOut(p) for p in partials], node.animate.set_stroke(GOOD, width=5), run_time=0.3)
        self.play(result.animate.set_stroke(GOOD).set_fill(GOOD, opacity=0.5), y_whole.animate.set_stroke(GOOD).set_fill(GOOD, opacity=0.5), run_time=0.6)
        self.loop_back(hold=2.6)
