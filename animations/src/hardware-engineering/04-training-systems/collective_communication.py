"""Ring all-reduce among four GPUs: reduce-scatter, then all-gather.

RingAllReduce: the note's simulation with N = 4. Each GPU cuts its gradient into four chunks
and only ever sends to its right-hand neighbour. In reduce-scatter step s, rank r sends chunk
(r - s) mod 4 and the neighbour adds it to its own copy. After three steps each GPU holds one
finished chunk. In all-gather step s, rank r sends chunk (r + 1 - s) mod 4 and the neighbour
overwrites its copy. After three more steps every GPU holds the full sum.

Each chunk is drawn with four small squares, one per GPU, placed where that GPU sits in the
ring. A filled square means that GPU's gradient is included in the chunk.

Embedded in hardware-engineering/04-training-systems/collective-communication.md
Render with:  python animations/render.py ring-all-reduce
"""

from common.style import *

N = 4
CELL, CELL_PITCH, PIP, PIP_OFFSET = 0.6, 0.68, 0.2, 0.13
BOX_W, BOX_H = 4.0, 1.0
TOP_Y, BOTTOM_Y = 1.8, -1.5
CENTRES = [(-4.8, TOP_Y), (0.3, TOP_Y), (0.3, BOTTOM_Y), (-4.8, BOTTOM_Y)]   # clockwise from the top left
CELLS_SHIFT, NAME_SHIFT = 0.48, 1.4        # chunks sit towards the outside of the ring, names towards the middle
PIP_AT = [(-1, 1), (1, 1), (1, -1), (-1, -1)]                            # GPU r's square sits where GPU r sits
ARC = -60 * DEGREES                                                      # chunks bow outwards as they travel
PANEL_L = 2.9


def chunk(have=()):
    """One chunk: an outline and four small squares, filled for each GPU whose gradient is in it."""
    outline = Square(CELL, stroke_color=MUTED, stroke_width=2).set_fill(BG, 1)
    pips = VGroup(*[Square(PIP, stroke_color=MUTED, stroke_width=1).set_fill(PRIMARY, 0)
                    .move_to([dx * PIP_OFFSET, dy * PIP_OFFSET, 0]) for dx, dy in PIP_AT])
    cell = VGroup(outline, pips)
    colour = GOOD if len(have) == N else PRIMARY
    for i in have:
        pips[i].set_fill(colour, 1).set_stroke(colour)
    if len(have) == N:
        outline.set_stroke(GOOD)
    return cell


class RingAllReduce(LoopScene):
    def construct(self):
        heading = T("ring all-reduce: every GPU needs the sum of all four gradients", size=SIZE_SMALL, color=MUTED)
        heading.move_to([-6.85, 3.55, 0], aligned_edge=LEFT)

        # ---- Four GPUs in a ring, each holding its own gradient in four chunks ----
        boxes, names, cells, cell_x = VGroup(), VGroup(), [], []
        for r, (cx, cy) in enumerate(CENTRES):
            outward = -1 if cx < 0 else 1                      # names face the middle, clear of travelling chunks
            boxes.add(RoundedRectangle(width=BOX_W, height=BOX_H, corner_radius=0.12, stroke_color=MUTED,
                                       stroke_width=1.5).move_to([cx, cy, 0]))
            names.add(T(f"GPU {r}", size=SIZE_SMALL, color=MUTED).move_to([cx - outward * NAME_SHIFT, cy, 0]))
            cell_x.append(cx + outward * CELLS_SHIFT)
            cells.append([chunk({r}).move_to([cell_x[r] + (c - 1.5) * CELL_PITCH, cy, 0]) for c in range(N)])
        all_cells = VGroup(*[cell for row in cells for cell in row])

        half_w, half_h = BOX_W / 2, BOX_H / 2
        ends = [((CENTRES[0][0] + half_w, TOP_Y), (CENTRES[1][0] - half_w, TOP_Y)),
                ((cell_x[1], TOP_Y - half_h), (cell_x[2], BOTTOM_Y + half_h)),
                ((CENTRES[2][0] - half_w, BOTTOM_Y), (CENTRES[3][0] + half_w, BOTTOM_Y)),
                ((cell_x[3], BOTTOM_Y + half_h), (cell_x[0], TOP_Y - half_h))]
        links = VGroup(*[Arrow([*a, 0], [*b, 0], buff=0.12, color=MUTED, stroke_width=3, tip_length=0.2,
                               max_tip_length_to_length_ratio=1, max_stroke_width_to_length_ratio=100)
                         for a, b in ends])

        # ---- Right-hand panel: what the squares mean, and a step counter ----
        key_one = chunk({0}).scale(0.8).move_to([PANEL_L + 0.3, 2.5, 0])
        key_one_text = T("one GPU's gradient", size=SIZE_SMALL, color=MUTED).next_to(key_one, RIGHT, buff=0.25)
        key_all = chunk({0, 1, 2, 3}).scale(0.8).move_to([PANEL_L + 0.3, 1.8, 0])
        key_all_text = T("sum of all four", size=SIZE_SMALL, color=MUTED).next_to(key_all, RIGHT, buff=0.25)

        step_label = T("step", size=SIZE_LABEL, color=MUTED).move_to([PANEL_L, 0.55, 0], aligned_edge=LEFT)
        step_anchor = [PANEL_L + 1.55, 0.55, 0]
        step_count = counter(0, size=40).move_to(step_anchor, aligned_edge=RIGHT)
        step_total = T("of 6", size=SIZE_LABEL, color=MUTED).move_to([PANEL_L + 1.8, 0.55, 0], aligned_edge=LEFT)
        phase_names, marks = [], []
        for row, text in enumerate(("reduce-scatter", "all-gather")):
            y = -0.4 - 0.62 * row
            phase_names.append(T(text, size=SIZE_SMALL, color=MUTED).move_to([PANEL_L, y, 0], aligned_edge=LEFT))
            marks.append([Square(0.32, stroke_color=MUTED, stroke_width=1.5).set_fill(PRIMARY, 0)
                          .move_to([PANEL_L + 2.85 + 0.46 * i, y, 0]) for i in range(N - 1)])
        panel = VGroup(key_one, key_one_text, key_all, key_all_text, step_label, step_count, step_total,
                       *phase_names, *[m for row in marks for m in row])

        self.add(heading, boxes, names, links, all_cells, panel)
        self.mark_loop_start()
        self.wait(0.4)
        self.say("Each GPU holds its own gradient, cut into 4 chunks")
        self.play(LaggedStart(*[Indicate(VGroup(*row), color=PRIMARY, scale_factor=1.08) for row in cells],
                              lag_ratio=0.15), run_time=1.2)

        have = [[{r} for _ in range(N)] for r in range(N)]      # have[rank][chunk]: whose gradients are in it
        steps_done = 0

        def step(phase, s, travel):
            """Every rank sends one chunk to its right-hand neighbour at the same moment."""
            nonlocal steps_done
            adding = phase == 0
            sends = [(r, (r - s) % N if adding else (r + 1 - s) % N) for r in range(N)]
            payloads = [set(have[r][c]) for r, c in sends]
            movers = []
            for r, c in sends:
                mover = cells[r][c].copy().set_z_index(5)
                mover[0].set_stroke(HOT, width=3.5)
                movers.append(mover)
            steps_done += 1
            step_count.set_value(steps_done).move_to(step_anchor, aligned_edge=RIGHT)
            mark = marks[phase][s]
            self.add(*movers)
            self.play(*[m.animate(path_arc=ARC).move_to(cells[(r + 1) % N][c]) for m, (r, c) in zip(movers, sends)],
                      links.animate.set_color(HOT), mark.animate.set_fill(HOT, 1).set_stroke(HOT),
                      run_time=travel)
            landing = [links.animate.set_color(MUTED), mark.animate.set_fill(PRIMARY, 1).set_stroke(PRIMARY)]
            for (r, c), payload, mover in zip(sends, payloads, movers):
                target = cells[(r + 1) % N][c]
                now = have[(r + 1) % N][c] | payload if adding else payload
                have[(r + 1) % N][c] = now
                colour = GOOD if len(now) == N else PRIMARY
                landing += [target[1][i].animate.set_fill(colour, 1).set_stroke(colour) for i in now]
                if len(now) == N:
                    landing.append(target[0].animate.set_stroke(GOOD))
                landing.append(FadeOut(mover))
            self.play(*landing, run_time=0.4)

        # ---- Phase 1: reduce-scatter ----
        self.say("Reduce-scatter: pass one chunk on, the neighbour adds it")
        self.play(phase_names[0].animate.set_color(INK), run_time=0.3)
        step(0, 0, travel=1.3)
        self.wait(0.3)
        self.say("Every link carries exactly one chunk per step")
        step(0, 1, travel=1.0)
        self.wait(0.2)
        step(0, 2, travel=1.0)
        finished = [cells[r][(r + 1) % N] for r in range(N)]
        self.say("After 3 steps, each GPU holds one finished chunk", GOOD)
        self.play(*[Indicate(cell, color=GOOD, scale_factor=1.25) for cell in finished], run_time=0.9)
        self.wait(0.3)

        # ---- Phase 2: all-gather ----
        self.say("All-gather: pass the finished chunks round the ring")
        self.play(phase_names[0].animate.set_color(MUTED), phase_names[1].animate.set_color(INK), run_time=0.3)
        for s in range(N - 1):
            step(1, s, travel=1.0)
            self.wait(0.2)

        formula = T("6 = 2 × (4 - 1)", size=SIZE_BODY, color=HOT).move_to([PANEL_L + 1.9, -1.95, 0])
        self.say("Every GPU has the full sum, in 6 steps", GOOD)
        self.play(FadeIn(formula, shift=0.15 * UP), phase_names[1].animate.set_color(MUTED), run_time=0.5)
        self.play(Indicate(step_count, color=HOT, scale_factor=1.3), run_time=0.7)
        self.loop_back(hold=2.3)
