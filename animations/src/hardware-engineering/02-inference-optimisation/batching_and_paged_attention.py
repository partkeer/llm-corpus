"""Batching and PagedAttention: two animations for one note.

1. BatchingStaticVsContinuous: the note's four-slot example, run with static and with
   continuous batching.
2. PagedAttentionBlockTable: block tables and copy-on-write. Blocks hold 4 tokens. Request A
   (10 tokens) sits in physical blocks 7, 1, 3 and request B (5 tokens) in blocks 2, 5,
   exactly as in the note's table.

Embedded in hardware-engineering/02-inference-optimisation/batching-and-paged-attention.md
Render with:  python animations/render.py batching-static-vs-continuous
              python animations/render.py paged-attention-block-table
"""

from common.style import *

# =====================================================================================
# 1. Static batching against continuous batching
# =====================================================================================
STEPS = 10
LENGTHS = [4, 10, 6, 2]                    # decode steps needed by requests A, B, C, D (slots 1 to 4)
FIRST = ["A", "B", "C", "D"]
REFILL = {0: "E", 2: "F", 3: "G"}          # continuous batching: who takes each freed slot
ARRIVAL_ORDER = ["G", "E", "F"]            # slot 4 frees first, then slot 1, then slot 3

CW, CH, CG, RG = 0.6, 0.46, 0.07, 0.12     # cell width, height, column gap, row gap
GRID_X, LEFT_X, SIDE_X = -5.2, -6.6, 2.35


class BatchPanel:
    """One half of the comparison: a slots-by-steps grid, a waiting queue and an idle counter."""

    def __init__(self, title, color, top_y):
        self.top_y = top_y
        self.heading = T(title, size=SIZE_BODY, color=color, weight=BOLD)
        self.heading.move_to([LEFT_X, top_y, 0], aligned_edge=LEFT)
        self.axis_label = T("decode steps →", size=SIZE_SMALL, color=MUTED)
        self.axis_label.move_to([self.x(STEPS - 1) + CW / 2, top_y, 0], aligned_edge=RIGHT)

        self.slot_labels = VGroup(*[
            T(f"slot {r + 1}", size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, self.y(r), 0], aligned_edge=LEFT)
            for r in range(4)])
        self.outlines = VGroup(*[
            cell(CW, CH, color=MUTED, stroke_width=1).set_stroke(opacity=0.35).move_to([self.x(c), self.y(r), 0])
            for r in range(4) for c in range(STEPS)])

        # Requests E, F and G wait in a queue to the right of the grid.
        self.queue_label = T("waiting", size=SIZE_SMALL, color=MUTED)
        self.queue_label.move_to([SIDE_X, self.y(0), 0], aligned_edge=LEFT)
        self.queue = {}
        for k, name in enumerate(ARRIVAL_ORDER):
            box = cell(CW, CH, color=GOOD, fill_opacity=0.45)
            box.move_to([SIDE_X + 1.75 + k * (CW + 0.12), self.y(0), 0])
            self.queue[name] = VGroup(box, label_in(box, name, size=SIZE_SMALL))

        self.idle_label = T("idle slot-steps", size=SIZE_SMALL, color=MUTED)
        self.idle_label.move_to([SIDE_X, self.y(2), 0], aligned_edge=LEFT)
        self.idle = counter(0, size=40, color=color)
        self.idle.next_to(self.idle_label, RIGHT, buff=0.3)
        self.idle_anchor = self.idle.get_left()
        self.idle_count = 0

    def x(self, col):
        return GRID_X + CW / 2 + col * (CW + CG)

    def y(self, row):
        return self.top_y - 0.72 - row * (CH + RG)

    def static(self):
        return VGroup(self.heading, self.axis_label, self.slot_labels, self.outlines,
                      self.queue_label, *self.queue.values(), self.idle_label, self.idle)

    def block(self, row, col, color, letter=None, idle=False):
        box = cell(CW, CH, color=color, fill_opacity=0.15 if idle else 0.45,
                   stroke_width=1.5 if idle else 2.5).move_to([self.x(col), self.y(row), 0])
        return VGroup(box, label_in(box, letter, size=SIZE_SMALL)) if letter else box

    def step(self, col, continuous):
        """Animations for one decode step (one column of the grid)."""
        anims, idle_now = [], 0
        for row, length in enumerate(LENGTHS):
            if col < length:                                   # the first request is still running
                anims.append(FadeIn(self.block(row, col, PRIMARY, FIRST[row] if col == 0 else None), scale=0.6))
            elif continuous and row in REFILL:                 # the slot was refilled from the queue
                if col == length:
                    anims.append(self.queue[REFILL[row]].animate.move_to([self.x(col), self.y(row), 0]))
                else:
                    anims.append(FadeIn(self.block(row, col, GOOD), scale=0.6))
            else:                                              # finished, but still holding its slot
                anims.append(FadeIn(self.block(row, col, BAD, idle=True), scale=0.6))
                idle_now += 1
        if idle_now:
            self.idle_count += idle_now
            anims += [UpdateFromFunc(self.idle, lambda m: m.move_to(self.idle_anchor, aligned_edge=LEFT)),
                      ChangeDecimalToValue(self.idle, self.idle_count)]
        return anims


class BatchingStaticVsContinuous(LoopScene):
    def construct(self):
        static = BatchPanel("Static batching", BAD, 3.35)
        continuous = BatchPanel("Continuous batching", GOOD, -0.1)
        divider = DashedLine([-6.6, 0.36, 0], [6.6, 0.36, 0], color=MUTED, stroke_width=1).set_opacity(0.4)
        self.add(divider, static.static(), continuous.static())
        self.mark_loop_start()
        self.wait(0.6)

        captions = {
            0: ("Four requests of different lengths start together", INK),
            2: ("D ends. Static: its slot idles. Continuous: G takes it", INK),
            4: ("Each freed slot is refilled on the very next step", GOOD),
            7: ("Static: E, F and G wait for the longest request", BAD),
        }
        for col in range(STEPS):
            if col in captions:
                self.say(*captions[col])
            self.play(*static.step(col, continuous=False), *continuous.step(col, continuous=True), run_time=0.55)
            self.wait(0.4 if col in (1, 3, 6) else 0.15)

        idle_total = sum(STEPS - n for n in LENGTHS)            # 6 + 0 + 4 + 8 = 18
        self.say(f"Idle slot-steps: {idle_total} of {4 * STEPS} against 0", HOT)
        self.play(Indicate(static.idle, color=BAD, scale_factor=1.3),
                  Indicate(continuous.idle, color=GOOD, scale_factor=1.3), run_time=1.0)
        self.loop_back()


# =====================================================================================
# 2. PagedAttention: block tables and copy-on-write
# =====================================================================================
N_BLOCKS, PER_BLOCK = 8, 4
BW, BH, BGAP = 1.48, 0.62, 0.12            # one physical block
PLACE = 0.27                                # one token place inside a block
STRIP_Y, TABLE_Y = 2.0, -1.15
EW, EH = 1.05, 0.56                         # one block-table entry

A_COL, B_COL, C_COL = PRIMARY, VIOLET, GOOD


def block_x(k):
    return -(N_BLOCKS * BW + (N_BLOCKS - 1) * BGAP) / 2 + BW / 2 + k * (BW + BGAP)


class BlockTable:
    """A request's block table: a heading and a row of "logical→physical" entries."""

    def __init__(self, title, color, left_x, mapping):
        self.color, self.entries, self.links = color, [], []
        for i, phys in enumerate(mapping):
            box = cell(EW, EH, color=color, fill_opacity=0.12).move_to([left_x + EW / 2 + i * (EW + 0.1), TABLE_Y, 0])
            self.entries.append(VGroup(box, label_in(box, f"{i}→{phys}")))
            self.links.append(self.link(i, phys))
        width = len(mapping) * EW + (len(mapping) - 1) * 0.1
        self.heading = T(title, size=SIZE_SMALL, color=color)
        self.heading.move_to([left_x + width / 2, TABLE_Y - 0.62, 0])

    def link(self, i, phys):
        """A line from a table entry up to the physical block it points at."""
        start = self.entries[i].get_top()
        end = [block_x(phys), STRIP_Y - BH / 2, 0]
        line = Line(start, end, color=self.color, stroke_width=2.5).set_opacity(0.75)
        return VGroup(line, Dot(end, radius=0.06, color=self.color))


class PagedAttentionBlockTable(LoopScene):
    def construct(self):
        title = T("GPU memory for KV caches, in blocks of 4 tokens", size=SIZE_LABEL, color=MUTED)
        title.move_to([-6.45, 3.45, 0], aligned_edge=LEFT)
        blocks, places, numbers = VGroup(), [], VGroup()
        for k in range(N_BLOCKS):
            box = cell(BW, BH, color=MUTED, stroke_width=2).move_to([block_x(k), STRIP_Y, 0])
            row = VGroup(*[Square(PLACE, stroke_color=MUTED, stroke_width=1).set_stroke(opacity=0.5)
                           for _ in range(PER_BLOCK)]).arrange(RIGHT, buff=0.07).move_to(box)
            blocks.add(box)
            places.append(row)
            numbers.add(T(str(k), size=SIZE_SMALL, color=MUTED).move_to([block_x(k), STRIP_Y + 0.58, 0]))
        self.add(title, blocks, *places, numbers)
        self.mark_loop_start()
        self.wait(0.5)

        def fill(block, count, color, start=0, lag=0.15):
            return LaggedStart(*[places[block][j].animate.set_fill(color, 0.85).set_stroke(color, 1, 1)
                                 for j in range(start, start + count)], lag_ratio=lag)

        # ---- 1. The old way: one contiguous slab per request, sized for the longest possible reply ----
        self.say("Old way: reserve the maximum length per request")
        slabs = VGroup()
        for first, name, color in ((0, "A", A_COL), (4, "B", B_COL)):
            left, right = block_x(first) - BW / 2 - 0.05, block_x(first + 3) + BW / 2 + 0.05
            frame = cell(right - left, BH + 0.16, color=color, stroke_width=3, radius=0.12)
            frame.move_to([(left + right) / 2, STRIP_Y, 0])
            note = T(f"reserved for {name}: 16 tokens", size=SIZE_SMALL, color=color).next_to(frame, DOWN, buff=0.2)
            slabs.add(VGroup(frame, note))
        self.play(FadeIn(slabs), run_time=0.6)
        self.play(fill(0, 4, A_COL), fill(1, 4, A_COL), fill(2, 2, A_COL), fill(4, 4, B_COL), fill(5, 1, B_COL),
                  run_time=1.2)
        unused = [(2, 2, 2), (3, 0, 4), (5, 1, 3), (6, 0, 4), (7, 0, 4)]
        self.say("Only 15 of the 32 reserved places hold tokens", BAD)
        self.play(*[fill(b, n, BAD, start=s, lag=0) for b, s, n in unused], run_time=0.6)
        self.wait(1.2)
        self.play(FadeOut(slabs), *[Restore(row) for row in places], run_time=0.7)

        # ---- 2. Paging: blocks are handed out one at a time and can sit anywhere ----
        table_a = BlockTable("Request A: 10 tokens", A_COL, -6.45, [7, 1, 3])
        table_b = BlockTable("Request B: 5 tokens", B_COL, -2.1, [2, 5])
        self.say("PagedAttention: hand out one small block at a time")
        self.play(FadeIn(table_a.heading), FadeIn(table_b.heading), run_time=0.5)
        grants = [(table_a, 0, 7, 4), (table_b, 0, 2, 4), (table_a, 1, 1, 4), (table_b, 1, 5, 1), (table_a, 2, 3, 2)]
        for step, (table, i, phys, count) in enumerate(grants):
            if step == 2:
                self.say("Blocks sit anywhere. A table records where")
            self.play(FadeIn(table.entries[i], shift=0.15 * UP), Create(table.links[i]),
                      blocks[phys].animate.set_stroke(table.color, 2.5), run_time=0.55)
            self.play(fill(phys, count, table.color), run_time=0.45)
        self.wait(0.8)

        # ---- 3. Sharing: a second request with the same prompt points at the same blocks ----
        table_c = BlockTable("Request C: same prompt as B", C_COL, 2.35, [2, 5])
        self.say("Same prompt again? C shares B's blocks", GOOD)
        badges = {k: T("2 users", size=SIZE_SMALL, color=HOT).move_to([block_x(k), STRIP_Y + 0.98, 0]) for k in (2, 5)}
        self.play(FadeIn(table_c.heading), FadeIn(VGroup(*table_c.entries), shift=0.15 * UP),
                  *[Create(link) for link in table_c.links], *[FadeIn(b) for b in badges.values()], run_time=0.9)
        self.wait(1.0)

        # ---- 4. Copy-on-write: C's next token would change shared block 5, so C gets its own copy ----
        self.say("C writes a token: the shared block is copied first", HOT)
        copy_of_token = places[5][0].copy()
        self.add(copy_of_token)
        new_entry = VGroup(table_c.entries[1][0].copy(), label_in(table_c.entries[1][0], "1→4"))
        self.play(copy_of_token.animate.move_to(places[4][0]).set_fill(C_COL, 0.85).set_stroke(C_COL, 1, 1),
                  blocks[4].animate.set_stroke(C_COL, 2.5),
                  Transform(table_c.links[1], table_c.link(1, 4)),
                  FadeOut(table_c.entries[1]), FadeIn(new_entry), FadeOut(badges[5]), run_time=1.2)
        self.play(places[4][1].animate.set_fill(HOT, 0.95).set_stroke(HOT, 1, 1), run_time=0.4)
        self.play(places[4][1].animate.set_fill(C_COL, 0.85).set_stroke(C_COL, 1, 1), run_time=0.4)
        self.wait(0.6)

        self.say("Memory is taken only when tokens need it", HOT)
        self.loop_back(hold=2.2)
