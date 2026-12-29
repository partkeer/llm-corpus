"""Fragments: each thread of a warp holds a fixed slice of each small matrix.

TensorCoreFragments: the instruction mma.m16n8k16 multiplies a 16 x 16 matrix A by a 16 x 8
matrix B into a 16 x 8 matrix C. Each of the warp's 32 threads supplies 8 values of A and
4 of B, and receives 4 results of C, at positions fixed by the formulas in the note. Stepping
through the threads fills every element exactly once. Then thread 5 alone: its 4 results sit
in rows 1 and 9, which need all 32 values of those two rows of A, and it holds only 8 of
them. The multiplication only makes sense for the warp as a whole.

Embedded in hardware-engineering/03-gpu-kernels/tensor-core-instructions.md
Render with:  python animations/render.py tensor-core-fragments
"""

from common.style import *

CELL, GRID_TOP, LEFT_X = 0.235, 2.0, -6.95
A_LEFT, B_LEFT, C_LEFT = -6.6, -2.15, 0.43
SIDE_X, STRIP_Y, FOCUS = 2.95, 2.72, 5


def a_position(lane, i):                       # A is 16 x 16, eight elements per thread
    group, t = lane >> 2, lane % 4
    row = group if (i < 2 or 4 <= i < 6) else group + 8
    return row, t * 2 + (i & 1) + (0 if i < 4 else 8)


def b_position(lane, i):                       # B is 16 x 8, four elements per thread
    group, t = lane >> 2, lane % 4
    return t * 2 + (i & 1) + (0 if i < 2 else 8), group


def c_position(lane, i):                       # C is 16 x 8, four results per thread
    group, t = lane >> 2, lane % 4
    return (group if i < 2 else group + 8), t * 2 + (i & 1)


class TensorCoreFragments(LoopScene):
    def construct(self):
        heading = T("one tensor core instruction (mma.m16n8k16): the warp computes C = A × B",
                    size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, 3.55, 0], aligned_edge=LEFT)
        self.add(heading)

        def grid(left, columns, name):
            cells = {(r, c): Square(CELL - 0.03, stroke_color=MUTED, stroke_width=1, fill_color=PRIMARY, fill_opacity=0)
                     .move_to([left + (c + 0.5) * CELL, GRID_TOP - (r + 0.5) * CELL, 0])
                     for r in range(16) for c in range(columns)}
            self.add(*cells.values(),
                     T(name, size=SIZE_SMALL, color=MUTED).move_to([left + columns * CELL / 2, GRID_TOP - 16 * CELL - 0.3, 0]))
            return cells

        a, b, c = grid(A_LEFT, 16, "A: 16 × 16"), grid(B_LEFT, 8, "B: 16 × 8"), grid(C_LEFT, 8, "C: 16 × 8")
        middle = GRID_TOP - 8 * CELL
        self.add(T("×", size=SIZE_BODY, color=MUTED).move_to([(A_LEFT + 16 * CELL + B_LEFT) / 2, middle, 0]),
                 T("=", size=SIZE_BODY, color=MUTED).move_to([(B_LEFT + 8 * CELL + C_LEFT) / 2, middle, 0]))
        strip = [Square(0.24, stroke_color=MUTED, stroke_width=1.5, fill_color=PRIMARY, fill_opacity=0)
                 .move_to([A_LEFT + 0.12 + lane * 0.288, STRIP_Y, 0]) for lane in range(32)]
        self.add(*strip, T("one warp: 32 threads", size=SIZE_SMALL, color=MUTED).move_to([SIDE_X, STRIP_Y, 0], aligned_edge=LEFT))
        self.mark_loop_start()
        self.wait(0.4)

        def held(lane):
            return ([a[a_position(lane, i)] for i in range(8)] + [b[b_position(lane, i)] for i in range(4)]
                    + [c[c_position(lane, i)] for i in range(4)])

        def paint(lane, colour, opacity):
            strip[lane].set_fill(colour, opacity=opacity)
            for square in held(lane):
                square.set_fill(colour, opacity=opacity)

        def side(line, text, colour=INK, size=SIZE_LABEL):
            return T(text, size=size, color=colour).move_to([SIDE_X, 1.75 - 0.45 * line, 0], aligned_edge=LEFT)

        # ---- A few threads slowly, then the rest ----
        self.say("Each thread holds a fixed share of each matrix")
        shares = [side(1, "8 values of A"), side(2, "4 values of B"), side(3, "4 results of C")]
        who = side(0, "thread 0 holds", HOT)
        paint(0, HOT, 1)
        self.play(FadeIn(who), *[FadeIn(s) for s in shares], run_time=0.4)
        self.wait(0.7)
        for lane in range(1, 4):
            paint(lane - 1, PRIMARY, 0.8)
            paint(lane, HOT, 1)
            self.remove(who)
            who = side(0, f"thread {lane} holds", HOT)
            self.add(who)
            self.wait(0.6)

        self.say("Together, the 32 threads cover every element once", GOOD)
        for lane in range(4, 32):
            paint(lane - 1, PRIMARY, 0.8)
            paint(lane, HOT, 1)
            self.remove(who)
            who = side(0, f"thread {lane} holds", HOT)
            self.add(who)
            self.wait(0.1)
        paint(31, PRIMARY, 0.8)
        self.remove(who)
        self.wait(0.8)

        # ---- One thread cannot work alone ----
        self.say(f"Thread {FOCUS} receives these 4 results of C")
        for lane in range(32):
            paint(lane, PRIMARY, 0.3)
        paint(FOCUS, HOT, 1)
        who = side(0, f"thread {FOCUS} holds", HOT)
        self.add(who)
        self.wait(1.2)

        self.say("They need two whole rows of A: 32 values. It holds 8", BAD)
        rows = sorted({c_position(FOCUS, i)[0] for i in range(4)})
        frames = [Rectangle(width=16 * CELL + 0.04, height=CELL + 0.02, stroke_color=BAD, stroke_width=3)
                  .move_to([A_LEFT + 8 * CELL, GRID_TOP - (r + 0.5) * CELL, 0]) for r in rows]
        need = [side(4.6, "its results need", BAD), side(5.6, "32 values of A", BAD), side(6.6, "it holds 8 of them", BAD)]
        self.play(*[Create(f) for f in frames], *[FadeIn(n) for n in need], run_time=0.8)
        self.wait(1.2)
        self.say("So the tensor core reads all 32 threads together")
        self.loop_back(hold=2.4)
