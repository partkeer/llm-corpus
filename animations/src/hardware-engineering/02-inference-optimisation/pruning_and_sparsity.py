"""The same number of zeros helps only when the hardware can skip them.

SparsityPatterns: three 8 x 8 weight matrices, each with half of its weights set to zero.
Scattered zeros: when the survivors are packed together the rows come out at different
lengths, so every position has to be stored and the kernel loses its regular rhythm. Two
zeros in every group of four: every row packs to exactly half, the pattern tensor cores can
use. Whole columns: what is left is simply a smaller dense matrix, which is faster everywhere.

Embedded in hardware-engineering/02-inference-optimisation/pruning-and-sparsity.md
Render with:  python animations/render.py sparsity-patterns
"""

import random

from common.style import *

N, CELL = 8, 0.4
LEFT_X, GRID_TOP = -6.95, 2.3
CENTRES = [-4.6, 0.0, 4.6]
TITLES = ["scattered", "2 in every 4", "whole columns"]
KEPT_COLUMNS = [0, 3, 4, 6]


def patterns():
    """For each matrix, the set of (row, column) positions that survive. Each keeps 32 of 64."""
    rng = random.Random(4)
    counts = [5, 2, 6, 3, 4, 6, 2, 4]                         # survivors per row: uneven, 32 in total
    scattered = {(r, c) for r in range(N) for c in rng.sample(range(N), counts[r])}
    two_of_four = {(r, g + c) for r in range(N) for g in (0, 4) for c in rng.sample(range(4), 2)}
    columns = {(r, c) for r in range(N) for c in KEPT_COLUMNS}
    return [scattered, two_of_four, columns]


class SparsityPatterns(LoopScene):
    def construct(self):
        heading = T("pruning: setting weights to zero, here half of each 8 × 8 weight matrix",
                    size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, 3.55, 0], aligned_edge=LEFT)
        self.add(heading)

        def spot(cx, row, col):
            return [cx + (col - (N - 1) / 2) * CELL, GRID_TOP - (row + 0.5) * CELL, 0]

        fills = []
        for cx, title in zip(CENTRES, TITLES):
            self.add(T(title, size=SIZE_LABEL).move_to([cx, GRID_TOP + 0.4, 0]))
            grid = {}
            for r in range(N):
                for c in range(N):
                    self.add(Square(CELL - 0.05, stroke_color=MUTED, stroke_width=1).set_stroke(opacity=0.5).move_to(spot(cx, r, c)))
                    grid[(r, c)] = Square(CELL - 0.05, stroke_width=0, fill_color=PRIMARY, fill_opacity=0.95).move_to(spot(cx, r, c))
            self.add(*grid.values())
            if title == TITLES[1]:                              # mark the two groups of four along each row
                divider = Line([cx, GRID_TOP + 0.08, 0], [cx, GRID_TOP - N * CELL - 0.08, 0], stroke_color=INK, stroke_width=2).set_z_index(2)
                self.add(divider)
            fills.append(grid)
        self.mark_loop_start()
        self.wait(0.4)

        bottom = GRID_TOP - N * CELL

        def under(cx, line, text, colour):
            return T(text, size=SIZE_SMALL, color=colour).move_to([cx, bottom - 0.35 - 0.36 * line, 0])

        # ---- Remove half of the weights, three ways ----
        kept = patterns()
        self.say("Three ways to set half of a weight matrix to zero")
        self.wait(0.3)
        zeroed = [grid[key] for grid, keep in zip(fills, kept) for key in grid if key not in keep]
        counts = [under(cx, 0, "32 of 64 are zero", MUTED) for cx in CENTRES]
        self.play(*[FadeOut(sq) for sq in zeroed], *[FadeIn(t) for t in counts], run_time=0.9)
        self.say("Each has 32 zeros. Can the hardware skip them?")
        self.wait(0.5)

        # ---- Pack the survivors to the left ----
        steps = [("Scattered: the rows pack to different lengths", BAD, "positions must be stored", "no speed-up on a GPU"),
                 ("2 in every 4: every row packs to exactly half", GOOD, "tensor cores can skip them", "up to twice the arithmetic"),
                 ("Whole columns: what is left is a smaller dense matrix", GOOD, "a smaller dense matrix", "faster on every chip")]
        for cx, grid, keep, (caption, colour, first, second) in zip(CENTRES, fills, kept, steps):
            self.say(caption, colour)
            moves = []
            for r in range(N):
                for rank, c in enumerate(sorted(c for (row, c) in keep if row == r)):
                    moves.append(grid[(r, c)].animate.move_to(spot(cx, r, rank)).set_fill(colour))
            if grid is fills[1]:
                moves.append(FadeOut(divider))
            self.play(*moves, run_time=0.9)
            self.play(FadeIn(under(cx, 1, first, colour)), FadeIn(under(cx, 2, second, colour)), run_time=0.4)
            self.wait(0.5)
        self.say("The same number of zeros. Only the regular ones help")
        self.loop_back(hold=2.4)
