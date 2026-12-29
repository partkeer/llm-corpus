"""Shape decides the bottleneck: one token against many tokens through the same weights.

MatmulShapeDecides: a 6 x 6 weight matrix, multiplied by one token on the left (decode) and
by eight tokens on the right (prefill). Both sides read the 36 weights from memory once, row
by row. On the left each weight is used once, so 36 multiplications are done. On the right
each weight is used for all eight tokens, so 288 are done on the same memory traffic. That
is why matrix times vector is limited by memory and matrix times matrix by arithmetic.

Embedded in hardware-engineering/01-compute-fundamentals/matrix-multiplication-on-accelerators.md
Render with:  python animations/render.py matmul-shape-decides
"""

from common.style import *

N, CELL = 6, 0.46                                   # the weight matrix is 6 x 6
LEFT_X, GRID_TOP = -6.95, 2.45
PANELS = [(-3.75, 1, "decode: 1 token"), (3.45, 8, "prefill: 8 tokens")]   # centre x, tokens, title
ROWS_Y = [-1.2, -1.62, -2.04]                       # the three readouts under each panel
VERDICT_Y = -2.55


class MatmulShapeDecides(LoopScene):
    def construct(self):
        heading = T("tokens × weight matrix: the weights are read from memory once either way",
                    size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, 3.55, 0], aligned_edge=LEFT)
        self.add(heading)

        panels = []
        for cx, tokens, title in PANELS:
            left, right = cx - 2.75, cx + 2.38
            grid_cx, grid_cy = right - N * CELL / 2, GRID_TOP - N * CELL / 2
            static = VGroup(T(title, size=SIZE_LABEL).move_to([left, 2.98, 0], aligned_edge=LEFT))
            cells = [[Square(CELL - 0.05, stroke_color=MUTED, stroke_width=1.5)
                      .move_to([grid_cx + (c - (N - 1) / 2) * CELL, grid_cy + ((N - 1) / 2 - r) * CELL, 0])
                      for c in range(N)] for r in range(N)]
            static.add(*[sq for row in cells for sq in row])
            token_rows = VGroup(*[VGroup(*[Square(0.19, stroke_width=0, fill_color=PRIMARY, fill_opacity=0.75)
                                           for _ in range(N)]).arrange(RIGHT, buff=0.03) for _ in range(tokens)])
            token_rows.arrange(DOWN, buff=0.07).move_to([left + 0.72, grid_cy, 0])
            static.add(token_rows, T("×", size=SIZE_BODY, color=MUTED).move_to([left + 1.72, grid_cy, 0]))
            static.add(T("tokens", size=SIZE_SMALL, color=MUTED).move_to([left + 0.72, GRID_TOP - N * CELL - 0.28, 0]),
                       T("weights", size=SIZE_SMALL, color=MUTED).move_to([grid_cx, GRID_TOP - N * CELL - 0.28, 0]))
            for y, text in zip(ROWS_Y, ("weights read from memory", "multiplications done", "uses per weight read")):
                static.add(T(text, size=SIZE_SMALL, color=MUTED).move_to([left, y, 0], aligned_edge=LEFT))
            self.add(static)
            panels.append({"left": left, "right": right, "cells": cells, "tokens": tokens, "grid_cx": grid_cx})

        self.mark_loop_start()
        self.wait(0.4)

        def value(panel, row, text, colour=INK):
            return T(text, size=SIZE_LABEL, color=colour).move_to([panel["right"], ROWS_Y[row], 0], aligned_edge=RIGHT)

        for panel in panels:
            panel["values"] = [value(panel, 0, "0"), value(panel, 1, "0"), value(panel, 2, "-", MUTED)]
        self.say("Both sides read the 36 weights from memory, row by row")
        self.play(*[FadeIn(v) for panel in panels for v in panel["values"]], run_time=0.3)

        frames = [Rectangle(width=N * CELL + 0.06, height=CELL + 0.04, stroke_color=HOT, stroke_width=3)
                  .move_to([panel["grid_cx"], GRID_TOP + CELL / 2, 0]) for panel in panels]
        for r in range(N):
            moves, shown = [], []
            for panel, frame in zip(panels, frames):
                uses = panel["tokens"]
                y = panel["cells"][r][0].get_center()[1]
                moves.append(frame.animate.move_to([panel["grid_cx"], y, 0]) if r else FadeIn(frame.move_to([panel["grid_cx"], y, 0])))
                for sq in panel["cells"][r]:
                    fill = Square(CELL - 0.05, stroke_width=0, fill_color=PRIMARY, fill_opacity=0.22 if uses == 1 else 0.95)
                    fill.move_to(sq).set_z_index(-1)
                    mark = T(f"×{uses}", size=SIZE_SMALL, color=INK if uses == 1 else BG).move_to(sq)
                    shown += [FadeIn(fill), FadeIn(mark)]
            self.play(*moves, *shown, run_time=0.6)
            for panel in panels:
                read = (r + 1) * N
                new = [value(panel, 0, str(read)), value(panel, 1, str(read * panel["tokens"])),
                       value(panel, 2, str(panel["tokens"]), HOT)]
                self.remove(*panel["values"])
                self.add(*new)
                panel["values"] = new
            self.wait(0.15)
        self.play(*[FadeOut(frame) for frame in frames], run_time=0.3)

        def verdict(panel, text, colour):
            centre = (panel["left"] + panel["right"]) / 2
            return T(text, size=SIZE_LABEL, color=colour).move_to([centre, VERDICT_Y, 0])

        self.say("One token: each weight is fetched, used once, and dropped", BAD)
        self.play(FadeIn(verdict(panels[0], "limited by memory", BAD)),
                  Indicate(panels[0]["values"][2], color=BAD, scale_factor=1.3), run_time=0.8)
        self.wait(1.0)
        self.say("Eight tokens: each weight fetched is used 8 times", GOOD)
        self.play(FadeIn(verdict(panels[1], "moves towards arithmetic", GOOD)),
                  Indicate(panels[1]["values"][2], color=GOOD, scale_factor=1.3), run_time=0.8)
        self.wait(1.0)
        self.say("Same memory traffic, 8 times the work: why batching pays")
        self.loop_back(hold=2.4)
