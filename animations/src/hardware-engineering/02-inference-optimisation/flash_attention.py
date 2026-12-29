"""FlashAttention: the score table is computed a tile at a time and never stored.

Traffic figures (40.3 GB against 4.4 GB) are the paper's measurements quoted in the note:
GPT-2 medium attention at 1,024 tokens on an A100.

Embedded in hardware-engineering/02-inference-optimisation/flash-attention.md
Render with:  python animations/render.py flash-attention-tiles
"""

import numpy as np

from common.style import *

N, TILE = 6, 2                              # a 6 x 6 score table, visited in 2 x 2 tiles
C, CGAP = 0.27, 0.045                       # one table cell and the gap between cells
PANEL_W = 6.3
HBM_Y, HBM_H = 1.55, 2.8                    # main memory box
CHIP_Y, CHIP_H = -1.13, 1.36                # on-chip memory box
TABLE_DX, TABLE_Y = -1.95, 1.3              # table position inside the main memory box
METER_Y = -2.27                              # the traffic meter under the two boxes
BAR_MAX = 4.6                               # length of the traffic bar at 40.3 GB
TRAFFIC = {"standard": 40.3, "flash": 4.4}


def running_stats():
    """Running maximum m and running sum l for the first row of each row block, tile by tile.

    Same recurrence as the note's runnable check, on a small random score table.
    """
    scores = np.random.default_rng(0).normal(size=(N, N))
    out = []
    for r in range(0, N, TILE):
        m, l = -np.inf, 0.0
        for c in range(0, N, TILE):
            tile = scores[r, c:c + TILE]
            m_new = max(m, tile.max())
            l = l * np.exp(m - m_new) + np.exp(tile - m_new).sum()
            m = m_new
            out.append((r, c, m, l))
    return out


class Panel:
    def __init__(self, title, color, cx, steps, ghost):
        self.cx, self.color = cx, color
        left = cx - PANEL_W / 2
        self.heading = T(title, size=SIZE_BODY, color=color, weight=BOLD).move_to([left, 3.4, 0], aligned_edge=LEFT)

        self.hbm = cell(PANEL_W, HBM_H, color=MUTED, stroke_width=2).move_to([cx, HBM_Y, 0])
        self.hbm_label = T("main memory (HBM): large, slow", size=SIZE_SMALL, color=MUTED)
        self.hbm_label.move_to([left + 0.2, HBM_Y + HBM_H / 2 - 0.27, 0], aligned_edge=LEFT)
        self.chip = cell(PANEL_W, CHIP_H, color=MUTED, stroke_width=2).move_to([cx, CHIP_Y, 0])
        self.chip_label = T("on-chip memory: small, fast", size=SIZE_SMALL, color=MUTED)
        self.chip_label.move_to([left + 0.2, CHIP_Y + CHIP_H / 2 - 0.25, 0], aligned_edge=LEFT)

        # The N x N table of attention scores.
        self.cells = VGroup()
        for r in range(N):
            for c in range(N):
                sq = Square(C, stroke_color=MUTED, stroke_width=1).move_to(self.cell_pos(r, c))
                if ghost:
                    sq = DashedVMobject(sq, num_dashes=8).set_stroke(width=1.5)
                self.cells.add(sq)

        # The numbered list of what happens, to the right of the table.
        self.steps = VGroup(*[T(s, size=SIZE_SMALL, color=MUTED) for s in steps])
        for i, line in enumerate(self.steps):
            line.move_to([cx - 0.7, TABLE_Y + 0.55 - i * 0.55, 0], aligned_edge=LEFT)

        # Arrows between the two boxes: up means "write to main memory", down means "read from it".
        gap_top, gap_bottom = HBM_Y - HBM_H / 2, CHIP_Y + CHIP_H / 2
        ax = cx + TABLE_DX
        self.up = Arrow([ax - 0.3, gap_bottom, 0], [ax - 0.3, gap_top, 0], buff=0.06, color=MUTED,
                        stroke_width=4, max_tip_length_to_length_ratio=0.35)
        self.down = Arrow([ax + 0.3, gap_top, 0], [ax + 0.3, gap_bottom, 0], buff=0.06, color=MUTED,
                          stroke_width=4, max_tip_length_to_length_ratio=0.35)

        # Traffic meter under the boxes.
        self.meter_label = T("main-memory traffic", size=SIZE_SMALL, color=MUTED)
        self.meter_label.move_to([left, METER_Y, 0], aligned_edge=LEFT)
        self.value = DecimalNumber(0, num_decimal_places=1, mob_class=Text, font_size=30, color=color,
                                   digit_buff_per_font_unit=0.004)
        self.value.move_to([cx + 0.35, METER_Y, 0], aligned_edge=LEFT)
        self.value_anchor = self.value.get_left()
        self.unit = T("GB", size=SIZE_LABEL, color=color)
        self.place_value()
        self.track = Rectangle(width=BAR_MAX, height=0.22, stroke_color=MUTED, stroke_width=1).set_stroke(opacity=0.4)
        self.track.move_to([left, METER_Y - 0.42, 0], aligned_edge=LEFT)
        self.bar_end, self.total = left, 0.0

    def place_value(self, *_):
        """Keep the number left-aligned as it gains digits, with its unit just after it."""
        self.value.move_to(self.value_anchor, aligned_edge=LEFT)
        self.unit.next_to(self.value, RIGHT, buff=0.18).align_to(self.value, DOWN)

    def cell_pos(self, r, c):
        half = (N - 1) / 2 * (C + CGAP)
        return [self.cx + TABLE_DX - half + c * (C + CGAP), TABLE_Y + half - r * (C + CGAP), 0]

    def static(self):
        return VGroup(self.heading, self.hbm, self.hbm_label, self.chip, self.chip_label, self.cells, self.steps,
                      self.up, self.down, self.meter_label, self.value, self.unit, self.track)

    def traffic(self, gigabytes):
        """Animations that lengthen the traffic bar and advance the number."""
        width = BAR_MAX * gigabytes / TRAFFIC["standard"]
        piece = Rectangle(width=width + 0.02, height=0.22, stroke_width=0).set_fill(self.color, 1.0)
        piece.move_to([self.bar_end - 0.02, METER_Y - 0.42, 0], aligned_edge=LEFT)    # overlap hides the seam
        self.bar_end += width
        self.total += gigabytes
        return [GrowFromEdge(piece, LEFT),
                UpdateFromFunc(self.value, self.place_value),
                UpdateFromFunc(self.unit, lambda m: m),          # redrawn each frame, since it moves too
                ChangeDecimalToValue(self.value, self.total)]

    def pulse(self, arrow, color):
        return Succession(arrow.animate(run_time=0.3).set_color(color), arrow.animate(run_time=0.3).set_color(MUTED))


class FlashAttentionTiles(LoopScene):
    def construct(self):
        std = Panel("Standard attention", BAD, -3.55,
                    ["1 write scores S", "2 read S, write P", "3 read P for output"], ghost=False)
        fla = Panel("FlashAttention", GOOD, 3.55,
                    ["Q, K, V: read once", "table: never stored", "output: written once"], ghost=True)
        self.add(std.static(), fla.static())
        self.mark_loop_start()
        self.wait(0.5)

        # ---- Standard: the whole table makes three trips through main memory ----
        third = TRAFFIC["standard"] / 3
        rows = [VGroup(*std.cells[r * N:(r + 1) * N]) for r in range(N)]

        def sweep(color):
            return LaggedStart(*[row.animate.set_fill(color, 0.75).set_stroke(color, 1) for row in rows], lag_ratio=0.2)

        self.say("Standard: write the whole score table to main memory")
        self.play(std.steps[0].animate.set_color(INK), std.pulse(std.up, BAD), sweep(PRIMARY),
                  *std.traffic(third), run_time=1.5)
        self.say("Read it back for softmax, write it again, read it again", BAD)
        self.play(std.steps[1].animate.set_color(INK), std.pulse(std.down, BAD), std.pulse(std.up, BAD),
                  sweep(VIOLET), *std.traffic(third), run_time=1.5)
        self.play(std.steps[2].animate.set_color(INK), std.pulse(std.down, BAD),
                  LaggedStart(*[Indicate(row, color=INK, scale_factor=1.05) for row in rows], lag_ratio=0.2),
                  *std.traffic(third), run_time=1.5)
        self.wait(0.5)

        # ---- FlashAttention: one tile at a time, entirely in on-chip memory ----
        self.say("FlashAttention: compute one small tile at a time, on-chip")
        tile_size = TILE * C + (TILE - 1) * CGAP
        window = Square(tile_size + 0.08, stroke_color=HOT, stroke_width=3).set_fill(HOT, 0.25)
        tile = VGroup(*[Square(C, stroke_color=HOT, stroke_width=1.5).set_fill(HOT, 0.6) for _ in range(TILE * TILE)])
        tile.arrange_in_grid(TILE, TILE, buff=CGAP).move_to([fla.cx + TABLE_DX, CHIP_Y - 0.2, 0])
        chip_top = [tile.get_x(), CHIP_Y + CHIP_H / 2, 0]
        beam = always_redraw(lambda: DashedLine(window.get_bottom(), chip_top, color=HOT, stroke_width=1.5))

        def stats(m, l):
            lines = VGroup(T(f"running max m = {m:5.2f}".replace("-", "−"), size=SIZE_SMALL, color=HOT),
                           T(f"running sum ℓ = {l:5.2f}", size=SIZE_SMALL, color=HOT))
            lines.arrange(DOWN, buff=0.14, aligned_edge=LEFT)
            return lines.move_to([fla.cx - 0.7, CHIP_Y - 0.2, 0], aligned_edge=LEFT)

        def centre(r, c):
            a, b = np.array(fla.cell_pos(r, c)), np.array(fla.cell_pos(r + TILE - 1, c + TILE - 1))
            return (a + b) / 2

        steps = running_stats()
        shown = None
        for k, (r, c, m, l) in enumerate(steps):
            new_row_block = c == 0
            if k == 0:
                window.move_to(centre(r, c))
                shown = stats(m, l)
                self.play(FadeIn(window), FadeIn(tile), FadeIn(shown),
                          fla.steps[0].animate.set_color(INK), fla.steps[1].animate.set_color(INK),
                          fla.pulse(fla.down, GOOD), *fla.traffic(TRAFFIC["flash"] / len(steps)), run_time=0.7)
                self.add(beam)                                  # a dashed line tying the window to the tile
            else:
                if k == 3:
                    self.say("A running max and sum keep the softmax exact")
                new = stats(m, l)
                self.play(window.animate.move_to(centre(r, c)), FadeOut(shown), FadeIn(new),
                          Indicate(tile, color=INK, scale_factor=1.12),
                          fla.pulse(fla.down, GOOD), *fla.traffic(TRAFFIC["flash"] / len(steps)), run_time=0.6)
                shown = new
            if c == N - TILE:                                   # end of a row block: its output is written out
                self.play(fla.pulse(fla.up, GOOD), fla.steps[2].animate.set_color(INK), run_time=0.45)
        self.remove(beam)
        self.play(FadeOut(window), FadeOut(tile), FadeOut(shown), run_time=0.5)

        self.say("Same output. 40.3 GB of traffic against 4.4 GB", HOT)
        self.play(Indicate(VGroup(std.value, std.unit), color=BAD, scale_factor=1.25),
                  Indicate(VGroup(fla.value, fla.unit), color=GOOD, scale_factor=1.25), run_time=1.0)
        self.loop_back()
