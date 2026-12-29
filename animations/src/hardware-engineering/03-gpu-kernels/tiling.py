"""Tiling a matrix multiplication: load a little, reuse it many times, at three sizes.

MatmulTilingLevels: the sizes of the note's simulation. C (128 x 128) = A (128 x 64) @ B (64 x 128).
One thread block owns a 64 x 64 tile of C and walks along K in 8 steps of 8. Each step loads
512 values of A and 512 of B from main memory and does 64 * 64 * 8 = 32,768 multiply-adds, so
the block does 32 multiply-adds per value loaded, against 0.5 for the naive kernel.

The second half shows the three nested tiles. The block tile (64 x 64) is the note's. The
warp tile is drawn as 32 x 32 for illustration, and the instruction tile is 16 x 8, the output
shape of the mma.m16n8k16 instruction.

Embedded in hardware-engineering/03-gpu-kernels/tiling-for-matrix-multiplication.md
Render with:  python animations/render.py matmul-tiling-levels
"""

from common.style import *

UNIT = 3.0 / 128                            # scene units per matrix element
M, N, K, TILE, STEP = 128, 128, 64, 64, 8
STEPS = K // STEP
C_LEFT, C_TOP, GAP = -4.85, 0.9, 0.25
A_LEFT, B_BOTTOM = C_LEFT - GAP - K * UNIT, C_TOP + GAP
SIDE = TILE * UNIT                          # the block tile on screen
THIN = STEP * UNIT                          # one step along K on screen
LOADS_PER_STEP = 2 * TILE * STEP            # 512 values of A + 512 of B
MULS_PER_STEP = TILE * TILE * STEP

PANEL_X, NUMBER_X = -1.0, 6.6
ZOOM_SIDE, ZOOM_LEFT, ZOOM_TOP = 2.5, -1.2, 0.3
LEGEND_X = 1.65


def box(left, top, width, height, color=MUTED, stroke_width=2, fill_opacity=0.0):
    r = Rectangle(width=width, height=height, stroke_color=color, stroke_width=stroke_width)
    r.set_fill(color, fill_opacity)
    return r.move_to([left + width / 2, top - height / 2, 0])


def faint(start, end):
    return Line(start, end, color=MUTED, stroke_width=1).set_opacity(0.35)


def number(color):
    n = Integer(0, mob_class=Text, font_size=SIZE_BODY, color=color, digit_buff_per_font_unit=0.004)
    return n


class MatmulTilingLevels(LoopScene):
    def construct(self):
        heading = T("C = A × B, computed one tile of C at a time", size=SIZE_SMALL, color=MUTED)
        heading.move_to([-6.85, 3.5, 0], aligned_edge=LEFT)

        # ---- The three matrices, in the usual picture: A to the left of C, B above it ----
        c_box = box(C_LEFT, C_TOP, N * UNIT, M * UNIT)
        a_box = box(A_LEFT, C_TOP, K * UNIT, M * UNIT)
        b_box = box(C_LEFT, B_BOTTOM + K * UNIT, N * UNIT, K * UNIT)
        mid_x, mid_y = C_LEFT + SIDE, C_TOP - SIDE
        grid = VGroup(
            faint([mid_x, C_TOP, 0], [mid_x, C_TOP - M * UNIT, 0]), faint([C_LEFT, mid_y, 0], [C_LEFT + N * UNIT, mid_y, 0]),
            faint([A_LEFT, mid_y, 0], [A_LEFT + K * UNIT, mid_y, 0]), faint([mid_x, B_BOTTOM, 0], [mid_x, B_BOTTOM + K * UNIT, 0]),
            *[faint([A_LEFT + k * THIN, C_TOP, 0], [A_LEFT + k * THIN, C_TOP - M * UNIT, 0]) for k in range(1, STEPS)],
            *[faint([C_LEFT, B_BOTTOM + k * THIN, 0], [C_LEFT + N * UNIT, B_BOTTOM + k * THIN, 0]) for k in range(1, STEPS)],
        )
        labels = VGroup(
            T("A  128 × 64", size=SIZE_SMALL).move_to([A_LEFT + K * UNIT / 2, C_TOP - M * UNIT - 0.3, 0]),
            T("C  128 × 128", size=SIZE_SMALL).move_to([C_LEFT + N * UNIT / 2, C_TOP - M * UNIT - 0.3, 0]),
            T("B  64 × 128", size=SIZE_SMALL).move_to([C_LEFT + N * UNIT / 2, B_BOTTOM + K * UNIT + 0.3, 0]),
        )
        k_marks = VGroup(
            T("K →", size=SIZE_SMALL, color=MUTED).move_to([A_LEFT + K * UNIT / 2, C_TOP + 0.3, 0]),
            T("K ↓", size=SIZE_SMALL, color=MUTED).move_to([C_LEFT - 0.45, B_BOTTOM + K * UNIT / 2, 0]),
        )

        # ---- Counters ----
        rows = [(2.8, "values loaded from main memory", BAD), (2.25, "multiply-adds done", GOOD)]
        counter_labels, counters, anchors = VGroup(), [], []
        for y, text, color in rows:
            counter_labels.add(T(text, size=SIZE_SMALL, color=MUTED).move_to([PANEL_X, y, 0], aligned_edge=LEFT))
            n = number(color)
            n.move_to([NUMBER_X, y, 0], aligned_edge=RIGHT)
            counters.append(n)
            anchors.append([NUMBER_X, y, 0])
        loads, muls = counters

        self.add(heading, grid, a_box, b_box, c_box, labels, k_marks, counter_labels, loads, muls)
        self.mark_loop_start()
        self.wait(0.4)

        # ---- 1. One tile of C, and the strips it needs ----
        c_tile = box(C_LEFT, C_TOP, SIDE, SIDE, color=PRIMARY, stroke_width=3)
        a_strip = box(A_LEFT, C_TOP, K * UNIT, SIDE, color=PRIMARY, stroke_width=0, fill_opacity=0.38)
        b_strip = box(C_LEFT, B_BOTTOM + K * UNIT, SIDE, K * UNIT, color=PRIMARY, stroke_width=0, fill_opacity=0.38)
        self.say("One thread block owns one 64 × 64 tile of C")
        self.play(Create(c_tile), run_time=0.6)
        self.wait(0.4)
        self.say("It needs one strip of A and one strip of B")
        self.play(FadeIn(a_strip, shift=0.2 * RIGHT), FadeIn(b_strip, shift=0.2 * DOWN), run_time=0.6)
        self.wait(0.6)

        # ---- 2. Walk along K: load two thin tiles, multiply, repeat ----
        def thin_tiles(k):
            a = box(A_LEFT + k * THIN, C_TOP, THIN, SIDE, color=HOT, stroke_width=0, fill_opacity=0.95)
            b = box(C_LEFT, B_BOTTOM + K * UNIT - k * THIN, SIDE, THIN, color=HOT, stroke_width=0, fill_opacity=0.95)
            return a, b

        def keep_right(i):
            return UpdateFromFunc(counters[i], lambda m: m.move_to(anchors[i], aligned_edge=RIGHT))

        a_tile, b_tile = thin_tiles(0)
        self.say("Step along K: load a thin tile of each")
        for k in range(STEPS):
            slow = k < 2
            if k == 0:
                self.play(FadeIn(a_tile), FadeIn(b_tile), run_time=0.3)
            else:
                a_next, b_next = thin_tiles(k)
                self.play(a_tile.animate.move_to(a_next), b_tile.animate.move_to(b_next), run_time=0.3 if slow else 0.15)
            if k == 1:
                self.say("1,024 values in, 32,768 multiply-adds out")
            a_copy, b_copy = a_tile.copy(), b_tile.copy()
            self.add(a_copy, b_copy)
            self.play(a_copy.animate.stretch_to_fit_width(SIDE).move_to(c_tile).set_opacity(0),
                      b_copy.animate.stretch_to_fit_height(SIDE).move_to(c_tile).set_opacity(0),
                      c_tile.animate.set_fill(PRIMARY, 0.09 * (k + 1)),
                      keep_right(0), ChangeDecimalToValue(loads, LOADS_PER_STEP * (k + 1)),
                      keep_right(1), ChangeDecimalToValue(muls, MULS_PER_STEP * (k + 1)),
                      run_time=0.55 if slow else 0.32)
            self.remove(a_copy, b_copy)
            if slow:
                self.wait(0.3)
        self.play(FadeOut(a_tile), FadeOut(b_tile), run_time=0.3)

        ratio_label = T("multiply-adds per value loaded", size=SIZE_SMALL, color=MUTED).move_to([PANEL_X, 1.7, 0], aligned_edge=LEFT)
        ratio = T(str(MULS_PER_STEP // LOADS_PER_STEP), size=SIZE_BODY, color=HOT).move_to([NUMBER_X, 1.7, 0], aligned_edge=RIGHT)
        naive = T("naive kernel: 0.5", size=SIZE_SMALL, color=MUTED).move_to([NUMBER_X, 1.25, 0], aligned_edge=RIGHT)
        self.say("32 multiply-adds per value loaded. Naive: 0.5", HOT)
        self.play(FadeIn(ratio_label), FadeIn(ratio), FadeIn(naive), run_time=0.5)
        self.wait(1.4)

        # ---- 3. The same idea at two smaller sizes ----
        zoom = box(ZOOM_LEFT, ZOOM_TOP, ZOOM_SIDE, ZOOM_SIDE, color=PRIMARY, stroke_width=3, fill_opacity=0.08)
        rays = VGroup(*[DashedLine(c_tile.get_corner(corner), zoom.get_corner(target), color=PRIMARY, stroke_width=1.5,
                                   dash_length=0.08).set_opacity(0.6)
                        for corner, target in ((UR, UL), (DR, DL))])
        half, quarter = ZOOM_SIDE / 2, ZOOM_SIDE / 8
        warp_grid = VGroup(faint([ZOOM_LEFT + half, ZOOM_TOP, 0], [ZOOM_LEFT + half, ZOOM_TOP - ZOOM_SIDE, 0]),
                           faint([ZOOM_LEFT, ZOOM_TOP - half, 0], [ZOOM_LEFT + ZOOM_SIDE, ZOOM_TOP - half, 0])).set_opacity(0.7)
        warp_tile = box(ZOOM_LEFT, ZOOM_TOP, half, half, color=VIOLET, stroke_width=3, fill_opacity=0.18)
        mma_grid = VGroup(*[faint([ZOOM_LEFT + i * quarter, ZOOM_TOP, 0], [ZOOM_LEFT + i * quarter, ZOOM_TOP - half, 0])
                            for i in range(1, 4)],
                          faint([ZOOM_LEFT, ZOOM_TOP - half / 2, 0], [ZOOM_LEFT + half, ZOOM_TOP - half / 2, 0])).set_opacity(0.7)
        mma_tile = box(ZOOM_LEFT, ZOOM_TOP, quarter, half / 2, color=GOOD, stroke_width=2.5, fill_opacity=0.7)

        def legend(row, title, move, color):
            y = ZOOM_TOP - 0.4 - row * 0.85
            swatch = Square(0.2, stroke_width=0).set_fill(color, 1).move_to([LEGEND_X + 0.1, y, 0])
            first = T(title, size=SIZE_SMALL, color=color).move_to([LEGEND_X + 0.4, y, 0], aligned_edge=LEFT)
            second = T(move, size=SIZE_SMALL, color=MUTED).move_to([LEGEND_X + 0.4, y - 0.32, 0], aligned_edge=LEFT)
            return VGroup(swatch, first, second)

        entries = [legend(0, "block tile  64 × 64", "main memory → shared memory", PRIMARY),
                   legend(1, "warp tile  32 × 32", "shared memory → registers", VIOLET),
                   legend(2, "instruction tile  16 × 8", "registers → tensor cores", GOOD)]

        self.say("The same trick repeats at two smaller sizes")
        self.play(ReplacementTransform(c_tile.copy().set_fill(opacity=0.08), zoom), Create(rays), FadeIn(entries[0]),
                  run_time=0.8)
        self.wait(0.5)
        self.play(FadeIn(warp_grid), FadeIn(warp_tile), FadeIn(entries[1]), run_time=0.6)
        self.wait(0.7)
        self.play(FadeIn(mma_grid), FadeIn(mma_tile), FadeIn(entries[2]), run_time=0.6)
        self.wait(0.7)
        self.say("Each level reuses data held in faster memory", HOT)
        self.loop_back(hold=2.0)
