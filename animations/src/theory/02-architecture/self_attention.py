"""Self-attention: score, mask, normalise, blend, on the note's 4 x 4 example.

Embedded in theory/02-architecture/self-attention.md
Render with:  python animations/render.py self-attention-score-mask-blend
"""

import numpy as np

from common.style import *

TOKENS = ["The", "cat", "sat", "on"]     # names for the four rows of X; the weights are random


def note_example():
    """The note's runnable example (seed 2), returning scores, weights, values and outputs."""
    rng = np.random.default_rng(2)
    n, d = 4, 8
    X = rng.normal(size=(n, d))
    Wq, Wk, Wv = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(3))
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    scores = Q @ K.T / np.sqrt(d)
    masked = np.where(np.triu(np.ones((n, n), dtype=bool), k=1), -np.inf, scores)
    e = np.exp(masked - masked.max(axis=-1, keepdims=True))
    A = e / e.sum(axis=-1, keepdims=True)
    return scores, A, V, A @ V


SCORES, WEIGHTS, VALUES, OUTPUT = note_example()
N = len(TOKENS)

CW, CH = 1.35, 1.0                  # one cell of the score table
GRID_LEFT, GRID_TOP = -5.45, 2.05   # top-left corner of the table
NUM_SIZE = 24

STRIP_LEFT, SW, SH = 2.2, 0.38, 0.6      # value strips on the right: 8 cells of SW x SH
STRIP_TOP, STRIP_PITCH = 1.85, 1.0       # strip i sits level with row i of the table
V_LO, V_HI = float(min(VALUES.min(), OUTPUT.min())), float(max(VALUES.max(), OUTPUT.max()))
DARK_BLUE = "#22343A"


def cell_centre(r, c):
    return np.array([GRID_LEFT + CW * (c + 0.5), GRID_TOP - CH * (r + 0.5), 0])


def number(value, r, c, color=INK):
    text = value if isinstance(value, str) else f"{value:.2f}"
    return T(text, size=NUM_SIZE, color=color).move_to(cell_centre(r, c))


def strip(vector, y):
    """A value vector as a row of 8 cells; brighter blue means a larger number."""
    cells = VGroup()
    for j, v in enumerate(vector):
        shade = interpolate_color(ManimColor(DARK_BLUE), ManimColor(PRIMARY), (v - V_LO) / (V_HI - V_LO))
        sq = Rectangle(width=SW, height=SH, stroke_color=BG, stroke_width=1.5).set_fill(shade, 1.0)
        sq.move_to([STRIP_LEFT + SW * (j + 0.5), y, 0])
        cells.add(sq)
    return cells


class SelfAttentionScoreMaskBlend(LoopScene):
    def construct(self):
        # ---- Opening picture: an empty table, queries down the side, keys along the top ----
        boxes = [[cell(CW - 0.08, CH - 0.08, color=MUTED, stroke_width=1.5).move_to(cell_centre(r, c))
                  for c in range(N)] for r in range(N)]
        row_labels, col_labels = VGroup(), VGroup()
        for i, word in enumerate(TOKENS):
            row_slot = Rectangle(width=1.0, height=CH).move_to(cell_centre(i, 0) + LEFT * (CW / 2 + 0.6))
            col_slot = Rectangle(width=CW, height=0.5).move_to(cell_centre(0, i) + UP * (CH / 2 + 0.3))
            row_labels.add(label_in(row_slot, word, color=PRIMARY))
            col_labels.add(label_in(col_slot, word, color=GOOD))
        queries = T("queries", size=SIZE_SMALL, color=MUTED).move_to(
            [row_labels.get_center()[0], col_labels.get_center()[1], 0])
        keys = T("keys", size=SIZE_SMALL, color=MUTED).next_to(col_labels, UP, buff=0.22)
        grid = VGroup(*[b for row in boxes for b in row])
        self.add(grid, row_labels, col_labels, queries, keys)
        self.mark_loop_start()
        self.wait(0.6)

        future = [(r, c) for r in range(N) for c in range(N) if c > r]

        # ---- 1. Score: every query against every key ----
        self.say("Score each query against each key")
        nums = [[number(SCORES[r, c], r, c) for c in range(N)] for r in range(N)]
        for r in range(N):
            self.play(row_labels[r].animate.set_color(HOT),
                      LaggedStart(*[FadeIn(nums[r][c], shift=0.12 * RIGHT) for c in range(N)], lag_ratio=0.2),
                      run_time=0.6)
            self.play(row_labels[r].animate.set_color(PRIMARY), run_time=0.15)
        self.wait(0.5)

        # ---- 2. Mask: hide the future ----
        self.say("Mask: no looking at later tokens", BAD)
        minus_inf = {rc: number("-inf", *rc, color=BAD) for rc in future}
        self.play(LaggedStart(*[AnimationGroup(boxes[r][c].animate.set_stroke(BAD, 2.5).set_fill(BAD, 0.18),
                                               FadeOut(nums[r][c]), FadeIn(minus_inf[(r, c)]))
                                for r, c in future], lag_ratio=0.15), run_time=1.3)
        self.wait(0.7)

        # ---- 3. Normalise: softmax along each row ----
        self.say("Softmax: each row becomes weights")
        weights = [[None] * N for _ in range(N)]
        ones = VGroup()
        for r in range(N):
            anims = []
            for c in range(N):
                w = WEIGHTS[r, c]
                old = minus_inf[(r, c)] if c > r else nums[r][c]
                if c > r:
                    weights[r][c] = number("0", r, c, color=MUTED)
                    anims.append(boxes[r][c].animate.set_stroke(MUTED, 1.5).set_fill(BAD, 0.0))
                else:
                    weights[r][c] = number(w, r, c)
                    anims.append(boxes[r][c].animate.set_stroke(PRIMARY, 2).set_fill(PRIMARY, 0.06 + 0.44 * w))
                anims += [FadeOut(old), FadeIn(weights[r][c])]
            one = T("= 1", size=NUM_SIZE, color=GOOD).move_to(cell_centre(r, N - 1) + RIGHT * (CW / 2 + 0.5))
            ones.add(one)
            self.play(*anims, FadeIn(one, shift=0.12 * RIGHT), run_time=0.6)
        self.wait(0.9)

        # ---- 4. Blend: the last token's output is a weighted mix of the value vectors ----
        last = N - 1
        self.say("Blend the values with those weights")
        frame = SurroundingRectangle(VGroup(*boxes[last]), color=HOT, buff=0.06, stroke_width=3, corner_radius=0.1)
        # Dim the other rows. Scale each box's own fill, so the empty masked cells stay empty.
        dim = [weights[r][c].animate.set_opacity(0.3) for r in range(last) for c in range(N)]
        dim += [boxes[r][c].animate.set_stroke(opacity=0.3).set_fill(opacity=0.3 * boxes[r][c].get_fill_opacity())
                for r in range(last) for c in range(N)]
        self.play(FadeOut(ones), Create(frame), row_labels[last].animate.set_color(HOT), *dim,
                  *[row_labels[r].animate.set_opacity(0.3) for r in range(last)], run_time=0.7)

        strips = VGroup(*[strip(VALUES[i], STRIP_TOP - SH / 2 - STRIP_PITCH * i) for i in range(N)])
        names = VGroup()
        for i, word in enumerate(TOKENS):
            slot = Rectangle(width=0.9, height=SH).move_to(strips[i]).align_to([STRIP_LEFT - 0.2, 0, 0], RIGHT)
            names.add(label_in(slot, word, color=GOOD))
        heading = T("value vectors", size=SIZE_SMALL, color=MUTED).next_to(strips[0], UP, buff=0.3)
        self.play(FadeIn(heading), LaggedStart(*[FadeIn(VGroup(names[i], strips[i]), shift=0.15 * LEFT)
                                                 for i in range(N)], lag_ratio=0.15), run_time=0.9)

        factors = VGroup(*[T(f"x {WEIGHTS[last, i]:.2f}", size=NUM_SIZE, color=HOT)
                           .next_to(strips[i], RIGHT, buff=0.25) for i in range(N)])
        self.play(LaggedStart(*[TransformFromCopy(weights[last][i], factors[i]) for i in range(N)],
                              lag_ratio=0.15), run_time=1.1)
        self.wait(0.4)

        # Each strip is squashed to its weight. The weights sum to 1, so the slices stack into one strip.
        out_y = STRIP_TOP - SH / 2 - STRIP_PITCH * (N - 1) - 0.95
        rule = Line([STRIP_LEFT - 1.1, out_y + SH / 2 + 0.17, 0], [STRIP_LEFT + 8 * SW + 1.45, out_y + SH / 2 + 0.17, 0],
                    color=MUTED, stroke_width=2)
        out_slot = Rectangle(width=0.9, height=SH).move_to([0, out_y, 0]).align_to([STRIP_LEFT - 0.2, 0, 0], RIGHT)
        out_name = label_in(out_slot, "on", color=HOT)
        out_note = T("output", size=SIZE_SMALL, color=MUTED).move_to(
            [factors.get_center()[0], out_y, 0])
        slices, top = VGroup(), out_y + SH / 2
        for i in range(N):
            h = SH * WEIGHTS[last, i]
            piece = strips[i].copy()
            piece.generate_target()
            piece.target.stretch_to_fit_height(h).move_to([strips[i].get_center()[0], top - h / 2, 0])
            top -= h
            slices.add(piece)
        self.play(Create(rule), FadeIn(out_name), FadeIn(out_note), run_time=0.4)
        self.play(LaggedStart(*[MoveToTarget(p) for p in slices], lag_ratio=0.2), run_time=1.6)
        blended = strip(OUTPUT[last], out_y)
        self.play(FadeOut(slices), FadeIn(blended), run_time=0.6)

        self.say("Each output: a weighted mix of the past", HOT)
        self.loop_back()
