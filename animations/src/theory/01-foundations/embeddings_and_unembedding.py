"""Embedding and unembedding: a lookup going in, one dot product per token coming out.

EmbeddingLookupAndUnembed: the note's small example, six tokens and width four. Going in, token
id 3 picks row 3 of the table W_E and that row is the input vector. Coming out, the final vector
h is dotted with every row of W_U, giving one score (logit) per token; the row most aligned with
h scores highest. Both tables have one row per token and the same width, so with weight tying a
single table does both jobs.

W_E, W_U and h are the arrays the note's code draws (seed 0), and the six logits are W_U @ h from
the same code. The note does not print them. Brighter blue means a larger number.

Embedded in theory/01-foundations/embeddings-and-unembedding.md
Render with:  python animations/render.py embedding-lookup-and-unembed
"""

import numpy as np

from common.style import *


def note_example():
    """The first two parts of the note's runnable check, returning the arrays it builds."""
    rng = np.random.default_rng(0)
    V, d = 6, 4
    W_E = rng.normal(size=(V, d))
    ids = np.array([3, 1, 3])
    assert np.allclose(W_E[ids], np.eye(V)[ids] @ W_E)          # the note's first printed line
    W_U = rng.normal(size=(V, d))
    h = rng.normal(size=d)
    logits = W_U @ h
    assert logits.shape == (V,) and np.isclose(logits[2], W_U[2] @ h)   # the note's second printed line
    return W_E, W_U, h, logits, int(ids[0])


W_E, W_U, H, LOGITS, TOKEN = note_example()
V, D = W_E.shape
LOW, HIGH = float(min(W_E.min(), W_U.min(), H.min())), float(max(W_E.max(), W_U.max(), H.max()))
BEST = int(LOGITS.argmax())

CW, CH = 0.6, 0.5
TABLE_TOP = 1.7
E_X, U_X, MID_X = -4.1, 2.5, -0.95          # centres of the two tables and of the column between them
MERGED_X = 0.0


def table(values, x):
    rows = VGroup(*[strip(row, LOW, HIGH, CW, CH) for row in values]).arrange(DOWN, buff=0)
    return rows.move_to([x, TABLE_TOP - CH * V / 2, 0])


def row_ids(x):
    return VGroup(*[T(str(i), size=SIZE_SMALL, color=MUTED).move_to([x, TABLE_TOP - CH * (i + 0.5), 0]) for i in range(V)])


class EmbeddingLookupAndUnembed(LoopScene):
    def construct(self):
        # ---- Opening picture: the two tables, each with one row per token ----
        w_e, w_u = table(W_E, E_X), table(W_U, U_X)
        e_ids, u_ids = row_ids(E_X - CW * D / 2 - 0.3), row_ids(U_X - CW * D / 2 - 0.3)
        e_name = T("W_E: embedding", size=SIZE_LABEL).move_to([E_X, TABLE_TOP + 0.7, 0])
        u_name = T("W_U: unembedding", size=SIZE_LABEL).move_to([U_X, TABLE_TOP + 0.7, 0])
        e_size = T("6 tokens × 4 numbers", size=SIZE_SMALL, color=MUTED).move_to([E_X, TABLE_TOP - 3.4, 0])
        u_size = T("6 tokens × 4 numbers", size=SIZE_SMALL, color=MUTED).move_to([U_X, TABLE_TOP - 3.4, 0])
        self.add(w_e, w_u, e_ids, u_ids, e_name, u_name, e_size, u_size)
        self.mark_loop_start()
        self.wait(0.6)

        # ---- 1. Going in: a token id picks one row ----
        self.say("Going in: token id 3 picks row 3")
        row_y = w_e[TOKEN].get_center()[1]
        chip_box = cell(0.95, 0.5, color=HOT, fill_opacity=0.12).move_to([E_X - CW * D / 2 - 1.1, TABLE_TOP + 0.1, 0])
        chip = VGroup(chip_box, label_in(chip_box, "id 3", size=SIZE_SMALL, color=HOT))
        frame = Rectangle(width=CW * D + 0.08, height=CH + 0.06, color=HOT, stroke_width=4).move_to(w_e[TOKEN])
        self.play(FadeIn(chip, shift=0.15 * DOWN), run_time=0.3)
        self.play(chip.animate.move_to([chip_box.get_center()[0], row_y, 0]), run_time=0.7)
        self.play(Create(frame), e_ids[TOKEN].animate.set_color(HOT), run_time=0.3)

        x_vec = w_e[TOKEN].copy()
        x_name = T("input vector", size=SIZE_SMALL, color=MUTED).move_to([MID_X, TABLE_TOP + 0.25, 0])
        self.add(x_vec)
        self.play(x_vec.animate.move_to([MID_X, TABLE_TOP - 0.3, 0]), run_time=0.7)
        self.play(FadeIn(x_name), FadeOut(chip), run_time=0.3)
        self.wait(0.9)

        # ---- 2. The layers turn it into a final vector ----
        self.say("The layers turn it into a final vector h")
        layers = cell(CW * D, 0.8, color=MUTED, fill_opacity=0.1).move_to([MID_X, TABLE_TOP - 1.5, 0])
        layers_name = label_in(layers, "the layers", size=SIZE_SMALL, color=MUTED)
        h_vec = strip(H, LOW, HIGH, CW, CH).move_to([MID_X, TABLE_TOP - 2.7, 0])
        h_name = T("final vector h", size=SIZE_SMALL, color=MUTED).move_to([MID_X, TABLE_TOP - 3.25, 0])
        arrow_in = Arrow(x_vec.get_bottom(), layers.get_top(), buff=0.08, color=MUTED, stroke_width=3,
                         max_tip_length_to_length_ratio=0.3)
        arrow_out = Arrow(layers.get_bottom(), h_vec.get_top(), buff=0.08, color=MUTED, stroke_width=3,
                          max_tip_length_to_length_ratio=0.3)
        self.play(FadeIn(layers), FadeIn(layers_name), GrowArrow(arrow_in), FadeOut(frame),
                  e_ids[TOKEN].animate.set_color(MUTED), run_time=0.5)
        self.play(GrowArrow(arrow_out), FadeIn(h_vec, shift=0.2 * DOWN), FadeIn(h_name), run_time=0.6)
        self.wait(0.9)

        # ---- 3. Coming out: h against every row ----
        self.say("Coming out: h is dotted with every row")
        h_frame = Rectangle(width=CW * D + 0.08, height=CH + 0.06, color=HOT, stroke_width=4).move_to(h_vec)
        sweep = Rectangle(width=CW * D + 0.08, height=CH + 0.06, color=HOT, stroke_width=4).move_to(w_u[0])
        logit_x = U_X + CW * D / 2 + 0.85
        logit_name = T("logits", size=SIZE_SMALL, color=MUTED).move_to([logit_x, TABLE_TOP + 0.3, 0])
        logits = VGroup(*[T(f"{z:.2f}".replace("-", "−"), size=SIZE_SMALL).move_to(
            [logit_x + 0.42, w_u[i].get_center()[1], 0], aligned_edge=RIGHT) for i, z in enumerate(LOGITS)])
        self.play(Create(h_frame), FadeIn(sweep), FadeIn(logit_name), run_time=0.4)
        for i in range(V):
            if i:
                self.play(sweep.animate.move_to(w_u[i]), run_time=0.25)
            self.play(FadeIn(logits[i], shift=0.12 * RIGHT), run_time=0.3)
        self.wait(0.3)

        # ---- 4. The best-aligned row wins ----
        self.say("The row most aligned with h scores highest", GOOD)
        self.play(sweep.animate.move_to(w_u[BEST]).set_stroke(GOOD), logits[BEST].animate.set_color(GOOD),
                  u_ids[BEST].animate.set_color(GOOD), FadeOut(h_frame), run_time=0.6)
        self.wait(1.4)

        # ---- 5. Weight tying: one table for both jobs ----
        self.say("Both tables have one row per token")
        middle = VGroup(x_vec, x_name, layers, layers_name, h_vec, h_name, arrow_in, arrow_out)
        self.play(FadeOut(middle), FadeOut(logits), FadeOut(logit_name), FadeOut(sweep),
                  u_ids[BEST].animate.set_color(MUTED), run_time=0.5)
        self.wait(0.8)
        self.say("Weight tying: one table does both jobs", GOOD)
        tied_name = T("W_E = W_U", size=SIZE_BODY, color=GOOD).move_to([MERGED_X, TABLE_TOP + 0.7, 0])
        tied_ids_x = MERGED_X - CW * D / 2 - 0.3
        target = table(W_E, MERGED_X)
        self.play(w_e.animate.move_to(target), e_ids.animate.set_x(tied_ids_x),
                  *[w_u[i][j].animate.move_to(target[i][j]).set_fill(target[i][j].get_fill_color(), 1.0)
                    for i in range(V) for j in range(D)],
                  u_ids.animate.set_x(tied_ids_x).set_opacity(0),
                  e_name.animate.move_to(tied_name).set_opacity(0), u_name.animate.move_to(tied_name).set_opacity(0),
                  e_size.animate.set_x(MERGED_X), u_size.animate.set_x(MERGED_X).set_opacity(0),
                  FadeIn(tied_name), run_time=1.2)
        outline = Rectangle(width=CW * D + 0.1, height=CH * V + 0.1, color=GOOD, stroke_width=4).move_to(target)
        ids_in = label_in(Rectangle(width=2, height=0.5).move_to([MERGED_X - CW * D / 2 - 1.9, TABLE_TOP - 1.5, 0]),
                          "token ids in", size=SIZE_SMALL, color=MUTED)
        logits_out = label_in(Rectangle(width=2, height=0.5).move_to([MERGED_X + CW * D / 2 + 1.6, TABLE_TOP - 1.5, 0]),
                              "logits out", size=SIZE_SMALL, color=MUTED)
        self.play(Create(outline), FadeIn(ids_in), FadeIn(logits_out), run_time=0.5)
        self.loop_back(hold=2.2)
