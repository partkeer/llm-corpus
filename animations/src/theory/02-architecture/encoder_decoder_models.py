"""Full mask against causal mask: which outputs notice when the last token changes.

MaskFullVsCausal: the note's test on five positions. Each grid is an attention mask: row t says
which inputs output t may see. The encoder's mask is full; the decoder's is a lower triangle.
The last input token is swapped. In the encoder every row can see it, so all five outputs change
(1 1 1 1 1). In the decoder only the last row can, so only the last output changes (0 0 0 0 1).
The four outputs that did not change are what a KV cache keeps.

The two rows of ones and zeros are the note's printed output; the scene runs the note's code and
checks them. The words are only names for the five positions.

Embedded in theory/02-architecture/encoder-decoder-models.md
Render with:  python animations/render.py mask-full-vs-causal
"""

import numpy as np

from common.style import *

WORDS, NEW_WORD = ["the", "cat", "sat", "on", "it"], "me"
T_LEN = 5


def note_example():
    """The note's code: one attention head, a full and a causal mask, and a change to the last token."""
    rng = np.random.default_rng(0)
    T_, d = 5, 8

    def attention(x_q, x_kv, mask):
        Wq, Wk, Wv = (np.random.default_rng(s).normal(size=(d, d)) / np.sqrt(d) for s in (1, 2, 3))
        scores = (x_q @ Wq) @ (x_kv @ Wk).T / np.sqrt(d)
        scores = np.where(mask, scores, -np.inf)
        w = np.exp(scores - scores.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
        return w @ (x_kv @ Wv)

    full = np.ones((T_, T_), dtype=bool)
    causal = np.tril(full)
    x = rng.normal(size=(T_, d)); x2 = x.copy(); x2[-1] += 1.0
    changed = {name: (np.abs(attention(x, x, mask) - attention(x2, x2, mask)).max(-1) > 1e-9).astype(int)
               for name, mask in (("encoder", full), ("decoder", causal))}
    return full, causal, changed


FULL, CAUSAL, CHANGED = note_example()
assert list(CHANGED["encoder"]) == [1, 1, 1, 1, 1] and list(CHANGED["decoder"]) == [0, 0, 0, 0, 1]   # the note's output

CELL = 0.72
GRID_TOP = 1.6
PANELS = {"encoder": -4.65, "decoder": 1.95}          # x of each grid's centre


class Panel:
    """One mask grid with its inputs along the top and its outputs down the right-hand side."""

    def __init__(self, x, mask, changed, title):
        self.mask, self.changed = mask, changed
        left = x - CELL * T_LEN / 2
        self.at = lambda r, c: np.array([left + CELL * (c + 0.5), GRID_TOP - CELL * (r + 0.5), 0])
        self.cells = [[Square(CELL - 0.06, stroke_color=PRIMARY if mask[r, c] else MUTED, stroke_width=1.5)
                       .set_fill(PRIMARY, 0.55 if mask[r, c] else 0.0).set_stroke(opacity=1.0 if mask[r, c] else 0.5)
                       .move_to(self.at(r, c)) for c in range(T_LEN)] for r in range(T_LEN)]
        self.grid = VGroup(*[sq for row in self.cells for sq in row])
        self.title = T(title, size=SIZE_LABEL).move_to([x, GRID_TOP + 1.5, 0])
        self.words = VGroup(*[label_in(Rectangle(width=CELL, height=0.4).move_to(self.at(0, c) + UP * (CELL / 2 + 0.3)),
                                       w, size=SIZE_SMALL) for c, w in enumerate(WORDS)])
        out_x = left + CELL * T_LEN + 0.6
        self.outputs = VGroup(*[cell(0.66, CELL - 0.18, stroke_width=2).move_to([out_x, self.at(r, 0)[1], 0])
                                for r in range(T_LEN)])
        self.outputs_name = T("outputs", size=SIZE_SMALL, color=MUTED).move_to([out_x - 0.3, self.words.get_center()[1], 0],
                                                                               aligned_edge=LEFT)
        self.flags = VGroup(*[T(str(v), size=SIZE_LABEL, color=HOT if v else MUTED)
                              .move_to([out_x + 0.75, self.at(r, 0)[1], 0]) for r, v in enumerate(changed)])
        self.new_word = label_in(Rectangle(width=CELL, height=0.4).move_to(self.words[-1]), NEW_WORD, size=SIZE_SMALL,
                                 color=HOT)
        self.opening = VGroup(self.grid, self.title, self.words, self.outputs, self.outputs_name)

    def row_frame(self, r):
        return Rectangle(width=CELL * T_LEN + 0.04, height=CELL + 0.02, color=HOT, stroke_width=3).move_to(
            (self.at(r, 0) + self.at(r, T_LEN - 1)) / 2)


class MaskFullVsCausal(LoopScene):
    def construct(self):
        enc = Panel(PANELS["encoder"], FULL, CHANGED["encoder"], "encoder: full mask")
        dec = Panel(PANELS["decoder"], CAUSAL, CHANGED["decoder"], "decoder: causal mask")
        self.add(enc.opening, dec.opening)
        self.mark_loop_start()
        self.wait(0.6)

        # ---- 1. How to read a mask ----
        self.say("Each row: the inputs one output may see")
        frames = [p.row_frame(2) for p in (enc, dec)]
        self.play(*[Create(f) for f in frames], *[p.outputs[2].animate.set_stroke(HOT, 3) for p in (enc, dec)], run_time=0.5)
        self.wait(1.0)
        self.say("Encoder: all of them. Decoder: none after it")
        self.wait(1.2)
        self.play(*[FadeOut(f) for f in frames], *[p.outputs[2].animate.set_stroke(MUTED, 2) for p in (enc, dec)],
                  run_time=0.3)

        # ---- 2. Change the last input ----
        self.say("Change only the last input token")
        last = T_LEN - 1
        self.play(*[FadeOut(p.words[last], shift=0.15 * UP) for p in (enc, dec)],
                  *[FadeIn(p.new_word, shift=0.15 * UP) for p in (enc, dec)], run_time=0.5)
        column = [[p.cells[r][last] for r in range(T_LEN)] for p in (enc, dec)]
        self.play(*[sq.animate.set_stroke(HOT, 3, opacity=1).set_fill(HOT, 0.55 if p.mask[r, last] else 0.0)
                    for p, col in zip((enc, dec), column) for r, sq in enumerate(col)], run_time=0.5)
        self.wait(0.6)

        # ---- 3. Encoder: every row sees the last column ----
        self.say("Encoder: every row sees it, so all five change")
        heading = [T("changed?", size=SIZE_SMALL, color=MUTED).move_to(
            [p.flags.get_center()[0] + 0.25, p.words.get_center()[1] + 0.42, 0]) for p in (enc, dec)]
        self.play(FadeIn(heading[0]), LaggedStart(*[AnimationGroup(enc.outputs[r].animate.set_stroke(HOT, 3).set_fill(HOT, 0.4),
                                                                   FadeIn(enc.flags[r], shift=0.1 * RIGHT))
                                                    for r in range(T_LEN)], lag_ratio=0.25), run_time=1.2)
        self.wait(0.7)

        # ---- 4. Decoder: only the last row does ----
        self.say("Decoder: only the last row sees it")
        self.play(FadeIn(heading[1]), dec.outputs[last].animate.set_stroke(HOT, 3).set_fill(HOT, 0.4),
                  LaggedStart(*[FadeIn(dec.flags[r], shift=0.1 * RIGHT) for r in range(T_LEN)], lag_ratio=0.25),
                  run_time=1.2)
        self.wait(0.7)

        # ---- 5. What did not change can be kept ----
        self.say("Four outputs are unchanged: a KV cache keeps them", GOOD)
        kept = VGroup(*[dec.outputs[r] for r in range(last)])
        brace_x = dec.flags.get_center()[0] + 0.55
        bracket = VMobject(color=GOOD, stroke_width=3).set_points_as_corners(
            [[brace_x, dec.at(0, 0)[1] + 0.22, 0], [brace_x + 0.15, dec.at(0, 0)[1] + 0.22, 0],
             [brace_x + 0.15, dec.at(last - 1, 0)[1] - 0.22, 0], [brace_x, dec.at(last - 1, 0)[1] - 0.22, 0]])
        cached = T("cached", size=SIZE_SMALL, color=GOOD).next_to(bracket, RIGHT, buff=0.15)
        self.play(*[b.animate.set_stroke(GOOD, 3).set_fill(GOOD, 0.4) for b in kept],
                  *[dec.flags[r].animate.set_color(GOOD) for r in range(last)], Create(bracket), FadeIn(cached), run_time=0.7)
        self.loop_back(hold=2.4)
