"""The feed-forward layer: widen the vector, switch part of it off, narrow it again.

FeedForwardExpandContract: one token's vector x (width D) is multiplied by W1 into a hidden vector
four times as wide, ReLU sets every negative entry to zero, and W2 brings the result back to
width D. Then the activation is taken away: the negative entries come back, the output changes,
and the two matrices fold into the single matrix W2 W1, which gives exactly that output.

The drawing uses D = 4 and a hidden width of 16. The 2017 transformer used 512 and 2,048, as the
note says. The entries of x, W1 and W2 are illustrative, drawn from a fixed random seed; every
cell shown is computed from them, and the single-matrix result is checked against the two-step
one below.

Embedded in theory/02-architecture/feed-forward-and-activations.md
Render with:  python animations/render.py feed-forward-expand-contract
"""

import numpy as np

from common.style import *

D_IN, D_HID = 4, 16
_rng = np.random.default_rng(3)
X = np.array([0.9, -0.6, 0.4, -1.1])                          # illustrative input vector
W1 = _rng.normal(size=(D_HID, D_IN)) * 0.7                     # illustrative weights
W2 = _rng.normal(size=(D_IN, D_HID)) * 0.5
HIDDEN = W1 @ X
ACTIVE = np.maximum(HIDDEN, 0)                                 # ReLU
OUT = W2 @ ACTIVE                                              # the layer's output
OUT_LINEAR = W2 @ HIDDEN                                       # the output with no activation
assert np.allclose(OUT_LINEAR, (W2 @ W1) @ X)                  # two matrices in a row are one matrix
assert 5 <= int((HIDDEN < 0).sum()) <= 11                      # a fair share of the hidden entries is negative
assert np.abs(OUT - OUT_LINEAR).max() > 0.5                    # and removing ReLU visibly changes the output

CELL_W, CELL_H = 0.56, 0.5
X_Y, HID_Y, OUT_Y, MID_X = 2.75, 0.75, -1.25, 1.2
NEG, ZERO = "#C4564C", "#3A3A3A"


def colour(v):
    """Blue for positive, red for negative, grey for zero; the stronger shade for larger sizes."""
    if abs(v) < 1e-9:
        return ManimColor(ZERO)
    strong = abs(v) > 0.8
    if v > 0:
        return ManimColor(PRIMARY) if strong else interpolate_color(ManimColor(DARK_BLUE), ManimColor(PRIMARY), 0.5)
    return ManimColor(BAD) if strong else interpolate_color(ManimColor(ZERO), ManimColor(NEG), 0.75)


def row(values, y):
    cells = VGroup(*[Rectangle(width=CELL_W, height=CELL_H, stroke_color=BG, stroke_width=2).set_fill(colour(v), 1.0)
                     for v in values]).arrange(RIGHT, buff=0)
    return cells.move_to([MID_X, y, 0])


def funnel(top, bottom, colour_=MUTED):
    """A four-sided shape joining the bottom edge of one row to the top edge of another."""
    shape = Polygon(top.get_corner(DL) + DOWN * 0.1, top.get_corner(DR) + DOWN * 0.1,
                    bottom.get_corner(UR) + UP * 0.1, bottom.get_corner(UL) + UP * 0.1,
                    stroke_color=colour_, stroke_width=2.5)
    return shape.set_fill(colour_, 0.12)


class FeedForwardExpandContract(LoopScene):
    def construct(self):
        x_row = row(X, X_Y)
        hid_slots = row(np.zeros(D_HID), HID_Y)
        out_slots = row(np.zeros(D_IN), OUT_Y)
        expand, contract = funnel(x_row, hid_slots), funnel(hid_slots, out_slots)
        w1 = T("W1", size=SIZE_LABEL).move_to(expand)
        w2 = T("W2", size=SIZE_LABEL).move_to(contract)

        def side(text, y, colour_=INK):
            return T(text, size=SIZE_SMALL, color=colour_).move_to([-6.75, y, 0], aligned_edge=LEFT)

        left = hid_slots.get_left()[0]
        tags = VGroup(side("input x", X_Y + 0.17), side("D numbers", X_Y - 0.17, MUTED),
                      side("hidden", HID_Y + 0.17), side("4D numbers", HID_Y - 0.17, MUTED),
                      side("output", OUT_Y + 0.17), side("D numbers", OUT_Y - 0.17, MUTED))
        for tag in tags:
            assert tag.get_right()[0] < left - 0.2
        key = VGroup()
        for text, c in (("positive", PRIMARY), ("negative", BAD), ("zero", ZERO)):
            swatch = Square(0.22, stroke_width=0).set_fill(c, 1.0)
            key.add(VGroup(swatch, T(text, size=SIZE_SMALL, color=MUTED)).arrange(RIGHT, buff=0.12))
        key.arrange(RIGHT, buff=0.45).move_to([MID_X, -2.35, 0])
        self.add(x_row, hid_slots, out_slots, expand, contract, w1, w2, tags, key)
        self.mark_loop_start()
        self.wait(0.5)

        # ---- 1. Expand ----
        self.say("Expand: W1 widens the vector four times")
        hidden = row(HIDDEN, HID_Y)
        self.play(expand.animate.set_stroke(HOT).set_fill(HOT, 0.2), run_time=0.3)
        self.play(LaggedStart(*[FadeIn(c, shift=DOWN * 0.25) for c in hidden], lag_ratio=0.05), run_time=1.3)
        self.play(expand.animate.set_stroke(MUTED).set_fill(MUTED, 0.12), run_time=0.3)
        self.wait(0.4)

        # ---- 2. Activate ----
        self.say("Activate: ReLU sets the negatives to zero")
        negative = [i for i in range(D_HID) if HIDDEN[i] < 0]
        self.play(*[hidden[i].animate.set_fill(ManimColor(ZERO)) for i in negative], run_time=0.9)
        self.wait(0.7)

        # ---- 3. Contract ----
        self.say("Contract: W2 brings it back to width D")
        out = row(OUT, OUT_Y)
        self.play(contract.animate.set_stroke(HOT).set_fill(HOT, 0.2), run_time=0.3)
        self.play(LaggedStart(*[FadeIn(c, shift=DOWN * 0.25) for c in out], lag_ratio=0.12), run_time=0.9)
        self.play(contract.animate.set_stroke(MUTED).set_fill(MUTED, 0.12), run_time=0.3)
        self.wait(0.9)

        # ---- 4. Without the activation ----
        self.say("Now take the activation away", BAD)
        self.play(*[hidden[i].animate.set_fill(colour(HIDDEN[i])) for i in negative],
                  *[out[i].animate.set_fill(colour(OUT_LINEAR[i])) for i in range(D_IN)], run_time=0.9)
        self.wait(0.7)

        self.say("Two matrices in a row are one matrix", HOT)
        single = Polygon(x_row.get_corner(DL) + DOWN * 0.1, x_row.get_corner(DR) + DOWN * 0.1,
                         out_slots.get_corner(UR) + UP * 0.1, out_slots.get_corner(UL) + UP * 0.1,
                         stroke_color=HOT, stroke_width=2.5).set_fill(HOT, 0.14)
        merged = VGroup(T("W2 W1", size=SIZE_LABEL, color=HOT), T("D × D", size=SIZE_SMALL, color=HOT)).arrange(DOWN, buff=0.12).move_to(single)
        ghost_a, ghost_b = expand.copy(), contract.copy()
        self.add(ghost_a, ghost_b)
        expand.set_opacity(0), contract.set_opacity(0)
        self.play(FadeOut(hidden), hid_slots.animate.set_opacity(0), w1.animate.set_opacity(0), w2.animate.set_opacity(0),
                  tags[2].animate.set_opacity(0), tags[3].animate.set_opacity(0),
                  ReplacementTransform(ghost_a, single), FadeOut(ghost_b), run_time=1.2)
        self.play(FadeIn(merged), run_time=0.4)
        self.wait(0.6)
        self.say("Same output: the extra width bought nothing")
        self.play(Indicate(out, color=HOT, scale_factor=1.1), run_time=0.8)
        self.loop_back(hold=1.6)
