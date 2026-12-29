"""A forward pass: tokens become vectors, pass through one repeated block, and end as probabilities.

TransformerForwardPass: the steps of the note's "Step by step, with shapes". Four tokens are
embedded into a T x D table of numbers (drawn with T = 4 and D = 6), which then passes through
L = 3 layers. In the attention half of a layer, tokens read from earlier tokens. In the
feed-forward half, each token is processed alone. The table never changes shape. At the end
the last token's vector is unembedded into one probability per vocabulary token.

The sizes are small so that they can be drawn. The numbers in the cells and the heights of the
bars are illustrative: the note gives shapes, not values.

Embedded in theory/02-architecture/transformer-overview.md
Render with:  python animations/render.py transformer-forward-pass
"""

import numpy as np

from common.style import *

TOKENS = ["The", "cat", "sat", "on"]
N, D, L = len(TOKENS), 6, 3

# ---- Left: the model as a stack, read from bottom to top ----
STACK_X, ROW_W, ROW_H = -5.3, 2.6, 0.5
STACK_BOTTOM = -2.75

# ---- Middle: the T x D table, one column per token ----
PITCH, CW, CH = 1.3, 0.85, 0.45
COL_X0 = -2.85                       # centre of the first column
TABLE_BOTTOM = -0.6
TOKEN_Y = -1.22

# ---- Right: the output bars ----
BAR_LEFT, BAR_W, BAR_PITCH, BAR_MAX = 3.1, 0.3, 0.42, 2.7
PROBS = [0.06, 0.13, 0.04, 0.46, 0.09, 0.17, 0.05]      # illustrative; they sum to 1
BEST = PROBS.index(max(PROBS))

DARK_BLUE = "#22343A"


def shade(v):
    return interpolate_color(ManimColor(DARK_BLUE), ManimColor(PRIMARY), float(v))


def cell_centre(t, d):
    return np.array([COL_X0 + PITCH * t, TABLE_BOTTOM + CH * (D - d - 0.5), 0])


class TransformerForwardPass(LoopScene):
    def construct(self):
        rng = np.random.default_rng(0)
        stages = [rng.uniform(0.05, 1.0, size=(N, D)) for _ in range(1 + 2 * L)]

        # ---- The stack: embed, L x (attention, feed-forward), unembed ----
        names = ["embed"] + ["attention", "feed-forward"] * L + ["unembed"]
        rows, labels, y = [], VGroup(), STACK_BOTTOM
        for i, name in enumerate(names):
            box = cell(ROW_W, ROW_H, color=MUTED, stroke_width=1.5).move_to([STACK_X, y + ROW_H / 2, 0])
            rows.append(box)
            labels.add(label_in(box, name, size=SIZE_SMALL, color=MUTED))
            inside_layer = 1 <= i <= 2 * L and i % 2 == 1          # an attention row: its partner sits close above
            y += ROW_H + (0.05 if inside_layer else 0.22)
        layer_marks = VGroup()
        for k in range(L):
            pair = VGroup(rows[1 + 2 * k], rows[2 + 2 * k])
            mark = T(str(k + 1), size=SIZE_LABEL, color=MUTED).next_to(pair, LEFT, buff=0.16)
            layer_marks.add(mark)
        stack = VGroup(*rows)
        heading = T("one block, 3 times", size=SIZE_SMALL, color=MUTED).next_to(stack, UP, buff=0.25)

        # ---- The table of numbers, empty at the start, and the tokens under it ----
        cells = [[Rectangle(width=CW, height=CH, stroke_color=MUTED, stroke_width=1.5)
                  .set_fill(shade(0), 0.0).move_to(cell_centre(t, d)) for d in range(D)] for t in range(N)]
        columns = [VGroup(*cells[t]) for t in range(N)]
        tokens = VGroup()
        for t, word in enumerate(TOKENS):
            slot = cell(1.1, 0.56, color=PRIMARY, stroke_width=2).move_to([COL_X0 + PITCH * t, TOKEN_Y, 0])
            tokens.add(VGroup(slot, label_in(slot, word, size=SIZE_LABEL)))
        shape = T("shape: T × D", size=SIZE_LABEL, color=MUTED).move_to(
            [COL_X0 + PITCH * (N - 1) / 2, TOKEN_Y - 0.8, 0])

        self.add(stack, labels, layer_marks, heading, *columns, tokens, shape)
        self.mark_loop_start()
        self.wait(0.6)

        def focus(i, previous=None, run_time=0.35):
            """Light up row i of the stack and return the animations that do it."""
            anims = [rows[i].animate.set_stroke(HOT, 3).set_fill(HOT, 0.15), labels[i].animate.set_color(HOT)]
            if previous is not None:
                anims += [rows[previous].animate.set_stroke(MUTED, 1.5).set_fill(MUTED, 0.0),
                          labels[previous].animate.set_color(MUTED)]
            return anims

        def recolour(stage, t):
            return [cells[t][d].animate.set_fill(shade(stages[stage][t, d]), 1.0) for d in range(D)]

        # ---- 1. Embed ----
        self.say("Embed: each token becomes a vector")
        self.play(*focus(0), run_time=0.35)
        self.play(LaggedStart(*[AnimationGroup(*recolour(0, t), Indicate(tokens[t], color=HOT, scale_factor=1.08))
                                for t in range(N)], lag_ratio=0.25), run_time=1.6)
        self.play(shape.animate.set_color(HOT), run_time=0.3)
        self.wait(0.5)

        def attention(stage, speed=1.0):
            arcs = VGroup()
            for j in range(1, N):
                for i in range(j):
                    start = columns[i].get_top() + UP * 0.08
                    end = columns[j].get_top() + UP * 0.08 + LEFT * 0.08 * (j - 1 - i)
                    arcs.add(CurvedArrow(start, end, angle=-PI / 2, color=HOT, stroke_width=3, tip_length=0.16))
            self.play(LaggedStart(*[Create(a) for a in arcs], lag_ratio=0.12), run_time=1.3 * speed)
            self.play(*[a for t in range(N) for a in recolour(stage, t)], run_time=0.6 * speed)
            self.play(FadeOut(arcs), run_time=0.3 * speed)

        def feed_forward(stage, speed=1.0):
            frames = [SurroundingRectangle(columns[t], color=HOT, buff=0.05, stroke_width=3) for t in range(N)]
            self.play(LaggedStart(*[AnimationGroup(Create(frames[t]), *recolour(stage, t)) for t in range(N)],
                                  lag_ratio=0.3), run_time=1.5 * speed)
            self.play(*[FadeOut(f) for f in frames], run_time=0.3 * speed)

        # ---- 2. Layer 1, slowly ----
        self.say("Attention: each token reads earlier tokens")
        self.play(*focus(1, 0), run_time=0.35)
        attention(1)
        self.say("Feed-forward: each token alone, no mixing")
        self.play(*focus(2, 1), run_time=0.35)
        feed_forward(2)

        # ---- 3. Layers 2 and 3, quickly: the same block, and the shape does not change ----
        self.say("Next layer: the same block again")
        row = 2
        for k in range(1, L):
            self.play(*focus(row + 1, row), run_time=0.25)
            attention(2 * k + 1, speed=0.45)
            self.play(*focus(row + 2, row + 1), run_time=0.25)
            feed_forward(2 * k + 2, speed=0.45)
            row += 2
            if k == 1:
                self.say("Still T × D: only the numbers change")
        self.play(Indicate(shape, color=HOT, scale_factor=1.15), run_time=0.6)

        # ---- 4. Unembed the last token's vector ----
        self.say("Unembed: one score per vocabulary token")
        last = columns[N - 1]
        arrow = Arrow([last.get_right()[0] + 0.15, last.get_center()[1], 0], [BAR_LEFT - 0.25, last.get_center()[1], 0],
                      color=MUTED, stroke_width=3, buff=0, max_tip_length_to_length_ratio=0.12)
        step_a = T("unembed", size=SIZE_SMALL, color=MUTED).next_to(arrow, UP, buff=0.12)
        step_b = T("softmax", size=SIZE_SMALL, color=MUTED).next_to(arrow, DOWN, buff=0.12)
        frame = SurroundingRectangle(last, color=HOT, buff=0.05, stroke_width=3)
        self.play(*focus(len(rows) - 1, row), Create(frame), GrowArrow(arrow), FadeIn(step_a), FadeIn(step_b),
                  run_time=0.6)

        base_y = TABLE_BOTTOM
        baseline = Line([BAR_LEFT - 0.1, base_y, 0], [BAR_LEFT + BAR_PITCH * len(PROBS) + 0.55, base_y, 0],
                        color=MUTED, stroke_width=2)
        bars = VGroup()
        for i, p in enumerate(PROBS):
            h = BAR_MAX * p / max(PROBS)
            bar = Rectangle(width=BAR_W, height=h, stroke_width=0).set_fill(PRIMARY, 1.0)
            bar.move_to([BAR_LEFT + BAR_PITCH * (i + 0.5), base_y + h / 2, 0])
            bars.add(bar)
        more = T("...", size=SIZE_LABEL, color=MUTED).move_to([BAR_LEFT + BAR_PITCH * len(PROBS) + 0.25, base_y + 0.2, 0])
        vocab = T("V bars, one per token", size=SIZE_SMALL, color=MUTED).next_to(baseline, DOWN, buff=0.2)
        ghost = last.copy()
        self.play(ghost.animate.move_to(arrow.get_end() + LEFT * 0.4).set_opacity(0.0), Create(baseline), run_time=0.7)
        self.remove(ghost)
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.08), FadeIn(more), FadeIn(vocab),
                  run_time=1.0)
        self.wait(0.3)

        # ---- 5. The tallest bar is the prediction ----
        self.say("Tallest bar: the predicted next token", HOT)
        winner = T("the", size=SIZE_LABEL, color=HOT).next_to(bars[BEST], UP, buff=0.12)
        self.play(bars[BEST].animate.set_fill(HOT, 1.0), FadeIn(winner, shift=0.1 * UP), run_time=0.5)
        self.loop_back()
