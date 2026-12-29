"""Sliding-window attention: each layer sees a short window, and stacked layers relay further back.

SlidingWindowReach: a row of 38 tokens under five stacked layers. Every layer lets a token attend
only to itself and the 7 tokens before it (a window of 8). The scene follows the last token. One
layer reaches 7 tokens back. Each extra layer reads windows that have already read windows, so the
reach grows by 7 per layer: 14, 21, 28 and 35 tokens back, the figures printed by Part 2 of the
note's code. The reach is recomputed here with that code's matrix product and checked.

The shading shows how many relays a token's information needs before it arrives: the nearest band
arrives directly, the furthest needs five hops. Fainter means more hops. That fading is a picture
of the note's warning that the reach is a best case, not a measurement of how much is lost.

Embedded in theory/02-architecture/long-context-attention-variants.md
Render with:  python animations/render.py sliding-window-reach
"""

import numpy as np

from common.style import *

N_TOKENS, WINDOW, LAYERS = 38, 8, 5
STEP = WINDOW - 1


def furthest_back(n, w, layers):
    """Part 2 of the note's code: how far back the last token can see after each layer."""
    A = np.tril(np.ones((n, n), dtype=int)) - np.tril(np.ones((n, n), dtype=int), -w)
    reach, out = np.eye(n, dtype=int), []
    for _ in range(layers):
        reach = ((reach @ A) > 0).astype(int)
        out.append(int(n - 1 - np.argmax(reach[-1])))
    return out


REACH = furthest_back(64, WINDOW, LAYERS)
assert REACH == [7, 14, 21, 28, 35] == furthest_back(N_TOKENS, WINDOW, LAYERS)

PITCH, CELL_W, CELL_H, ROW_PITCH = 0.3, 0.25, 0.38, 0.62
X_RIGHT, Y_TOKENS = 6.55, -1.45
HOP_OPACITY = [1.0, 0.78, 0.58, 0.42, 0.28]                   # one step per relay


def spot(col, row):
    return np.array([X_RIGHT - (N_TOKENS - 1 - col) * PITCH, Y_TOKENS + row * ROW_PITCH, 0])


class SlidingWindowReach(LoopScene):
    def construct(self):
        last = N_TOKENS - 1
        grid = [[Rectangle(width=CELL_W, height=CELL_H, stroke_width=0).set_fill(MUTED, 0.22).move_to(spot(c, r))
                 for c in range(N_TOKENS)] for r in range(LAYERS + 1)]
        tokens = VGroup(*grid[0])
        names = VGroup(T("tokens", size=SIZE_SMALL, color=INK).move_to([-5.95, Y_TOKENS, 0]),
                       *[T(f"layer {r}", size=SIZE_SMALL, color=MUTED).move_to([-5.95, Y_TOKENS + r * ROW_PITCH, 0])
                         for r in range(1, LAYERS + 1)])
        assert names.get_right()[0] < spot(0, 0)[0] - CELL_W / 2 - 0.15
        layer_rows = VGroup(*[VGroup(*grid[r]) for r in range(1, LAYERS + 1)]).set_opacity(0.0)
        names[1:].set_opacity(0.0)
        tokens[last].set_fill(HOT, 1.0)
        pointer = T("the last token", size=SIZE_SMALL, color=HOT).next_to(tokens[last], DOWN, buff=0.14).align_to(tokens[last], RIGHT)
        head = T("window: 8 tokens", size=SIZE_LABEL, color=MUTED).move_to([-6.6, 3.3, 0], aligned_edge=LEFT)
        reach_name = T("reach:", size=SIZE_LABEL, color=MUTED).move_to([0.2, 3.3, 0], aligned_edge=LEFT)
        reach_zero = T("0 tokens back", size=SIZE_LABEL, color=INK).next_to(reach_name, RIGHT, buff=0.25)
        self.add(tokens, layer_rows, names, pointer, head, reach_name, reach_zero)
        self.mark_loop_start()
        self.wait(0.5)

        reach_text = reach_zero.copy()
        reach_zero.set_opacity(0)
        self.add(reach_text)
        brace = None
        for layer in range(1, LAYERS + 1):
            if layer == 1:
                self.say("One layer: each token sees only 8 tokens")
            elif layer == 2:
                self.say("A second layer reads windows of windows")
            elif layer == 3:
                self.say("Every layer adds 7 more tokens of reach")

            # The new layer's row appears, and the last token's output in it lights up.
            fast = layer > 2
            top = grid[layer][last]
            self.play(*[c.animate.set_fill(MUTED, 0.22) for c in grid[layer]], names[layer].animate.set_opacity(1.0),
                      run_time=0.3 if fast else 0.45)
            anims = [top.animate.set_fill(HOT, 1.0)]
            # Below it, the cone widens: row (layer - j) is lit as far as 7j back.
            for j in range(1, layer + 1):
                r = layer - j
                for c in range(last - STEP * j, last - STEP * (j - 1)):
                    anims.append(grid[r][c].animate.set_fill(PRIMARY, HOP_OPACITY[j - 1] if r == 0 else 0.5))
                if r > 0:
                    anims.append(grid[r][last].animate.set_fill(PRIMARY, 0.5))
            if layer > 1:
                anims.append(grid[layer - 1][last].animate.set_fill(PRIMARY, 0.5))
            window = Rectangle(width=WINDOW * PITCH + 0.06, height=CELL_H + 0.12, stroke_color=HOT, stroke_width=3)
            window.move_to((spot(last - STEP, layer - 1) + spot(last, layer - 1)) / 2)
            new_text = T(f"{REACH[layer - 1]} tokens back", size=SIZE_LABEL, color=HOT).next_to(reach_name, RIGHT, buff=0.25)
            if brace is None:
                self.play(Create(window), run_time=0.4)
            else:
                self.play(brace.animate.move_to(window), run_time=0.3)
                window = brace
            self.play(*anims, FadeOut(reach_text, shift=UP * 0.15), FadeIn(new_text, shift=UP * 0.15),
                      run_time=0.6 if fast else 0.9)
            brace, reach_text = window, new_text
            self.wait(0.25 if fast else 0.7)

        self.play(FadeOut(brace), run_time=0.3)
        span = BraceBetweenPoints(spot(last - REACH[-1], 0) + DOWN * 0.3 + LEFT * PITCH / 2, spot(last - 1, 0) + DOWN * 0.3 + RIGHT * PITCH / 2,
                                  direction=DOWN, color=MUTED, buff=0.0)
        self.say("Five layers of 8 reach 35 tokens back")
        self.play(pointer.animate.set_opacity(0), run_time=0.3)
        span_text = T("35 tokens", size=SIZE_SMALL, color=INK).next_to(span, DOWN, buff=0.08)
        self.play(FadeIn(span), FadeIn(span_text), run_time=0.5)
        self.wait(1.0)

        self.say("But far tokens arrive by relay, hop after hop", BAD)
        hops = VGroup()
        for j in range(1, LAYERS + 1):
            centre = (spot(last - STEP * j, 0) + spot(last - STEP * (j - 1) - 1, 0)) / 2
            label = T(f"{j} hop" + ("s" if j > 1 else ""), size=SIZE_SMALL, color=INK if j < 4 else BAD).move_to(centre + UP * 0.0)
            hops.add(label)
        hops.shift(UP * (LAYERS * ROW_PITCH + 0.55))
        ticks = VGroup(*[DashedLine(spot(last - STEP * j, 0) + LEFT * PITCH / 2 + DOWN * 0.22,
                                    spot(last - STEP * j, 0) + LEFT * PITCH / 2 + UP * (LAYERS * ROW_PITCH + 0.8),
                                    color=MUTED, stroke_width=1.5, dash_length=0.07) for j in range(1, LAYERS + 1)])
        self.play(FadeIn(ticks), LaggedStart(*[FadeIn(h, shift=LEFT * 0.2) for h in hops], lag_ratio=0.25), run_time=1.5)
        self.wait(0.8)
        self.say("The reach is a best case, not a guarantee")
        self.loop_back(hold=2.0)
