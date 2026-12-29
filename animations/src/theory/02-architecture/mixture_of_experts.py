"""Mixture of experts: a router scores every expert, and only the best two run.

MoeTopKRouting: the note's layer, eight experts with two used per token. For one token the router
gives eight scores; the top two experts are run and the other six stay idle. A softmax over just
those two scores gives the gate values, and the output is the gated blend of the two experts.
More tokens follow, each lighting its own pair, while a bar under each expert shows its share of
the work so far. Over 1,000 tokens the shares settle near one eighth each. The last caption gives
the note's count for Mixtral 8x7B: 46.7 billion weights held in memory, 12.9 billion used per token.

The scores, pairs and gates are those of the first twelve tokens in the note's code (seed 0); the
note does not print them. The 1,000-token counts and the two Mixtral numbers are its printed output.

Embedded in theory/02-architecture/mixture-of-experts.md
Render with:  python animations/render.py moe-top-k-routing
"""

import numpy as np

from common.style import *


def note_example():
    """The router part of the note's code: scores, top-two experts and gates for 1,000 tokens."""
    rng = np.random.default_rng(0)
    d, d_ff, E, K, T_ = 16, 32, 8, 2, 1000
    rng.normal(size=(E, d, d_ff)); rng.normal(size=(E, d_ff, d))      # the experts' weights, drawn first as in the note
    Wg = rng.normal(size=(d, E)) / np.sqrt(d)
    x = rng.normal(size=(T_, d))
    logits = x @ Wg
    top = np.argsort(-logits, axis=1)[:, :K]
    picked = np.take_along_axis(logits, top, axis=1)
    gate = np.exp(picked - picked.max(1, keepdims=True)); gate /= gate.sum(1, keepdims=True)
    assert list(np.bincount(top.ravel(), minlength=E)) == [212, 227, 227, 252, 263, 310, 225, 284]   # the note's output

    dim, hidden, layers, experts, top_k, vocab = 4096, 14336, 32, 8, 2, 32000
    per_expert = 3 * dim * hidden
    other = layers * (2 * dim * dim + 2 * dim * (8 * 128)) + 2 * vocab * dim
    sizes = (f"{(layers * experts * per_expert + other) / 1e9:.1f}B", f"{(layers * top_k * per_expert + other) / 1e9:.1f}B")
    assert sizes == ("46.7B", "12.9B")                                                                 # the note's output
    return logits, top, gate


LOGITS, TOP, GATE = note_example()
E, QUICK = 8, 12                              # experts, and how many tokens are shown one at a time

X0, PITCH = -5.9, 1.45
XS = [X0 + PITCH * i for i in range(E)]
MID = (XS[0] + XS[-1]) / 2
EXPERT_Y, SCORE_Y, ROUTER_Y, TOKEN_Y = 0.75, 1.62, 2.3, 3.2
BASE_Y, FULL = -2.0, 4.4                     # the foot of the load bars, and the height of a share of 1


def counts(n):
    return np.bincount(TOP[:n].ravel(), minlength=E)


def bar(i, share):
    height = max(share * FULL, 0.02)
    return Rectangle(width=0.8, height=height, stroke_width=0).set_fill(PRIMARY, 1).move_to(
        [XS[i], BASE_Y + height / 2, 0])


def tally(n):
    return VGroup(*[T(str(c), size=SIZE_SMALL, color=INK if c else MUTED).move_to([XS[i], BASE_Y - 0.3, 0])
                    for i, c in enumerate(counts(n))])


class MoeTopKRouting(LoopScene):
    def construct(self):
        # ---- Opening picture: a router above eight idle experts ----
        experts = VGroup(*[cell(1.2, 0.8).move_to([x, EXPERT_Y, 0]) for x in XS])
        names = VGroup(*[label_in(b, f"E{i}", size=SIZE_LABEL, color=MUTED) for i, b in enumerate(experts)])
        router = cell(XS[-1] - XS[0] + 1.2, 0.5, color=MUTED, fill_opacity=0.1).move_to([MID, ROUTER_Y, 0])
        router_name = label_in(router, "router", size=SIZE_SMALL, color=MUTED)
        side = T("8 experts", size=SIZE_SMALL, color=MUTED).move_to([XS[-1] + 0.85, EXPERT_Y, 0], aligned_edge=LEFT)
        self.add(experts, names, router, router_name, side)
        self.mark_loop_start()
        self.wait(0.6)

        def token_chip(n):
            box = cell(2.6 if "," in str(n) else 1.9, 0.5, color=HOT, fill_opacity=0.12).move_to([MID, TOKEN_Y, 0])
            return VGroup(box, label_in(box, f"{n} tokens" if "," in str(n) else f"token {n}", size=SIZE_SMALL, color=HOT))

        def light(pair, on=True):
            return [a for i in pair for a in (
                experts[i].animate.set_stroke(PRIMARY if on else MUTED, 3 if on else 2.5).set_fill(PRIMARY, 0.4 if on else 0),
                names[i].animate.set_color(INK if on else MUTED))]

        # ---- 1. The router scores every expert ----
        self.say("A router scores every expert for this token")
        chip = token_chip(1)
        feed = Arrow([MID, TOKEN_Y - 0.25, 0], router.get_top(), buff=0.05, color=HOT, stroke_width=3,
                     max_tip_length_to_length_ratio=0.35)
        scores = VGroup(*[T(f"{z:.2f}".replace("-", "−"), size=SIZE_SMALL).move_to([x, SCORE_Y, 0])
                          for x, z in zip(XS, LOGITS[0])])
        self.play(FadeIn(chip, shift=0.15 * DOWN), run_time=0.3)
        self.play(GrowArrow(feed), router.animate.set_stroke(HOT), run_time=0.3)
        self.play(LaggedStart(*[FadeIn(s, shift=0.12 * DOWN) for s in scores], lag_ratio=0.12), run_time=0.9)
        self.wait(0.5)

        # ---- 2. Only the top two run ----
        first = [int(i) for i in TOP[0]]
        idle = [i for i in range(E) if i not in first]
        self.say("Only the top two are run")
        self.play(*light(first), *[scores[i].animate.set_color(PRIMARY) for i in first],
                  *[scores[i].animate.set_color(MUTED).set_opacity(0.5) for i in idle], router.animate.set_stroke(MUTED),
                  run_time=0.5)
        self.wait(0.7)

        # ---- 3. Gates, then the blend ----
        self.say("A softmax over those two gives the gates")
        out_x, out_y = (XS[first[0]] + XS[first[1]]) / 2, -1.45
        out = cell(1.9, 0.55, color=PRIMARY, fill_opacity=0.3, stroke_width=3).move_to([out_x, out_y, 0])
        out_name = label_in(out, "output", size=SIZE_SMALL)
        wires, gates = VGroup(), VGroup()
        for slot, i in enumerate(first):
            foot = experts[i].get_bottom()
            wires.add(VMobject(color=PRIMARY, stroke_width=3).set_points_as_corners(
                [foot, [foot[0], out_y, 0], out.get_left() if foot[0] < out_x else out.get_right()]))
            gates.add(T(f"× {GATE[0][slot]:.2f}", size=SIZE_LABEL, color=PRIMARY).move_to(
                [foot[0] + (0.2 if foot[0] < out_x else -0.2), -0.35, 0], aligned_edge=LEFT if foot[0] < out_x else RIGHT))
        self.play(FadeIn(gates, shift=0.12 * DOWN), run_time=0.4)
        self.wait(0.7)
        self.say("The output blends two; six stay idle")
        self.play(Create(wires), run_time=0.5)
        self.play(FadeIn(out), FadeIn(out_name), run_time=0.3)
        self.wait(0.9)

        # ---- 4. Every token picks its own pair ----
        self.say("Every token gets its own pair")
        bars = VGroup(*[bar(i, 0) for i in range(E)])
        baseline = Line([XS[0] - 0.65, BASE_Y, 0], [XS[-1] + 0.65, BASE_Y, 0], color=MUTED, stroke_width=2)
        even = DashedLine([XS[0] - 0.65, BASE_Y + FULL / E, 0], [XS[-1] + 0.65, BASE_Y + FULL / E, 0], color=MUTED,
                          stroke_width=2, dash_length=0.12)
        even_name = T("even share", size=SIZE_SMALL, color=MUTED).move_to([XS[-1] + 0.85, BASE_Y + FULL / E, 0],
                                                                         aligned_edge=LEFT)
        tally_name = T("times used", size=SIZE_SMALL, color=MUTED).move_to([XS[-1] + 0.85, BASE_Y - 0.3, 0], aligned_edge=LEFT)
        numbers = tally(1)
        self.play(FadeOut(wires), FadeOut(out), FadeOut(out_name), FadeOut(gates), FadeOut(scores), FadeOut(feed),
                  run_time=0.4)
        self.play(FadeIn(baseline), FadeIn(even), FadeIn(even_name), FadeIn(tally_name), FadeIn(numbers), FadeIn(bars),
                  run_time=0.3)
        self.play(*[bars[i].animate.become(bar(i, s)) for i, s in enumerate(counts(1) / 2)], run_time=0.4)
        pair = first
        for n in range(2, QUICK + 1):
            new_pair = [int(i) for i in TOP[n - 1]]
            new_chip, new_numbers = token_chip(n), tally(n)
            self.remove(chip, numbers)
            self.add(new_chip, new_numbers)
            chip, numbers = new_chip, new_numbers
            self.play(*light([i for i in pair if i not in new_pair], on=False), *light(new_pair),
                      *[bars[i].animate.become(bar(i, s)) for i, s in enumerate(counts(n) / (2 * n))], run_time=0.28)
            pair = new_pair
            self.wait(0.12)
        self.wait(0.4)

        # ---- 5. Over many tokens the load evens out ----
        self.say("Over 1,000 tokens the load spreads out")
        final_chip, final_numbers = token_chip("1,000"), tally(1000)
        self.remove(chip, numbers)
        self.add(final_chip, final_numbers)
        self.play(*light(pair, on=False), *[bars[i].animate.become(bar(i, s)) for i, s in enumerate(counts(1000) / 2000)],
                  run_time=1.0)
        self.wait(1.2)

        # ---- 6. What that means for a real model ----
        self.say("Mixtral: 46.7B weights held, 12.9B used per token")
        self.play(*light(first), run_time=0.4)
        self.loop_back(hold=2.4)
