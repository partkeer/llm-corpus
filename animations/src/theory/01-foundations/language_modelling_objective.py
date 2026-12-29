"""Next-token training: the targets are the inputs moved along by one, so one pass gives a loss everywhere.

NextTokenShiftedTargets: the note's sentence "The cat sat on the mat". It is copied into inputs
(all tokens but the last) and targets (all tokens but the first), and the targets are slid one
place left so that each sits above the input that must predict it. Because of the causal mask,
position 3 sees only "The cat sat". One pass through the model gives five predictions. At each
position the probability given to the target becomes a loss, and the five losses are averaged.

The bar heights are made up for the drawing (probabilities 0.50, 0.25, 0.10, 0.80 and 0.40, with
each loss equal to minus the logarithm of the probability). The note's worked numbers are in its
next section, for a separate four-position example, so no numbers are shown here.

Embedded in theory/01-foundations/language-modelling-objective.md
Render with:  python animations/render.py next-token-shifted-targets
"""

import numpy as np

from common.style import *

TOKENS = ["The", "cat", "sat", "on", "the", "mat"]
N = len(TOKENS) - 1                                   # five predictions
P_TARGET = np.array([0.50, 0.25, 0.10, 0.80, 0.40])   # illustrative
LOSS = -np.log(P_TARGET)

X0, PITCH, BOX_W, BOX_H = -3.75, 1.5, 1.25, 0.6
START_Y, INPUT_Y, TARGET_Y = 0.6, -2.05, 2.8
BAND_Y, BAND_H = -0.2, 0.6
BASE_Y, P_SCALE, LOSS_SCALE = 0.5, 1.3, 0.62
MEAN_X = 5.1
EXAMPLE = 2                                           # the position picked out first: "sat"


def col(i):
    return X0 + PITCH * i


class NextTokenShiftedTargets(LoopScene):
    def construct(self):
        def token(word, i, y, colour):
            box = cell(BOX_W, BOX_H, color=colour, stroke_width=2).move_to([col(i), y, 0])
            return VGroup(box, label_in(box, word, size=SIZE_LABEL))

        row = VGroup(*[token(w, i, START_Y, PRIMARY) for i, w in enumerate(TOKENS)])
        heading = T("one sentence, six tokens", size=SIZE_SMALL, color=MUTED).next_to(row, UP, buff=0.35)
        self.add(row, heading)
        self.mark_loop_start()
        self.wait(0.6)

        # ---- 1. Two copies of the same text ----
        self.say("Make two copies: inputs and targets")
        targets = VGroup(*[token(w, i, START_Y, GOOD) for i, w in enumerate(TOKENS)])
        name_in = T("inputs", size=SIZE_LABEL, color=PRIMARY).move_to([-6.75, INPUT_Y, 0], aligned_edge=LEFT)
        name_out = T("targets", size=SIZE_LABEL, color=GOOD).move_to([-6.75, TARGET_Y, 0], aligned_edge=LEFT)
        self.add(targets)
        self.play(targets.animate.shift(UP * (TARGET_Y - START_Y)), row.animate.shift(UP * (INPUT_Y - START_Y)),
                  heading.animate.set_opacity(0), FadeIn(name_in), FadeIn(name_out), run_time=1.0)
        self.wait(0.3)

        # ---- 2. Drop the ends and shift the targets ----
        self.say("Slide the targets one place left")
        self.play(row[-1].animate.set_opacity(0), FadeOut(targets[0]), run_time=0.5)
        targets.remove(targets[0])
        self.play(targets.animate.shift(LEFT * PITCH), run_time=0.8)
        self.wait(0.5)

        # ---- 3. One position: what it sees and what it must predict ----
        left, right = col(0) - PITCH / 2, col(N - 1) + PITCH / 2
        band = Rectangle(width=right - left, height=BAND_H, stroke_color=MUTED, stroke_width=2).set_fill(MUTED, 0.12)
        band.move_to([(left + right) / 2, BAND_Y, 0])
        band_name = T("model", size=SIZE_LABEL, color=MUTED).move_to(band)

        def fan(i, colour, width):
            return VGroup(*[Line([col(j), INPUT_Y + BOX_H / 2 + 0.06, 0], [col(i), BAND_Y - BAND_H / 2, 0],
                                 color=colour, stroke_width=width) for j in range(i + 1)])

        self.say("Position 3 sees only: The cat sat")
        hot_fan = fan(EXAMPLE, HOT, 4)
        self.play(FadeIn(band), FadeIn(band_name), run_time=0.4)
        self.play(LaggedStart(*[Create(line) for line in hot_fan], lag_ratio=0.2),
                  *[row[j][0].animate.set_stroke(HOT, 4) for j in range(EXAMPLE + 1)], run_time=0.9)
        self.wait(0.4)
        self.say("It must predict the token above: on")
        up = Arrow([col(EXAMPLE), BAND_Y + BAND_H / 2, 0], [col(EXAMPLE), TARGET_Y - BOX_H / 2 - 0.08, 0],
                   color=HOT, stroke_width=4, buff=0, max_tip_length_to_length_ratio=0.1)
        self.play(GrowArrow(up), targets[EXAMPLE][0].animate.set_stroke(HOT, 4), run_time=0.7)
        self.wait(0.8)

        # ---- 4. Every position at once ----
        self.say("One pass does this at all five positions")
        fans = VGroup(*[fan(i, PRIMARY, 2.5) for i in range(N)])
        self.play(FadeOut(hot_fan), FadeOut(up), *[row[j][0].animate.set_stroke(PRIMARY, 2) for j in range(EXAMPLE + 1)],
                  targets[EXAMPLE][0].animate.set_stroke(GOOD, 2), run_time=0.4)
        self.play(LaggedStart(*[Create(f) for f in fans], lag_ratio=0.25), run_time=1.3)
        self.wait(0.5)

        # ---- 5. A probability for each target, and a loss from each probability ----
        baseline = Line([left, BASE_Y, 0], [right, BASE_Y, 0], color=MUTED, stroke_width=2)

        def bar(x, height, colour, width=0.42):
            return Rectangle(width=width, height=height, stroke_width=0).set_fill(colour, 1.0).move_to(
                [x, BASE_Y + height / 2, 0])

        p_bars = VGroup(*[bar(col(i) - 0.27, P_SCALE * P_TARGET[i], PRIMARY) for i in range(N)])
        loss_bars = VGroup(*[bar(col(i) + 0.27, LOSS_SCALE * LOSS[i], BAD) for i in range(N)])
        name_p = T("p of target", size=SIZE_SMALL, color=PRIMARY).move_to([-6.75, BASE_Y + 0.85, 0], aligned_edge=LEFT)
        name_loss = T("loss: −ln p", size=SIZE_SMALL, color=BAD).move_to([-6.75, BASE_Y + 0.4, 0], aligned_edge=LEFT)
        self.say("Probability the model gave each target")
        self.play(Create(baseline), FadeIn(name_p), LaggedStart(*[GrowFromEdge(b, DOWN) for b in p_bars], lag_ratio=0.12),
                  run_time=1.0)
        self.wait(0.4)
        self.say("Low probability means a high loss")
        self.play(FadeIn(name_loss), LaggedStart(*[GrowFromEdge(b, DOWN) for b in loss_bars], lag_ratio=0.12),
                  run_time=1.0)
        self.play(Indicate(VGroup(p_bars[2], loss_bars[2]), color=HOT, scale_factor=1.08), run_time=0.7)
        self.wait(0.3)

        # ---- 6. One number for the whole sequence ----
        self.say("Average the five: the training loss", BAD)
        mean = bar(MEAN_X, LOSS_SCALE * LOSS.mean(), BAD, width=0.7)
        mean_base = Line([MEAN_X - 0.75, BASE_Y, 0], [MEAN_X + 0.75, BASE_Y, 0], color=MUTED, stroke_width=2)
        mean_name = T("loss", size=SIZE_LABEL, color=BAD).next_to(mean_base, DOWN, buff=0.18)
        mean_note = T("average", size=SIZE_SMALL, color=MUTED).next_to(mean, UP, buff=0.15)
        movers = [b.copy() for b in loss_bars]
        self.add(*movers)
        self.play(Create(mean_base), *[Transform(m, mean) for m in movers], run_time=1.1)
        self.play(FadeIn(mean_name), FadeIn(mean_note), run_time=0.4)
        self.loop_back()
