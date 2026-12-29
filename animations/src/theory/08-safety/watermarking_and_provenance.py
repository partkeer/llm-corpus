"""Watermarking: a keyed green list tilts every choice, and a detector counts the green tokens.

WatermarkGreenList: the green-list scheme in two halves.

Generation. The previous token is hashed with a secret key, and the result splits the vocabulary
into a green list and the rest. Every green token's logit gets delta = 2 added, so green bars
rise and the others shrink. A token is sampled, and the next position gets a new split.

Detection. Someone holding the key re-hashes the text and counts how many tokens fall on their
green list. Chance alone gives a half. The surplus is turned into a z-score, and a text is
flagged when z > 4. The score grows with length: 3.6 at 25 tokens, 5.1 at 50, 7.1 at 100 and 9.9
at 200. Those four are block A of the note's worked example, which uses a green fraction of a
half and delta = 2 (the paper's own example uses a quarter). "About 85% green" is what those four
scores imply through the note's z-score formula, checked below.

The twelve-word vocabulary, its probabilities, the key and the picked words are illustrative.
The green lists are drawn by a generator seeded from the key and the previous word, the boosted
bars are computed from the bars before them, and each picked word is checked to be the likeliest
one after the boost. The pattern of green squares in the detection half is a random 85% draw.

Embedded in theory/08-safety/watermarking-and-provenance.md
Render with:  python animations/render.py watermark-green-list
"""

import numpy as np

from common.style import *

GAMMA, DELTA, FLAG = 0.5, 2.0, 4
NOTE_Z = {25: 3.6, 50: 5.1, 100: 7.1, 200: 9.9}             # block A of the note's output
SHARES = [GAMMA + z * np.sqrt(GAMMA * (1 - GAMMA) / n) for n, z in NOTE_Z.items()]   # the note's formula, solved for g / T
assert all(round(100 * q) in (85, 86) for q in SHARES)

VOCAB = ["on", "the", "mat", "a", "down", "by", "and", "in", "up", "then", "at", "still"]
START = ["The", "cat", "sat"]
STEPS = [                                                   # (picked word, illustrative probabilities before the watermark)
    ("on", [.30, .02, .01, .01, .22, .10, .03, .09, .07, .04, .05, .06]),
    ("the", [.01, .40, .02, .28, .02, .01, .02, .03, .04, .05, .04, .08]),
    ("mat", [.02, .01, .42, .01, .12, .03, .05, .04, .10, .06, .04, .10]),
]
KEY = 6                                                     # the secret (illustrative)


def green_list(previous):
    """Half the vocabulary, chosen by a generator seeded from the key and the previous word."""
    seed = KEY * 1000 + sum(ord(ch) for ch in previous)
    return sorted(np.random.default_rng(seed).permutation(len(VOCAB))[:int(GAMMA * len(VOCAB))])


def boosted(p, green):
    """Add delta to every green logit: multiply those probabilities by e^delta and rescale."""
    lifted = np.array(p) * np.exp(DELTA * np.isin(np.arange(len(VOCAB)), green))
    return lifted / lifted.sum()


def plan():
    out, previous = [], START[-1]
    for word, p in STEPS:
        assert abs(sum(p) - 1) < 1e-9
        green = green_list(previous)
        after = boosted(p, green)
        assert VOCAB.index(word) in green and int(np.argmax(after)) == VOCAB.index(word), (previous, green)
        out.append((previous, word, np.array(p), green, after))
        previous = word
    return out


PLAN = plan()
X0, PITCH, BASE_Y, FULL = -5.5, 1.0, -1.7, 4.0
TEXT_Y, TEXT_X0, TEXT_PITCH = 3.25, -6.0, 1.2

SQ, PER_ROW = 0.3, 40
MARKS = np.random.default_rng(1).random(200) < 0.855       # which of 200 tokens land on green (illustrative)
Z_X0, Z_UNIT, Z_Y = -5.0, 1.0, -1.1


def word_cell(i, word, color=MUTED, fill=0.0):
    box = cell(1.08, 0.5, color=color, fill_opacity=fill, stroke_width=2).move_to([TEXT_X0 + TEXT_PITCH * i, TEXT_Y, 0])
    return VGroup(box, label_in(box, word, size=SIZE_SMALL))


def square(i):
    return Square(SQ - 0.06, stroke_width=0).set_fill(GOOD if MARKS[i] else MUTED, 1 if MARKS[i] else 0.45).move_to(
        [-(PER_ROW - 1) * SQ / 2 + SQ * (i % PER_ROW), 2.9 - SQ * (i // PER_ROW), 0])


class WatermarkGreenList(LoopScene):
    def construct(self):
        # ---- Opening picture: the text so far and the model's next-token bars ----
        text = VGroup(*[word_cell(i, w) for i, w in enumerate(START)])
        bars = Bars(VOCAB, PLAN[0][2], start=[X0, BASE_Y, 0], pitch=PITCH, thickness=0.62, full=FULL)
        self.add(text, bars)
        self.mark_loop_start()
        self.wait(0.5)
        extras = VGroup()

        def source(previous):
            return T(f'green list = hash(key, "{previous}")', size=SIZE_SMALL, color=HOT).move_to([0, 2.3, 0])

        def recolour(green):
            return [bar.animate.set_fill(GOOD if i in green else MUTED, 1) for i, bar in enumerate(bars.bars)] + [
                label.animate.set_color(GOOD if i in green else MUTED) for i, label in enumerate(bars.labels)]

        def pick(step, word):
            i = VOCAB.index(word)
            new = word_cell(len(START) + step, word, color=GOOD, fill=0.25)
            ring = SurroundingRectangle(VGroup(bars.bars[i], bars.labels[i]), color=HOT, stroke_width=3, buff=0.08)
            extras.add(new, ring)
            return ring, new, i

        # ---- 1. Hash the previous token ----
        previous, word, p, green, after = PLAN[0]
        self.say("Hash the previous token with a secret key")
        last = text[-1][0]
        hashed = source(previous)
        extras.add(hashed)
        self.play(last.animate.set_stroke(HOT, 3.5), FadeIn(hashed, shift=0.15 * DOWN), run_time=0.5)
        self.wait(0.4)

        # ---- 2. The green list ----
        self.say("It marks half the vocabulary green")
        self.play(*recolour(green), run_time=0.5)
        self.wait(0.6)

        # ---- 3. The push ----
        self.say("Add δ = 2 to every green logit")
        self.play(*bars.resize(after), run_time=0.8)
        self.wait(0.6)

        # ---- 4. Sample ----
        self.say("Sample: green words now win more often")
        ring, new, i = pick(0, word)
        self.play(Create(ring), run_time=0.3)
        self.play(TransformFromCopy(bars.labels[i], new), last.animate.set_stroke(MUTED, 2), run_time=0.6)
        self.wait(0.3)

        # ---- 5. A new split at every position ----
        self.say("Next word: a new hash, a new green list")
        for step, (previous, word, p, green, after) in enumerate(PLAN[1:], start=1):
            fresh = source(previous)
            self.play(FadeOut(ring), *[bar.animate.become(bars.shape(k, v).set_fill(PRIMARY, 1)) for k, (bar, v) in enumerate(zip(bars.bars, p))],
                      bars.labels.animate.set_color(INK), hashed.animate.become(fresh), run_time=0.4)
            self.play(*recolour(green), run_time=0.3)
            self.play(*bars.resize(after), run_time=0.4)
            ring, new, i = pick(step, word)
            self.play(Create(ring), TransformFromCopy(bars.labels[i], new), run_time=0.5)
            self.wait(0.2)

        # ---- 6. Detection ----
        self.say("To detect: re-hash the text, count the green")
        self.play(FadeOut(extras), text.animate.set_opacity(0), bars.animate.set_opacity(0), run_time=0.5)
        squares = [square(k) for k in range(200)]
        share = T("about 85% green; chance alone gives 50%", size=SIZE_SMALL, color=MUTED).move_to([0, 3.4, 0])
        axis = Line([Z_X0, Z_Y, 0], [Z_X0 + 10.4 * Z_UNIT, Z_Y, 0], color=MUTED, stroke_width=2)
        ticks = VGroup(*[VGroup(Line([Z_X0 + z * Z_UNIT, Z_Y, 0], [Z_X0 + z * Z_UNIT, Z_Y - 0.1, 0], color=MUTED, stroke_width=2),
                                T(str(z), size=SIZE_SMALL, color=MUTED).move_to([Z_X0 + z * Z_UNIT, Z_Y - 0.35, 0]))
                         for z in range(0, 11, 2)])
        name = T("z-score", size=SIZE_SMALL, color=MUTED).move_to([Z_X0 - 0.35, Z_Y + 0.3, 0], aligned_edge=RIGHT)
        limit = DashedLine([Z_X0 + FLAG * Z_UNIT, Z_Y, 0], [Z_X0 + FLAG * Z_UNIT, Z_Y + 1.0, 0], color=HOT, stroke_width=2.5,
                           dash_length=0.1)
        limit_name = T("flag when z > 4", size=SIZE_SMALL, color=HOT).move_to([Z_X0 + FLAG * Z_UNIT, Z_Y + 1.25, 0])

        def score(n):
            z = NOTE_Z[n]
            colour = GOOD if z > FLAG else PRIMARY
            bar = Rectangle(width=z * Z_UNIT, height=0.46, stroke_width=0).set_fill(colour, 1).move_to(
                [Z_X0 + z * Z_UNIT / 2, Z_Y + 0.3, 0])
            words = T(f"{n} tokens: z = {z}", size=SIZE_SMALL, color=BG, weight=BOLD)
            return VGroup(bar, words.move_to([Z_X0 + z * Z_UNIT - 0.15, Z_Y + 0.3, 0], aligned_edge=RIGHT))

        self.play(LaggedStart(*[FadeIn(s) for s in squares[:25]], lag_ratio=0.06), FadeIn(share), FadeIn(axis), FadeIn(ticks),
                  FadeIn(name), FadeIn(limit), FadeIn(limit_name), run_time=1.2)

        # ---- 7. A short text ----
        self.say("25 tokens: the score is still under 4")
        gauge = score(25)
        self.play(GrowFromEdge(gauge[0], LEFT), FadeIn(gauge[1]), run_time=0.6)
        self.wait(0.7)

        # ---- 8. Longer texts ----
        self.say("Longer text, same lean: the score climbs", color=GOOD)
        lengths = list(NOTE_Z)
        for a, b in zip(lengths, lengths[1:]):
            self.play(FadeIn(VGroup(*squares[a:b])), gauge.animate.become(score(b)), run_time=0.6)
            self.wait(0.45)
        self.loop_back(hold=2.3)
