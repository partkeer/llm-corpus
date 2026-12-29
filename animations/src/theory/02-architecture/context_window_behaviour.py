"""Attention has a fixed budget: every extra token takes a share of it.

SoftmaxBudgetDilution: one bar of length 1 is all the attention a head can give. The blue part is
the share that lands on the one relevant token (the "needle", score 10); the grey part goes to
irrelevant filler. Growing the filler from 1,000 to 1,000,000 tokens squeezes the needle from 0.931
to 0.013. Back at 10,000 filler tokens, rivals that score 9 are added (red). One rival takes a
visible slice; sixteen leave the needle with 0.131, almost exactly what 100,000 filler tokens left.

Every needle share is the printed output of the note's simulation, re-run here in the same order.
The rivals' share is not printed: it is the number of rivals times e^-1 times the needle's share,
because each rival scores one less than the needle.

Embedded in theory/02-architecture/context-window-behaviour.md
Render with:  python animations/render.py softmax-budget-dilution
"""

import numpy as np

from common.style import *


def note_example():
    """The note's simulation, called in the same order so that the random draws match."""
    rng = np.random.default_rng(0)

    def weight_on_needle(needle_score, n_filler, n_rivals=0, rival_score=0.0, trials=200):
        out = []
        for _ in range(trials):
            filler = rng.normal(0.0, 1.0, n_filler)
            rivals = np.full(n_rivals, rival_score)
            scores = np.concatenate([[needle_score], filler, rivals])
            scores -= scores.max()
            w = np.exp(scores) / np.exp(scores).sum()
            out.append(w[0])
        return float(np.mean(out))

    by_length = [weight_on_needle(10.0, n, trials=20) for n in (1_000, 10_000, 100_000, 1_000_000)]
    by_rivals = [weight_on_needle(10.0, 10_000, r, 9.0) for r in (0, 1, 4, 16)]
    assert [f"{w:.3f}" for w in by_length] == ["0.931", "0.572", "0.118", "0.013"]      # the note's output
    assert [f"{w:.3f}" for w in by_rivals] == ["0.572", "0.472", "0.310", "0.131"]      # the note's output
    return by_length, by_rivals


BY_LENGTH, BY_RIVALS = note_example()
LENGTHS = ["1,000", "10,000", "100,000", "1,000,000"]
RIVALS = [0, 1, 4, 16]

BAR_LEFT, WIDTH, BAR_Y, BAR_H = -5.6, 11.2, 2.15, 0.95
TABLE_Y, ROW = 0.1, 0.52
TABLES = {"length": -3.1, "rivals": 3.3}


def parts(needle, rivals=0.0):
    """The three slices of the bar: needle, rivals, filler."""
    out, x = VGroup(), BAR_LEFT
    for share, colour in ((needle, PRIMARY), (rivals, BAD), (1 - needle - rivals, MUTED)):
        w = max(share * WIDTH, 0.001)
        out.add(Rectangle(width=w, height=BAR_H, stroke_width=0).set_fill(colour, 0.9 if colour != MUTED else 0.45)
                .move_to([x + w / 2, BAR_Y, 0]))
        x += share * WIDTH
    return out


def row(table, i, left, right, color=INK):
    y = TABLE_Y - ROW * (i + 1)
    return VGroup(T(left, size=SIZE_LABEL, color=color).move_to([TABLES[table] - 0.3, y, 0], aligned_edge=RIGHT),
                  T(right, size=SIZE_LABEL, color=color).move_to([TABLES[table] + 0.7, y, 0], aligned_edge=LEFT))


class SoftmaxBudgetDilution(LoopScene):
    def construct(self):
        # ---- Opening picture: the whole budget, with 1,000 filler tokens ----
        frame = Rectangle(width=WIDTH + 0.12, height=BAR_H + 0.12, color=INK, stroke_width=2).move_to(
            [BAR_LEFT + WIDTH / 2, BAR_Y, 0])
        bar = parts(BY_LENGTH[0])
        total = T("all of one head's attention = 1", size=SIZE_SMALL, color=MUTED).move_to(
            [BAR_LEFT + WIDTH / 2, BAR_Y + 0.85, 0])
        legend = VGroup()
        for name, colour, x in (("needle (score 10)", PRIMARY, BAR_LEFT), ("rivals (score 9)", BAD, BAR_LEFT + 4.3),
                                ("filler (score near 0)", MUTED, BAR_LEFT + 8.2)):
            swatch = Square(0.22, stroke_width=0).set_fill(colour, 0.9).move_to([x + 0.11, BAR_Y - 0.85, 0])
            legend.add(swatch, T(name, size=SIZE_SMALL, color=colour).next_to(swatch, RIGHT, buff=0.15))
        heads = VGroup()
        for table, left, right in (("length", "filler tokens", "needle"), ("rivals", "rivals", "needle")):
            y = TABLE_Y
            heads.add(T(left, size=SIZE_SMALL, color=MUTED).move_to([TABLES[table] - 0.3, y, 0], aligned_edge=RIGHT),
                      T(right, size=SIZE_SMALL, color=MUTED).move_to([TABLES[table] + 0.7, y, 0], aligned_edge=LEFT))
        heads.add(T("among 10,000 filler tokens:", size=SIZE_SMALL, color=MUTED).move_to([TABLES["rivals"] + 0.2, TABLE_Y + 0.45, 0]),
                  T("more and more filler:", size=SIZE_SMALL, color=MUTED).move_to([TABLES["length"] + 0.2, TABLE_Y + 0.45, 0]))
        first = row("length", 0, LENGTHS[0], f"{BY_LENGTH[0]:.3f}")
        self.add(bar, frame, total, legend, heads, first)
        self.mark_loop_start()
        self.wait(0.8)

        def squeeze(needle, rivals=0.0):
            return [old.animate.become(new) for old, new in zip(bar, parts(needle, rivals))]

        # ---- 1. More filler ----
        self.say("Every extra token takes a share")
        rows = VGroup()
        for i in (1, 2, 3):
            r = row("length", i, LENGTHS[i], f"{BY_LENGTH[i]:.3f}")
            rows.add(r)
            self.play(*squeeze(BY_LENGTH[i]), FadeIn(r, shift=0.1 * DOWN), run_time=0.8)
            self.wait(0.6)
        self.say("1,000 times the text: 0.931 falls to 0.013")
        self.wait(1.4)

        # ---- 2. Back to 10,000, then rivals ----
        self.say("Back to 10,000 filler tokens")
        r0 = row("rivals", 0, "0", f"{BY_RIVALS[0]:.3f}")
        rows.add(r0)
        self.play(*squeeze(BY_RIVALS[0]), FadeIn(r0, shift=0.1 * DOWN), run_time=0.8)
        self.wait(0.6)
        self.say("Add rivals scoring just below the needle", color=BAD)
        for i in (1, 2, 3):
            r = row("rivals", i, str(RIVALS[i]), f"{BY_RIVALS[i]:.3f}")
            rows.add(r)
            self.play(*squeeze(BY_RIVALS[i], RIVALS[i] * np.exp(-1) * BY_RIVALS[i]), FadeIn(r, shift=0.1 * DOWN),
                      run_time=0.8)
            self.wait(0.7)

        # ---- 3. The comparison ----
        self.say("16 rivals cost about as much as 90,000 filler tokens", color=HOT)
        marks = VGroup(*[SurroundingRectangle(r, color=HOT, buff=0.1, stroke_width=2.5) for r in (rows[1], rows[6])])
        self.play(Create(marks), rows[1].animate.set_color(HOT), rows[6].animate.set_color(HOT), run_time=0.5)
        self.loop_back(hold=2.6)
