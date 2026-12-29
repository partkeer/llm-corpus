"""Masked diffusion: fill in many positions per pass, keep the sure ones, hide the rest again.

MaskedDiffusionUnmasking: the same twelve-word sentence written two ways. The top row is
autoregressive: one token per pass through the network, left to right, so twelve passes. The
bottom row is a masked diffusion model following the note's three generation steps: start with
every position masked, predict all of them, keep the confident predictions, mask the others
again, and repeat. It finishes in four passes, and one early guess ("dog") is replaced by a
different word once more of the sentence is fixed.

The sentence, which positions are kept in which pass and the wrong guess are illustrative. The
closing line is from Part 4 of the note's code: a 256-token block takes 256 autoregressive passes
against 12 denoising steps, about 21 tokens per pass. A diffusion pass costs more than an
autoregressive step, so passes are compared here, not seconds.

Embedded in theory/02-architecture/alternative-sequence-models.md
Render with:  python animations/render.py masked-diffusion-unmasking
"""

from common.style import *

WORDS = ["The", "cat", "sat", "on", "the", "mat", "and", "saw", "a", "bird", "fly", "by"]
KEPT = [[0, 4, 6, 8], [1, 3, 5, 11], [2, 7, 9], [10]]          # positions kept in each diffusion pass (illustrative)
GUESS = {(0, 9): "dog", (0, 10): "run", (1, 10): "go", (0, 7): "was", (0, 2): "is"}   # unsure guesses that differ from the final word
BLOCK, BLOCK_STEPS = 256, 12                                   # Part 4 of the note's code
assert sorted(p for group in KEPT for p in group) == list(range(len(WORDS)))
assert round(BLOCK / BLOCK_STEPS, 1) == 21.3

CELL_W, CELL_H, PITCH = 0.92, 0.62, 1.0
TOP_Y, BOTTOM_Y, X0 = 1.75, -0.75, -5.5
MASK = "#3A3A3A"


def spot(i, y):
    return np.array([X0 + i * PITCH, y, 0])


class MaskedDiffusionUnmasking(LoopScene):
    def construct(self):
        n = len(WORDS)
        top = VGroup(*[cell(CELL_W, CELL_H, MUTED, fill=MASK, fill_opacity=0.0, stroke_width=1.5).move_to(spot(i, TOP_Y)) for i in range(n)])
        bottom = VGroup(*[cell(CELL_W, CELL_H, MUTED, fill=MASK, fill_opacity=1.0, stroke_width=1.5).move_to(spot(i, BOTTOM_Y)) for i in range(n)])
        left, right = top.get_left()[0], top.get_right()[0]
        top_name = T("Autoregressive: one token per pass", size=SIZE_LABEL).move_to([left, TOP_Y + 0.78, 0], aligned_edge=LEFT)
        bottom_name = T("Masked diffusion: many tokens per pass", size=SIZE_LABEL).move_to([left, BOTTOM_Y + 0.78, 0], aligned_edge=LEFT)

        def passes(k, y, colour=MUTED):
            return T(f"passes: {k}", size=SIZE_LABEL, color=colour).move_to([right, y + 0.78, 0], aligned_edge=RIGHT)

        top_zero, bottom_zero = passes(0, TOP_Y), passes(0, BOTTOM_Y)
        assert bottom_name.get_right()[0] < bottom_zero.get_left()[0] - 0.3
        key = VGroup(Square(0.24, stroke_color=MUTED, stroke_width=1.5).set_fill(MASK, 1.0), T("= [MASK]", size=SIZE_SMALL, color=MUTED)).arrange(RIGHT, buff=0.15)
        key.move_to([left, BOTTOM_Y - 0.75, 0], aligned_edge=LEFT)
        self.add(top, bottom, top_name, bottom_name, top_zero, bottom_zero, key)
        self.mark_loop_start()
        self.wait(0.5)

        # ---- 1. Autoregressive: twelve passes ----
        self.say("One pass through the network per token")
        top_count = top_zero.copy()
        top_zero.set_opacity(0)
        self.add(top_count)
        for i, word in enumerate(WORDS):
            text = label_in(top[i], word, SIZE_SMALL)
            new_count = passes(i + 1, TOP_Y, INK)
            self.remove(top_count)
            self.add(new_count)
            top_count = new_count
            self.play(FadeIn(text, shift=UP * 0.1), top[i].animate.set_stroke(PRIMARY, width=2.5), run_time=0.28)
        self.wait(0.5)

        # ---- 2. Diffusion: predict everything, keep the confident ones ----
        bottom_count = bottom_zero.copy()
        bottom_zero.set_opacity(0)
        self.add(bottom_count)
        masked = set(range(n))
        for k, group in enumerate(KEPT):
            if k == 0:
                self.say("Start all masked; predict every position")
            guesses = {i: label_in(bottom[i], GUESS.get((k, i), WORDS[i]), SIZE_SMALL, MUTED) for i in sorted(masked)}
            new_count = passes(k + 1, BOTTOM_Y, INK)
            self.remove(bottom_count)
            self.add(new_count)
            bottom_count = new_count
            self.play(*[FadeIn(g) for g in guesses.values()], run_time=0.5 if k == 0 else 0.4)
            self.wait(0.5 if k == 0 else 0.15)
            if k == 0:
                self.say("Keep the confident ones, mask the rest again")
            elif k == 1:
                self.say("Repeat: fewer masks left each pass")
            keep_anims, drop_anims = [], []
            for i in sorted(masked):
                if i in group:
                    keep_anims += [guesses[i].animate.set_color(INK), bottom[i].animate.set_fill(MASK, 0.0).set_stroke(GOOD, width=2.5)]
                else:
                    drop_anims.append(FadeOut(guesses[i]))
            self.play(*keep_anims, run_time=0.5)
            if drop_anims:
                self.play(*drop_anims, run_time=0.45)
            masked -= set(group)
            self.wait(0.6 if k == 0 else 0.25)

        # ---- 3. Compare the counts ----
        self.say("Same sentence: 12 passes against 4", HOT)
        self.play(Indicate(top_count, color=HOT, scale_factor=1.15), Indicate(bottom_count, color=HOT, scale_factor=1.15), run_time=0.9)
        scale = T("A 256-token block: 256 passes against about 12", size=SIZE_LABEL, color=HOT).move_to([0, BOTTOM_Y - 1.45, 0])
        self.play(FadeIn(scale, shift=UP * 0.15), key.animate.set_opacity(0), run_time=0.5)
        self.loop_back(hold=2.6)
