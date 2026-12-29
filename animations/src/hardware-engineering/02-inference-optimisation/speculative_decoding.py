"""Speculative decoding: a small model drafts, the large model verifies in one pass.

Greedy case, 4 tokens drafted per round. Round 1 has a mismatch at the third token,
round 2 is fully accepted and earns the bonus token.

Embedded in hardware-engineering/02-inference-optimisation/speculative-decoding.md
Render with:  python animations/render.py speculative-decoding-draft-verify
"""

from common.style import *

CONTEXT = ["The", "cat", "sat"]
# Each round: what the draft model guesses, and what the large model would have written.
ROUNDS = [
    {"draft": ["on", "the", "red", "rug"], "target": ["on", "the", "warm"]},              # third guess is wrong
    {"draft": ["mat", "by", "the", "door"], "target": ["mat", "by", "the", "door", "."]},  # all right, plus a bonus
]
GAMMA = 4
SLOTS = len(CONTEXT) + sum(len(r["target"]) for r in ROUNDS)      # 3 + 3 + 5 = 11
SW, SH, GAP = 1.05, 0.66, 0.1
TEXT_Y, DRAFT_Y, MARK_Y, PASS_Y, COUNT_Y = 2.5, 0.85, 0.2, -1.05, -2.25
LEFT_X = -(SLOTS * SW + (SLOTS - 1) * GAP) / 2
DRAFT_COL, TARGET_COL = VIOLET, PRIMARY


def slot_x(i):
    return LEFT_X + SW / 2 + i * (SW + GAP)


def token(word, color, slot, y, fill=0.15):
    box = cell(SW, SH, color=color, fill_opacity=fill).move_to([slot_x(slot), y, 0])
    return VGroup(box, label_in(box, word))


def tick_mark(x):
    mark = VMobject(stroke_color=GOOD, stroke_width=6)
    mark.set_points_as_corners([[-0.15, 0.0, 0], [-0.04, -0.12, 0], [0.17, 0.14, 0]])
    return mark.move_to([x, MARK_Y, 0])


def cross_mark(x):
    arms = [Line([-0.13, -0.13, 0], [0.13, 0.13, 0]), Line([-0.13, 0.13, 0], [0.13, -0.13, 0])]
    return VGroup(*arms).set_stroke(BAD, 6).move_to([x, MARK_Y, 0])


class SpeculativeDecodingDraftVerify(LoopScene):
    def construct(self):
        text_label = T("text so far", size=SIZE_LABEL, color=MUTED).move_to([LEFT_X, TEXT_Y + 0.7, 0], aligned_edge=LEFT)
        context = VGroup(*[token(w, INK, i, TEXT_Y, fill=0.0) for i, w in enumerate(CONTEXT)])
        draft_label = T("draft model: small and fast, one token at a time", size=SIZE_LABEL, color=DRAFT_COL)
        draft_label.move_to([LEFT_X, DRAFT_Y + 0.7, 0], aligned_edge=LEFT)
        target_label = T("large model: checks every guess in one pass", size=SIZE_LABEL, color=TARGET_COL)
        target_label.move_to([LEFT_X, PASS_Y + 0.7, 0], aligned_edge=LEFT)

        gained_label = T("new tokens", size=SIZE_LABEL, color=MUTED).move_to([LEFT_X, COUNT_Y, 0], aligned_edge=LEFT)
        gained = counter(0, size=40, color=GOOD).next_to(gained_label, RIGHT, buff=0.3)
        passes_label = T("large-model passes", size=SIZE_LABEL, color=MUTED).move_to([0.4, COUNT_Y, 0], aligned_edge=LEFT)
        passes_label.align_to(gained_label, UP)               # same baseline, despite the descenders
        passes = counter(0, size=40, color=TARGET_COL).next_to(passes_label, RIGHT, buff=0.3)
        anchors = {gained: gained.get_left(), passes: passes.get_left()}

        def count_to(number, value):
            return [UpdateFromFunc(number, lambda m: m.move_to(anchors[number], aligned_edge=LEFT)),
                    ChangeDecimalToValue(number, value)]

        self.add(text_label, context, draft_label, target_label, gained_label, gained, passes_label, passes)
        self.mark_loop_start()
        self.wait(0.5)

        captions = [
            ("A small draft model guesses 4 tokens, one by one",
             "The large model checks all 4 in a single pass",
             ("Keep the matching run. Replace the first miss", INK)),
            ("Round 2: the draft model guesses 4 more",
             "Again, one pass of the large model checks them all",
             ("All 4 match, so the large model adds a bonus token", GOOD)),
        ]
        start, total, n_passes = len(CONTEXT), 0, 0
        for spec, (say_draft, say_verify, say_result) in zip(ROUNDS, captions):
            draft, target = spec["draft"], spec["target"]
            n_ok = next((i for i in range(GAMMA) if draft[i] != target[i]), GAMMA)   # length of the matching run

            # 1. Draft: the small model writes its guesses one after another.
            self.say(say_draft)
            guesses = [token(w, DRAFT_COL, start + i, DRAFT_Y) for i, w in enumerate(draft)]
            for g in guesses:
                self.play(FadeIn(g, shift=0.25 * RIGHT), run_time=0.3)

            # 2. Verify: one wide pass over all the guessed positions, and the position after them.
            self.say(say_verify)
            width = (GAMMA + 1) * SW + GAMMA * GAP
            sweep = cell(width, SH, color=TARGET_COL, fill_opacity=0.12)
            sweep.move_to([slot_x(start) - SW / 2 + width / 2, PASS_Y, 0])
            sweep_text = T("1 pass", size=SIZE_LABEL, color=TARGET_COL).move_to(sweep)
            n_passes += 1
            self.play(FadeIn(sweep), FadeIn(sweep_text), *count_to(passes, n_passes), run_time=0.5)
            self.play(sweep.animate(rate_func=there_and_back).set_fill(HOT, 0.6).set_stroke(HOT), run_time=0.8)
            marks = [tick_mark(slot_x(start + i)) for i in range(n_ok)]
            if n_ok < GAMMA:
                marks.append(cross_mark(slot_x(start + n_ok)))
            self.play(LaggedStart(*[FadeIn(m, scale=1.6) for m in marks], lag_ratio=0.35), run_time=0.9)

            # 3. Accept the matching run, and take one token from the large model itself.
            self.say(*say_result)
            own = token(target[n_ok], TARGET_COL, start + n_ok, PASS_Y)       # the large model's own token
            fates = [g[0].animate.set_stroke(GOOD).set_fill(GOOD, 0.3) for g in guesses[:n_ok]]
            fates += [g.animate.set_opacity(0.25) for g in guesses[n_ok:]]    # the miss and everything after it
            self.play(*fates, FadeOut(sweep_text), FadeIn(own, scale=0.8), run_time=0.7)
            self.wait(0.5)
            kept = guesses[:n_ok] + [own]
            total += len(kept)
            self.play(*[k.animate.move_to([k.get_x(), TEXT_Y, 0]) for k in kept],
                      *[FadeOut(g, shift=0.3 * DOWN) for g in guesses[n_ok:]],
                      *[FadeOut(m) for m in marks], FadeOut(sweep), *count_to(gained, total), run_time=0.9)
            self.wait(0.7)
            start += len(kept)

        self.say(f"{total} tokens for {n_passes} large-model passes, not {total}", HOT)
        self.play(Indicate(gained, color=GOOD, scale_factor=1.3),
                  Indicate(passes, color=TARGET_COL, scale_factor=1.3), run_time=1.0)
        self.loop_back()
