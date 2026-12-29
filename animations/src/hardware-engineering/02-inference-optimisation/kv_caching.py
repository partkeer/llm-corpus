"""KV caching: the same four tokens generated with and without a cache.

Embedded in hardware-engineering/02-inference-optimisation/kv-caching.md
Render with:  python animations/render.py kv-caching-with-vs-without
"""

from common.style import *

PROMPT = ["The", "cat", "sat"]
GENERATED = ["on", "the", "warm", "mat"]
TOKENS = PROMPT + GENERATED

SLOT_W, SLOT_H, GAP = 1.2, 0.62, 0.12
LEFT_X = -6.55                      # left edge of the token rows
SQ, SQ_GAP, SQ_COLS = 0.3, 0.09, 6  # the "work done" squares on the right


class Panel:
    """One of the two rows of the comparison: heading, tokens, K/V boxes and a work tally."""

    def __init__(self, title, color, top_y, max_work):
        self.color = color
        tok_y, kv_y = top_y - 0.85, top_y - 1.65
        self.heading = T(title, size=SIZE_BODY, color=color, weight=BOLD)
        self.heading.move_to([LEFT_X, top_y, 0], aligned_edge=LEFT)

        self.tokens, self.kv = VGroup(), VGroup()
        for i, word in enumerate(TOKENS):
            x = LEFT_X + SLOT_W / 2 + i * (SLOT_W + GAP)
            box = cell(SLOT_W, SLOT_H, color=PRIMARY, fill_opacity=0.12 if i >= len(PROMPT) else 0.0)
            box.move_to([x, tok_y, 0])
            label = label_in(box, word)
            self.tokens.add(VGroup(box, label))

            kv_box = cell(SLOT_W, SLOT_H, color=MUTED, stroke_width=1.5).move_to([x, kv_y, 0])
            kv_label = label_in(kv_box, "K V", size=SIZE_SMALL, color=MUTED)
            self.kv.add(VGroup(kv_box, kv_label))

        # Work tally: one square per token pushed through the model.
        grid_x = 3.15
        self.tally_label = T("tokens processed", size=SIZE_SMALL, color=MUTED)
        self.tally_label.move_to([grid_x, top_y, 0], aligned_edge=LEFT)
        self.count = counter(0, size=40, color=color)
        self.count.next_to(self.tally_label, RIGHT, buff=0.25)
        self.count_anchor = self.count.get_left()     # keep the number left-aligned as it gains digits
        self.squares = VGroup()
        for k in range(max_work):
            row, col = divmod(k, SQ_COLS)
            sq = Square(SQ, stroke_width=0).set_fill(color, 0.9)
            sq.move_to([grid_x + SQ / 2 + col * (SQ + SQ_GAP), tok_y + 0.15 - row * (SQ + SQ_GAP), 0])
            self.squares.add(sq)
        self.work = 0

    def static(self):
        return VGroup(self.heading, self.kv, self.tally_label, self.count)

    def run(self, positions, keep):
        """Animations for pushing the tokens at `positions` through the model.

        keep=True stores their keys and values (green); keep=False throws them away afterwards.
        """
        flash, settle = [], []
        for i in positions:
            box, label = self.kv[i]
            flash.append(AnimationGroup(box.animate.set_fill(HOT, 0.85).set_stroke(HOT, 2.5),
                                        label.animate.set_color(BG)))
            if keep:
                settle.append(AnimationGroup(box.animate.set_fill(GOOD, 0.3).set_stroke(GOOD, 2.5),
                                             label.animate.set_color(GOOD)))
            else:
                settle.append(AnimationGroup(box.animate.set_fill(MUTED, 0.0).set_stroke(MUTED, 1.5),
                                             label.animate.set_color(MUTED)))
        new_squares = self.squares[self.work:self.work + len(positions)]
        self.work += len(positions)
        tally = AnimationGroup(
            LaggedStart(*[GrowFromCenter(s) for s in new_squares], lag_ratio=0.25),
            UpdateFromFunc(self.count, lambda m: m.move_to(self.count_anchor, aligned_edge=LEFT)),
            ChangeDecimalToValue(self.count, self.work),
        )
        return (AnimationGroup(LaggedStart(*flash, lag_ratio=0.25), tally),
                AnimationGroup(*settle))


class KVCachingWithVsWithout(LoopScene):
    def construct(self):
        n_prompt, n_gen = len(PROMPT), len(GENERATED)
        work_without = sum(range(n_prompt, n_prompt + n_gen))      # 3 + 4 + 5 + 6 = 18
        work_with = n_prompt + (n_gen - 1)                         # 3 + 1 + 1 + 1 = 6
        without = Panel("Without cache", BAD, 3.1, work_without)
        cached = Panel("With KV cache", GOOD, 0.15, work_with)
        divider = DashedLine([-6.6, 0.78, 0], [6.6, 0.78, 0], color=MUTED, stroke_width=1).set_opacity(0.4)

        self.add(divider, without.static(), cached.static())
        for panel in (without, cached):
            self.add(*panel.tokens[:n_prompt])
        self.mark_loop_start()
        self.wait(0.8)

        captions = [
            ("Prefill: both read the 3 prompt tokens", INK),
            ("No cache: all 4 tokens go through again", BAD),
            ("Cache: only the 1 new token is processed", GOOD),
            ("The gap widens with every token", INK),
        ]
        for step in range(n_gen):
            seen = n_prompt + step                    # tokens in the sequence before this step
            self.say(*captions[step])
            a_flash, a_settle = without.run(range(seen), keep=False)
            new_positions = range(seen) if step == 0 else [seen - 1]
            b_flash, b_settle = cached.run(new_positions, keep=True)
            self.play(a_flash, b_flash, run_time=1.5)
            self.wait(0.3)
            # Both produce the same next token.
            self.play(a_settle, b_settle,
                      FadeIn(without.tokens[seen], shift=0.2 * RIGHT),
                      FadeIn(cached.tokens[seen], shift=0.2 * RIGHT), run_time=0.7)
            self.wait(0.6)

        self.say(f"Same text. {work_without} token passes against {work_with}.", HOT)
        self.play(Indicate(without.count, color=BAD, scale_factor=1.3),
                  Indicate(cached.count, color=GOOD, scale_factor=1.3), run_time=1.0)
        self.loop_back()
