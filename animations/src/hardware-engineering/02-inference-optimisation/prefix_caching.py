"""Prefix caching: a chain of block hashes, on the prompts from the note's runnable example.

A 12-token system prompt plus a 5-token question, in blocks of 4 tokens. The hash function is
the one in the note, so the names shown are the real first four characters of each hash.

Embedded in hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md
Render with:  python animations/render.py prefix-caching-hash-chain
"""

import hashlib

from common.style import *

BLOCK = 4
SYSTEM = list(range(100, 112))                         # a 12-token system prompt
PROMPTS = [                                            # title, tokens, colour of the result
    ("A: system prompt + question 1", SYSTEM + [1, 2, 3, 4, 5], INK),
    ("B: same system prompt + question 2", SYSTEM + [6, 7, 8, 9, 10], GOOD),
    ("C: one system-prompt token changed + question 1", [100, 999] + SYSTEM[2:] + [1, 2, 3, 4, 5], BAD),
]

TOK, TOK_GAP = 0.27, 0.09                              # one token square
BLOCK_W, BLOCK_H, PITCH = 1.7, 0.52, 2.12              # a block of 4 tokens, and the spacing of blocks
CHIP_W, CHIP_H = 1.2, 0.46                             # a hash "name tag"
LEFT_X, RESULT_X = -6.45, 5.4
ROW_TOPS = [3.45, 1.35, -0.75]


def block_hashes(tokens, salt=""):
    """The note's function: each full block is named by a hash of (parent's hash, its own tokens)."""
    hashes, parent = [], salt
    for i in range(0, len(tokens) - len(tokens) % BLOCK, BLOCK):
        block = tuple(tokens[i:i + BLOCK])
        parent = hashlib.sha256(repr((parent, block)).encode()).hexdigest()[:8]
        hashes.append(parent)
    return hashes


def token_colour(tok):
    if tok == 999:
        return BAD                                     # the edited token
    if tok >= 100:
        return PRIMARY                                 # system prompt
    return VIOLET if tok <= 5 else HOT                 # question 1, question 2


class Row:
    """One prompt: a title, its blocks of tokens, and a hash chip under each full block."""

    def __init__(self, title, tokens, top_y):
        self.tokens, self.hashes = tokens, block_hashes(tokens)
        self.block_y, self.chip_y = top_y - 0.62, top_y - 1.4
        self.title = T(title, size=SIZE_LABEL, color=INK).move_to([LEFT_X, top_y, 0], aligned_edge=LEFT)

        self.blocks, self.squares = VGroup(), {}
        for b in range(0, len(tokens), BLOCK):
            chunk = tokens[b:b + BLOCK]
            full = len(chunk) == BLOCK
            x = self.block_x(b // BLOCK)
            box = cell(BLOCK_W, BLOCK_H, color=MUTED, stroke_width=1.5).move_to([x, self.block_y, 0])
            if not full:
                box = DashedVMobject(box, num_dashes=36)
            row = VGroup()
            for j, tok in enumerate(chunk):
                sq = Square(TOK, stroke_width=0).set_fill(token_colour(tok), 0.9)
                sq.move_to([x + (j - (BLOCK - 1) / 2) * (TOK + TOK_GAP), self.block_y, 0])
                self.squares[b + j] = sq
                row.add(sq)
            self.blocks.add(VGroup(box, row))
        self.partial_note = VGroup(T("not full,", size=SIZE_SMALL, color=MUTED),
                                   T("not cached", size=SIZE_SMALL, color=MUTED)).arrange(DOWN, buff=0.1)
        self.partial_note.move_to([self.block_x(len(self.hashes)), self.chip_y + 0.05, 0])

        self.chips, self.links = [], []
        for k, h in enumerate(self.hashes):
            box = cell(CHIP_W, CHIP_H, color=INK, stroke_width=2).move_to([self.block_x(k), self.chip_y, 0])
            self.chips.append(VGroup(box, label_in(box, h[:4], size=SIZE_LABEL)))
            down = Line([self.block_x(k), self.block_y - BLOCK_H / 2, 0], box.get_top(), color=MUTED, stroke_width=2)
            link = VGroup(down)
            if k > 0:                                  # the chain: this name takes in the previous name
                link.add(Arrow(self.chips[k - 1].get_right(), box.get_left(), buff=0.06, color=MUTED,
                               stroke_width=3, max_tip_length_to_length_ratio=0.3))
            self.links.append(link)

    def block_x(self, k):
        return LEFT_X + BLOCK_W / 2 + k * PITCH

    def result(self, reused, color):
        caption = T("tokens reused", size=SIZE_SMALL, color=MUTED)
        number = T(f"{reused} of {len(self.tokens)}", size=SIZE_BODY, color=color, weight=BOLD)
        return VGroup(caption, number).arrange(DOWN, buff=0.18).move_to([RESULT_X, (self.block_y + self.chip_y) / 2, 0])

    def name_block(self, k, color):
        """Animations that compute block k's name: flash yellow, then settle in `color`."""
        box, label = self.chips[k]
        box.set_stroke(HOT).set_fill(HOT, 0.25)
        label.set_color(HOT)
        appear = AnimationGroup(FadeIn(self.links[k]), FadeIn(self.chips[k], shift=0.12 * DOWN))
        settle = AnimationGroup(box.animate.set_stroke(color).set_fill(color, 0.0 if color == INK else 0.18),
                                label.animate.set_color(color))
        return Succession(appear, settle)


class PrefixCachingHashChain(LoopScene):
    def construct(self):
        rows = [Row(title, tokens, top) for (title, tokens, _), top in zip(PROMPTS, ROW_TOPS)]
        a, b, c = rows
        self.add(a.title, a.blocks)
        self.mark_loop_start()
        self.wait(0.5)

        cached = set()                                 # names the server holds so far

        def serve(row, colour_hit, colour_miss, extra=()):
            """Name the blocks left to right. A block is reused only if every block before it was."""
            hits, still_matching = 0, True
            for k, h in enumerate(row.hashes):
                still_matching = still_matching and h in cached
                hits += still_matching
                anims = [row.name_block(k, colour_hit if still_matching else colour_miss)]
                if still_matching:                     # point out the stored block with the same name
                    anims.append(Indicate(a.chips[k], color=GOOD, scale_factor=1.15))
                self.play(*anims, *(extra if k == 0 else ()), run_time=0.75)
            cached.update(row.hashes)
            return hits * BLOCK

        # ---- A: nothing is cached yet, so every block is computed and stored ----
        self.say("Cut the prompt into blocks of 4 tokens")
        self.play(FadeIn(a.partial_note), run_time=0.5)
        self.wait(0.5)
        self.say("Each block's name hashes its tokens and the name before")
        reused = serve(a, GOOD, INK)
        self.play(FadeIn(a.result(reused, MUTED)), run_time=0.4)
        self.wait(0.6)

        # ---- B: the same opening, so the first three names are already known ----
        self.say("B starts the same way, then asks something else")
        self.play(FadeIn(b.title), FadeIn(b.blocks), FadeIn(b.partial_note), run_time=0.6)
        reused = serve(b, GOOD, INK)
        self.say("3 names match: those 12 tokens are not processed again", GOOD)
        self.play(FadeIn(b.result(reused, GOOD)), run_time=0.4)
        self.wait(1.0)

        # ---- C: one early token differs, so every name from there on is new ----
        self.say("C changes a single token in the first block", BAD)
        self.play(FadeIn(c.title), FadeIn(c.blocks), FadeIn(c.partial_note), run_time=0.6)
        self.play(Indicate(c.squares[1], color=BAD, scale_factor=2.0), run_time=0.7)
        reused = serve(c, GOOD, BAD)
        self.say("Every later name changes too, so nothing is reused", BAD)
        self.play(FadeIn(c.result(reused, BAD)), run_time=0.4)
        self.wait(1.0)

        self.say("So put whatever changes at the end of the prompt", HOT)
        self.loop_back()
