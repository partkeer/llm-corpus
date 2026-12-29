"""Byte-pair encoding: the vocabulary is built by gluing together the most frequent neighbouring pair.

BpeMerges: the note's small example. The training text holds `low` 6 times, `lowest` twice,
`widest` 3 times and `oldest` 4 times. Four merges are learned in turn: e + s (seen 9 times),
es + t (9), l + o (8) and lo + w (8). At the end `lowest` is two symbols, `low` and `est`.

The pair counts are worked out here from the words and their counts, and checked against the
note's table.

Embedded in theory/01-foundations/tokenisation.md
Render with:  python animations/render.py bpe-merges
"""

from common.style import *

WORDS = [("low", 6), ("lowest", 2), ("widest", 3), ("oldest", 4)]
MERGES = [("e", "s", 9), ("es", "t", 9), ("l", "o", 8), ("lo", "w", 8)]      # pair and the note's count

X0, PITCH, BOX = -4.9, 0.84, 0.74          # centre of the first letter, spacing, box size
ROW_Y = [1.95, 0.9, -0.15, -1.2]
COUNT_X = -6.25
PANEL_X = 3.75


class Symbol:
    """One box in a word: a single letter at the start, a longer piece after a merge."""

    def __init__(self, row, start, end, text, base):
        self.text, self.start, self.end, self.base = text, start, end, base
        width = (end - start) * PITCH + BOX
        colour = MUTED if base else PRIMARY
        box = cell(width, BOX, color=colour, stroke_width=2, fill_opacity=0.0 if base else 0.18)
        box.move_to([X0 + PITCH * (start + end) / 2, ROW_Y[row], 0])
        self.mob = VGroup(box, label_in(box, text, size=SIZE_BODY))


class BpeMerges(LoopScene):
    def construct(self):
        rows = [[Symbol(r, i, i, ch, True) for i, ch in enumerate(word)] for r, (word, _) in enumerate(WORDS)]
        counts = VGroup(*[T(f"×{n}", size=SIZE_BODY, color=INK).move_to([COUNT_X, ROW_Y[r], 0])
                          for r, (_, n) in enumerate(WORDS)])
        head_words = T("training words", size=SIZE_SMALL, color=MUTED).move_to(
            [X0 - BOX / 2, ROW_Y[0] + 0.85, 0], aligned_edge=LEFT)
        head_count = T("count", size=SIZE_SMALL, color=MUTED).move_to([COUNT_X, ROW_Y[0] + 0.85, 0])
        head_pair = T("most frequent pair", size=SIZE_SMALL, color=MUTED).move_to([PANEL_X, 2.3, 0])
        head_vocab = T("new symbols", size=SIZE_SMALL, color=MUTED).move_to([PANEL_X, -0.35, 0])

        letters = VGroup(*[s.mob for row in rows for s in row])
        self.add(letters, counts, head_words, head_count, head_pair, head_vocab)
        self.mark_loop_start()
        self.wait(0.6)

        # Where each new symbol will sit in the list on the right.
        chip_widths = [0.5 + 0.32 * len(a + b) for a, b, _ in MERGES]
        total_width = sum(chip_widths) + 0.2 * (len(MERGES) - 1)
        chip_x, x = [], PANEL_X - total_width / 2
        for w in chip_widths:
            chip_x.append(x + w / 2)
            x += w + 0.2

        tally = None
        for step, (a, b, expected) in enumerate(MERGES):
            slow = step == 0
            speed = 1.0 if slow else 0.7

            # ---- Find every place where the pair occurs ----
            matches = []
            for r, row in enumerate(rows):
                i = 0
                while i < len(row) - 1:
                    if row[i].text == a and row[i + 1].text == b:
                        matches.append((r, i))
                        i += 2
                    else:
                        i += 1
            hit_rows = sorted({r for r, _ in matches})
            total = sum(WORDS[r][1] for r, _ in matches)
            assert total == expected, (a, b, total)

            if slow:
                self.say("Find the most frequent neighbouring pair")
            else:
                self.say(f"Next: {a} + {b}, {total} times")
            pair = T(f"{a} + {b}", size=SIZE_TITLE, color=HOT).move_to([PANEL_X, 1.6, 0])
            adds = T(" + ".join(str(WORDS[r][1]) for r in hit_rows) + f" = {total}", size=SIZE_BODY).move_to(
                [PANEL_X, 0.85, 0])
            glow = [rows[r][i + d].mob[0].animate.set_stroke(HOT, 4).set_fill(HOT, 0.22)
                    for r, i in matches for d in (0, 1)]
            out = [FadeOut(tally)] if tally is not None else []
            self.play(*glow, *out, FadeIn(pair), *[counts[r].animate.set_color(HOT) for r in hit_rows],
                      run_time=0.7 * speed)
            self.play(FadeIn(adds, shift=0.1 * UP), run_time=0.4 * speed)
            tally = VGroup(pair, adds)
            self.wait(0.9 if slow else 0.25)

            # ---- Glue each occurrence into one symbol and add it to the vocabulary ----
            if slow:
                self.say(f"Glue it into one new symbol: {a + b}")
            anims, first = [], None
            for r, i in sorted(matches, key=lambda m: (m[0], -m[1])):
                left, right = rows[r][i], rows[r][i + 1]
                merged = Symbol(r, left.start, right.end, a + b, False)
                first = first or merged
                for old in (left, right):
                    anims.append(old.mob.animate.set_opacity(0) if old.base else FadeOut(old.mob))
                anims.append(FadeIn(merged.mob))
                rows[r][i:i + 2] = [merged]
            chip_box = cell(chip_widths[step], 0.62, color=PRIMARY, stroke_width=2, fill_opacity=0.18).move_to(
                [chip_x[step], -1.1, 0])
            chip = VGroup(chip_box, label_in(chip_box, a + b, size=SIZE_LABEL))
            self.play(*anims, *[counts[r].animate.set_color(INK) for r in hit_rows], run_time=0.6 * speed)
            self.play(TransformFromCopy(first.mob, chip), run_time=0.6 * speed)
            self.wait(0.5 if slow else 0.2)

        # ---- What four merges have done to one word ----
        self.say("lowest is now two pieces: low + est", GOOD)
        done = rows[1]
        self.play(FadeOut(tally), *[s.mob[0].animate.set_stroke(GOOD, 4).set_fill(GOOD, 0.25) for s in done],
                  run_time=0.6)
        self.loop_back()
