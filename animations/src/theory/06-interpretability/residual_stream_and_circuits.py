"""An induction circuit: one head leaves a note in the residual stream and a later head reads it.

InductionCircuitTwoHeads: the note's hand-built two-layer model on "<bos> the dog sat on the".
Each position's stream has four regions: TOK, POS, PREV and OUT. Head 1 writes each token's
previous token into PREV. Head 2, at the last "the", looks for the position whose PREV note is
"the", finds "dog" with attention weight 1.0, and copies "dog" into OUT. The logits are dog 5.00
(from head 2) against cat 2.00 (a bigram habit on the direct path), so the prediction is "dog".
With head 1 switched off there are no notes, head 2 falls back to <bos>, the dog logit drops to
0.00 and the prediction reverts to "cat".

The model below is the note's code, and every value drawn is asserted against it.

Embedded in theory/06-interpretability/residual-stream-and-circuits.md
Render with:  python animations/render.py induction-circuit-two-heads
"""

import numpy as np

from common.style import *

# ---- The note's model ----
vocab = ["<bos>", "the", "dog", "cat", "sat", "on"]
V, TMAX = len(vocab), 8
TOK, POS, PREV, OUT = slice(0, V), slice(V, V + TMAX), slice(V + TMAX, 2 * V + TMAX), slice(2 * V + TMAX, 3 * V + TMAX)
d = 3 * V + TMAX


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def head(stream, W_QK, W_OV):
    scores = stream @ W_QK @ stream.T
    scores[np.triu_indices(len(stream), k=1)] = -np.inf
    pattern = softmax(scores)
    return pattern @ stream @ W_OV, pattern


QK1, OV1 = np.zeros((d, d)), np.zeros((d, d))
QK1[POS, POS] = 20 * np.eye(TMAX, k=-1)
OV1[TOK, PREV] = np.diag([0, 1, 1, 1, 1, 1])
QK2, OV2 = np.zeros((d, d)), np.zeros((d, d))
QK2[TOK, PREV] = 20 * np.eye(V)
QK2[TOK, TOK.start] = 10
OV2[TOK, OUT] = np.diag([0, 1, 1, 1, 1, 1])
W_U = np.zeros((d, V))
W_U[OUT] = 5 * np.eye(V)
W_U[TOK.start + vocab.index("the"), vocab.index("cat")] = 2

WORDS = ["<bos>", "the", "dog", "sat", "on", "the"]


def run(ablate_head1=False):
    ids = [vocab.index(w) for w in WORDS]
    embed = np.zeros((len(ids), d))
    embed[np.arange(len(ids)), ids] = 1
    embed[np.arange(len(ids)), V + np.arange(len(ids))] = 1
    out1, pat1 = head(embed, QK1, OV1)
    if ablate_head1:
        out1 = np.zeros_like(out1)
    out2, pat2 = head(embed + out1, QK2, OV2)
    logits = (embed + out1 + out2)[-1] @ W_U
    return out1, out2, pat1, pat2, logits


def region(vector, part):
    """The token written in one region of one position's stream, or "" if the region is empty."""
    values = vector[part]
    return vocab[int(values.argmax())] if values.max() > 0.5 else ""


out1, out2, pat1, pat2, logits = run()
NOTES = [region(row, PREV) for row in out1]                       # what head 1 wrote at each position
assert NOTES == ["", "", "the", "dog", "sat", "on"]
assert [int(i) for i in pat1.argmax(1)] == [0, 0, 1, 2, 3, 4]
LOOKS_AT = int(pat2[-1].argmax())
assert WORDS[LOOKS_AT] == "dog" and round(float(pat2[-1, LOOKS_AT]), 2) == 1.0
assert region(out2[-1], OUT) == "dog"
DOG, CAT = float(logits[vocab.index("dog")]), float(logits[vocab.index("cat")])
assert (round(DOG, 2), round(CAT, 2)) == (5.0, 2.0)
_, off2, _, off_pat2, off_logits = run(ablate_head1=True)
FALLBACK = int(off_pat2[-1].argmax())
assert WORDS[FALLBACK] == "<bos>" and region(off2[-1], OUT) == ""
assert (round(float(off_logits[2]), 2), round(float(off_logits[3]), 2)) == (0.0, 2.0)

N = len(WORDS)
COL_X0, COL_DX, CELL_W, CELL_H = -3.95, 1.9, 1.7, 0.46
TOKEN_Y, ROW_Y0, ROW_DY = 2.2, 1.35, 0.55                 # token row, first stream row, row pitch
ROWS = ["TOK", "POS", "PREV", "OUT"]
BAR_X0, BAR_UNIT, DOG_Y, CAT_Y = -3.6, 0.9, -1.5, -2.2


def col(k):
    return COL_X0 + COL_DX * k


class InductionCircuitTwoHeads(LoopScene):
    def construct(self):
        # ---- Tokens, and under each one its residual stream in four regions ----
        tokens = VGroup()
        for k, word in enumerate(WORDS):
            box = cell(CELL_W, 0.55, color=INK, stroke_width=2).move_to([col(k), TOKEN_Y, 0])
            tokens.add(VGroup(box, label_in(box, word)))
        boxes = {name: [cell(CELL_W, CELL_H, stroke_width=1.5).move_to([col(k), ROW_Y0 - ROW_DY * r, 0]) for k in range(N)]
                 for r, name in enumerate(ROWS)}
        row_names = VGroup(*[T(name, size=SIZE_SMALL, color=MUTED).move_to([-6.75, ROW_Y0 - ROW_DY * r, 0], aligned_edge=LEFT)
                             for r, name in enumerate(ROWS)])
        filled = VGroup(*[label_in(boxes["TOK"][k], WORDS[k], size=SIZE_SMALL, color=MUTED) for k in range(N)],
                        *[label_in(boxes["POS"][k], str(k), size=SIZE_SMALL, color=MUTED) for k in range(N)])
        head1 = T("head 1: writes PREV", size=SIZE_SMALL, color=MUTED).move_to([-6.75, 3.6, 0], aligned_edge=LEFT)
        head2 = T("head 2: reads PREV, writes OUT", size=SIZE_SMALL, color=MUTED).move_to([-2.2, 3.6, 0], aligned_edge=LEFT)

        # ---- The two logits that matter, at the last position ----
        logit_name = T("logits at the last position", size=SIZE_SMALL, color=MUTED).move_to([-6.75, -0.9, 0], aligned_edge=LEFT)
        bar_names = VGroup(T("dog", size=SIZE_LABEL).move_to([BAR_X0 - 0.2, DOG_Y, 0], aligned_edge=RIGHT),
                           T("cat", size=SIZE_LABEL).move_to([BAR_X0 - 0.2, CAT_Y, 0], aligned_edge=RIGHT))
        axis = Line([BAR_X0, DOG_Y + 0.4, 0], [BAR_X0, CAT_Y - 0.4, 0], color=MUTED, stroke_width=2)

        self.add(tokens, *[b for name in ROWS for b in boxes[name]], row_names, filled, head1, head2,
                 logit_name, bar_names, axis)
        self.mark_loop_start()
        self.wait(0.5)

        def arc(src, dst, color, width, bulge=0.45):
            """An arrow over the token row from one position to an earlier one."""
            start, end = np.array([col(src) - 0.25, TOKEN_Y + 0.33, 0]), np.array([col(dst) + 0.25, TOKEN_Y + 0.33, 0])
            angle = 4 * np.arctan(bulge / (np.linalg.norm(start - end) / 2))
            return CurvedArrow(start, end, angle=angle, color=color, stroke_width=width, tip_length=0.18)

        def bar(value, y, color):
            length = max(value * BAR_UNIT, 0.03)
            return Rectangle(width=length, height=0.42, stroke_width=0).set_fill(color, 1).move_to(
                [BAR_X0 + length / 2, y, 0])

        def value_text(value, y, color=INK):
            return T(f"{value:.2f}", size=SIZE_LABEL, color=color).move_to(
                [BAR_X0 + max(value * BAR_UNIT, 0.03) + 0.2, y, 0], aligned_edge=LEFT)

        # ---- 1. Where things start ----
        self.say("Each position's stream starts with two entries")
        self.wait(0.6)

        # ---- 2. Head 1 writes notes ----
        self.say("Head 1 notes down each token's previous token")
        arcs1 = VGroup(*[arc(k, k - 1, PRIMARY if NOTES[k] else MUTED, 3.5, bulge=0.3) for k in range(1, N)])
        self.play(head1.animate.set_color(PRIMARY), *[Create(a) for a in arcs1], run_time=0.7)
        notes = {k: label_in(boxes["PREV"][k], NOTES[k], size=SIZE_SMALL, color=PRIMARY) for k in range(N) if NOTES[k]}
        self.play(*[TransformFromCopy(tokens[k - 1][1], notes[k]) for k in notes], run_time=0.8)
        self.wait(0.5)
        self.play(FadeOut(arcs1), head1.animate.set_color(MUTED), run_time=0.3)

        # ---- 3. Head 2 reads them ----
        last = N - 1
        self.say('Head 2 asks: whose previous token is "the"?')
        self.play(head2.animate.set_color(HOT), boxes["TOK"][last].animate.set_stroke(HOT, 4), run_time=0.4)
        self.wait(0.3)
        self.play(boxes["PREV"][LOOKS_AT].animate.set_stroke(HOT, 4), notes[LOOKS_AT].animate.set_color(HOT), run_time=0.4)
        look = arc(last, LOOKS_AT, HOT, 5)
        weight = T("weight 1.0", size=SIZE_SMALL, color=HOT).move_to([(col(last) + col(LOOKS_AT)) / 2, TOKEN_Y + 1.03, 0])
        self.play(Create(look), FadeIn(weight), run_time=0.6)
        self.wait(0.4)

        self.say('It finds "dog" and copies it to OUT')
        written = label_in(boxes["OUT"][last], "dog", size=SIZE_SMALL, color=HOT)
        self.play(TransformFromCopy(tokens[LOOKS_AT][1], written), boxes["OUT"][last].animate.set_stroke(HOT, 4), run_time=0.8)
        self.wait(0.4)

        # ---- 4. The logits ----
        self.say("Context beats habit: the prediction is dog")
        dog_bar, cat_bar = bar(0, DOG_Y, HOT), bar(0, CAT_Y, MUTED)
        dog_value, cat_value = value_text(DOG, DOG_Y), value_text(CAT, CAT_Y)
        dog_why = T("from head 2", size=SIZE_SMALL, color=HOT).next_to(dog_value, RIGHT, buff=0.3)
        cat_why = T('habit: "the cat"', size=SIZE_SMALL, color=MUTED).next_to(cat_value, RIGHT, buff=0.3)
        self.add(dog_bar, cat_bar)
        self.play(dog_bar.animate.become(bar(DOG, DOG_Y, HOT)), cat_bar.animate.become(bar(CAT, CAT_Y, MUTED)), run_time=0.7)
        guess_name = T("prediction", size=SIZE_SMALL, color=MUTED).move_to([5.3, DOG_Y + 0.05, 0])
        guess = T("dog", size=SIZE_TITLE, color=GOOD).move_to([5.3, CAT_Y + 0.1, 0])
        self.play(FadeIn(dog_value), FadeIn(cat_value), FadeIn(dog_why), FadeIn(cat_why), FadeIn(guess_name), FadeIn(guess),
                  run_time=0.4)
        self.wait(1.0)

        # ---- 5. Switch head 1 off ----
        self.say("Switch off head 1: no notes, so no match", BAD)
        strike = Line(head1.get_left() + LEFT * 0.08, head1.get_right() + RIGHT * 0.08, color=BAD, stroke_width=5)
        self.play(Create(strike), run_time=0.3)
        self.play(*[FadeOut(note) for note in notes.values()], boxes["PREV"][LOOKS_AT].animate.set_stroke(MUTED, 1.5),
                  run_time=0.5)
        rest = arc(last, FALLBACK, BAD, 5)
        self.play(Transform(look, rest), weight.animate.move_to([(col(last) + col(FALLBACK)) / 2, TOKEN_Y + 1.03, 0]).set_color(BAD),
                  run_time=0.6)
        zero_value = value_text(0, DOG_Y, BAD)
        self.play(FadeOut(written), boxes["OUT"][last].animate.set_stroke(MUTED, 1.5), FadeOut(dog_why),
                  dog_bar.animate.become(bar(0, DOG_Y, HOT)), Transform(dog_value, zero_value), run_time=0.6)
        self.say("Head 2 rests on <bos> and the habit wins: cat", BAD)
        new_guess = T("cat", size=SIZE_TITLE, color=BAD).move_to(guess)
        self.play(Transform(guess, new_guess), run_time=0.4)
        self.wait(0.8)
        self.say("Head 1 matters only through head 2")
        self.loop_back(hold=2.2)
