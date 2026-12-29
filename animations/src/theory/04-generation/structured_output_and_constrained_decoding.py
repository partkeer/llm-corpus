"""Constrained decoding: at every step, tokens that would break the format are masked out before sampling.

ConstrainedDecodingMask: the note's example. The format is {"age": N}, written as a state machine
with states 0 to 12. The vocabulary has 33 tokens and the "model" is random scores. At each step
the tokens that keep the output valid stay (green), every other token's score is set to minus
infinity (red, then gone), and one of the survivors is sampled. A token that covers several
characters moves the marker several states. The first output is {"age": 938}, and all 1,000
outputs are valid with the mask against none without it.

The state machine, vocabulary and random scores below are copied from the note's code and run
with the same seed, so the allowed sets and the sampled tokens are the note's.

Embedded in theory/04-generation/structured-output-and-constrained-decoding.md
Render with:  python animations/render.py constrained-decoding-mask
"""

import numpy as np

from common.style import *

# ---- The note's state machine, vocabulary and index ----
PREFIX = '{"age": '
FIRST, SECOND, THIRD, DONE = 8, 9, 10, 12


def step(state, ch):
    if state < FIRST:
        return state + 1 if ch == PREFIX[state] else None
    if state == FIRST:
        return SECOND if ch in "123456789" else None
    if state in (SECOND, THIRD):
        return state + 1 if ch in "0123456789" else (DONE if ch == "}" else None)
    if state == 11:
        return DONE if ch == "}" else None
    return None


VOCAB = ['{', '{"', '"', 'a', 'g', 'e', 'ge', 'age', '":', '": ', ':', ' ', '}', '}}', '7}', '42', '100',
         'name', 'the', ' years', 'null', '\n'] + list("0123456789") + ["<eos>"]
EOS = len(VOCAB) - 1


def walk(state, token):
    for ch in token:
        state = step(state, ch)
        if state is None:
            return None
    return state


INDEX = {s: {} for s in range(DONE + 1)}
for s in INDEX:
    for tid, tok in enumerate(VOCAB[:-1]):
        end = walk(s, tok)
        if end is not None:
            INDEX[s][tid] = end
INDEX[DONE][EOS] = DONE


def first_output():
    """The note's first constrained generation (seed 0), recording each step."""
    rng = np.random.default_rng(0)
    state, out, steps = 0, "", []
    for _ in range(12):
        logits = rng.normal(size=len(VOCAB))
        allowed = list(INDEX[state])
        mask = np.full(len(VOCAB), -np.inf)
        mask[allowed] = 0.0
        masked = logits + mask
        kept = np.exp(masked - masked.max())
        kept /= kept.sum()
        tid = int(rng.choice(len(VOCAB), p=kept))
        raw = np.exp(logits - logits.max())
        steps.append(dict(state=state, allowed=allowed, tid=tid, raw=raw / raw.sum(), kept=kept))
        if tid == EOS:
            break
        out += VOCAB[tid]
        state = INDEX[state][tid]
    return steps, out


STEPS, OUTPUT = first_output()
assert OUTPUT == '{"age": 938}'
assert [VOCAB[t] for t in INDEX[0]] == ['{', '{"']

COLS = 11
CHIP_W, CHIP_H, CHIP_DX, CHIP_DY = 1.1, 0.58, 1.2, 0.72
GRID_X0, GRID_Y0 = -6.0, 0.72
CHAIN_X0, CHAIN_Y = -6.0, 2.45
OUT_Y = -1.9
EDGES = ["{", '"', "a", "g", "e", '"', ":", "_", "1-9", "0-9", "0-9", "}"]


def shown(token):
    return token.replace(" ", "_").replace("\n", "\\n")


def on_line(text, at, size=SIZE_SMALL, color=INK):
    """Text centred on `at` sideways but sitting on a shared baseline, so that a lone quote mark
    stays high and a lone underscore stays low instead of both being centred."""
    ruled = T("x" + text, size=size, color=color)
    ruled.shift(UP * (at[1] - ruled[0].get_center()[1]))
    glyphs = VGroup(*ruled[1:])
    return glyphs.shift(RIGHT * (at[0] - glyphs.get_center()[0]))


class ConstrainedDecodingMask(LoopScene):
    def construct(self):
        # ---- The format as a chain of states ----
        def state_at(k):
            return np.array([CHAIN_X0 + k, CHAIN_Y, 0])

        title = VGroup(T("format:", size=SIZE_SMALL, color=MUTED), T('{"age": N}', size=SIZE_LABEL),
                       T("N is a whole number from 1 to 999", size=SIZE_SMALL, color=MUTED)).arrange(RIGHT, buff=0.3)
        title.move_to([0, 3.5, 0])
        chain = VGroup()
        for k in range(DONE + 1):
            ring = Circle(radius=0.25, color=MUTED, stroke_width=2).move_to(state_at(k))
            chain.add(ring, T(str(k), size=SIZE_SMALL, color=MUTED).move_to(ring))
            if k < DONE:
                chain.add(Line(state_at(k) + RIGHT * 0.25, state_at(k + 1) + LEFT * 0.25, color=MUTED, stroke_width=2))
                chain.add(on_line(EDGES[k], state_at(k) + RIGHT * 0.5 + UP * 0.42))
        for k in (SECOND, THIRD):                      # a closing brace may come early
            chain.add(ArcBetweenPoints(state_at(k) + DOWN * 0.27, state_at(DONE) + DOWN * 0.27 + LEFT * 0.05 * (DONE - k),
                                       angle=PI / 3, color=MUTED, stroke_width=2))
        chain.add(T("}", size=SIZE_SMALL, color=INK).move_to(state_at(10) + RIGHT * 0.5 + DOWN * 0.78))
        marker = Circle(radius=0.34, color=HOT, stroke_width=5).move_to(state_at(0))

        # ---- The vocabulary as a grid of chips, shaded by score ----
        def shade(p, top):
            return 0.06 + 0.6 * float(p) / float(top)

        boxes, labels = [], []
        for i, token in enumerate(VOCAB):
            at = [GRID_X0 + CHIP_DX * (i % COLS), GRID_Y0 - CHIP_DY * (i // COLS), 0]
            box = cell(CHIP_W, CHIP_H, color=MUTED, stroke_width=1.5).move_to(at)
            box.set_fill(PRIMARY, shade(STEPS[0]["raw"][i], STEPS[0]["raw"].max()))
            boxes.append(box)
            labels.append(on_line(shown(token), box.get_center()))
        grid_name = T("vocabulary: 33 tokens (shade = score, _ = space)", size=SIZE_SMALL, color=MUTED).move_to(
            [GRID_X0 - CHIP_W / 2, GRID_Y0 + 0.62, 0], aligned_edge=LEFT)

        # ---- The output line ----
        out_name = T("output", size=SIZE_LABEL, color=MUTED).move_to([GRID_X0 - CHIP_W / 2, OUT_Y, 0], aligned_edge=LEFT)
        out_text = T(OUTPUT, size=SIZE_TITLE).move_to([-4.7, OUT_Y, 0], aligned_edge=LEFT)
        glyphs = iter(out_text)                         # Text keeps one shape per visible character

        self.add(title, chain, marker, *boxes, *labels, grid_name, out_name)
        self.mark_loop_start()
        self.wait(0.6)

        def colour_mask(k, faded):
            """Allowed tokens turn green. The rest turn red and, once faded, almost disappear."""
            info, anims = STEPS[k], []
            for i in range(len(VOCAB)):
                if i in info["allowed"]:
                    anims.append(boxes[i].animate.set_stroke(GOOD, 3.5, opacity=1).set_fill(GOOD, 0.15 + 0.55 * info["kept"][i]))
                    anims.append(labels[i].animate.set_opacity(1))
                elif faded:
                    anims.append(boxes[i].animate.set_stroke(BAD, 1.5, opacity=0.3).set_fill(BAD, 0.0))
                    anims.append(labels[i].animate.set_opacity(0.18))
                else:
                    anims.append(boxes[i].animate.set_stroke(BAD, 2.5, opacity=1).set_fill(BAD, 0.22))
            return anims

        def sample(k):
            """The chosen chip lights up and its characters join the output."""
            tid = STEPS[k]["tid"]
            anims = [boxes[tid].animate.set_stroke(HOT, 5, opacity=1).set_fill(HOT, 0.35)]
            if tid != EOS:
                piece = VGroup(*[next(glyphs) for ch in VOCAB[tid] if not ch.isspace()])
                anims.append(TransformFromCopy(labels[tid], piece))
            return anims

        def move_on(k, show_scores):
            """Move the marker to the state the token leads to. Then either show the next step's
            scores in full, or (for the quick steps) go straight to the next step's mask."""
            info = STEPS[k]
            anims = [marker.animate.move_to(state_at(INDEX[info["state"]][info["tid"]]))]
            if not show_scores:
                return anims + colour_mask(k + 1, faded=True)
            nxt = STEPS[k + 1]["raw"]
            for i in range(len(VOCAB)):
                anims.append(boxes[i].animate.set_stroke(MUTED, 1.5, opacity=1).set_fill(PRIMARY, shade(nxt[i], nxt.max())))
                anims.append(labels[i].animate.set_opacity(1))
            return anims

        def choose(k, look=0.3):
            self.wait(look)
            self.play(*sample(k), run_time=0.3)
            self.wait(0.25)

        # ---- 1. State 0, slowly ----
        self.say("State 0: which tokens keep the output valid?")
        self.play(*colour_mask(0, faded=False), run_time=0.3)
        self.wait(1.0)
        self.say("Every other score is set to minus infinity")
        self.play(*colour_mask(0, faded=True), run_time=0.3)
        self.wait(0.7)
        self.say("Sample from the tokens that are left")
        self.play(*sample(0), run_time=0.5)
        self.wait(0.3)
        self.say("Two characters at once: on to state 2")
        self.play(*move_on(0, show_scores=True), run_time=0.3)
        self.wait(0.5)

        # ---- 2. The fixed text ----
        self.say("The same at every step")
        self.play(*colour_mask(1, faded=True), run_time=0.25)
        choose(1)
        self.play(*move_on(1, show_scores=False), run_time=0.25)
        choose(2)
        self.play(*move_on(2, show_scores=True), run_time=0.25)

        # ---- 3. The number ----
        self.say("State 8: a number starts, but not with 0")
        self.play(*colour_mask(3, faded=True), run_time=0.25)
        choose(3, look=1.0)
        self.play(*move_on(3, show_scores=True), run_time=0.25)
        self.say("State 9: another digit, or close with }")
        self.play(*colour_mask(4, faded=True), run_time=0.25)
        choose(4, look=1.0)
        self.play(*move_on(4, show_scores=False), run_time=0.25)
        choose(5)
        self.play(*move_on(5, show_scores=False), run_time=0.25)
        choose(6)
        self.say("At the end only <eos> is allowed")
        self.play(*move_on(6, show_scores=False), run_time=0.25)
        choose(7, look=0.5)

        # ---- 4. The result ----
        self.say("The model could not leave the format", GOOD)
        with_mask = T("with the mask:    1000 of 1000 valid", size=SIZE_SMALL, color=GOOD)
        without = T("without the mask:    0 of 1000 valid", size=SIZE_SMALL, color=BAD)
        tally = VGroup(with_mask, without).arrange(DOWN, buff=0.22, aligned_edge=RIGHT).move_to(
            [6.55, OUT_Y, 0], aligned_edge=RIGHT)
        self.play(out_text.animate.set_color(GOOD), FadeIn(tally, shift=0.15 * UP), run_time=0.6)
        self.loop_back(hold=2.6, run_time=0.6)
