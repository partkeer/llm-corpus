"""The generation loop: the model scores the next token, a separate step chooses one, and it is appended.

GenerationLoopAppend: run 1 of the note's code. The prompt is "the dog". On each trip round the
loop the whole sequence goes into the model, the model returns a score for every token in the
vocabulary, the top one is chosen, and the chosen token joins the end of the sequence. The
output is "sat on the mat ." and then the model predicts <eos>, so the loop stops with the
reason end_turn.

The toy model below is copied from the note, so the bars are its real probabilities.

Embedded in theory/04-generation/autoregressive-generation-loop.md
Render with:  python animations/render.py generation-loop-append
"""

import numpy as np

from common.style import *

# ---- The note's toy model: next-word scores from counting which word follows each pair ----
corpus = ("the cat sat on the mat . <eos> the dog sat on the rug . <eos> "
          "the dog sat on the mat . <eos> the cat saw the dog . <eos>").split()
vocab = sorted(set(corpus))
tok = {w: i for i, w in enumerate(vocab)}
counts = {}
for a, b, c in zip(corpus, corpus[1:], corpus[2:]):
    counts.setdefault((tok[a], tok[b]), np.full(len(vocab), 0.01))[tok[c]] += 1


def model(ids):
    return np.log(counts.get((ids[-2], ids[-1]), np.ones(len(vocab))))


def run(prompt):
    """Greedy generation, as in run 1 of the note. Returns the probabilities and choice at each step."""
    ids, steps = [tok[w] for w in prompt.split()], []
    while True:
        logits = model(ids)
        probs = np.exp(logits) / np.exp(logits).sum()
        nxt = int(np.argmax(logits))
        steps.append((probs, nxt))
        if vocab[nxt] == "<eos>":
            return steps
        ids.append(nxt)


PROMPT = "the dog"
STEPS = run(PROMPT)
assert [vocab[n] for _, n in STEPS] == ["sat", "on", "the", "mat", ".", "<eos>"]

ROW_Y, ROW_X0, ROW_PITCH = 2.75, -5.9, 1.12
MID_Y = -0.35
MODEL_AT, CHOOSE_AT = np.array([-4.9, MID_Y, 0]), np.array([4.4, MID_Y, 0])
BAR_X, BAR_TOP, BAR_PITCH = -1.25, 1.45, 0.4


class GenerationLoopAppend(LoopScene):
    def construct(self):
        def token(word, colour):
            box = cell(1.0, 0.56, color=colour, stroke_width=2).set_fill(BG, 1.0)
            return VGroup(box, label_in(box, word, size=SIZE_LABEL))

        def slot(i):
            return np.array([ROW_X0 + ROW_PITCH * i, ROW_Y, 0])

        prompt = VGroup(*[token(w, PRIMARY).move_to(slot(i)) for i, w in enumerate(PROMPT.split())])
        n_prompt = len(prompt)

        model_box = cell(2.3, 1.5, color=INK, stroke_width=3).move_to(MODEL_AT)
        model_name = T("model", size=SIZE_BODY).move_to(MODEL_AT)
        choose_box = cell(2.3, 1.5, color=INK, stroke_width=3).move_to(CHOOSE_AT)
        choose_name = T("choose", size=SIZE_BODY).move_to(CHOOSE_AT)
        choose_note = VGroup(T("outside the model", size=SIZE_SMALL, color=MUTED),
                             T("here: take the top score", size=SIZE_SMALL, color=MUTED)).arrange(DOWN, buff=0.14)
        choose_note.next_to(choose_box, DOWN, buff=0.25)

        bars = Bars(vocab, np.zeros(len(vocab)), start=[BAR_X, BAR_TOP, 0], pitch=BAR_PITCH, thickness=0.26,
                    full=2.6, vertical=False)
        bars_name = T("a score for every token", size=SIZE_SMALL, color=MUTED).move_to([BAR_X + 0.35, BAR_TOP + 0.52, 0])

        def arrow(start, end):
            return Arrow(start, end, color=MUTED, stroke_width=3, buff=0, max_tip_length_to_length_ratio=0.18)

        into = arrow([MODEL_AT[0], ROW_Y - 0.45, 0], [MODEL_AT[0], MID_Y + 0.82, 0])
        into_name = VGroup(T("the sequence", size=SIZE_SMALL, color=MUTED), T("so far", size=SIZE_SMALL, color=MUTED))
        into_name.arrange(DOWN, buff=0.14, aligned_edge=LEFT).next_to(into, RIGHT, buff=0.2)
        out = arrow([MODEL_AT[0] + 1.25, MID_Y, 0], [BAR_X - 1.15, MID_Y, 0])
        pick = arrow([BAR_X + 2.8, MID_Y, 0], [CHOOSE_AT[0] - 1.25, MID_Y, 0])

        self.add(prompt, model_box, model_name, choose_box, choose_name, choose_note, bars, bars_name,
                 into, into_name, out, pick)
        self.mark_loop_start()
        self.wait(0.6)

        def lit(*mobs):
            return [m.animate.set_color(HOT) for m in mobs]

        def unlit(*mobs):
            return [m.animate.set_color(INK if m in (model_box, model_name, choose_box, choose_name) else MUTED)
                    for m in mobs]

        def trip(step, slow):
            probs, nxt = STEPS[step]
            word, stop = vocab[nxt], vocab[nxt] == "<eos>"
            k = 1.0 if slow else 0.5

            if slow:
                self.say("The sequence so far goes into the model")
            self.play(*lit(into, model_box, model_name), run_time=0.6 * k)
            if slow:
                self.wait(0.3)
                self.say("Out comes a score for every token")
            self.play(*unlit(into, model_box, model_name), *lit(out), *bars.resize(probs), run_time=0.7 * k)
            if slow:
                self.wait(0.3)
                self.say(f"A separate step chooses one: {word}")
            chosen = token(word, BAD if stop else GOOD).move_to(CHOOSE_AT + UP * 1.2)
            self.play(*unlit(out), *lit(pick, choose_box, choose_name), bars.bars[nxt].animate.set_fill(HOT),
                      bars.labels[nxt].animate.set_color(HOT), FadeIn(chosen, shift=0.2 * UP), run_time=0.7 * k)
            if stop:
                return chosen
            if slow:
                self.wait(0.3)
                self.say("Append it, then go round again")
            self.play(chosen.animate(path_arc=PI / 3).move_to(slot(n_prompt + step)),
                      *unlit(pick, choose_box, choose_name), bars.bars[nxt].animate.set_fill(PRIMARY),
                      bars.labels[nxt].animate.set_color(INK), run_time=0.8 * (1.0 if slow else 0.6))
            return chosen

        # ---- 1. One trip round the loop, slowly ----
        trip(0, slow=True)
        self.wait(0.2)

        # ---- 2. Four more trips ----
        self.say("Each trip adds exactly one token")
        for step in range(1, len(STEPS) - 1):
            trip(step, slow=False)

        # ---- 3. The model predicts the end marker ----
        self.say("The model predicts <eos>: the loop stops", HOT)
        trip(len(STEPS) - 1, slow=False)
        reason = T("stop reason: end_turn", size=SIZE_LABEL, color=HOT).move_to([4.2, ROW_Y, 0])
        self.play(FadeIn(reason, shift=0.15 * UP), run_time=0.5)
        self.loop_back()
