"""From one squeezed vector to attention: how the decoder came to look back at the source.

Seq2seqBottleneckToAttention: an encoder reads "the black cat sleeps" one word at a time. In the
first encoder-decoder models only its last state reached the decoder, so the whole sentence had
to fit in one fixed-size vector. Attention keeps every encoder state: for each output word the
decoder weighs all of them, blends them into a context vector, and writes from that.

The sentence and the weights are illustrative, chosen so that the word order differs between the
two languages ("black cat" becomes "chat noir"). The note describes the method without numbers.

Embedded in theory/01-foundations/before-transformers.md
Render with:  python animations/render.py seq2seq-bottleneck-to-attention
"""

from common.style import *

SOURCE = ["the", "black", "cat", "sleeps"]
TARGET = ["le", "chat", "noir", "dort"]
WEIGHTS = [                                   # one row per output word: how much it draws on each source word
    [0.90, 0.04, 0.04, 0.02],
    [0.05, 0.10, 0.80, 0.05],
    [0.03, 0.85, 0.10, 0.02],
    [0.02, 0.03, 0.10, 0.85],
]
assert all(abs(sum(row) - 1) < 1e-9 for row in WEIGHTS)

XS = [-2.9, -0.7, 1.5, 3.7]
ENC_Y, DEC_Y, MID_Y = 1.7, -1.3, 0.2
BW, BH = 1.5, 0.75


def chain(y):
    return VGroup(*[Arrow([XS[i] + BW / 2, y, 0], [XS[i + 1] - BW / 2, y, 0], buff=0.08, color=MUTED, stroke_width=3,
                          max_tip_length_to_length_ratio=0.3) for i in range(3)])


class Seq2seqBottleneckToAttention(LoopScene):
    def construct(self):
        # ---- Opening picture: an encoder row above a decoder row ----
        enc = VGroup(*[cell(BW, BH).move_to([x, ENC_Y, 0]) for x in XS])
        dec = VGroup(*[cell(BW, BH).move_to([x, DEC_Y, 0]) for x in XS])
        enc_names = VGroup(*[label_in(b, f"state {i + 1}", size=SIZE_SMALL, color=MUTED) for i, b in enumerate(enc)])
        words = VGroup(*[label_in(Rectangle(width=BW, height=0.5).move_to([x, ENC_Y + 0.95, 0]), w)
                         for x, w in zip(XS, SOURCE)])
        enc_chain, dec_chain = chain(ENC_Y), chain(DEC_Y)
        enc_lane = T("encoder", size=SIZE_SMALL, color=MUTED).move_to([XS[0] - BW / 2 - 0.35, ENC_Y, 0], aligned_edge=RIGHT)
        dec_lane = T("decoder", size=SIZE_SMALL, color=MUTED).move_to([XS[0] - BW / 2 - 0.35, DEC_Y, 0], aligned_edge=RIGHT)
        self.add(enc, dec, enc_names, words, enc_chain, dec_chain, enc_lane, dec_lane)
        self.mark_loop_start()
        self.wait(0.6)

        # ---- 1. The encoder reads one word at a time, and each state replaces the one before ----
        self.say("The encoder reads one word at a time")
        for i in range(4):
            anims = [enc[i].animate.set_stroke(PRIMARY, 3).set_fill(PRIMARY, 0.3), enc_names[i].animate.set_color(INK),
                     words[i].animate.set_color(HOT)]
            if i:
                anims += [enc[i - 1].animate.set_stroke(MUTED, 2.5, opacity=0.45).set_fill(PRIMARY, 0.05),
                          enc_names[i - 1].animate.set_color(MUTED).set_opacity(0.45),
                          words[i - 1].animate.set_color(INK)]
            self.play(*anims, run_time=0.5)
        self.play(words[3].animate.set_color(INK), run_time=0.2)
        self.wait(0.3)

        # ---- 2. Only the last state is handed over ----
        self.say("Only the last state reaches the decoder")
        vector = cell(2.3, 0.7, color=PRIMARY, fill_opacity=0.3, stroke_width=3).move_to([(XS[1] + XS[2]) / 2, MID_Y, 0])
        vector_name = label_in(vector, "one vector", size=SIZE_SMALL)
        pipe_in = VMobject(color=PRIMARY, stroke_width=4).set_points_as_corners(
            [enc[3].get_bottom(), [XS[3], MID_Y, 0], vector.get_right()])
        pipe_out = VMobject(color=PRIMARY, stroke_width=4).set_points_as_corners(
            [vector.get_left(), [XS[0], MID_Y, 0], dec[0].get_top()])
        self.play(Create(pipe_in), run_time=0.5)
        self.play(FadeIn(vector), FadeIn(vector_name), run_time=0.3)
        self.play(Create(pipe_out), run_time=0.5)
        self.wait(0.3)

        # ---- 3. The decoder writes the whole translation from it ----
        self.say("The decoder writes everything from it")
        out_words = VGroup(*[label_in(Rectangle(width=BW, height=0.5).move_to([x, DEC_Y - 0.95, 0]), w)
                             for x, w in zip(XS, TARGET)])
        for i in range(4):
            self.play(dec[i].animate.set_stroke(PRIMARY, 3).set_fill(PRIMARY, 0.3), FadeIn(out_words[i], shift=0.12 * DOWN),
                      run_time=0.4)
        self.wait(0.3)

        self.say("However long the sentence: one vector", BAD)
        self.play(vector.animate.set_stroke(BAD).set_fill(BAD, 0.35), pipe_in.animate.set_stroke(BAD),
                  pipe_out.animate.set_stroke(BAD), run_time=0.4)
        self.play(vector.animate.scale(1.12), vector_name.animate.scale(1.12), rate_func=there_and_back, run_time=0.6)
        self.wait(0.7)

        # ---- 4. Attention keeps every encoder state ----
        self.say("Attention: keep every encoder state", GOOD)
        self.play(FadeOut(vector), FadeOut(vector_name), FadeOut(pipe_in), FadeOut(pipe_out), FadeOut(out_words),
                  *[b.animate.set_stroke(MUTED, 2.5).set_fill(MUTED, 0) for b in dec], run_time=0.5)
        self.play(*[b.animate.set_stroke(GOOD, 3, opacity=1).set_fill(GOOD, 0.25) for b in enc],
                  *[n.animate.set_color(INK).set_opacity(1) for n in enc_names], run_time=0.6)
        self.wait(0.6)

        # ---- 5. For each output word: weigh the states, blend them, write ----
        self.say("For each output word, weigh the states")
        weights = [VGroup(*[label_in(enc[i], f"{w:.2f}", size=SIZE_LABEL) for i, w in enumerate(row)]) for row in WEIGHTS]
        out_words = VGroup(*[label_in(Rectangle(width=BW, height=0.5).move_to([x, DEC_Y - 0.95, 0]), w)
                             for x, w in zip(XS, TARGET)])

        def rays(k):
            """Lines from every encoder state to the context vector for output word k; thicker means more weight."""
            return VGroup(*[Line(enc[i].get_bottom() + DOWN * 0.06, [XS[k], MID_Y + 0.33, 0], color=GOOD,
                                 stroke_width=1.2 + 7 * w).set_stroke(opacity=0.35 + 0.65 * w)
                            for i, w in enumerate(WEIGHTS[k])])

        context = cell(1.45, 0.5, color=GOOD, fill_opacity=0.25).move_to([XS[0], MID_Y, 0])
        context_name = label_in(context, "context", size=SIZE_SMALL)
        blend = VGroup(context, context_name)
        down = Arrow([XS[0], MID_Y - 0.25, 0], dec[0].get_top(), buff=0.06, color=GOOD, stroke_width=3,
                     max_tip_length_to_length_ratio=0.25)
        lines = rays(0)
        self.play(FadeOut(enc_names), FadeIn(weights[0]),
                  *[enc[i].animate.set_fill(GOOD, 0.08 + 0.6 * w) for i, w in enumerate(WEIGHTS[0])],
                  Create(lines), run_time=0.6)
        self.play(FadeIn(blend), GrowArrow(down), run_time=0.3)
        self.play(dec[0].animate.set_stroke(PRIMARY, 3).set_fill(PRIMARY, 0.3), FadeIn(out_words[0], shift=0.12 * DOWN),
                  run_time=0.35)
        self.wait(0.5)
        for k in range(1, 4):
            if k == 1:
                self.say("The weights sum to 1 and change every step")
            if k == 3:
                self.say("The decoder looks back at what it needs")
            self.play(FadeOut(weights[k - 1]), FadeIn(weights[k]),
                      *[enc[i].animate.set_fill(GOOD, 0.08 + 0.6 * w) for i, w in enumerate(WEIGHTS[k])],
                      Transform(lines, rays(k)), blend.animate.set_x(XS[k]), down.animate.set_x(XS[k]), run_time=0.7)
            self.play(dec[k].animate.set_stroke(PRIMARY, 3).set_fill(PRIMARY, 0.3), FadeIn(out_words[k], shift=0.12 * DOWN),
                      run_time=0.35)
            self.wait(0.6)
        self.loop_back(hold=1.8)
