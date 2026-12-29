"""The residual stream: blocks read from a running vector and add their results back.

ResidualStreamReadWrite: one token's stream drawn as a track running up from the embedding. An
attention block reads the track, computes something, and its output joins the track at a plus
sign. A feed-forward block then does the same, reading the sum so far. Nothing is overwritten:
above each plus the track carries one more stripe, so later blocks see everything written before
them. On the way back, a gradient runs straight down the track, because an add passes it on
unchanged to both of its inputs.

There are no numbers in this animation; it follows the three numbered points under "The residual
stream view" and the sentence on gradients under "The fix".

Embedded in theory/02-architecture/normalisation-and-residuals.md
Render with:  python animations/render.py residual-stream-read-write
"""

from common.style import *

TRACK_X, BLOCK_X = -0.6, 3.4
BOTTOM, TOP = -2.2, 3.0
READS, WRITES = (-1.75, 0.25), (-0.55, 1.45)           # heights where each block taps the track and adds back
NAMES, COLOURS = ("attention", "feed-forward"), (PRIMARY, VIOLET)
GAP = 0.13                                             # distance between neighbouring stripes


def plus_sign(at):
    ring = Circle(radius=0.3, color=INK, stroke_width=3).set_fill(BG, 1).move_to(at)
    cross = VGroup(Line(LEFT * 0.16, RIGHT * 0.16, color=INK, stroke_width=4),
                   Line(DOWN * 0.16, UP * 0.16, color=INK, stroke_width=4)).move_to(at)
    return VGroup(ring, cross)


class ResidualStreamReadWrite(LoopScene):
    def construct(self):
        # ---- Opening picture: the track, two blocks beside it, and the wiring ----
        track = Line([TRACK_X, BOTTOM, 0], [TRACK_X, TOP, 0], color=INK, stroke_width=6)
        start = cell(2.2, 0.55).move_to([TRACK_X, BOTTOM - 0.3, 0])
        start_name = label_in(start, "embedding", size=SIZE_SMALL, color=MUTED)
        end_name = T("to the output", size=SIZE_SMALL, color=MUTED).next_to(track, UP, buff=0.12)
        tip = Triangle(color=INK, fill_opacity=1, stroke_width=0).scale(0.13).move_to([TRACK_X, TOP, 0])
        stream_name = T("one token's\nresidual stream", size=SIZE_SMALL, color=MUTED, line_spacing=0.9)
        stream_name.move_to([TRACK_X - 0.45, (READS[0] + BOTTOM) / 2 + 0.22, 0], aligned_edge=RIGHT)

        blocks, block_names, read_wires, write_wires, pluses = VGroup(), VGroup(), VGroup(), VGroup(), VGroup()
        for name, r, w in zip(NAMES, READS, WRITES):
            box = cell(2.9, 0.75).move_to([BLOCK_X, (r + w) / 2, 0])
            blocks.add(box)
            block_names.add(label_in(box, name, size=SIZE_LABEL, color=MUTED))
            read_wires.add(VMobject(color=MUTED, stroke_width=3).set_points_as_corners(
                [[TRACK_X, r, 0], [BLOCK_X, r, 0], box.get_bottom()]))
            write_wires.add(VMobject(color=MUTED, stroke_width=3).set_points_as_corners(
                [box.get_top(), [BLOCK_X, w, 0], [TRACK_X + 0.3, w, 0]]))
            pluses.add(plus_sign([TRACK_X, w, 0]))
        taps = VGroup(*[Dot([TRACK_X, r, 0], radius=0.09, color=INK) for r in READS])
        self.add(track, tip, start, start_name, end_name, stream_name, read_wires, write_wires, blocks, block_names,
                 taps, pluses)
        self.mark_loop_start()
        self.wait(0.6)

        # ---- What the stream holds, listed on the left as it grows ----
        ledger_x = -6.3
        ledger_title = T("the stream holds", size=SIZE_SMALL, color=MUTED).move_to([ledger_x, 2.6, 0], aligned_edge=LEFT)
        ledger = [T("the embedding", size=SIZE_LABEL, color=INK), T("+ attention's output", size=SIZE_LABEL, color=PRIMARY),
                  T("+ feed-forward's output", size=SIZE_LABEL, color=VIOLET)]
        for i, line in enumerate(ledger):
            line.move_to([ledger_x, 2.0 - 0.55 * i, 0], aligned_edge=LEFT)

        self.say("Each token has a running vector: the stream")
        pulse = Dot([TRACK_X, BOTTOM, 0], radius=0.13, color=HOT)
        self.play(FadeIn(pulse), FadeIn(ledger_title), FadeIn(ledger[0]), run_time=0.4)
        self.play(pulse.animate.move_to([TRACK_X, READS[0], 0]), run_time=0.6, rate_func=linear)

        stripes = []
        captions = (("Attention reads the stream", "and adds its output back"),
                    ("Feed-forward reads the sum so far", "and adds its own output too"))
        for k in range(2):
            box, name, colour = blocks[k], block_names[k], COLOURS[k]
            # Read: a copy goes off to the block while the stream carries on up.
            self.say(captions[k][0])
            reader = Dot([TRACK_X, READS[k], 0], radius=0.11, color=HOT)
            self.play(MoveAlongPath(reader, read_wires[k]), read_wires[k].animate.set_stroke(HOT),
                      pulse.animate.move_to([TRACK_X, WRITES[k] - 0.45, 0]), run_time=0.9, rate_func=linear)
            self.play(FadeOut(reader), box.animate.set_stroke(colour, 3).set_fill(colour, 0.25), name.animate.set_color(INK),
                      read_wires[k].animate.set_stroke(MUTED), run_time=0.35)
            # Write: the block's output travels to the plus and joins the track as a new stripe.
            self.say(captions[k][1])
            writer = Dot(box.get_top(), radius=0.11, color=colour)
            self.play(MoveAlongPath(writer, write_wires[k]), write_wires[k].animate.set_stroke(colour), run_time=0.7,
                      rate_func=linear)
            x = TRACK_X + GAP * (k + 1)
            stripe = Line([x, WRITES[k], 0], [x, TOP - 0.12, 0], color=colour, stroke_width=6)
            stripes.append(stripe)
            self.add(stripe)
            self.bring_to_front(pluses, pulse)
            next_stop = READS[k + 1] if k == 0 else TOP - 0.3
            self.play(FadeOut(writer), Create(stripe), pluses[k][0].animate.set_stroke(colour), FadeIn(ledger[k + 1]),
                      pulse.animate.move_to([TRACK_X, next_stop, 0]), run_time=0.9, rate_func=linear)
            self.wait(0.3)
        self.play(FadeOut(pulse), run_time=0.2)

        # ---- Nothing was overwritten ----
        self.say("Nothing is overwritten: the stream is a sum", GOOD)
        frame = SurroundingRectangle(VGroup(*ledger), color=GOOD, buff=0.15, stroke_width=3, corner_radius=0.1)
        self.play(Create(frame), run_time=0.5)
        self.wait(1.0)

        # ---- Backward: the gradient runs straight down, and each plus copies it into its block ----
        self.say("Going back, each plus passes the gradient on")
        grad = Dot([TRACK_X, TOP - 0.3, 0], radius=0.14, color=HOT)
        grad_name = T("gradient", size=SIZE_SMALL, color=HOT).next_to(grad, LEFT, buff=0.3)
        self.play(FadeOut(frame), FadeIn(grad), FadeIn(grad_name), run_time=0.3)
        self.play(grad.animate.move_to([TRACK_X, WRITES[1], 0]), run_time=0.3, rate_func=linear)
        for k, stop in ((1, WRITES[0]), (0, BOTTOM)):
            # At a plus the gradient is copied: one copy carries on down, one goes into the block.
            branch = Dot([TRACK_X, WRITES[k], 0], radius=0.1, color=HOT)
            back = write_wires[k].copy().reverse_points()
            self.add(branch)
            self.bring_to_front(pluses[k], grad)
            self.play(grad.animate.move_to([TRACK_X, stop, 0]), MoveAlongPath(branch, back),
                      run_time=(WRITES[k] - stop) / 2.4, rate_func=linear)
            self.play(FadeOut(branch), run_time=0.15)
        self.say("so it reaches every layer directly", GOOD)
        self.play(FadeOut(grad), FadeOut(grad_name), run_time=0.3)
        self.loop_back(hold=1.6)
