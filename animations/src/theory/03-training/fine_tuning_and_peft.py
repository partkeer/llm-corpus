"""LoRA: the pretrained weight stays frozen and two thin matrices beside it do all the learning.

LoraLowRankUpdate: the note's example, a 512 x 512 weight W0 (262,144 numbers) with a rank-8
adapter: A is 8 x 512 and B is 512 x 8, together 8,192 numbers, which is 3.1% of W0. The input
goes through W0 and, on a side path, through A and then B. B starts at zero, so at first the side
path adds nothing. Training changes only A and B. Afterwards B times A is a full-size square that
is added into W0, leaving one matrix of the original size.

The drawing leaves out the constant alpha / r that scales the side path. The strips are not to
scale: at true scale A and B would be 64 times thinner than they are long.

Embedded in theory/03-training/fine-tuning-and-peft.md
Render with:  python animations/render.py lora-low-rank-update
"""

from common.style import *

D, R = 512, 8
FULL, THIN = D * D, 2 * D * R
assert (FULL, THIN, f"{THIN / FULL:.1%}") == (262144, 8192, "3.1%")       # the note's last printed line

MAIN_Y, SIDE_Y = 1.45, -1.45
W_AT, SIDE = [-0.6, MAIN_Y, 0], 2.6
A_AT, B_AT = [-2.3, SIDE_Y, 0], [0.9, SIDE_Y, 0]
X_AT, H_AT, PLUS_AT = [-5.6, MAIN_Y, 0], [5.7, MAIN_Y, 0], [3.3, MAIN_Y, 0]


def lock(color=MUTED):
    """A padlock drawn from shapes: a filled body and an arc for the shackle."""
    body = RoundedRectangle(width=0.5, height=0.38, corner_radius=0.06, stroke_width=0).set_fill(color, 1)
    shackle = Arc(radius=0.15, start_angle=0, angle=PI, color=color, stroke_width=5).move_to(body.get_top() + UP * 0.1)
    return VGroup(shackle, body)


class LoraLowRankUpdate(LoopScene):
    def construct(self):
        # ---- The pretrained layer: x goes in, W0 multiplies it, h comes out ----
        w0 = Square(SIDE, color=MUTED, stroke_width=3).set_fill(MUTED, 0.16).move_to(W_AT)
        w0_name = T("W0", size=SIZE_TITLE).move_to(w0.get_center() + UP * 0.45)
        padlock = lock().move_to(w0.get_center() + DOWN * 0.4 + LEFT * 0.62)
        frozen = T("frozen", size=SIZE_SMALL, color=MUTED).next_to(padlock[1], RIGHT, buff=0.18)
        w0_size = T("512 × 512 = 262,144 numbers", size=SIZE_SMALL, color=MUTED).next_to(w0, UP, buff=0.2)
        x_box, h_box = cell(0.8, 0.7).move_to(X_AT), cell(0.8, 0.7).move_to(H_AT)
        x_name, h_name = label_in(x_box, "x"), label_in(h_box, "h")
        x_note = T("input", size=SIZE_SMALL, color=MUTED).next_to(x_box, UP, buff=0.15)
        h_note = T("output", size=SIZE_SMALL, color=MUTED).next_to(h_box, UP, buff=0.15)
        into_w = Arrow(x_box.get_right(), w0.get_left(), buff=0.1, color=MUTED, stroke_width=3,
                       max_tip_length_to_length_ratio=0.07)
        out_of_w = Arrow(w0.get_right(), h_box.get_left(), buff=0.1, color=MUTED, stroke_width=3,
                         max_tip_length_to_length_ratio=0.05)
        self.add(w0, w0_name, padlock, frozen, w0_size, x_box, x_name, h_box, h_name, x_note, h_note, into_w, out_of_w)
        self.mark_loop_start()
        self.wait(0.6)

        # ---- 1. Frozen ----
        self.say("LoRA freezes the pretrained weight W0")
        self.play(padlock.animate.set_color(HOT), frozen.animate.set_color(HOT), run_time=0.4)
        self.play(padlock.animate.set_color(MUTED), frozen.animate.set_color(MUTED), run_time=0.4)
        self.wait(0.3)

        # ---- 2. The side path ----
        a = Rectangle(width=SIDE, height=0.34, color=PRIMARY, stroke_width=3).set_fill(PRIMARY, 0.35).move_to(A_AT)
        b = Rectangle(width=0.34, height=SIDE, color=PRIMARY, stroke_width=3).set_fill(PRIMARY, 0.0).move_to(B_AT)
        a_name = T("A: 8 × 512", size=SIZE_SMALL, color=PRIMARY).next_to(a, DOWN, buff=0.18)
        b_name = T("B: 512 × 8", size=SIZE_SMALL, color=PRIMARY).move_to([B_AT[0] + 0.4, SIDE_Y - 0.95, 0], aligned_edge=LEFT)
        down = Line(x_box.get_bottom() + DOWN * 0.1, [X_AT[0], SIDE_Y, 0], color=MUTED, stroke_width=3)
        into_a = Arrow([X_AT[0], SIDE_Y, 0], a.get_left(), buff=0, color=MUTED, stroke_width=3,
                       max_tip_length_to_length_ratio=0.12)
        a_to_b = Arrow(a.get_right(), b.get_left(), buff=0.1, color=MUTED, stroke_width=3,
                       max_tip_length_to_length_ratio=0.14)
        squeezed = T("8 numbers", size=SIZE_SMALL, color=MUTED).next_to(a_to_b, UP, buff=0.2).align_to(b.get_left() + LEFT * 0.12, RIGHT)
        along = Line(b.get_right() + RIGHT * 0.1, [PLUS_AT[0], SIDE_Y, 0], color=MUTED, stroke_width=3)
        plus = Circle(radius=0.3, color=INK, stroke_width=3).set_fill(BG, 1).move_to(PLUS_AT)
        plus_sign = VGroup(Line(LEFT * 0.16, RIGHT * 0.16, color=INK, stroke_width=4),
                           Line(DOWN * 0.16, UP * 0.16, color=INK, stroke_width=4)).move_to(PLUS_AT)
        up = Arrow([PLUS_AT[0], SIDE_Y, 0], plus.get_bottom(), buff=0.05, color=MUTED, stroke_width=3,
                   max_tip_length_to_length_ratio=0.08)
        wires = VGroup(down, into_a, a_to_b, squeezed, along, up)
        self.say("Beside it go two thin matrices, A and B")
        self.play(FadeIn(a), FadeIn(b), FadeIn(a_name), FadeIn(b_name), run_time=0.6)
        self.play(FadeIn(wires), FadeIn(plus), FadeIn(plus_sign), run_time=0.6)
        self.wait(0.4)

        tally = VGroup(T("A and B hold", size=SIZE_SMALL, color=MUTED), T("8,192 numbers", size=SIZE_LABEL, color=PRIMARY),
                       T("3.1% of W0", size=SIZE_LABEL, color=PRIMARY)).arrange(DOWN, buff=0.18, aligned_edge=LEFT)
        tally.move_to([3.9, -1.75, 0], aligned_edge=LEFT)
        self.say("Together they are 3.1% of the size of W0")
        self.play(FadeIn(tally, shift=0.15 * UP), run_time=0.5)
        self.wait(0.9)

        # ---- 3. At the start the side path adds nothing ----
        self.say("B starts at zero, so the output is unchanged")
        main_dot = Dot(x_box.get_right(), radius=0.11, color=HOT)
        side_dot = Dot(x_box.get_bottom(), radius=0.11, color=HOT)
        side_path = VMobject().set_points_as_corners([x_box.get_bottom(), [X_AT[0], SIDE_Y, 0], b.get_center()])
        self.play(main_dot.animate.move_to(plus.get_left() + LEFT * 0.2), MoveAlongPath(side_dot, side_path),
                  run_time=1.3, rate_func=linear)
        zero = T("0", size=SIZE_LABEL, color=MUTED).move_to(b.get_right() + RIGHT * 0.3)
        self.play(FadeOut(side_dot), FadeIn(zero), b.animate.set_stroke(HOT), run_time=0.3)
        zero_path = VMobject().set_points_as_corners([zero.get_center(), [PLUS_AT[0], SIDE_Y, 0], plus.get_bottom() + DOWN * 0.3])
        self.play(MoveAlongPath(zero, zero_path), b.animate.set_stroke(PRIMARY), run_time=0.8, rate_func=linear)
        self.play(FadeOut(zero, shift=0.2 * UP), main_dot.animate.move_to(h_box.get_left() + LEFT * 0.15), run_time=0.5)
        self.play(FadeOut(main_dot), h_box.animate.set_stroke(GOOD, 4), run_time=0.3)
        self.wait(0.4)

        # ---- 4. Training touches only A and B ----
        self.say("Training changes only A and B")
        self.play(h_box.animate.set_stroke(MUTED, 2.5), run_time=0.2)
        for fill_a, fill_b in ((0.75, 0.6), (0.3, 0.2), (0.7, 0.65), (0.4, 0.35)):
            hot = fill_a > 0.5
            self.play(a.animate.set_fill(HOT if hot else PRIMARY, fill_a).set_stroke(HOT if hot else PRIMARY),
                      b.animate.set_fill(HOT if hot else PRIMARY, fill_b).set_stroke(HOT if hot else PRIMARY),
                      run_time=0.35)
        self.wait(0.5)

        # ---- 5. Merge ----
        self.say("Afterwards, B times A is a full-size square")
        product = Square(SIDE, color=PRIMARY, stroke_width=3).set_fill(PRIMARY, 0.3).move_to([W_AT[0], SIDE_Y, 0])
        product_name = T("B × A", size=SIZE_BODY, color=PRIMARY).move_to(product)
        self.play(FadeOut(wires), FadeOut(a_name), FadeOut(b_name), FadeOut(tally), FadeOut(plus), FadeOut(plus_sign),
                  run_time=0.4)
        self.play(Transform(a, product), Transform(b, product.copy()), run_time=0.9)
        self.play(FadeIn(product_name), run_time=0.3)
        self.wait(0.5)
        self.say("Add it into W0: one matrix, the same size", GOOD)
        merged_name = T("W0 + B × A", size=SIZE_BODY, color=GOOD).move_to(w0)
        self.play(a.animate.move_to(W_AT), b.animate.move_to(W_AT), product_name.animate.move_to(W_AT).set_opacity(0),
                  w0_name.animate.set_opacity(0), padlock.animate.set_opacity(0), frozen.animate.set_opacity(0), run_time=0.8)
        self.play(FadeOut(a), FadeOut(b), w0.animate.set_stroke(GOOD).set_fill(GOOD, 0.22), FadeIn(merged_name), run_time=0.5)
        self.loop_back(hold=2.4)
