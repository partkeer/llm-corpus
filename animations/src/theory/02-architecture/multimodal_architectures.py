"""An image becomes tokens: cut it into patches, project each patch, and place them beside the text.

ImagePatchesToTokens: the numbers printed by Part 1 of the note's "Seeing it in code". A picture of
224 x 224 pixels is cut into a 16 x 16 grid of patches, each 14 pixels square, which is 256
patches of 14 x 14 x 3 = 588 numbers. A vision encoder and a projector turn every patch into a
vector of 4,096 numbers, the width of the language model. The 256 image tokens are joined to 12
text tokens, so the model receives 268 tokens. Each figure is recomputed and checked below.

The picture itself (a sun over hills) and the wording of the text prompt are illustrative. One
square of the drawn grid is one patch, so the drawing shows the picture at patch resolution.

Embedded in theory/02-architecture/multimodal-architectures.md
Render with:  python animations/render.py image-patches-to-tokens
"""

import numpy as np

from common.style import *

SIDE, PATCH, D_MODEL, N_TEXT = 224, 14, 4096, 12
GRID = SIDE // PATCH
N_PATCH, PATCH_NUMBERS = GRID * GRID, PATCH * PATCH * 3
assert (GRID, N_PATCH, PATCH_NUMBERS, N_PATCH + N_TEXT) == (16, 256, 588, 268)     # the note's output

IMG_C, IMG_CELL = np.array([-4.6, 1.75, 0]), 0.19
SLIVER, STRIP_H = 0.04, 0.42
PATCH_Y, BOX_Y, TOKEN_Y = -0.65, -1.38, -2.1
SKY, SKY_LOW, SUN, HILL, HILL_DARK = "#2E6F9E", "#5FA3C9", "#FFD84A", "#5E9E4B", "#3F7A3A"


def picture(row, col):
    """An illustrative 16 x 16 picture: sky, a sun and two hills."""
    if (row - 3.5) ** 2 + (col - 11.5) ** 2 < 5:
        return SUN
    if row > 10.5 + 2.2 * np.sin(col / 2.6):
        return HILL
    if row > 12.2 - 1.6 * np.sin(col / 3.4 + 2):
        return HILL_DARK
    return SKY if row < 6 else SKY_LOW


class ImagePatchesToTokens(LoopScene):
    def construct(self):
        cells = VGroup()
        for r in range(GRID):
            for c in range(GRID):
                square = Square(IMG_CELL, stroke_color=picture(r, c), stroke_width=1).set_fill(picture(r, c), 1.0)
                cells.add(square.move_to(IMG_C + np.array([(c - 7.5) * IMG_CELL, (7.5 - r) * IMG_CELL, 0])))
        frame = Square(GRID * IMG_CELL + 0.06, stroke_color=MUTED, stroke_width=2).move_to(IMG_C)

        def fact(text, y, colour=INK, size=SIZE_LABEL):
            return T(text, size=size, color=colour).move_to([-2.3, y, 0], aligned_edge=LEFT)

        facts = VGroup(fact("an image: 224 × 224 pixels", 2.9),
                       fact("cut into 14-pixel patches", 2.2),
                       fact("16 × 16 = 256 patches", 1.6, HOT),
                       fact("each patch: 14 × 14 × 3 = 588 numbers", 1.0, MUTED, SIZE_SMALL))
        assert facts.get_right()[0] < 6.9
        facts[1:].set_opacity(0)

        patch_w = N_PATCH * SLIVER
        total_w = (N_PATCH + N_TEXT) * SLIVER
        x0 = -total_w / 2
        box = cell(patch_w, 0.46, MUTED, fill_opacity=0.1).move_to([x0 + patch_w / 2, BOX_Y, 0])
        box_text = T("vision encoder, then a projector to the model's width", size=SIZE_SMALL, color=MUTED).move_to(box)
        assert box_text.width < patch_w - 0.3
        self.add(cells, frame, facts, box, box_text)
        self.mark_loop_start()
        self.wait(0.6)

        # ---- 1. Cut into patches ----
        self.say("Cut the image into a grid of patches")
        cuts = VGroup(*[Line(IMG_C + np.array([(k - 8) * IMG_CELL, -8 * IMG_CELL, 0]), IMG_C + np.array([(k - 8) * IMG_CELL, 8 * IMG_CELL, 0]),
                             color=BG, stroke_width=1.5) for k in range(1, GRID)],
                      *[Line(IMG_C + np.array([-8 * IMG_CELL, (k - 8) * IMG_CELL, 0]), IMG_C + np.array([8 * IMG_CELL, (k - 8) * IMG_CELL, 0]),
                             color=BG, stroke_width=1.5) for k in range(1, GRID)])
        self.play(Create(cuts, lag_ratio=0.03), facts[1].animate.set_opacity(1), run_time=1.2)
        self.play(facts[2].animate.set_opacity(1), facts[3].animate.set_opacity(1), run_time=0.5)
        self.wait(0.8)

        # ---- 2. Lay the patches out in reading order ----
        self.say("Lay the 256 patches out, row by row")
        slivers = VGroup()
        for k, square in enumerate(cells):
            sliver = Rectangle(width=SLIVER, height=STRIP_H, stroke_width=0).set_fill(square.get_fill_color(), 1.0)
            slivers.add(sliver.move_to([x0 + (k + 0.5) * SLIVER, PATCH_Y, 0]))
        patch_tag = T("256 patches", size=SIZE_SMALL, color=INK).next_to(slivers, UP, buff=0.12).align_to(slivers, LEFT)
        movers = VGroup(*[c.copy() for c in cells])
        self.add(movers)
        self.remove(cuts)
        self.play(cells.animate.set_opacity(0.25),
                  LaggedStart(*[AnimationGroup(*[Transform(movers[r * GRID + c], slivers[r * GRID + c]) for c in range(GRID)])
                                for r in range(GRID)], lag_ratio=0.12), run_time=2.6)
        self.play(FadeIn(patch_tag), run_time=0.3)
        self.wait(0.5)

        # ---- 3. Project every patch to the model's width ----
        self.say("Each patch becomes one vector: a soft token")
        blue = [interpolate_color(ManimColor(DARK_BLUE), ManimColor(PRIMARY), 0.95 if k % 2 else 0.6) for k in range(N_PATCH)]
        tokens = VGroup(*[Rectangle(width=SLIVER, height=STRIP_H, stroke_width=0).set_fill(blue[k], 1.0)
                          .move_to([x0 + (k + 0.5) * SLIVER, TOKEN_Y, 0]) for k in range(N_PATCH)])
        self.play(box.animate.set_stroke(HOT), box_text.animate.set_color(HOT), run_time=0.3)
        self.play(LaggedStart(*[TransformFromCopy(movers[k], tokens[k]) for k in range(N_PATCH)], lag_ratio=0.004), run_time=1.8)
        self.play(box.animate.set_stroke(MUTED), box_text.animate.set_color(MUTED), run_time=0.3)
        image_tag = T("256 image tokens", size=SIZE_SMALL, color=PRIMARY).next_to(tokens, DOWN, buff=0.14).align_to(tokens, LEFT)
        self.play(FadeIn(image_tag), run_time=0.3)
        self.wait(0.4)

        # ---- 4. The text joins on the end ----
        self.say("The prompt's 12 text tokens join the row")
        text_tokens = VGroup(*[Rectangle(width=SLIVER, height=STRIP_H, stroke_width=0).set_fill(GOOD, 1.0 if k % 2 else 0.65)
                               .move_to([x0 + (N_PATCH + k + 0.5) * SLIVER, TOKEN_Y, 0]) for k in range(N_TEXT)])
        text_tag = T("+ 12 text", size=SIZE_SMALL, color=GOOD).next_to(text_tokens, DOWN, buff=0.14).align_to(text_tokens, RIGHT)
        prompt = T('"What is in this picture?"', size=SIZE_SMALL, color=GOOD).move_to([x0 + total_w, 0.2, 0], aligned_edge=RIGHT)
        assert prompt.get_left()[0] > facts.get_left()[0] and prompt.get_top()[1] < facts.get_bottom()[1] - 0.15
        drop = Line([text_tokens.get_center()[0], prompt.get_bottom()[1] - 0.1, 0], [text_tokens.get_center()[0], TOKEN_Y + STRIP_H / 2 + 0.08, 0],
                    color=GOOD, stroke_width=2.5).add_tip(tip_length=0.16, tip_width=0.14)
        self.play(FadeIn(prompt), run_time=0.4)
        self.play(Create(drop), run_time=0.5)
        self.play(FadeIn(text_tokens), FadeIn(text_tag), run_time=0.5)
        self.wait(0.5)
        total = T("= 268 tokens, each 4,096 numbers", size=SIZE_SMALL, color=HOT).next_to(image_tag, RIGHT, buff=0.5)
        assert total.get_right()[0] < text_tag.get_left()[0] - 0.3
        self.say("To the model: 268 tokens in one sequence", HOT)
        self.play(FadeIn(total), run_time=0.4)
        self.loop_back(hold=2.4)
