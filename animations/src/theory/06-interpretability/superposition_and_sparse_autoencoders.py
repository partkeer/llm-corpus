"""Superposition: five features share two dimensions once they are rarely active together.

SuperpositionFiveFeaturesTwoDims: the opening example of "Toy Models of Superposition". A layer
has two dimensions and there are five features. With dense features the model keeps two of them,
one per axis, and drops the other three. With sparse features all five get a direction, 72
degrees apart: a pentagon. The price is interference. Switching one feature on leaves a shadow on
its two neighbours, because their directions are not perpendicular to it. When two neighbours are
on together, each one's readout comes out too large, which is rare when features are sparse.

The shadows are drawn to scale: a shadow is the active arrow projected onto its neighbour, which
is cos 72 degrees = 0.31 of its length. No numbers are shown. The paper's intermediate
arrangement (four features as two opposite pairs) is skipped.

Embedded in theory/06-interpretability/superposition-and-sparse-autoencoders.md
Render with:  python animations/render.py superposition-five-features-two-dims
"""

import numpy as np

from common.style import *

CENTRE = np.array([-3.3, 0.0, 0])
LENGTH = 2.0
DENSE = {0: 0, 1: 90}                                  # dense: features 1 and 2 on the two axes
SPARSE = [18, 90, 162, 234, 306]                       # sparse: five directions 72 degrees apart
LEAK = float(np.cos(np.radians(72)))                   # how much of a feature shows up in a neighbour's readout
LIST_X, LIST_Y0, LIST_DY = 2.0, 1.25, 0.68


def unit(degrees):
    return np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees)), 0])


def tip(degrees, scale=1.0):
    return CENTRE + LENGTH * scale * unit(degrees)


class SuperpositionFiveFeaturesTwoDims(LoopScene):
    def construct(self):
        # ---- A plane with two dimensions ----
        axes = VGroup(Line(CENTRE + LEFT * 2.6, CENTRE + RIGHT * 2.6, color=MUTED, stroke_width=1.5),
                      Line(CENTRE + DOWN * 2.6, CENTRE + UP * 2.6, color=MUTED, stroke_width=1.5))
        plane_name = T("a layer with 2 dimensions", size=SIZE_SMALL, color=MUTED).move_to([CENTRE[0], 3.55, 0])
        origin = Dot(CENTRE, radius=0.07, color=MUTED)

        # ---- Five features, and how often they are on ----
        list_name = T("5 features", size=SIZE_LABEL).move_to([LIST_X - 0.45, 2.75, 0], aligned_edge=LEFT)
        chips, chip_names = [], []
        for k in range(5):
            box = cell(0.9, 0.5, stroke_width=2).move_to([LIST_X, LIST_Y0 - LIST_DY * k, 0])
            chips.append(box)
            chip_names.append(label_in(box, str(k + 1), size=SIZE_LABEL))
        track = Line([1.3, -2.55, 0], [2.7, -2.55, 0], color=MUTED, stroke_width=4)
        knob = Dot([1.3, -2.55, 0], radius=0.15, color=HOT)
        dense_name = label_in(Rectangle(width=1.2, height=0.4).move_to([1.3, -2.15, 0]), "dense", size=SIZE_SMALL, color=HOT)
        sparse_name = label_in(Rectangle(width=1.2, height=0.4).move_to([2.7, -2.15, 0]), "sparse", size=SIZE_SMALL, color=MUTED)
        setting = T("often on together", size=SIZE_SMALL, color=MUTED).move_to([3.15, -2.55, 0], aligned_edge=LEFT)

        self.add(axes, plane_name, origin, list_name, *chips, *chip_names, track, knob, dense_name, sparse_name, setting)
        self.mark_loop_start()
        self.wait(0.5)

        def arrow(degrees, color=PRIMARY, width=6):
            return Arrow(CENTRE, tip(degrees), buff=0, color=color, stroke_width=width, tip_length=0.24,
                         max_stroke_width_to_length_ratio=20)

        def number(k, degrees):
            return T(str(k + 1), size=SIZE_LABEL, color=PRIMARY).move_to(tip(degrees, 1.17))

        def status(k, text, color):
            return T(text, size=SIZE_SMALL, color=color).move_to([LIST_X + 0.7, LIST_Y0 - LIST_DY * k, 0], aligned_edge=LEFT)

        # ---- 1. The problem ----
        self.say("Five features, but only two dimensions")
        self.wait(0.7)

        # ---- 2. Dense: two features kept ----
        self.say("Dense features: two get an axis each")
        arrows = {k: arrow(a) for k, a in DENSE.items()}
        numbers = {k: number(k, a) for k, a in DENSE.items()}
        notes = [status(k, "own axis", GOOD) if k in DENSE else status(k, "dropped", BAD) for k in range(5)]
        self.play(*[GrowArrow(arrows[k]) for k in DENSE], *[FadeIn(numbers[k]) for k in DENSE],
                  *[chips[k].animate.set_stroke(PRIMARY, 3) for k in DENSE], *[FadeIn(notes[k]) for k in DENSE], run_time=0.8)
        self.wait(0.3)
        self.say("The other three are not represented", BAD)
        self.play(*[FadeIn(notes[k]) for k in range(2, 5)], *[chip_names[k].animate.set_opacity(0.35) for k in range(2, 5)],
                  run_time=0.5)
        self.wait(0.9)

        # ---- 3. Sparse: all five fit ----
        self.say("Sparse features: all five fit, as a pentagon")
        new_setting = T("rarely on together", size=SIZE_SMALL, color=HOT).move_to(setting, aligned_edge=LEFT)
        self.play(knob.animate.move_to([2.7, -2.55, 0]), dense_name.animate.set_color(MUTED), sparse_name.animate.set_color(HOT),
                  setting.animate.set_opacity(0), FadeIn(new_setting), *[FadeOut(note) for note in notes], run_time=0.6)
        for k in range(2, 5):
            arrows[k], numbers[k] = arrow(SPARSE[k]), number(k, SPARSE[k])
        outline = Polygon(*[tip(a) for a in SPARSE], color=MUTED, stroke_width=2)
        self.play(Rotate(arrows[0], np.radians(SPARSE[0] - DENSE[0]), about_point=CENTRE),
                  numbers[0].animate.move_to(tip(SPARSE[0], 1.17)),
                  *[GrowArrow(arrows[k]) for k in range(2, 5)], *[FadeIn(numbers[k]) for k in range(2, 5)],
                  *[chips[k].animate.set_stroke(PRIMARY, 3) for k in range(2, 5)],
                  *[chip_names[k].animate.set_opacity(1) for k in range(2, 5)], run_time=1.1)
        self.play(Create(outline), run_time=0.6)
        self.wait(0.7)

        # ---- 4. One feature on: shadows on the neighbours ----
        def switch(k, on):
            colour = HOT if on else PRIMARY
            return [arrows[k].animate.set_color(colour), numbers[k].animate.set_color(colour),
                    chips[k].animate.set_stroke(colour, 4 if on else 3).set_fill(colour, 0.3 if on else 0.0)]

        def shadow(source, target, color):
            """The active arrow projected onto a neighbour: a dashed drop line and a thick stub."""
            foot = tip(SPARSE[target], LEAK)
            drop = DashedLine(tip(SPARSE[source]), foot, color=MUTED, stroke_width=2, dash_length=0.1)
            stub = Line(CENTRE, foot, color=color, stroke_width=14).set_stroke(opacity=0.75)
            return VGroup(drop, stub)

        self.say("Switch one on: a little leaks into its neighbours")
        self.play(*switch(1, True), outline.animate.set_stroke(opacity=0.35), run_time=0.4)
        leaks = VGroup(shadow(1, 0, HOT), shadow(1, 2, HOT))
        self.play(*[Create(leak[0]) for leak in leaks], run_time=0.5)
        self.play(*[Create(leak[1]) for leak in leaks], run_time=0.5)
        self.wait(1.0)

        # ---- 5. Two neighbours on: the readouts are wrong ----
        self.say("Two neighbours on together: both read too high", BAD)
        self.play(*switch(2, True), FadeOut(leaks), run_time=0.4)
        drops = VGroup(DashedLine(tip(SPARSE[1]), tip(SPARSE[2], LEAK), color=MUTED, stroke_width=2, dash_length=0.1),
                       DashedLine(tip(SPARSE[2]), tip(SPARSE[1], LEAK), color=MUTED, stroke_width=2, dash_length=0.1))
        extra = VGroup(*[Line(tip(SPARSE[k]), tip(SPARSE[k], 1 + LEAK), color=BAD, stroke_width=10) for k in (1, 2)])
        self.play(Create(drops), run_time=0.5)
        self.play(*[Create(line) for line in extra], *[numbers[k].animate.move_to(tip(SPARSE[k], 1.17 + LEAK)).set_color(BAD)
                                                       for k in (1, 2)], run_time=0.6)
        self.wait(0.9)
        self.say("That is rare when features are sparse", GOOD)
        self.loop_back(hold=2.4)
