"""Positional encoding: positions as turning hands, first added to the input, then applied as a rotation.

SinusoidalClockHands: the sinusoidal encoding of the original transformer as four dials. Each pair
of dimensions is one hand; the pair's two numbers are the hand's height (sin) and width (cos). The
speeds come from the note's formula with D = 8, a width chosen for the drawing, which gives 1, 0.1,
0.01 and 0.001 rad per position. The counter stops at positions 20 and 100 and the four hands are
stamped as that position's fingerprint.

RopeRotation: the note's worked example with one pair of dimensions and theta = 0.1. A query at
position 5 is turned by 0.5 rad and a key at position 2 by 0.2 rad, so the angle between them is
0.3 rad. Both then move 100 positions along, to 105 and 102. Each arrow spins more than once round
the circle (to 10.5 rad and 10.2 rad) but the angle between them is still 0.3 rad.

The small dial is a second pair of dimensions. It turns at half the speed, a value chosen for the
drawing; the note gives the formula for the speeds but works through one pair only.

Embedded in theory/02-architecture/positional-encoding.md
Render with:  python animations/render.py sinusoidal-clock-hands
              python animations/render.py rope-rotation
"""

import numpy as np

from common.style import *

THETA, THETA_SLOW = 0.1, 0.05
Q_POS, K_POS, SHIFT = 5, 2, 100

C_BIG, R_BIG = np.array([-3.6, 0.45, 0]), 2.25
C_SMALL, R_SMALL = np.array([1.45, -1.55, 0]), 0.8
KEY_LENGTH = 0.8                       # the key arrow is drawn shorter so both can be seen at angle 0

LABEL_X, POS_X, ANGLE_X = 0.55, 3.15, 4.55
HEAD_Y, QUERY_Y, KEY_Y, GAP_Y = 2.55, 1.85, 1.15, 0.2


def hand(centre, length, colour, width):
    return Line(centre, centre + RIGHT * length, color=colour, stroke_width=width).add_tip(
        tip_length=0.24, tip_width=0.2)


class RopeRotation(LoopScene):
    def construct(self):
        # ---- The big dial: one pair of dimensions drawn as a plane ----
        circle = Circle(radius=R_BIG, color=MUTED, stroke_width=2).move_to(C_BIG)
        axis = DashedLine(C_BIG, C_BIG + RIGHT * (R_BIG + 0.35), color=MUTED, stroke_width=2, dash_length=0.1)
        zero = T("0", size=SIZE_SMALL, color=MUTED).next_to(axis, RIGHT, buff=0.1)
        title = T("one pair of dimensions", size=SIZE_SMALL, color=MUTED).next_to(circle, UP, buff=0.22)
        key = hand(C_BIG, R_BIG * KEY_LENGTH, GOOD, 7)
        query = hand(C_BIG, R_BIG, PRIMARY, 5)
        dot = Dot(C_BIG, radius=0.06, color=INK)

        # ---- The small dial: a second pair that turns more slowly ----
        circle2 = Circle(radius=R_SMALL, color=MUTED, stroke_width=1.5).move_to(C_SMALL)
        axis2 = DashedLine(C_SMALL, C_SMALL + RIGHT * (R_SMALL + 0.2), color=MUTED, stroke_width=1.5, dash_length=0.08)
        key2 = Line(C_SMALL, C_SMALL + RIGHT * R_SMALL * KEY_LENGTH, color=GOOD, stroke_width=5)
        query2 = Line(C_SMALL, C_SMALL + RIGHT * R_SMALL, color=PRIMARY, stroke_width=3.5)
        small = VGroup(circle2, axis2, key2, query2).set_stroke(opacity=0.55)
        note2 = T("a second pair", size=SIZE_SMALL, color=MUTED).next_to(circle2, RIGHT, buff=0.45)

        # ---- The readout ----
        def at(text, x, y, colour=INK, size=SIZE_LABEL):
            return T(text, size=size, color=colour).move_to([x, y, 0], aligned_edge=LEFT)

        head = VGroup(at("position", POS_X - 0.35, HEAD_Y, MUTED, SIZE_SMALL), at("turned by", ANGLE_X, HEAD_Y, MUTED, SIZE_SMALL))
        names = VGroup(at("query", LABEL_X, QUERY_Y, PRIMARY), at("key", LABEL_X, KEY_Y, GOOD))
        rule = Line([LABEL_X, 0.68, 0], [6.6, 0.68, 0], color=MUTED, stroke_width=1.5)
        gap_name = at("angle between", LABEL_X, GAP_Y, MUTED)
        start_values = VGroup(at("0", POS_X, QUERY_Y), at("0.0 rad", ANGLE_X, QUERY_Y),
                              at("0", POS_X, KEY_Y), at("0.0 rad", ANGLE_X, KEY_Y))

        self.add(circle, axis, zero, title, small, note2, key, query, dot, head, names, rule, gap_name, start_values)
        self.mark_loop_start()

        # The numbers that change are rebuilt from two trackers; the opening ones step aside.
        q, k = ValueTracker(0), ValueTracker(0)
        live = VGroup(*[v.copy() for v in start_values])
        live[0].add_updater(lambda m: m.become(at(f"{round(q.get_value())}", POS_X, QUERY_Y)))
        live[1].add_updater(lambda m: m.become(at(f"{q.get_value() * THETA:.1f} rad", ANGLE_X, QUERY_Y)))
        live[2].add_updater(lambda m: m.become(at(f"{round(k.get_value())}", POS_X, KEY_Y)))
        live[3].add_updater(lambda m: m.become(at(f"{k.get_value() * THETA:.1f} rad", ANGLE_X, KEY_Y)))
        start_values.set_opacity(0)
        self.add(live)
        self.wait(0.6)

        def turn(query_steps, key_steps, run_time, rate=smooth):
            """Move the query and key along by some positions; every hand turns by position x speed."""
            anims = []
            if query_steps:
                anims += [q.animate(rate_func=rate).increment_value(query_steps),
                          Rotate(query, query_steps * THETA, about_point=C_BIG, rate_func=rate),
                          Rotate(query2, query_steps * THETA_SLOW, about_point=C_SMALL, rate_func=rate)]
            if key_steps:
                anims += [k.animate(rate_func=rate).increment_value(key_steps),
                          Rotate(key, key_steps * THETA, about_point=C_BIG, rate_func=rate),
                          Rotate(key2, key_steps * THETA_SLOW, about_point=C_SMALL, rate_func=rate)]
            return anims

        # ---- 1. Position sets the turn ----
        self.say("Each position turns the vector 0.1 rad")
        self.play(*turn(Q_POS, 0, 1.3), run_time=1.3)
        self.play(*turn(0, K_POS, 1.0), run_time=1.0)
        self.wait(0.3)

        # ---- 2. The angle between them ----
        self.say("The angle between them: 0.3 rad")
        wedge = AnnularSector(inner_radius=0, outer_radius=R_BIG * KEY_LENGTH, start_angle=K_POS * THETA,
                              angle=(Q_POS - K_POS) * THETA, arc_center=C_BIG, stroke_width=0).set_fill(HOT, 0.55)
        wedge2 = AnnularSector(inner_radius=0, outer_radius=R_SMALL * KEY_LENGTH, start_angle=K_POS * THETA_SLOW,
                               angle=(Q_POS - K_POS) * THETA_SLOW, arc_center=C_SMALL, stroke_width=0).set_fill(HOT, 0.4)
        gap_value = at("0.3 rad", ANGLE_X, GAP_Y, HOT)
        self.bring_to_back(wedge, wedge2)
        self.play(FadeIn(wedge), FadeIn(wedge2), FadeIn(gap_value), gap_name.animate.set_color(HOT), run_time=0.6)
        self.wait(1.0)

        # ---- 3. Slide both along by 100 positions ----
        self.say("Now move both 100 positions along")
        spin = turn(SHIFT, SHIFT, 3.6)
        spin += [Rotate(wedge, SHIFT * THETA, about_point=C_BIG), Rotate(wedge2, SHIFT * THETA_SLOW, about_point=C_SMALL)]
        self.play(*spin, run_time=3.6)
        self.wait(0.4)

        # ---- 4. Nothing about the gap has changed ----
        self.say("Still 0.3 rad: only the distance counts", HOT)
        self.play(Indicate(gap_value, color=HOT, scale_factor=1.2), Indicate(wedge, color=HOT, scale_factor=1.08), run_time=0.9)
        self.wait(1.0)

        # ---- 5. Other pairs of dimensions follow the same rule at other speeds ----
        self.say("Other pairs turn slower, by the same rule")
        ring = Circle(radius=R_SMALL + 0.14, color=HOT, stroke_width=3).move_to(C_SMALL)
        self.play(Create(ring), small.animate.set_stroke(opacity=1.0), note2.animate.set_color(INK), run_time=0.7)
        self.wait(2.0)

        # ---- Wind everything back to position 0 so that the loop closes ----
        def unwind(total):
            return -(total % TAU) if total % TAU < PI else TAU - total % TAU

        self.play(
            q.animate.set_value(0), k.animate.set_value(0),
            Rotate(query, unwind((Q_POS + SHIFT) * THETA), about_point=C_BIG),
            Rotate(key, unwind((K_POS + SHIFT) * THETA), about_point=C_BIG),
            Rotate(query2, unwind((Q_POS + SHIFT) * THETA_SLOW), about_point=C_SMALL),
            Rotate(key2, unwind((K_POS + SHIFT) * THETA_SLOW), about_point=C_SMALL),
            FadeOut(wedge), FadeOut(wedge2), FadeOut(ring), FadeOut(gap_value),
            run_time=1.0)
        for m in live:
            m.clear_updaters()
        self.loop_back(hold=0.2, run_time=0.6)


# ---- Sinusoidal encoding: four dials ----
WIDTH_D = 8                                                    # model width used for the drawing
SPEEDS = [1 / 10000 ** (2 * i / WIDTH_D) for i in range(WIDTH_D // 2)]     # the note's formula
assert np.allclose(SPEEDS, [1, 0.1, 0.01, 0.001])
STOPS = (20, 100)                                              # positions whose fingerprints are stamped
DIAL_X, DIAL_Y, DIAL_R = [-2.9, -0.1, 2.7, 5.5], 1.55, 0.95
STAMP_Y, STAMP_R = [-1.25, -2.3], 0.34


def dial(centre, radius, angle, colour=PRIMARY, width=5.0, ring=2.0):
    """A circle with one hand at the given angle, measured anticlockwise from the right."""
    centre = np.array(centre, dtype=float)
    face = Circle(radius=radius, color=MUTED, stroke_width=ring).move_to(centre)
    tip = centre + radius * np.array([np.cos(angle), np.sin(angle), 0])
    return VGroup(face, Line(centre, tip, color=colour, stroke_width=width), Dot(centre, radius=radius * 0.06, color=INK))


class SinusoidalClockHands(LoopScene):
    def construct(self):
        centres = [np.array([x, DIAL_Y, 0]) for x in DIAL_X]
        dials = VGroup(*[dial(c, DIAL_R, 0) for c in centres])
        hands = [d[1] for d in dials]
        names = VGroup(*[T(f"pair {i}", size=SIZE_SMALL, color=MUTED).next_to(dials[i], UP, buff=0.18) for i in range(4)])
        speeds = VGroup(*[T(f"{s:g} rad/step", size=SIZE_SMALL, color=INK if i == 0 else MUTED).next_to(dials[i], DOWN, buff=0.18)
                          for i, s in enumerate(SPEEDS)])
        for label in speeds:
            assert label.width < DIAL_X[1] - DIAL_X[0] - 0.2
        heading = T("position", size=SIZE_LABEL, color=MUTED).move_to([-5.6, DIAL_Y + 0.55, 0])
        start_count = T("0", size=44, color=HOT).move_to([-5.6, DIAL_Y - 0.15, 0])
        self.add(dials, names, speeds, heading, start_count)
        self.mark_loop_start()

        pos = ValueTracker(0)
        count = start_count.copy()
        count.add_updater(lambda m: m.become(T(f"{round(pos.get_value())}", size=44, color=HOT).move_to([-5.6, DIAL_Y - 0.15, 0])))
        start_count.set_opacity(0)
        self.add(count)
        self.wait(0.5)

        def run_to(target, run_time, rate=smooth):
            steps = target - pos.get_value()
            return [pos.animate(rate_func=rate).set_value(target)] + [
                Rotate(hand, steps * s, about_point=c, rate_func=rate) for hand, s, c in zip(hands, SPEEDS, centres)]

        def stamp(position, row):
            y = STAMP_Y[row]
            tag = T(f"position {position}", size=SIZE_SMALL, color=HOT).move_to([-5.6, y, 0])
            minis = VGroup(*[dial([x, y, 0], STAMP_R, position * s, HOT, 3.5, 1.5) for x, s in zip(DIAL_X, SPEEDS)])
            self.play(FadeIn(tag), *[TransformFromCopy(dials[i], minis[i]) for i in range(4)], run_time=0.9)
            return VGroup(tag, minis)

        # ---- 1. Count up: every hand turns, each at its own speed ----
        self.say("Each pair of dimensions is a clock hand")
        self.play(*run_to(STOPS[0], 3.0), run_time=3.0)
        self.say("The first turns fast, the last barely moves")
        self.play(Indicate(speeds[0], color=HOT, scale_factor=1.1), Indicate(speeds[3], color=HOT, scale_factor=1.1), run_time=0.9)

        # ---- 2. What is stored: the height and width of each hand ----
        self.say("A pair stores its hand's height and width")
        c, a = centres[1], STOPS[0] * SPEEDS[1]
        tip = c + DIAL_R * np.array([np.cos(a), np.sin(a), 0])
        foot = np.array([tip[0], c[1], 0])
        rise = DashedLine(foot, tip, color=GOOD, stroke_width=3.5, dash_length=0.08)
        run = Line(c, foot, color=VIOLET, stroke_width=4.5)
        # The dial is too small to label inside, so the two names sit underneath it.
        sin_tag = T("height = sin", size=SIZE_SMALL, color=GOOD).next_to(speeds[1], DOWN, buff=0.3)
        cos_tag = T("width = cos", size=SIZE_SMALL, color=VIOLET).next_to(sin_tag, DOWN, buff=0.14)
        assert sin_tag.width < DIAL_X[1] - DIAL_X[0] - 0.2
        self.play(Create(rise), Create(run), FadeIn(sin_tag), FadeIn(cos_tag), run_time=0.7)
        self.wait(1.2)
        self.play(FadeOut(rise), FadeOut(run), FadeOut(sin_tag), FadeOut(cos_tag), run_time=0.4)

        # ---- 3. Stamp two positions ----
        self.say("Stamp the four hands at position 20")
        first = stamp(STOPS[0], 0)
        self.play(*run_to(STOPS[1], 3.2), run_time=3.2)
        self.say("And again at position 100")
        second = stamp(STOPS[1], 1)
        self.wait(0.3)

        # ---- 4. The fingerprints differ ----
        self.say("Every position gets its own set of angles", HOT)
        self.play(Indicate(first[1], color=HOT, scale_factor=1.08), Indicate(second[1], color=HOT, scale_factor=1.08), run_time=0.9)
        self.wait(1.6)

        # ---- Wind back to position 0 so that the loop closes ----
        def unwind(total):
            return -(total % TAU) if total % TAU < PI else TAU - total % TAU

        self.play(pos.animate.set_value(0),
                  *[Rotate(hand, unwind(STOPS[1] * s), about_point=c) for hand, s, c in zip(hands, SPEEDS, centres)],
                  FadeOut(first), FadeOut(second), run_time=1.0)
        count.clear_updaters()
        self.loop_back(hold=0.2, run_time=0.6)
