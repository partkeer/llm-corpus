"""GRPO: each sampled answer is judged against the average of its own group.

GrpoGroupBaseline: the note's code. One question is answered eight times and two answers are
correct, so the rewards are 1, 0, 0, 1, 0, 0, 0, 0 with a group mean of 0.25. The advantage of each
answer is (reward - mean) / spread, where the spread is the group's standard deviation: +1.73 for
the two correct answers and -0.58 for the six wrong ones. Both are recomputed and checked below.

Then every answer is correct. Each reward equals the mean, so every advantage is zero and the
question teaches nothing. The note's one-line formula would divide zero by zero here; the scene
shows the zero difference from the mean, which is the consequence the note states.

Embedded in theory/03-training/reinforcement-learning-for-reasoning.md
Render with:  python animations/render.py grpo-group-baseline
"""

import numpy as np

from common.style import *

REWARDS = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])    # the note's group of eight
ADVANTAGE = (REWARDS - REWARDS.mean()) / REWARDS.std()
assert list(ADVANTAGE.round(2)) == [1.73, -0.58, -0.58, 1.73, -0.58, -0.58, -0.58, -0.58]
assert REWARDS.mean() == 0.25

PITCH, X0, CELL = 1.25, -4.5, 0.8
ANSWER_Y, FLOOR_Y, ZERO_Y = 1.45, -2.2, -1.35
REWARD_UNIT, ADV_UNIT, BAR_W = 1.9, 0.8, 0.62


def tick(colour=GOOD, size=0.2):
    return VMobject(stroke_color=colour, stroke_width=6).set_points_as_corners(
        [np.array([-size, 0, 0]), np.array([-size * 0.3, -size * 0.7, 0]), np.array([size, size * 0.8, 0])])


def cross(colour=BAD, size=0.17):
    return VGroup(Line([-size, -size, 0], [size, size, 0], color=colour, stroke_width=6),
                  Line([-size, size, 0], [size, -size, 0], color=colour, stroke_width=6))


def bar(i, low, high, colour):
    """A bar for answer i between two heights on the frame."""
    low, high = min(low, high), max(low, high)
    return Rectangle(width=BAR_W, height=max(high - low, 0.03), stroke_width=0).set_fill(colour, 1.0).move_to(
        [X0 + i * PITCH, (low + high) / 2, 0])


class GrpoGroupBaseline(LoopScene):
    def construct(self):
        n = len(REWARDS)
        xs = [X0 + i * PITCH for i in range(n)]
        question = cell(3.6, 0.62, PRIMARY, fill_opacity=0.12).move_to([(xs[0] + xs[-1]) / 2, 3.1, 0])
        q_text = label_in(question, "one question", SIZE_LABEL)
        boxes = VGroup(*[cell(CELL, CELL, MUTED, stroke_width=2).move_to([x, ANSWER_Y, 0]) for x in xs])
        fan = VGroup(*[Line(question.get_bottom(), b.get_top(), color=MUTED, stroke_width=1.5) for b in boxes])

        def side(text, y, colour=MUTED):
            return T(text, size=SIZE_SMALL, color=colour).move_to([-6.85, y, 0], aligned_edge=LEFT)

        side_answers = side("8 sampled", ANSWER_Y + 0.17)
        side_answers2 = side("answers", ANSWER_Y - 0.17)
        assert side_answers.get_right()[0] < boxes.get_left()[0] - 0.15
        floor = Line([xs[0] - 0.6, FLOOR_Y, 0], [xs[-1] + 0.6, FLOOR_Y, 0], color=MUTED, stroke_width=2)
        self.add(question, q_text, boxes, fan, side_answers, side_answers2, floor)
        self.mark_loop_start()
        self.wait(0.5)

        # ---- 1. Sample eight answers and check them ----
        self.say("Sample eight answers; a checker marks each one")
        marks = VGroup(*[(tick() if r else cross()).move_to(boxes[i]) for i, r in enumerate(REWARDS)])
        self.play(LaggedStart(*[FadeIn(m, scale=0.6) for m in marks], lag_ratio=0.12), run_time=1.4)
        reward_tag = side("reward", FLOOR_Y + 0.3, INK)
        bars = VGroup(*[bar(i, FLOOR_Y, FLOOR_Y + r * REWARD_UNIT, GOOD if r else BAD) for i, r in enumerate(REWARDS)])
        values = VGroup(*[T(f"{int(r)}", size=SIZE_LABEL).next_to(bars[i], UP, buff=0.12) for i, r in enumerate(REWARDS)])
        self.play(FadeIn(reward_tag), FadeIn(bars), FadeIn(values), run_time=0.6)
        self.wait(0.5)

        # ---- 2. The group mean is the baseline ----
        self.say("The group's own average is the baseline")
        mean_y = FLOOR_Y + REWARDS.mean() * REWARD_UNIT
        mean_line = DashedLine([xs[0] - 0.6, mean_y, 0], [xs[-1] + 0.6, mean_y, 0], color=HOT, stroke_width=3, dash_length=0.1)
        mean_tag = T("mean 0.25", size=SIZE_SMALL, color=HOT).next_to(mean_line, RIGHT, buff=0.12)
        assert mean_tag.get_right()[0] < 7.0
        self.play(Create(mean_line), FadeIn(mean_tag), run_time=0.7)
        self.wait(0.9)

        # ---- 3. Advantage: distance from the mean, in units of the spread ----
        self.say("Advantage = (reward − mean) ÷ spread")
        zero_line = Line([xs[0] - 0.6, ZERO_Y, 0], [xs[-1] + 0.6, ZERO_Y, 0], color=HOT, stroke_width=2.5)
        zero_tag = T("0", size=SIZE_SMALL, color=HOT).next_to(zero_line, RIGHT, buff=0.12)
        adv_tag = side("advantage", ZERO_Y, INK)
        new_bars = VGroup(*[bar(i, ZERO_Y, ZERO_Y + a * ADV_UNIT, GOOD if a > 0 else BAD) for i, a in enumerate(ADVANTAGE)])
        new_values = VGroup(*[T(f"{a:+.2f}".replace("-", "−"), size=SIZE_SMALL, color=GOOD if a > 0 else BAD)
                              .next_to(new_bars[i], UP if a > 0 else DOWN, buff=0.1) for i, a in enumerate(ADVANTAGE)])
        self.play(ReplacementTransform(mean_line, zero_line), ReplacementTransform(mean_tag, zero_tag),
                  floor.animate.set_opacity(0), FadeOut(reward_tag), FadeIn(adv_tag),
                  *[ReplacementTransform(bars[i], new_bars[i]) for i in range(n)],
                  *[ReplacementTransform(values[i], new_values[i]) for i in range(n)], run_time=1.4)
        self.wait(0.6)
        self.say("A rare success earns a large push: +1.73", GOOD)
        self.play(*[Indicate(new_values[i], color=GOOD, scale_factor=1.25) for i in (0, 3)], run_time=0.9)
        self.wait(1.0)

        # ---- 4. Every answer correct ----
        self.say("Now suppose all eight are correct")
        all_ticks = VGroup(*[tick().move_to(boxes[i]) for i in range(n)])
        flat = VGroup(*[bar(i, ZERO_Y, ZERO_Y, MUTED) for i in range(n)])
        zeros = VGroup(*[T("0", size=SIZE_SMALL, color=MUTED).next_to(flat[i], UP, buff=0.1) for i in range(n)])
        self.play(*[ReplacementTransform(marks[i], all_ticks[i]) for i in range(n)], run_time=0.7)
        self.play(*[ReplacementTransform(new_bars[i], flat[i]) for i in range(n)],
                  *[ReplacementTransform(new_values[i], zeros[i]) for i in range(n)], run_time=1.0)
        self.say("Every advantage is zero: nothing to learn", HOT)
        self.loop_back(hold=2.4)
