"""Self-consistency: voting amplifies the commonest answer, whether or not it is the right one.

SelfConsistencyVoting: the two cases from the note's simulation, side by side, as tallies that
fill while samples arrive. In case A the right answer comes up 40% of the time and six wrong
answers 10% each. In case B the right answer comes up 30% of the time and one wrong answer 45%.

The accuracy shown under each panel is the note's printed result for a majority vote over 1, 5, 15
and 40 samples: 0.392, 0.595, 0.863 and 0.990 for case A, and 0.299, 0.311, 0.250 and 0.140 for
case B. Those are averages over 20,000 simulated questions. The tallies are one run of 40 samples
for each case, drawn here from the same probabilities with a fixed seed, so they show a single
question and not the average. In this run case B's right answer leads after five samples and is
overtaken later, which is checked below.

Embedded in theory/04-generation/reasoning-models-and-test-time-compute.md
Render with:  python animations/render.py self-consistency-voting
"""

import numpy as np

from common.style import *

CASES = {"A": [0.40, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10], "B": [0.30, 0.45, 0.05, 0.05, 0.05, 0.05, 0.05]}
STAGES = (1, 5, 15, 40)
NOTE_VOTE = {"A": ["0.392", "0.595", "0.863", "0.990"], "B": ["0.299", "0.311", "0.250", "0.140"]}   # the note's output
SEED = 3                                                       # the one run that is drawn
RUNS = {name: np.random.default_rng(SEED).choice(7, size=STAGES[-1], p=probs) for name, probs in CASES.items()}
FINAL = {name: np.bincount(run, minlength=7) for name, run in RUNS.items()}
assert FINAL["A"].argmax() == 0 and FINAL["B"].argmax() == 1                       # A's vote is right, B's is the popular wrong answer
assert np.bincount(RUNS["B"][:5], minlength=7).argmax() == 0                       # B's right answer leads early in this run

PANEL_X = {"A": -3.55, "B": 3.55}
COL_PITCH, BRICK_W, BRICK_H, BRICK_PITCH, FLOOR_Y = 0.78, 0.56, 0.135, 0.17, -1.55
POPULAR = "#FC6255"
WRONG = "#A8574F"


def column_x(name, answer):
    return PANEL_X[name] + (answer - 3) * COL_PITCH


class SelfConsistencyVoting(LoopScene):
    def construct(self):
        titles = VGroup(T("A: wrong answers scattered", size=SIZE_LABEL).move_to([PANEL_X["A"], 3.3, 0]),
                        T("B: one popular wrong answer", size=SIZE_LABEL).move_to([PANEL_X["B"], 3.3, 0]))
        assert titles[0].get_right()[0] < titles[1].get_left()[0] - 0.4
        floors, shares, kinds = VGroup(), VGroup(), VGroup()
        for name, probs in CASES.items():
            floors.add(Line([column_x(name, 0) - 0.45, FLOOR_Y, 0], [column_x(name, 6) + 0.45, FLOOR_Y, 0], color=MUTED, stroke_width=2))
            for a, p in enumerate(probs):
                colour = GOOD if a == 0 else (POPULAR if p > probs[0] else MUTED)
                shares.add(T(f"{round(100 * p)}%", size=SIZE_SMALL, color=colour).move_to([column_x(name, a), FLOOR_Y - 0.28, 0]))
            kinds.add(T("right", size=SIZE_SMALL, color=GOOD).move_to([column_x(name, 0), FLOOR_Y - 0.66, 0]),
                      T("wrong answers", size=SIZE_SMALL, color=MUTED).move_to([(column_x(name, 1) + column_x(name, 6)) / 2, FLOOR_Y - 0.66, 0]))

        def readout(name, n, value, colour=INK):
            line = VGroup(T(f"samples: {n}", size=SIZE_SMALL, color=MUTED), T("vote is right", size=SIZE_SMALL, color=MUTED),
                          T(value, size=SIZE_BODY, color=colour)).arrange(RIGHT, buff=0.3)
            return line.move_to([PANEL_X[name], FLOOR_Y - 1.2, 0])

        opening = VGroup(readout("A", 0, "–"), readout("B", 0, "–"))
        self.add(titles, floors, shares, kinds, opening)
        self.mark_loop_start()
        self.wait(0.5)

        bricks = {name: [] for name in CASES}
        for name, run in RUNS.items():
            heights = [0] * 7
            for answer in run:
                colour = GOOD if answer == 0 else (POPULAR if CASES[name][answer] > CASES[name][0] else WRONG)
                brick = Rectangle(width=BRICK_W, height=BRICK_H, stroke_width=0).set_fill(colour, 1.0)
                brick.move_to([column_x(name, answer), FLOOR_Y + 0.05 + BRICK_H / 2 + heights[answer] * BRICK_PITCH, 0])
                heights[answer] += 1
                bricks[name].append(brick)
            assert FLOOR_Y + max(heights) * BRICK_PITCH + 0.2 < 2.9

        current = [opening[0], opening[1]]
        opening_hidden = False
        captions = ["One sample each: right 40% and 30% of the time",
                    "Draw more samples; the commonest answer wins",
                    None, None]
        done = 0
        for k, n in enumerate(STAGES):
            if captions[k]:
                self.say(captions[k])
            new = [readout("A", n, NOTE_VOTE["A"][k], GOOD if k == 3 else INK), readout("B", n, NOTE_VOTE["B"][k], BAD if k >= 2 else INK)]
            arriving = [bricks[name][i] for i in range(done, n) for name in CASES]
            self.play(LaggedStart(*[FadeIn(b, shift=DOWN * 0.3) for b in arriving], lag_ratio=0.35 if len(arriving) < 12 else 0.08),
                      run_time=[0.5, 1.2, 1.8, 2.6][k])
            if not opening_hidden:
                opening.set_opacity(0)
                opening_hidden = True
                self.add(*new)
            else:
                self.remove(*current)
                self.add(*new)
            current, done = new, n
            self.wait([0.9, 1.0, 0.8, 0.4][k])

        # ---- Who wins the vote ----
        self.say("A: the right answer pulls clear, 0.990", GOOD)
        lead_a = SurroundingRectangle(VGroup(*[b for b, a in zip(bricks["A"], RUNS["A"]) if a == 0]), color=GOOD, buff=0.07, stroke_width=3)
        self.play(Create(lead_a), run_time=0.5)
        self.wait(1.0)
        self.say("B: the popular wrong answer wins, 0.140", BAD)
        lead_b = SurroundingRectangle(VGroup(*[b for b, a in zip(bricks["B"], RUNS["B"]) if a == 1]), color=BAD, buff=0.07, stroke_width=3)
        self.play(Create(lead_b), run_time=0.5)
        self.wait(1.2)
        self.say("Voting amplifies the commonest answer", HOT)
        self.loop_back(hold=2.2)
