"""Decoding and sampling: temperature reshapes the distribution, truncation rules cut its tail.

TemperatureReshapesDistribution: the note's five tokens with logits [4.0, 3.5, 1.0, 0.5, -2.0].
At t = 1 the probabilities are the note's row: 0.592, 0.359, 0.029, 0.018, 0.001. Turning t down
to 0.5 and then towards 0 piles probability onto token A. Turning it up to 2 spreads probability
into the tail, and random draws start to land on unlikely tokens. The order A to E never changes.

TopPTruncateRenormalise: the same five tokens under the three truncation rules. Top-k 2 keeps the
two tallest bars. Top-p 0.9 adds bars from the top until the running total reaches 0.9, which
happens at A + B = 0.951. Min-p 0.1 keeps every bar at least a tenth as tall as the tallest, a
cut-off of 0.059. On this distribution all three keep A and B, and the two survivors are rescaled
to sum to 1. The distribution is then flattened (t = 1.4): top-p and min-p both widen to let C
in, while top-k still keeps two.

The bars at other temperatures are computed here from the same logits with the note's formula.
The kept sets come from the rules in the note's sample_next function. The two numbers the note
prints for the truncation rules, 0.951 and 0.0592, are checked.

Embedded in theory/04-generation/decoding-and-sampling.md
Render with:  python animations/render.py temperature-reshapes-distribution
              python animations/render.py top-p-truncate-renormalise
"""

import numpy as np

from common.style import *

NAMES = ["A", "B", "C", "D", "E"]
LOGITS = np.array([4.0, 3.5, 1.0, 0.5, -2.0])


def probs(t):
    z = LOGITS / t
    e = np.exp(z - z.max())
    return e / e.sum()


assert [f"{p:.3f}" for p in probs(1.0)] == ["0.592", "0.359", "0.029", "0.018", "0.001"]      # the note's row

BAR_X0, BAR_PITCH, BASE_Y, FULL = -4.6, 1.3, -1.3, 3.5
TRACK_X0, TRACK_LEN, TRACK_Y = 2.7, 3.6, 0.7          # the slider covers t = 0 to t = 2
N_DRAWS = 8


def knob_x(t):
    return TRACK_X0 + TRACK_LEN * t / 2.0


class TemperatureReshapesDistribution(LoopScene):
    def construct(self):
        bars = Bars(NAMES, probs(1.0), start=[BAR_X0, BASE_Y, 0], pitch=BAR_PITCH, thickness=0.85, full=FULL,
                    label_size=SIZE_BODY)
        logit_name = T("logit", size=SIZE_SMALL, color=MUTED).move_to([BAR_X0 - 1.05, BASE_Y - 0.85, 0], aligned_edge=RIGHT)
        logit_row = VGroup(*[T(f"{z:.1f}".replace("-", "−"), size=SIZE_SMALL, color=MUTED).move_to(
            [BAR_X0 + BAR_PITCH * i, BASE_Y - 0.85, 0]) for i, z in enumerate(LOGITS)])

        def number(i, t):
            p = probs(t)[i]
            return T(f"{p:.3f}", size=SIZE_SMALL).move_to([BAR_X0 + BAR_PITCH * i, BASE_Y + max(p * FULL, 0.02) + 0.25, 0])

        start_numbers = VGroup(*[number(i, 1.0) for i in range(5)])

        # ---- The slider ----
        formula = T("p = softmax(logit ÷ t)", size=SIZE_LABEL).move_to([TRACK_X0 + TRACK_LEN / 2, 2.5, 0])
        track = Line([TRACK_X0, TRACK_Y, 0], [TRACK_X0 + TRACK_LEN, TRACK_Y, 0], color=MUTED, stroke_width=4)
        ticks = VGroup()
        for t in (0, 0.5, 1, 1.5, 2):
            ticks.add(Line([knob_x(t), TRACK_Y - 0.12, 0], [knob_x(t), TRACK_Y + 0.12, 0], color=MUTED, stroke_width=2))
            if t in (0, 1, 2):
                ticks.add(T(str(t), size=SIZE_SMALL, color=MUTED).move_to([knob_x(t), TRACK_Y - 0.45, 0]))
        track_name = T("temperature t", size=SIZE_SMALL, color=MUTED).move_to([TRACK_X0 + TRACK_LEN / 2, TRACK_Y + 0.6, 0])
        knob = Dot([knob_x(1.0), TRACK_Y, 0], radius=0.17, color=HOT)

        def readout(t):
            return T(f"t = {t:.2f}", size=SIZE_TITLE, color=HOT).move_to([TRACK_X0 + TRACK_LEN / 2, TRACK_Y - 1.35, 0])

        start_readout = readout(1.0)

        self.add(bars, logit_name, logit_row, start_numbers, formula, track, ticks, track_name, knob, start_readout)
        self.mark_loop_start()

        # Everything that follows the temperature is driven by one tracker.
        temp = ValueTracker(1.0)
        live_numbers = VGroup(*[n.copy() for n in start_numbers])
        for i, n in enumerate(live_numbers):
            n.add_updater(lambda m, i=i: m.become(number(i, temp.get_value())))
        live_readout = start_readout.copy()
        live_readout.add_updater(lambda m: m.become(readout(temp.get_value())))
        start_numbers.set_opacity(0)
        start_readout.set_opacity(0)
        self.add(live_numbers, live_readout)
        bars.add_updater(lambda m: m.set_values(probs(temp.get_value())))
        knob.add_updater(lambda m: m.move_to([knob_x(temp.get_value()), TRACK_Y, 0]))
        self.wait(0.6)

        # ---- 1. t = 1 ----
        self.say("t = 1: the model's own distribution")
        self.wait(1.2)

        # ---- 2. Lower: sharper ----
        self.say("Lower t: sharper, A takes more")
        self.play(temp.animate.set_value(0.5), run_time=1.3)
        self.wait(0.8)

        # ---- 3. Towards zero: greedy ----
        self.say("t near 0: greedy, always A")
        self.play(temp.animate.set_value(0.05), run_time=1.2)
        self.wait(0.8)

        # ---- 4. Higher: flatter ----
        self.say("Higher t: flatter, the tail wakes up")
        self.play(temp.animate.set_value(2.0), run_time=1.9)
        self.wait(0.7)

        # ---- 5. Sampling at t = 2 ----
        self.say("Samples now land on unlikely tokens too")
        rng = np.random.default_rng(3)
        draws = rng.choice(5, size=N_DRAWS, p=probs(2.0))
        assert any(d >= 2 for d in draws)                      # at least one draw from the tail
        totals = [int((draws == i).sum()) for i in range(5)]
        seen, dots = [0] * 5, VGroup()
        for d in draws:
            x = BAR_X0 + BAR_PITCH * d
            colour = BAD if d >= 2 else INK
            dot = Dot([x, BASE_Y + probs(2.0)[d] * FULL + 0.75, 0], radius=0.09, color=colour)
            rest = [x + 0.22 * (seen[d] - (totals[d] - 1) / 2), BASE_Y - 1.3, 0]
            seen[d] += 1
            dots.add(dot)
            self.play(FadeIn(dot, scale=2.0), run_time=0.15)
            self.play(dot.animate.move_to(rest), run_time=0.22)
        self.wait(0.6)

        # ---- 6. Back to t = 1: the ranking never changed ----
        self.say("At every t the order stays A, B, C, D, E")
        self.play(temp.animate.set_value(1.0), FadeOut(dots), run_time=1.3)
        for m in (*live_numbers, live_readout, bars, knob):
            m.clear_updaters()
        self.loop_back(hold=1.6)


# ---------------------------------------------------------------------------------------------
# Truncation rules
# ---------------------------------------------------------------------------------------------

FLAT_T = 1.4                                  # the flatter distribution used for the last step
TOP_K, TOP_P, MIN_P = 2, 0.9, 0.1


def kept(p, top_k=None, top_p=None, min_p=None):
    """How many tokens survive, using the rules in the note's sample_next. The bars are already sorted."""
    keep = np.ones_like(p, dtype=bool)
    order = np.argsort(-p)
    if top_k is not None:
        keep[order[top_k:]] = False
    if top_p is not None:
        cum = np.cumsum(p[order])
        keep[order[np.searchsorted(cum, top_p) + 1:]] = False
    if min_p is not None:
        keep &= p >= min_p * p.max()
    assert keep[:keep.sum()].all()            # the survivors are the leading bars
    return int(keep.sum())


P1, P2 = probs(1.0), probs(FLAT_T)
assert f"{P1[:2].sum():.3f}" == "0.951" and f"{MIN_P * P1.max():.4f}" == "0.0592"                 # the note's two numbers
assert [kept(P1, top_k=TOP_K), kept(P1, top_p=TOP_P), kept(P1, min_p=MIN_P)] == [2, 2, 2]         # the note: only A and B
assert [kept(P2, top_k=TOP_K), kept(P2, top_p=TOP_P), kept(P2, min_p=MIN_P)] == [2, 3, 3]

CUT_X0, CUT_PITCH, CUT_BASE, CUT_FULL, CUT_WIDTH = -3.1, 1.45, -0.55, 4.4, 0.9
ROW_Y = {"top-k": -1.5, "top-p": -1.95, "min-p": -2.4}


def bar_x(i):
    return CUT_X0 + CUT_PITCH * i


class TopPTruncateRenormalise(LoopScene):
    def construct(self):
        # ---- Opening picture: the five bars at t = 1, and the three rules waiting ----
        bars = Bars(NAMES, P1, start=[CUT_X0, CUT_BASE, 0], pitch=CUT_PITCH, thickness=CUT_WIDTH, full=CUT_FULL,
                    label_size=SIZE_BODY)

        def numbers(values, shown=5):
            return VGroup(*[T(f"{v:.3f}", size=SIZE_SMALL).move_to([bar_x(i), CUT_BASE + max(v * CUT_FULL, 0.02) + 0.42, 0])
                            for i, v in enumerate(values) if i < shown])

        figures = numbers(P1)
        rules = {name: T(f"{name} {setting}", size=SIZE_LABEL, color=MUTED).move_to(
            [bar_x(0) - 1.15, ROW_Y[name], 0], aligned_edge=RIGHT)
            for name, setting in (("top-k", TOP_K), ("top-p", TOP_P), ("min-p", MIN_P))}
        keeps = T("keeps", size=SIZE_SMALL, color=MUTED).move_to([bar_x(0) - 1.15, ROW_Y["top-k"] + 0.45, 0],
                                                                aligned_edge=RIGHT)
        self.add(bars, figures, keeps, *rules.values())
        self.mark_loop_start()
        self.wait(0.6)
        state = {"figures": figures}
        figures_at_start = figures

        def span(name, n):
            return Line([bar_x(0) - CUT_WIDTH / 2, ROW_Y[name], 0], [bar_x(n - 1) + CUT_WIDTH / 2, ROW_Y[name], 0],
                        color=GOOD, stroke_width=7)

        def swap_figures(new):
            """Animations that replace the numbers above the bars."""
            old = state["figures"]
            state["figures"] = new
            leave = old.animate.set_opacity(0) if old is figures_at_start else FadeOut(old)
            return [leave, FadeIn(new)]

        def cut(name, n, p):
            """Drop the bars after the first n, rescale the rest to sum to 1, record the result, then put them back."""
            self.play(*[bars.bars[i].animate.set_fill(BAD, 1) for i in range(n, 5)], run_time=0.3)
            left = np.where(np.arange(5) < n, p, 0.0)
            left = left / left.sum()
            line = span(name, n)
            self.play(*bars.resize(left), *swap_figures(numbers(left, shown=n)), Create(line),
                      rules[name].animate.set_color(INK), run_time=0.6)
            self.wait(0.7)
            self.play(*[bar.animate.become(bars.shape(i, v).set_fill(PRIMARY, 1)) for i, (bar, v) in enumerate(zip(bars.bars, p))],
                      *swap_figures(numbers(p)), run_time=0.45)
            return line

        # ---- 1. Top-k ----
        self.say("Top-k 2: keep the two most likely")
        self.wait(0.3)
        spans = {"top-k": cut("top-k", 2, P1)}

        # ---- 2. Top-p ----
        self.say("Top-p 0.9: add from the top until 0.9")

        def total(n, p, done):
            y = CUT_BASE + p[0] * CUT_FULL + 0.85
            left, right = bar_x(0) - CUT_WIDTH / 2, bar_x(n - 1) + CUT_WIDTH / 2
            colour = GOOD if done else HOT
            bracket = VMobject(color=colour, stroke_width=3).set_points_as_corners(
                [[left, y - 0.12, 0], [left, y, 0], [right, y, 0], [right, y - 0.12, 0]])
            text = T(f"running total {p[:n].sum():.3f}" + (": stop" if done else ""), size=SIZE_SMALL, color=colour)
            return VGroup(bracket, text.move_to([left, y + 0.3, 0], aligned_edge=LEFT))

        running = total(1, P1, False)
        self.play(FadeIn(running), run_time=0.3)
        self.wait(0.4)
        self.play(running.animate.become(total(2, P1, True)), run_time=0.4)
        self.wait(0.5)
        spans["top-p"] = cut("top-p", 2, P1)
        self.play(FadeOut(running), run_time=0.2)

        # ---- 3. Min-p ----
        self.say("Min-p 0.1: keep bars over a tenth of the tallest")

        def floor(p):
            y = CUT_BASE + MIN_P * p.max() * CUT_FULL
            line = DashedLine([bar_x(0) - 0.75, y, 0], [bar_x(4) + 0.75, y, 0], color=HOT, stroke_width=2.5, dash_length=0.1)
            text = T(f"0.1 × {p.max():.3f} = {MIN_P * p.max():.3f}", size=SIZE_SMALL, color=HOT)
            return VGroup(line, text.move_to([bar_x(4) + 0.9, y + 0.02, 0], aligned_edge=LEFT))

        cut_off = floor(P1)
        self.play(FadeIn(cut_off), run_time=0.3)
        self.wait(0.7)
        spans["min-p"] = cut("min-p", 2, P1)
        self.play(FadeOut(cut_off), run_time=0.2)

        # ---- 4. A flatter distribution ----
        self.say(f"Now flatten the distribution (t = {FLAT_T})")
        self.play(*bars.resize(P2), *swap_figures(numbers(P2)), run_time=0.8)
        self.wait(0.5)

        # ---- 5. The adaptive rules widen ----
        self.say("Top-p and min-p let C in; top-k cannot", color=GOOD)
        running = total(2, P2, False)
        self.play(FadeIn(running), run_time=0.3)
        self.wait(0.4)
        self.play(running.animate.become(total(3, P2, True)), spans["top-p"].animate.become(span("top-p", 3)), run_time=0.5)
        self.wait(0.4)
        cut_off = floor(P2)
        self.play(FadeIn(cut_off), run_time=0.3)
        self.play(spans["min-p"].animate.become(span("min-p", 3)), bars.bars[3].animate.set_fill(BAD, 1),
                  bars.bars[4].animate.set_fill(BAD, 1), run_time=0.5)
        self.loop_back(hold=2.6)
