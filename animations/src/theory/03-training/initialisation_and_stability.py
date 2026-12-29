"""A signal sent through 50 random layers dies, explodes or survives, depending on the weight scale.

SignalThrough50Layers: a chart of the typical size of a number in the signal (log scale) against
the layer it has reached. Three traces are drawn, one per starting scale of the weights. With a
multiplier of 1.0 the signal shrinks by about 0.71 at every layer and ends near 1e-08. With 2.0 it
grows by about 1.41 per layer and ends above 1e+07. With the square root of 2 (He initialisation)
it stays close to 1 the whole way.

The traces come from the note's code (width 512, seed 0), recording the size after every layer
rather than only at the end. The three end values are the note's printed output.

Embedded in theory/03-training/initialisation-and-stability.md
Render with:  python animations/render.py signal-through-50-layers
"""

import numpy as np

from common.style import *


def trace(std_multiplier, layers=50, width=512, seed=0):
    """The note's final_scale, keeping the size after every layer."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=width)
    sizes = [np.sqrt((x**2).mean())]
    for _ in range(layers):
        W = rng.normal(size=(width, width)) * std_multiplier / np.sqrt(width)
        x = np.maximum(W @ x, 0)
        sizes.append(np.sqrt((x**2).mean()))
    return np.array(sizes)


RUNS = {"small": trace(1.0), "he": trace(np.sqrt(2)), "large": trace(2.0)}
assert [f"{RUNS[k][-1]:.3g}" for k in ("small", "he", "large")] == ["2.72e-08", "0.913", "3.07e+07"]   # the note's output

X0, X1, Y_MID, DECADE = -5.0, 2.9, 0.35, 0.3          # the plot area; DECADE is the height of one power of ten
LAYERS = 50


def at(layer, size):
    return np.array([X0 + (X1 - X0) * layer / LAYERS, Y_MID + DECADE * np.log10(size), 0])


def curve(key, colour):
    return VMobject(color=colour, stroke_width=4).set_points_as_corners([at(i, s) for i, s in enumerate(RUNS[key])])


class SignalThrough50Layers(LoopScene):
    def construct(self):
        # ---- Opening picture: empty axes, with the healthy level marked ----
        y_axis = Line(at(0, 1e-9), at(0, 1e9), color=MUTED, stroke_width=2)
        x_axis = Line(at(0, 1e-9), at(LAYERS, 1e-9), color=MUTED, stroke_width=2)
        ticks = VGroup()
        for power, name in ((-8, "1e−08"), (-4, "1e−04"), (0, "1"), (4, "1e+04"), (8, "1e+08")):
            p = at(0, 10.0**power)
            ticks.add(Line(p + 0.08 * LEFT, p, color=MUTED, stroke_width=2),
                      T(name, size=SIZE_SMALL, color=MUTED).move_to(p + 0.2 * LEFT, aligned_edge=RIGHT))
        for layer in range(0, LAYERS + 1, 10):
            p = at(layer, 1e-9)
            ticks.add(Line(p, p + 0.08 * DOWN, color=MUTED, stroke_width=2),
                      T(str(layer), size=SIZE_SMALL, color=MUTED).move_to(p + 0.32 * DOWN))
        x_name = T("layer", size=SIZE_SMALL, color=MUTED).move_to(at(LAYERS, 1e-9) + 0.75 * RIGHT + 0.32 * DOWN)
        y_name = T("size of the signal", size=SIZE_SMALL, color=MUTED).move_to(at(0, 1e9) + 0.35 * UP + 0.3 * LEFT)
        level = DashedLine(at(0, 1), at(LAYERS, 1), color=MUTED, stroke_width=2, dash_length=0.12)
        self.add(level, y_axis, x_axis, ticks, x_name, y_name)
        self.mark_loop_start()
        self.wait(0.6)

        def run(key, colour, caption, scale, rate, end, rate_at, rate_shift):
            """Draw one trace, with the weight scale and end value beside its tip and the per-layer factor on it."""
            line = curve(key, colour)
            tip = at(LAYERS, RUNS[key][-1])
            dot = Dot(at(0, RUNS[key][0]), radius=0.08, color=colour)
            end_label = VGroup(T(scale, size=SIZE_LABEL, color=colour), T(end, size=SIZE_LABEL, color=INK))
            end_label.arrange(DOWN, buff=0.12, aligned_edge=LEFT).move_to(tip + 0.3 * RIGHT, aligned_edge=LEFT)
            factor = T(rate, size=SIZE_SMALL, color=colour).move_to(at(rate_at, RUNS[key][rate_at]) + rate_shift)
            self.say(caption, color=colour)
            self.add(dot)
            self.play(Create(line), MoveAlongPath(dot, line), run_time=1.8, rate_func=linear)
            self.play(FadeIn(end_label, shift=0.1 * RIGHT), FadeIn(factor), run_time=0.4)
            self.wait(0.9)
            return VGroup(line, dot, end_label, factor)

        self.say("Send a signal through 50 random layers")
        self.wait(1.0)
        small = run("small", BAD, "Weights too small: it fades away", "weights × 1.0", "× 0.71 per layer", "ends at 2.72e−08",
                    22, 0.45 * DOWN + 1.5 * LEFT)
        large = run("large", BAD, "Weights too large: it blows up", "weights × 2.0", "× 1.41 per layer", "ends at 3.07e+07",
                    22, 0.45 * UP + 1.5 * LEFT)
        he = run("he", GOOD, "Scaled by √2 (He): it holds steady", "weights × √2", "", "ends at 0.913", 22, 0.3 * UP)
        self.wait(0.3)
        self.say("A factor of √2 decides: working or dead")
        self.play(small.animate.set_opacity(0.7), large.animate.set_opacity(0.7), run_time=0.4)
        self.loop_back(hold=2.4)
