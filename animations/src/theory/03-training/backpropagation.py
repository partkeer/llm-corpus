"""Backpropagation on a small graph: values flow forwards, sensitivities flow backwards.

BackpropChainRuleGraph: the note's example f = (x + y) * z with x = -2, y = 5, z = -4. The
forward pass gives q = 3 and f = -12. The backward pass starts from 1 at the output. The
multiply gate sends each input the signal times the other input's value (-4 to q, 3 to z).
The add gate copies its signal unchanged to both inputs (-4 to x, -4 to y).

Values are drawn above each wire in blue and gradients below it in yellow.

Embedded in theory/03-training/backpropagation.md
Render with:  python animations/render.py backprop-chain-rule-graph
"""

import numpy as np

from common.style import *

X, Y, Z = -2, 5, -4
Q = X + Y
F = Q * Z

IN_X = -5.6
P_X, P_Y, P_Z = np.array([IN_X, 2.55, 0]), np.array([IN_X, 0.05, 0]), np.array([IN_X, -1.9, 0])
P_ADD, P_MUL, P_OUT = np.array([-1.9, 1.3, 0]), np.array([1.9, -0.2, 0]), np.array([5.5, -0.2, 0])
GATE_R = 0.42


def num(v):
    """A whole number with a proper minus sign."""
    return f"−{abs(v)}" if v < 0 else str(v)


class BackpropChainRuleGraph(LoopScene):
    def construct(self):
        # ---- Nodes ----
        def input_box(name, at):
            box = cell(0.8, 0.7, color=MUTED, stroke_width=2).move_to(at)
            return VGroup(box, label_in(box, name, size=SIZE_BODY))

        def gate(symbol, at):
            ring = Circle(radius=GATE_R, color=INK, stroke_width=3).move_to(at).set_fill(BG, 1.0)
            return VGroup(ring, T(symbol, size=SIZE_TITLE).move_to(at))

        nodes = {"x": input_box("x", P_X), "y": input_box("y", P_Y), "z": input_box("z", P_Z),
                 "f": input_box("f", P_OUT)}
        add, mul = gate("+", P_ADD), gate("×", P_MUL)

        # ---- Wires, each with a place for a value above it and a gradient below it ----
        def wire(a, b, pad_a, pad_b):
            direction = (b - a) / np.linalg.norm(b - a)
            return Line(a + direction * pad_a, b - direction * pad_b, color=MUTED, stroke_width=3)

        wires = {
            "x": wire(P_X, P_ADD, 0.5, GATE_R), "y": wire(P_Y, P_ADD, 0.5, GATE_R),
            "q": wire(P_ADD, P_MUL, GATE_R, GATE_R), "z": wire(P_Z, P_MUL, 0.5, GATE_R),
            "f": wire(P_MUL, P_OUT, GATE_R, 0.5),
        }

        def beside(name, side, where=0.5):
            """A point just above (side = +1) or below (-1) a wire."""
            line = wires[name]
            direction = line.get_unit_vector()
            normal = np.array([-direction[1], direction[0], 0])
            return line.point_from_proportion(where) + normal * 0.42 * side

        q_name = T("q", size=SIZE_LABEL, color=MUTED).move_to(beside("q", 1, 0.2))
        legend = VGroup(T("value", size=SIZE_SMALL, color=PRIMARY), T("above the wire", size=SIZE_SMALL, color=MUTED),
                        T("gradient", size=SIZE_SMALL, color=HOT), T("below the wire", size=SIZE_SMALL, color=MUTED))
        legend.arrange_in_grid(rows=2, cols=2, buff=(0.25, 0.15), cell_alignment=LEFT).move_to([4.4, 2.75, 0])
        formula = T("f = (x + y) × z", size=SIZE_BODY).move_to([0.2, 2.75, 0])

        self.add(*wires.values(), *nodes.values(), add, mul, q_name, legend, formula)
        self.mark_loop_start()
        self.wait(0.6)

        def value(name, v, where=0.5):
            return T(num(v), size=SIZE_BODY, color=PRIMARY).move_to(beside(name, 1, where))

        def grad(name, v, where=0.5):
            return T(num(v), size=SIZE_BODY, color=HOT).move_to(beside(name, -1, where))

        def pulse(name, colour, backwards=False):
            line = wires[name]
            start, end = (line.get_end(), line.get_start()) if backwards else (line.get_start(), line.get_end())
            dot = Dot(start, radius=0.11, color=colour)
            return dot, dot.animate.move_to(end)

        def send(names, colour, backwards=False, run_time=0.7):
            dots, moves = zip(*[pulse(n, colour, backwards) for n in names])
            self.add(*dots)
            self.play(*moves, run_time=run_time)
            self.remove(*dots)

        # ---- 1. Forward pass ----
        self.say("Forward: compute the values", PRIMARY)
        vx, vy, vz = value("x", X, 0.3), value("y", Y, 0.3), value("z", Z, 0.4)
        self.play(FadeIn(vx), FadeIn(vy), FadeIn(vz), run_time=0.5)
        send(["x", "y"], PRIMARY)
        vq = value("q", Q, 0.55)
        self.play(FadeIn(vq, scale=1.3), add[0].animate.set_stroke(PRIMARY, 5), run_time=0.5)
        self.play(add[0].animate.set_stroke(INK, 3), run_time=0.2)
        send(["q", "z"], PRIMARY)
        vf = value("f", F)
        self.play(FadeIn(vf, scale=1.3), mul[0].animate.set_stroke(PRIMARY, 5), run_time=0.5)
        self.play(mul[0].animate.set_stroke(INK, 3), run_time=0.2)
        self.wait(0.5)

        # ---- 2. Backward pass: start from 1 at the output ----
        self.say("Backward: start with 1 at the output", HOT)
        gf = grad("f", 1)
        self.play(FadeIn(gf, scale=1.3), run_time=0.5)
        self.wait(0.4)

        # ---- 3. Multiply gate: signal times the other input's value ----
        self.say("Multiply: signal × the other input's value")
        self.play(mul[0].animate.set_stroke(HOT, 5), run_time=0.3)
        send(["f"], HOT, backwards=True, run_time=0.5)
        work_q = T(f"1 × ({num(Z)})", size=SIZE_LABEL, color=HOT).move_to(beside("q", -1, 0.55) + DOWN * 0.05)
        work_z = T(f"1 × {num(Q)}", size=SIZE_LABEL, color=HOT).move_to(beside("z", -1, 0.5) + RIGHT * 0.35)
        self.play(FadeIn(work_q), FadeIn(work_z), Indicate(vz, color=HOT, scale_factor=1.2),
                  Indicate(vq, color=HOT, scale_factor=1.2), run_time=0.8)
        self.wait(0.7)
        gq, gz = grad("q", Z, 0.55), grad("z", Q, 0.5)
        self.play(ReplacementTransform(work_q, gq), ReplacementTransform(work_z, gz), run_time=0.5)
        send(["q", "z"], HOT, backwards=True, run_time=0.6)
        self.play(mul[0].animate.set_stroke(INK, 3), run_time=0.3)

        # ---- 4. Add gate: the signal is copied to both inputs ----
        self.say("Add: copies the signal to both inputs")
        self.play(add[0].animate.set_stroke(HOT, 5), run_time=0.3)
        gx, gy = grad("x", Z, 0.3), grad("y", Z, 0.3)
        self.play(TransformFromCopy(gq, gx), TransformFromCopy(gq, gy), run_time=0.8)
        send(["x", "y"], HOT, backwards=True, run_time=0.6)
        self.wait(0.5)

        # ---- 5. The point to remember ----
        self.say("An add passes the gradient straight through", GOOD)
        self.play(add[0].animate.set_stroke(GOOD, 5), *[m.animate.set_color(GOOD) for m in (gq, gx, gy)],
                  *[wires[n].animate.set_stroke(GOOD, 4) for n in ("x", "y", "q")], run_time=0.6)
        self.loop_back()
