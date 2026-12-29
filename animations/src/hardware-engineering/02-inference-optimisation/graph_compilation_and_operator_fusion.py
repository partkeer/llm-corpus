"""Operator fusion: three kernels and six trips to memory become one kernel and two trips.

OperatorFusionTrips: a chain of three elementwise operations, y = tanh(c * h + 1), shortened
from the note's seven-kernel activation. Run eagerly, each operation is its own kernel that
reads a whole tensor from GPU memory and writes a whole tensor back: six trips, and two
temporaries stored in memory. Fused, the tensor is read once, all three operations happen in
registers, and the result is written once: two trips and no temporaries.

Embedded in hardware-engineering/02-inference-optimisation/graph-compilation-and-operator-fusion.md
Render with:  python animations/render.py operator-fusion-trips
"""

from common.style import *

OPS = ["× c", "+ 1", "tanh"]
SLOT_X = [-4.2, -1.6, 1.0, 3.6]                    # where tensors rest in memory
KERNEL_X = [-2.9, -0.3, 2.3]                       # where each operation happens
STRIP_L, STRIP_R = -6.95, 4.45
TENSOR_W, TENSOR_H, CELLS = 1.0, 0.3, 4
COUNT_X = 5.75


def tensor(colour, opacity=1.0):
    """A tensor, drawn as a short bar of four numbers."""
    w = TENSOR_W / CELLS
    return VGroup(*[Rectangle(width=w - 0.04, height=TENSOR_H, stroke_width=0, fill_color=colour, fill_opacity=opacity)
                    .move_to([(i - (CELLS - 1) / 2) * w, 0, 0]) for i in range(CELLS)])


def memory_strip(y):
    strip = RoundedRectangle(width=STRIP_R - STRIP_L, height=0.62, corner_radius=0.1, stroke_color=MUTED, stroke_width=1.5)
    strip.move_to([(STRIP_L + STRIP_R) / 2, y, 0])
    name = T("GPU memory", size=SIZE_SMALL, color=MUTED).move_to([STRIP_L + 0.2, y, 0], aligned_edge=LEFT)
    return VGroup(strip, name)


def trip(start, end, colour):
    return Arrow(start, end, buff=0.08, color=colour, stroke_width=3, tip_length=0.16,
                 max_tip_length_to_length_ratio=1, max_stroke_width_to_length_ratio=100)


class OperatorFusionTrips(LoopScene):
    def construct(self):
        heading = T("y = tanh(c × h + 1): three small operations on every number in h", size=SIZE_SMALL, color=MUTED)
        heading.move_to([-6.95, 3.55, 0], aligned_edge=LEFT)

        # ---- Top lane: eager, one kernel per operation ----
        E_TITLE, E_KERNEL, E_MEM = 3.05, 2.2, 0.75
        eager_title = T("eager: one kernel per operation", size=SIZE_LABEL).move_to([-6.95, E_TITLE, 0], aligned_edge=LEFT)
        eager_memory = memory_strip(E_MEM)
        eager_kernels = VGroup()
        for x, op in zip(KERNEL_X, OPS):
            box = RoundedRectangle(width=1.7, height=1.0, corner_radius=0.1, stroke_color=MUTED, stroke_width=2)
            box.move_to([x, E_KERNEL, 0])
            eager_kernels.add(VGroup(box, T(op, size=SIZE_LABEL).move_to([x, E_KERNEL + 0.25, 0])))
        eager_h = tensor(PRIMARY).move_to([SLOT_X[0], E_MEM, 0])
        eager_h_name = T("h", size=SIZE_SMALL, color=PRIMARY).next_to(eager_h, RIGHT, buff=0.12)

        # ---- Bottom lane: fused, one kernel for all three ----
        F_TITLE, F_KERNEL, F_MEM = -0.3, -1.15, -2.45
        fused_title = T("fused: one kernel, the work stays in registers", size=SIZE_LABEL)
        fused_title.move_to([-6.95, F_TITLE, 0], aligned_edge=LEFT)
        fused_memory = memory_strip(F_MEM)
        fused_box = RoundedRectangle(width=KERNEL_X[2] - KERNEL_X[0] + 1.7, height=1.0, corner_radius=0.1,
                                     stroke_color=MUTED, stroke_width=2).move_to([KERNEL_X[1], F_KERNEL, 0])
        fused_ops = VGroup(*[T(op, size=SIZE_LABEL).move_to([x, F_KERNEL + 0.25, 0]) for x, op in zip(KERNEL_X, OPS)])
        fused_h = tensor(PRIMARY).move_to([SLOT_X[0], F_MEM, 0])
        fused_h_name = T("h", size=SIZE_SMALL, color=PRIMARY).next_to(fused_h, RIGHT, buff=0.12)

        # ---- Counters on the right ----
        count_title = T("trips to memory", size=SIZE_SMALL, color=MUTED).move_to([COUNT_X, 3.05, 0])
        eager_count = counter(0, size=56, color=BAD).move_to([COUNT_X, 1.5, 0])
        fused_count = counter(0, size=56, color=GOOD).move_to([COUNT_X, -1.8, 0])

        self.add(heading, eager_title, eager_memory, eager_kernels, eager_h, eager_h_name,
                 fused_title, fused_memory, fused_box, fused_ops, fused_h, fused_h_name,
                 count_title, eager_count, fused_count)
        self.mark_loop_start()
        self.wait(0.4)

        # Each new count is a fresh number that replaces the one before. The opening zeros are
        # only hidden, so loop_back() can bring them back unchanged.
        showing = {"eager": eager_count, "fused": fused_count}
        anchors = {"eager": [COUNT_X, 1.5, 0], "fused": [COUNT_X, -1.8, 0]}

        def bump(lane, value):
            old = showing[lane]
            if old in (eager_count, fused_count):
                old.set_opacity(0)
            else:
                self.remove(old)
            showing[lane] = counter(value, size=56, color=BAD if lane == "eager" else GOOD).move_to(anchors[lane])
            self.add(showing[lane])

        # ---- Eager: up to a kernel, down to memory, three times over ----
        self.say("Eager: every operation reads memory and writes it back")
        middle_trips = []
        for k in range(3):
            source = [SLOT_X[k], E_MEM, 0]
            inside = [KERNEL_X[k], E_KERNEL - 0.2, 0]
            target = [SLOT_X[k + 1], E_MEM, 0]
            mover = tensor(HOT).move_to(source).set_z_index(3)
            up = trip([SLOT_X[k] + 0.25, E_MEM + 0.31, 0], [KERNEL_X[k] - 0.45, E_KERNEL - 0.5, 0], INK if k == 0 else BAD)
            down = trip([KERNEL_X[k] + 0.45, E_KERNEL - 0.5, 0], [SLOT_X[k + 1] - 0.25, E_MEM + 0.31, 0], INK if k == 2 else BAD)
            middle_trips += [a for a, needed in ((up, k == 0), (down, k == 2)) if not needed]
            self.add(mover)
            bump("eager", 2 * k + 1)
            self.play(mover.animate.move_to(inside), Create(up), run_time=0.5)
            self.play(Indicate(eager_kernels[k][1], color=HOT, scale_factor=1.3), run_time=0.35)
            bump("eager", 2 * k + 2)
            self.play(mover.animate.move_to(target), Create(down), run_time=0.5)
            last = k == 2
            stored = tensor(PRIMARY if last else BAD, 1.0 if last else 0.55).move_to(target)
            name = T("y" if last else "temp", size=SIZE_SMALL, color=PRIMARY if last else BAD).next_to(stored, RIGHT, buff=0.12)
            self.add(stored)
            self.remove(mover)
            self.play(FadeIn(name), run_time=0.2)
        self.say("Six trips, and two temporaries stored in memory", BAD)
        self.play(Indicate(showing["eager"], color=BAD, scale_factor=1.25),
                  *[Indicate(a, color=BAD, scale_factor=1.1) for a in middle_trips], run_time=0.9)
        self.wait(0.4)

        # ---- Fused: one trip in, three operations in registers, one trip out ----
        self.say("Fused: read once, do all three in registers, write once")
        mover = tensor(HOT).move_to([SLOT_X[0], F_MEM, 0]).set_z_index(3)
        stations = [[x, F_KERNEL - 0.2, 0] for x in KERNEL_X]
        up = trip([SLOT_X[0] + 0.25, F_MEM + 0.31, 0], [KERNEL_X[0] - 0.45, F_KERNEL - 0.5, 0], INK)
        down = trip([KERNEL_X[2] + 0.45, F_KERNEL - 0.5, 0], [SLOT_X[3] - 0.25, F_MEM + 0.31, 0], INK)
        self.add(mover)
        bump("fused", 1)
        self.play(mover.animate.move_to(stations[0]), Create(up), run_time=0.5)
        for k in range(3):
            if k:
                self.play(mover.animate.move_to(stations[k]), run_time=0.4)
            self.play(Indicate(fused_ops[k], color=HOT, scale_factor=1.3), run_time=0.35)
        bump("fused", 2)
        self.play(mover.animate.move_to([SLOT_X[3], F_MEM, 0]), Create(down), run_time=0.5)
        result = tensor(PRIMARY).move_to([SLOT_X[3], F_MEM, 0])
        result_name = T("y", size=SIZE_SMALL, color=PRIMARY).next_to(result, RIGHT, buff=0.12)
        self.add(result)
        self.remove(mover)
        self.play(FadeIn(result_name), run_time=0.2)
        self.say("Two trips: the temporaries never touch memory", GOOD)
        self.play(Indicate(showing["fused"], color=GOOD, scale_factor=1.25), run_time=0.8)
        self.loop_back(hold=2.5)
