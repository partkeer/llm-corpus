"""The CUDA hierarchy: grid, thread block, warp, thread, each an enlargement of the last.

CudaHierarchyZoom: four panels from left to right. One kernel launch creates a grid of
thread blocks. One block is enlarged to show its warps, one warp to show its 32 threads, and
one thread to show what it owns: a copy of the kernel code and private registers. Under each
panel are the three facts from the note's table: the name, what it is, and (in blue) the
hardware it maps to.

The example launch has 36 blocks of 256 threads, so 36 × 8 × 32 = 9,216 threads.

Embedded in hardware-engineering/03-gpu-kernels/cuda-execution-model.md
Render with:  python animations/render.py cuda-hierarchy-zoom
"""

from common.style import *

PANEL_X = [-5.3, -1.8, 1.7, 5.2]
PANEL_Y, PANEL = 1.45, 3.0
FACTS = [
    ("grid", "one kernel launch", "the whole GPU"),
    ("thread block", "up to 1,024 threads", "one SM"),
    ("warp", "32 threads", "one scheduler slot"),
    ("thread", "one copy of the code", "its own registers"),
]
GRID_N, PICK_BLOCK = 6, (2, 4)            # blocks per side, and the block that gets enlarged
WARPS, PICK_WARP = 8, 2
PICK_THREAD = 13


def frame(index, colour=MUTED):
    return RoundedRectangle(width=PANEL, height=PANEL, corner_radius=0.1, stroke_color=colour,
                            stroke_width=2).move_to([PANEL_X[index], PANEL_Y, 0])


def facts(index):
    name, what, hardware = FACTS[index]
    return VGroup(
        T(name, size=SIZE_LABEL).move_to([PANEL_X[index], PANEL_Y - 1.93, 0]),
        T(what, size=SIZE_SMALL, color=MUTED).move_to([PANEL_X[index], PANEL_Y - 2.37, 0]),
        T(hardware, size=SIZE_SMALL, color=PRIMARY).move_to([PANEL_X[index], PANEL_Y - 2.77, 0]),
    )


def zoom_lines(small, big):
    """Two thin lines from the right-hand corners of a small element to the left-hand corners of its enlargement."""
    return VGroup(*[Line(small.get_corner(corner_a), big.get_corner(corner_b), color=PRIMARY, stroke_width=1.5)
                    .set_opacity(0.55).set_z_index(-1)
                    for corner_a, corner_b in ((UR, UL), (DR, DL))])


class CudaHierarchyZoom(LoopScene):
    def construct(self):
        heading = T("one launch of a GPU function (a kernel): 36 blocks of 256 threads", size=SIZE_SMALL, color=MUTED)
        heading.move_to([-6.95, 3.55, 0], aligned_edge=LEFT)

        # ---- Panel 1: the grid of thread blocks ----
        pitch = 0.46
        blocks = VGroup(*[Square(0.35, stroke_color=MUTED, stroke_width=1.5).set_fill(PRIMARY, 0)
                          .move_to([PANEL_X[0] + (c - (GRID_N - 1) / 2) * pitch,
                                    PANEL_Y - (r - (GRID_N - 1) / 2) * pitch, 0])
                          for r in range(GRID_N) for c in range(GRID_N)])
        grid_frame, grid_facts = frame(0), facts(0)
        picked_block = blocks[PICK_BLOCK[0] * GRID_N + PICK_BLOCK[1]]

        self.add(heading, grid_frame, blocks, grid_facts)
        self.mark_loop_start()
        self.wait(0.4)
        self.say("One kernel launch creates a grid of thread blocks")
        self.play(LaggedStart(*[Indicate(b, color=HOT, scale_factor=1.2) for b in blocks], lag_ratio=0.02),
                  run_time=1.0)

        def enlarge(small, index, contents, caption):
            """Pick one element, draw its enlargement as the next panel, then fill the panel in."""
            self.say(caption)
            self.play(small.animate.set_fill(PRIMARY, 1).set_stroke(PRIMARY), run_time=0.3)
            big = frame(index, PRIMARY)
            self.play(ReplacementTransform(small.copy().set_fill(opacity=0), big), run_time=0.7)
            lines = zoom_lines(small, big)
            self.play(FadeIn(lines), FadeIn(contents), FadeIn(facts(index)), run_time=0.5)

        # ---- Panel 2: one thread block, made of warps ----
        warps = VGroup(*[Rectangle(width=2.45, height=0.22, stroke_color=MUTED, stroke_width=1.5).set_fill(PRIMARY, 0)
                         .move_to([PANEL_X[1], PANEL_Y - (w - (WARPS - 1) / 2) * 0.32, 0]) for w in range(WARPS)])
        enlarge(picked_block, 1, warps, "Each block runs on one streaming multiprocessor (SM)")
        self.wait(0.7)

        # ---- Panel 3: one warp, made of 32 threads ----
        threads = VGroup(*[Square(0.25, stroke_color=MUTED, stroke_width=1.5).set_fill(HOT, 0)
                           .move_to([PANEL_X[2] + (t % 8 - 3.5) * 0.32, PANEL_Y - (t // 8 - 1.5) * 0.32, 0])
                           for t in range(32)])
        enlarge(warps[PICK_WARP], 2, threads, "Its threads run in groups of 32, called warps")
        self.wait(0.3)
        self.say("A warp's 32 threads all run the same instruction")
        for _ in range(2):
            self.play(*[t.animate.set_fill(HOT, 0.9) for t in threads], run_time=0.25)
            self.play(*[t.animate.set_fill(HOT, 0) for t in threads], run_time=0.3)

        # ---- Panel 4: one thread, with its copy of the code and its own registers ----
        left = PANEL_X[3] - 1.15
        code_label = T("kernel code", size=SIZE_SMALL, color=MUTED).move_to([left, PANEL_Y + 1.12, 0], aligned_edge=LEFT)
        code = VGroup(*[Rectangle(width=w, height=0.12, stroke_width=0, fill_color=MUTED, fill_opacity=0.8)
                        .move_to([left, PANEL_Y + 0.7 - i * 0.26, 0], aligned_edge=LEFT)
                        for i, w in enumerate([1.7, 2.2, 1.4, 1.9])])
        reg_label = T("registers", size=SIZE_SMALL, color=MUTED).move_to([left, PANEL_Y - 0.5, 0], aligned_edge=LEFT)
        registers = VGroup(*[Square(0.42, stroke_color=MUTED, stroke_width=1.5).set_fill(HOT, 0)
                             .move_to([left + 0.21 + i * 0.54, PANEL_Y - 1.0, 0]) for i in range(4)])
        thread_parts = VGroup(code_label, code, reg_label, registers)
        picked_thread = threads[PICK_THREAD]
        picked_thread.set_fill(PRIMARY, 0)
        enlarge(picked_thread, 3, thread_parts, "Each thread runs the code with its own registers")
        for i, line in enumerate(code):
            self.play(line.animate.set_fill(HOT, 1), registers[i].animate.set_fill(HOT, 0.9), run_time=0.22)
            self.play(line.animate.set_fill(MUTED, 0.8), registers[i].animate.set_fill(PRIMARY, 0.6), run_time=0.22)

        # ---- The whole launch, counted ----
        total = T("36 blocks × 8 warps × 32 threads = 9,216 threads", size=SIZE_LABEL, color=GOOD)
        total.move_to([0, -2.2, 0])
        self.say("Blue: the hardware each level maps to", PRIMARY)
        self.play(FadeIn(total), run_time=0.5)
        self.loop_back(hold=2.6)
