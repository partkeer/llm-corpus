"""FSDP's forward pass: all-gather a layer, compute it, free it, and what that does to memory.

FsdpGatherUseFree: four GPUs and a model of four layers. At rest each GPU stores one quarter
(a shard) of every layer. For each layer in turn, every GPU collects the missing shards into
a working copy, computes the layer, then frees the working copy. A memory bar under each GPU
shows a quarter of the model at rest and a peak of the shards plus one full layer, which is
the peak-memory rule quoted in the note.

With only four layers, one layer is a quarter of the model, so the peak here is 50%. In a real
model with many layers the gathered layer is a much smaller addition.

Embedded in hardware-engineering/04-training-systems/data-parallelism-and-fsdp.md
Render with:  python animations/render.py fsdp-gather-use-free
"""

from common.style import *

GPUS = LAYERS = 4
GPU_X = [-4.3, -1.2, 1.9, 5.0]
SEG_W, SEG_H, SEG_PITCH = 0.5, 0.36, 0.56
BAR_W = 3 * SEG_PITCH + SEG_W
LAYER_Y = [2.3, 1.75, 1.2, 0.65]
NAME_Y, WORK_Y, MEM_Y = 2.95, -0.45, -1.55
LABEL_X = GPU_X[0] - BAR_W / 2 - 0.18


def seg_place(gpu, part, y):
    return [GPU_X[gpu] + (part - 1.5) * SEG_PITCH, y, 0]


def segment(colour, opacity):
    return Rectangle(width=SEG_W, height=SEG_H, stroke_width=0, fill_color=colour, fill_opacity=opacity)


class FsdpGatherUseFree(LoopScene):
    def construct(self):
        heading = T("FSDP forward pass: 4 GPUs, a model of 4 layers, each layer split in 4 shards", size=SIZE_SMALL, color=MUTED)
        heading.move_to([-6.95, 3.55, 0], aligned_edge=LEFT)

        names = VGroup(*[T(f"GPU {g}", size=SIZE_LABEL).move_to([GPU_X[g], NAME_Y, 0]) for g in range(GPUS)])
        ghosts = VGroup(*[Rectangle(width=SEG_W, height=SEG_H, stroke_color=MUTED, stroke_width=1.5).set_stroke(opacity=0.75)
                          .move_to(seg_place(g, part, y))
                          for g in range(GPUS) for y in LAYER_Y + [WORK_Y] for part in range(GPUS)])
        # shards[layer][gpu]: the quarter of that layer which this GPU stores for good.
        shards = [[segment(PRIMARY, 1).move_to(seg_place(g, g, LAYER_Y[layer])) for g in range(GPUS)]
                  for layer in range(LAYERS)]
        shard_group = VGroup(*[s for row in shards for s in row])

        layer_labels = VGroup(*[T(f"layer {layer + 1}", size=SIZE_SMALL, color=MUTED)
                                .move_to([LABEL_X, LAYER_Y[layer], 0], aligned_edge=RIGHT) for layer in range(LAYERS)])
        work_label = T("gathered", size=SIZE_SMALL, color=MUTED).move_to([LABEL_X, WORK_Y, 0], aligned_edge=RIGHT)
        mem_label = T("memory", size=SIZE_SMALL, color=MUTED).move_to([LABEL_X, MEM_Y, 0], aligned_edge=RIGHT)

        # Memory bars: the full width is the whole model, so the shards fill a quarter.
        gauges = VGroup(*[Rectangle(width=BAR_W, height=0.3, stroke_color=MUTED, stroke_width=1.5)
                          .move_to([GPU_X[g], MEM_Y, 0]) for g in range(GPUS)])
        at_rest = VGroup(*[Rectangle(width=BAR_W / 4, height=0.3, stroke_width=0, fill_color=PRIMARY, fill_opacity=1)
                           .move_to([GPU_X[g] - BAR_W / 2, MEM_Y, 0], aligned_edge=LEFT) for g in range(GPUS)])
        rest_text = VGroup(*[T("25%", size=SIZE_SMALL, color=PRIMARY).move_to([GPU_X[g] - BAR_W * 3 / 8, MEM_Y - 0.5, 0])
                             for g in range(GPUS)])

        self.add(heading, names, ghosts, shard_group, layer_labels, work_label, mem_label, gauges, at_rest, rest_text)
        self.mark_loop_start()
        self.wait(0.4)
        self.say("At rest: each GPU stores a quarter of every layer")
        self.play(LaggedStart(*[Indicate(s, color=HOT, scale_factor=1.15) for s in shard_group], lag_ratio=0.04),
                  run_time=1.0)
        self.wait(0.3)

        peak_marks = VGroup(*[VGroup(
            Line([GPU_X[g], MEM_Y - 0.25, 0], [GPU_X[g], MEM_Y + 0.25, 0], color=INK, stroke_width=3),
            T("peak 50%", size=SIZE_SMALL).move_to([GPU_X[g] - 0.08, MEM_Y - 0.5, 0], aligned_edge=LEFT),
        ) for g in range(GPUS)])

        def gather_use_free(layer, captions=None, speed=1.0):
            label = layer_labels[layer]
            # All-gather: every shard of this layer is copied into the working copy on every GPU.
            if captions:
                self.say(captions[0])
            copies = [segment(HOT, 1).move_to(seg_place(owner, owner, LAYER_Y[layer])).set_z_index(3)
                      for owner in range(GPUS) for _ in range(GPUS)]
            targets = [seg_place(holder, owner, WORK_Y) for owner in range(GPUS) for holder in range(GPUS)]
            extra = VGroup(*[Rectangle(width=BAR_W / 4, height=0.3, stroke_width=0, fill_color=HOT, fill_opacity=1)
                             .move_to([GPU_X[g] - BAR_W / 4, MEM_Y, 0], aligned_edge=LEFT) for g in range(GPUS)])
            self.add(*copies)
            grow = [GrowFromEdge(e, LEFT) for e in extra]
            if layer == 0:
                grow.append(FadeIn(peak_marks))
            self.play(label.animate.set_color(HOT),
                      LaggedStart(*[c.animate.move_to(t) for c, t in zip(copies, targets)], lag_ratio=0.03),
                      *grow, run_time=1.3 * speed)
            # Compute with the full weights.
            if captions:
                self.say(captions[1])
            self.play(*[Indicate(c, color=INK, scale_factor=1.12) for c in copies], run_time=0.8 * speed)
            # Free the working copy; the layer is finished.
            if captions:
                self.say(captions[2])
            self.play(*[FadeOut(c) for c in copies], FadeOut(extra), label.animate.set_color(GOOD),
                      run_time=0.6 * speed)

        gather_use_free(0, ("All-gather: each GPU collects the missing shards",
                            "Compute layer 1 with the full weights",
                            "Free them: back to one quarter"))
        self.wait(0.3)
        self.say("The same for layers 2, 3 and 4, one at a time")
        for layer in range(1, LAYERS):
            gather_use_free(layer, speed=0.55)
        self.say("Peak memory: the shards plus one full layer", GOOD)
        self.play(*[Indicate(mark, color=HOT, scale_factor=1.15) for mark in peak_marks], run_time=0.8)
        self.loop_back(hold=2.4)
