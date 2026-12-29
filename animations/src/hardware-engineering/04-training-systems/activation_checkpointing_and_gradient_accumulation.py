"""Activation checkpointing: less memory, paid for with extra forward work.

ActivationCheckpointingSawtooth: a 12-layer network, trained two ways. Plain backpropagation
stores the input of every layer on the way forward and frees them on the way back, so 12
tensors are held at the peak. With a checkpoint every fourth layer, only 3 inputs are kept on
the way forward. On the way back each segment is rebuilt from its checkpoint, used and freed,
so the memory trace is a sawtooth that peaks at 6 tensors (3 checkpoints plus 3 rebuilt), at
the price of 9 extra layer runs. The counting follows the note's snippet, which uses 16 layers
and reports 16, 7 and 12.

Embedded in hardware-engineering/04-training-systems/activation-checkpointing-and-gradient-accumulation.md
Render with:  python animations/render.py activation-checkpointing-sawtooth
"""

from common.style import *

LAYERS, SEGMENT = 12, 4
LEFT_X, LAYER_X0, LAYER_PITCH = -6.95, -6.68, 0.57
PLOT_L, PLOT_W, PLOT_H = 1.95, 4.8, 1.8
TOP_Y, BOTTOM_Y = 3.0, 0.0                          # title heights of the two lanes
MAX_STEPS = 33                                      # the longer of the two runs, so both plots share a time scale


def plain_steps():
    """Each step: (mode, layer the marker sits on, slots filled, slots freed, extra layer runs)."""
    steps = [("forward", i, [(i, "held")], [], 0) for i in range(LAYERS)]
    steps += [("backward", i, [], [i], 0) for i in reversed(range(LAYERS))]
    return steps


def checkpointed_steps():
    steps = [("forward", i, [(i, "kept")] if i % SEGMENT == 0 else [(i, "dropped")], [], 0) for i in range(LAYERS)]
    for start in reversed(range(0, LAYERS, SEGMENT)):
        steps += [("rebuild", i, [(i + 1, "held")], [], 1) for i in range(start, start + SEGMENT - 1)]
        steps += [("backward", i, [], [i], 0) for i in reversed(range(start, start + SEGMENT))]
    return steps


class ActivationCheckpointingSawtooth(LoopScene):
    def construct(self):
        heading = T("a 12-layer network: backpropagation needs each layer's input again on the way back",
                    size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, 3.55, 0], aligned_edge=LEFT)

        def lane(title, title_y):
            layer_y, slot_y = title_y - 0.65, title_y - 1.27
            top, bottom = title_y - 0.4, title_y - 0.4 - PLOT_H
            static = VGroup(T(title, size=SIZE_LABEL).move_to([LEFT_X, title_y, 0], aligned_edge=LEFT))
            boxes = VGroup()
            for i in range(LAYERS):
                x = LAYER_X0 + i * LAYER_PITCH
                box = cell(0.48, 0.48, color=MUTED, stroke_width=1.5, radius=0.05).move_to([x, layer_y, 0])
                boxes.add(VGroup(box, T(str(i + 1), size=SIZE_SMALL, color=MUTED).move_to(box)))
                static.add(Square(0.4, stroke_color=MUTED, stroke_width=1).set_stroke(opacity=0.45).move_to([x, slot_y, 0]))
            static.add(boxes)
            end_x = LAYER_X0 + (LAYERS - 1) * LAYER_PITCH + 0.5
            static.add(T("layers", size=SIZE_SMALL, color=MUTED).move_to([end_x, layer_y, 0], aligned_edge=LEFT))
            static.add(T("held", size=SIZE_SMALL, color=MUTED).move_to([end_x, slot_y, 0], aligned_edge=LEFT))
            static.add(Line([PLOT_L, top, 0], [PLOT_L, bottom, 0], color=MUTED, stroke_width=1.5),
                       Line([PLOT_L, bottom, 0], [PLOT_L + PLOT_W, bottom, 0], color=MUTED, stroke_width=1.5),
                       T("12", size=SIZE_SMALL, color=MUTED).move_to([PLOT_L - 0.12, top, 0], aligned_edge=RIGHT),
                       T("0", size=SIZE_SMALL, color=MUTED).move_to([PLOT_L - 0.12, bottom, 0], aligned_edge=RIGHT),
                       T("tensors held, over time", size=SIZE_SMALL, color=MUTED)
                       .move_to([PLOT_L + 0.15, title_y, 0], aligned_edge=LEFT))
            return static, layer_y, slot_y, bottom

        lane_a = lane("store everything", TOP_Y)
        lane_b = lane("checkpoint every 4th", BOTTOM_Y)
        self.add(heading, lane_a[0], lane_b[0])
        self.mark_loop_start()
        self.wait(0.4)

        def run(lane_parts, title_y, steps, colour, step_time, captions, on_step=None):
            _, layer_y, slot_y, bottom = lane_parts

            def spot(step, held):
                return [PLOT_L + PLOT_W * step / MAX_STEPS, bottom + PLOT_H * held / LAYERS, 0]

            marker = Square(0.58, stroke_color=HOT, stroke_width=3).move_to([LAYER_X0 - LAYER_PITCH, layer_y, 0])
            mode_text, mode_now, slots, held, peak = None, None, {}, 0, 0
            self.add(marker)
            for number, (mode, layer, fill, free, extra) in enumerate(steps):
                if mode in captions:
                    self.say(*captions.pop(mode))
                if mode != mode_now:
                    if mode_text is not None:
                        self.remove(mode_text)
                    mode_text = T(mode, size=SIZE_SMALL, color=HOT).move_to([-2.6, title_y, 0], aligned_edge=LEFT)
                    mode_now = mode
                    self.add(mode_text)
                changes, passing, before = [], [], held
                for index, kind in fill:
                    square = Square(0.4, stroke_width=0, fill_opacity=1,
                                    fill_color={"held": PRIMARY, "kept": GOOD, "dropped": MUTED}[kind])
                    square.move_to([LAYER_X0 + index * LAYER_PITCH, slot_y, 0])
                    if kind == "dropped":                       # shown for a moment, then discarded
                        passing.append(square)
                        changes.append(FadeIn(square, rate_func=there_and_back))
                    else:
                        slots[index] = square
                        changes.append(FadeIn(square))
                        held += 1
                peak = max(peak, held)
                for index in free:
                    changes.append(FadeOut(slots.pop(index)))
                    held -= 1
                trace = Line(spot(number, before), spot(number + 1, held), color=colour, stroke_width=3)
                self.play(marker.animate.move_to([LAYER_X0 + layer * LAYER_PITCH, layer_y, 0]), *changes,
                          Create(trace), run_time=step_time, rate_func=linear)
                self.remove(*passing)
                if on_step:
                    on_step(extra)
            self.remove(marker, mode_text)
            end = spot(len(steps), 0)
            return peak, end, spot

        def peak_mark(spot, peak, colour, steps):
            line = DashedLine(spot(0, peak), spot(MAX_STEPS, peak), color=colour, stroke_width=2, dash_length=0.08)
            text = T(f"peak {peak}", size=SIZE_SMALL, color=colour).move_to(spot(MAX_STEPS, peak) + 0.2 * DOWN, aligned_edge=RIGHT)
            took = T(f"{steps} steps", size=SIZE_SMALL, color=MUTED).move_to(spot(steps, 0) + 0.24 * DOWN)
            if took.get_right()[0] > PLOT_L + PLOT_W:           # keep the label inside the plot's width
                took.move_to(spot(MAX_STEPS, 0) + 0.24 * DOWN, aligned_edge=RIGHT)
            self.play(Create(line), FadeIn(text), FadeIn(took), run_time=0.5)

        # ---- Plain backpropagation ----
        peak, _, spot = run(lane_a, TOP_Y, plain_steps(), BAD, 0.11, {
            "forward": ("Plain backprop: store every layer's input",),
            "backward": ("Then walk back, freeing them as they are used",)})
        peak_mark(spot, peak, BAD, len(plain_steps()))
        self.wait(0.3)

        # ---- Checkpointed ----
        extra_label = T("extra layer runs", size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, BOTTOM_Y - 2.2, 0], aligned_edge=LEFT)
        extra_anchor = extra_label.get_right() + 0.25 * RIGHT
        extra_count = counter(0, size=SIZE_BODY, color=HOT).move_to(extra_anchor, aligned_edge=LEFT)
        total = [0]

        def count_extra(extra):
            if extra:
                total[0] += extra
                extra_count.set_value(total[0]).move_to(extra_anchor, aligned_edge=LEFT)

        self.play(FadeIn(extra_label), FadeIn(extra_count), run_time=0.3)
        peak, _, spot = run(lane_b, BOTTOM_Y, checkpointed_steps(), PRIMARY, 0.14, {
            "forward": ("Checkpointing: keep only every fourth input",),
            "rebuild": ("Going back: rebuild one segment, use it, free it",)}, on_step=count_extra)
        peak_mark(spot, peak, GOOD, len(checkpointed_steps()))
        self.say("Half the memory, for 9 extra layer runs", GOOD)
        self.play(Indicate(extra_count, color=HOT, scale_factor=1.3), run_time=0.8)
        self.loop_back(hold=2.4)
