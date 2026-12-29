"""Many fine-tuned variants in one batch: share the big multiply, split only the small ones.

LoraMultiplexing: three requests in one batch, each from a customer with its own small
adapter (a LoRA: two thin matrices A and B). The output for a request is x W + (x A) B.
The first term uses the base weights W, which are the same for everyone, so the whole batch
goes through them in a single multiply. Only the second term differs, and it is two small
multiplies with that request's own adapter. Adding the two gives each request its answer.

Embedded in hardware-engineering/05-serving-systems/multi-tenant-serving.md
Render with:  python animations/render.py lora-multiplexing
"""

from common.style import *

LANES = [0.5, -0.55, -1.6]
REQ_X, A_X, B_X, PLUS_X, OUT_X = -5.7, -2.6, -0.6, 2.2, 4.9
BASE_X, BASE_Y, BASE_W, BASE_H, FLOW_Y = -1.6, 2.2, 5.4, 1.3, 2.35


class LoraMultiplexing(LoopScene):
    def construct(self):
        heading = T("three customers share one model; each has a small adapter (LoRA) of its own",
                    size=SIZE_SMALL, color=MUTED).move_to([-6.95, 3.55, 0], aligned_edge=LEFT)
        self.add(heading)

        def wire(*points):
            return VMobject(stroke_color=MUTED, stroke_width=2).set_points_as_corners([[x, y, 0] for x, y in points]).set_stroke(opacity=0.6)

        base = cell(BASE_W, BASE_H, color=PRIMARY, fill_opacity=0.12).move_to([BASE_X, BASE_Y, 0])
        self.add(base, T("base weights W: large, shared", size=SIZE_SMALL, color=PRIMARY).move_to([BASE_X, BASE_Y - 0.42, 0]),
                 T("small adapters, one per customer", size=SIZE_SMALL, color=VIOLET).move_to([BASE_X, 1.2, 0]),
                 cell(2.3, 3.05, radius=0.15, stroke_width=1.5).move_to([REQ_X, LANES[1], 0]),
                 T("one batch", size=SIZE_SMALL, color=MUTED).move_to([REQ_X, LANES[2] - 0.75, 0]),
                 wire((REQ_X, LANES[0] + 0.48), (REQ_X, FLOW_Y), (BASE_X - BASE_W / 2, FLOW_Y)),
                 wire((BASE_X + BASE_W / 2, FLOW_Y), (PLUS_X, FLOW_Y), (PLUS_X, LANES[0] + 0.24)),
                 wire((PLUS_X, LANES[0] - 0.24), (PLUS_X, LANES[1] + 0.24)),
                 wire((PLUS_X, LANES[1] - 0.24), (PLUS_X, LANES[2] + 0.24)))
        requests, a_boxes, b_boxes, pluses, outputs = [], [], [], [], []
        for i, y in enumerate(LANES):
            request = cell(1.9, 0.6).move_to([REQ_X, y, 0])
            a_box = cell(1.3, 0.6, color=VIOLET, fill_opacity=0.15).move_to([A_X, y, 0])
            b_box = cell(1.3, 0.6, color=VIOLET, fill_opacity=0.15).move_to([B_X, y, 0])
            plus = Circle(radius=0.24, stroke_color=MUTED, stroke_width=2).move_to([PLUS_X, y, 0])
            output = cell(1.9, 0.6, fill=GOOD).move_to([OUT_X, y, 0])
            self.add(wire((REQ_X + 0.95, y), (A_X - 0.65, y)), wire((A_X + 0.65, y), (B_X - 0.65, y)),
                     wire((B_X + 0.65, y), (PLUS_X - 0.24, y)), wire((PLUS_X + 0.24, y), (OUT_X - 0.95, y)),
                     request, a_box, b_box, plus, output,
                     label_in(request, f"request {i + 1}", size=SIZE_SMALL), label_in(a_box, f"A{i + 1}", size=SIZE_SMALL),
                     label_in(b_box, f"B{i + 1}", size=SIZE_SMALL), T("+", size=SIZE_LABEL, color=MUTED).move_to(plus),
                     label_in(output, f"answer {i + 1}", size=SIZE_SMALL, color=MUTED))
            requests.append(request); a_boxes.append(a_box); b_boxes.append(b_box); pluses.append(plus); outputs.append(output)
        self.mark_loop_start()
        self.wait(0.4)

        def bar(x, y, colour=HOT):
            return Rectangle(width=0.9, height=0.2, stroke_width=0, fill_color=colour, fill_opacity=1).move_to([x, y, 0]).set_z_index(3)

        # ---- The setting ----
        self.say("Three requests, each with its own small adapter")
        self.play(*[Indicate(box, color=VIOLET, scale_factor=1.12) for box in a_boxes + b_boxes], run_time=0.9)
        self.wait(0.3)

        # ---- One shared multiply ----
        self.say("One multiply by the base weights, for the whole batch", PRIMARY)
        stack = [FLOW_Y + (1 - i) * 0.26 for i in range(3)]
        shared = [bar(REQ_X, y) for y in LANES]
        self.play(*[FadeIn(b) for b in shared], run_time=0.3)
        self.play(*[b.animate.move_to([REQ_X, y, 0]) for b, y in zip(shared, stack)], run_time=0.6)
        self.play(*[b.animate.move_to([BASE_X, y, 0]) for b, y in zip(shared, stack)], run_time=0.8)
        self.play(base.animate.set_fill(opacity=0.5).set_stroke(HOT), run_time=0.3)
        self.play(base.animate.set_fill(opacity=0.12).set_stroke(PRIMARY),
                  *[b.animate.set_fill(PRIMARY) for b in shared], run_time=0.3)
        self.play(*[b.animate.move_to([PLUS_X, y, 0]) for b, y in zip(shared, stack)], run_time=0.8)
        self.wait(0.4)

        # ---- Two small multiplies each ----
        self.say("Then two small multiplies each, with its own adapter", VIOLET)
        own = [bar(REQ_X, y) for y in LANES]
        self.play(*[FadeIn(b) for b in own], run_time=0.3)
        for boxes, x in ((a_boxes, A_X), (b_boxes, B_X)):
            self.play(*[b.animate.move_to([x, y, 0]) for b, y in zip(own, LANES)], run_time=0.7)
            self.play(*[box.animate.set_fill(opacity=0.6) for box in boxes], run_time=0.2)
            self.play(*[box.animate.set_fill(opacity=0.15) for box in boxes], run_time=0.2)
        self.play(*[b.animate.move_to([PLUS_X - 1.0, y, 0]).set_fill(VIOLET) for b, y in zip(own, LANES)], run_time=0.6)
        self.wait(0.3)

        # ---- Add ----
        self.say("Add the two parts: every request gets its own answer", GOOD)
        self.play(*[b.animate.move_to([PLUS_X, y, 0]).set_opacity(0) for b, y in zip(shared, LANES)],
                  *[b.animate.move_to([PLUS_X, y, 0]).set_opacity(0) for b, y in zip(own, LANES)],
                  *[plus.animate.set_stroke(GOOD, width=4) for plus in pluses], run_time=0.9)
        self.play(*[output.animate.set_stroke(GOOD).set_fill(opacity=0.35) for output in outputs], run_time=0.5)
        self.wait(0.6)
        self.say("Any mix of adapters can ride in the same batch")
        self.loop_back(hold=2.4)
