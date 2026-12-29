"""Interference: a long prompt on a shared GPU freezes every stream that is mid-answer.

PrefillDecodeInterference: two timelines of the same 600 ms, using the note's example. Three
users receive a token every 25 ms. At 150 ms a 4,000-token prompt arrives. On one shared GPU
its prefill joins the next step, that step takes 200 ms, and all three streams freeze for
that long. With prefill on a second GPU the three streams never pause; the new request's KV
cache is sent across when its prefill is done, and its tokens start a little later.

Embedded in hardware-engineering/05-serving-systems/disaggregated-prefill-and-decode.md
Render with:  python animations/render.py prefill-decode-interference
"""

from common.style import *

BEAT_MS, BEATS = 25, 24                  # one decode step, and the length of the timeline in steps
ARRIVE, PREFILL, TRANSFER = 6, 8, 2      # all in beats: 150 ms, 200 ms, 50 ms
LEFT_X, T0_X, UNIT = -6.95, -5.25, 0.5
ROW_H, ROW_PITCH = 0.3, 0.42


def bx(beat):
    return T0_X + UNIT * beat


def piece(beat, y, kind):
    """One beat in one row: a token, part of a prefill, or part of a freeze."""
    colour, opacity, width = {"token": (PRIMARY, 0.95, UNIT - 0.12), "prefill": (VIOLET, 0.95, UNIT + 0.01),
                              "frozen": (BAD, 0.25, UNIT + 0.01)}[kind]
    return (Rectangle(width=width, height=ROW_H, stroke_width=0, fill_color=colour, fill_opacity=opacity)
            .move_to([bx(beat) + UNIT / 2, y, 0]))


class PrefillDecodeInterference(LoopScene):
    def construct(self):
        heading = T("three users are mid-answer, one token every 25 ms; then a long prompt arrives",
                    size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, 3.55, 0], aligned_edge=LEFT)

        def section(title, title_y, rows):
            ys = [title_y - 0.5 - ROW_PITCH * i for i in range(len(rows))]
            static = VGroup(T(title, size=SIZE_LABEL).move_to([LEFT_X, title_y, 0], aligned_edge=LEFT))
            for name, y in zip(rows, ys):
                static.add(T(name, size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, y, 0], aligned_edge=LEFT))
                static.add(Rectangle(width=UNIT * BEATS, height=ROW_H + 0.06, stroke_color=MUTED, stroke_width=1)
                           .set_stroke(opacity=0.3).move_to([bx(BEATS / 2), y, 0]))
            return static, ys

        static_a, ys_a = section("one GPU for everything", 3.0, ["user 1", "user 2", "user 3", "new user"])
        static_b, ys_b = section("prefill on a second GPU", 0.55, ["prefill", "user 1", "user 2", "user 3", "new user"])

        axis_y = ys_b[-1] - 0.4
        axis = VGroup(Line([bx(0), axis_y, 0], [bx(BEATS), axis_y, 0], color=MUTED, stroke_width=1.5))
        for beat in range(0, BEATS + 1, 4):
            axis.add(Line([bx(beat), axis_y, 0], [bx(beat), axis_y - 0.1, 0], color=MUTED, stroke_width=1.5))
            axis.add(T(str(beat * BEAT_MS), size=SIZE_SMALL, color=MUTED).move_to([bx(beat), axis_y - 0.33, 0]))
        axis.add(T("time (ms)", size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, axis_y - 0.33, 0], aligned_edge=LEFT))
        arrival = VGroup(
            DashedLine([bx(ARRIVE), 2.78, 0], [bx(ARRIVE), axis_y, 0], color=MUTED, stroke_width=1.5, dash_length=0.08),
            T("prompt arrives", size=SIZE_SMALL, color=MUTED).move_to([bx(ARRIVE) + 0.12, 3.0, 0], aligned_edge=LEFT))
        arrival[0].set_z_index(-1)

        self.add(heading, static_a, static_b, axis, arrival)
        self.mark_loop_start()
        self.wait(0.4)

        # ---- What happens in each beat ----
        done = ARRIVE + PREFILL
        shared = [[] for _ in range(BEATS)]
        for beat in range(BEATS):
            for y in ys_a[:3]:
                shared[beat].append(piece(beat, y, "frozen" if ARRIVE <= beat < done else "token"))
            if ARRIVE <= beat < done:
                shared[beat].append(piece(beat, ys_a[3], "prefill"))
            elif beat >= done:
                shared[beat].append(piece(beat, ys_a[3], "token"))
        split = [[] for _ in range(BEATS)]
        for beat in range(BEATS):
            split[beat] += [piece(beat, y, "token") for y in ys_b[1:4]]
            if ARRIVE <= beat < done:
                split[beat].append(piece(beat, ys_b[0], "prefill"))
            elif beat >= done + TRANSFER:
                split[beat].append(piece(beat, ys_b[4], "token"))

        middle = bx(ARRIVE + PREFILL / 2)
        frozen_text = VGroup(*[T("frozen for 200 ms", size=SIZE_SMALL, color=BAD).move_to([middle, y, 0]) for y in ys_a[:3]])
        prompt_a = T("4,000-token prompt", size=SIZE_SMALL, color=BG).move_to([middle, ys_a[3], 0])
        prompt_b = T("4,000-token prompt", size=SIZE_SMALL, color=BG).move_to([middle, ys_b[0], 0])
        hand_start, hand_end = np.array([bx(done), ys_b[0], 0]), np.array([bx(done + TRANSFER), ys_b[4] + 0.2, 0])
        hand_mid = (hand_start + hand_end) / 2
        hand_over = [Line(hand_start, hand_mid, color=HOT, stroke_width=4).set_z_index(5),
                     Arrow(hand_mid, hand_end, buff=0, color=HOT, stroke_width=4, tip_length=0.2,
                           max_tip_length_to_length_ratio=1, max_stroke_width_to_length_ratio=100).set_z_index(5)]
        hand_text = T("KV cache sent across", size=SIZE_SMALL, color=HOT).move_to([bx(done) + 0.2, ys_b[0], 0], aligned_edge=LEFT)

        heads = {}

        def sweep(name, beats, ys, start, stop, step_time, extras=None):
            """Move a playhead from one beat to another; each beat's pieces grow as it passes."""
            if name not in heads:
                top, bottom = ys[0] + ROW_H / 2 + 0.1, ys[-1] - ROW_H / 2 - 0.1
                heads[name] = Line([bx(0), top, 0], [bx(0), bottom, 0], color=HOT, stroke_width=3).set_z_index(4)
                self.add(heads[name])
            for beat in range(start, stop):
                more = (extras or {}).get(beat, [])
                self.play(*[GrowFromEdge(rect, LEFT) for rect in beats[beat]], *more,
                          heads[name].animate.shift(UNIT * RIGHT), run_time=step_time, rate_func=linear)
            if stop == BEATS:
                self.play(FadeOut(heads[name]), run_time=0.25)

        # ---- One GPU: the prefill joins the batch ----
        self.say("One GPU: every step gives each user a token")
        sweep("a", shared, ys_a, 0, ARRIVE, 0.14)
        self.say("A 4,000-token prompt joins: that step takes 200 ms", BAD)
        sweep("a", shared, ys_a, ARRIVE, done, 0.2)
        self.play(FadeIn(frozen_text), FadeIn(prompt_a), run_time=0.3)
        self.say("Every user's text freezes until it is done", BAD)
        sweep("a", shared, ys_a, done, BEATS, 0.1)
        verdict_a = T("3 users frozen for 200 ms", size=SIZE_SMALL, color=BAD).move_to([bx(BEATS), 3.0, 0], aligned_edge=RIGHT)
        self.play(FadeIn(verdict_a), run_time=0.3)
        self.wait(0.4)

        # ---- Two GPUs: the decode GPU never sees the prompt ----
        self.say("Second GPU: the prompt is processed elsewhere")
        sweep("b", split, ys_b, 0, done, 0.13)
        self.play(FadeIn(prompt_b), run_time=0.25)
        self.say("Its KV cache is sent across: decoding never pauses", GOOD)
        sweep("b", split, ys_b, done, BEATS, 0.13,
              extras={done: [Create(hand_over[0])], done + 1: [GrowArrow(hand_over[1]), FadeIn(hand_text)]})
        verdict_b = T("no freeze", size=SIZE_SMALL, color=GOOD).move_to([bx(BEATS), 0.55, 0], aligned_edge=RIGHT)
        self.play(FadeIn(verdict_b), run_time=0.3)
        self.loop_back(hold=2.5)
