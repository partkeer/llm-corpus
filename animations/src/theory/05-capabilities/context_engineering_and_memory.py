"""Context policies: left alone a context only grows; clearing or compacting turns that into a sawtooth.

ContextPoliciesKeepClearCompact: the note's simulation of an 80-step agent run, as three bars
whose length is the size of the context at each step. Every step adds a 150-token action and a
3,000-token tool result to a 5,000-token system prompt. "Keep everything" grows to 253,850
tokens. "Clear old results" replaces all but the five newest results with 20-token stubs whenever
the context passes 60,000 tokens, and peaks at 59,650. "Compact" replaces the history with a
2,000-token summary plus the last five steps, and peaks at 58,550.

The sizes at every step come from running the note's `run` function with a record kept of what
the context holds. The three peaks and the three input totals are checked against the note's
printed table. The sizes themselves are the note's invented ones, not measurements.

Embedded in theory/05-capabilities/context-engineering-and-memory.md
Render with:  python animations/render.py context-policies-keep-clear-compact
"""

import numpy as np

from common.style import *

SYSTEM, ACTION, RESULT, STEPS = 5_000, 150, 3_000, 80
LIMIT, KEEP, STUB, SUMMARY = 60_000, 5, 20, 2_000
PARTS = ("system", "summary", "stub", "action", "result")


def run(policy):
    """The note's simulation, returning what the context holds at each model call."""
    ctx, history = [("system", SYSTEM)], []
    for step in range(STEPS):
        size = sum(t for _, t in ctx)
        if size > LIMIT and policy == "clear":
            results = [i for i, (label, _) in enumerate(ctx) if label.startswith("result")]
            for i in results[:-KEEP]:
                ctx[i] = (f"stub{i}", STUB)
        if size > LIMIT and policy == "compact":
            ctx = [("system", SYSTEM), (f"summary{step}", SUMMARY)] + ctx[-2 * KEEP:]
        history.append({part: sum(t for label, t in ctx if label.startswith(part)) for part in PARTS})
        ctx += [(f"action{step}", ACTION), (f"result{step}", RESULT)]
    return history


POLICIES = [("keep", "keep everything"), ("clear", "clear old results"), ("compact", "compact to a summary")]
HISTORY = {policy: run(policy) for policy, _ in POLICIES}
SIZES = {policy: [sum(step.values()) for step in HISTORY[policy]] for policy, _ in POLICIES}
assert [max(SIZES[p]) for p, _ in POLICIES] == [253_850, 59_650, 58_550]             # the note's peaks
assert [sum(SIZES[p]) for p, _ in POLICIES] == [10_354_000, 3_204_980, 3_025_100]     # and its input totals
FIRST_TRIM = next(i for i in range(1, STEPS) if SIZES["clear"][i] < SIZES["clear"][i - 1])
assert FIRST_TRIM == 18 == next(i for i in range(1, STEPS) if SIZES["compact"][i] < SIZES["compact"][i - 1])

BAR_X, BAR_H, UNIT = -3.3, 0.62, 8.5 / 253_850                # the longest bar is 8.5 units
SIZE_X = 6.9                                                   # right edge of the column of live sizes
ROW_Y = {"keep": 1.75, "clear": 0.15, "compact": -1.45}
SYSTEM_GREY, STUB_GREY = "#9A9A9A", "#5A5A5A"


def bar(policy, step):
    """The context at one step: system prompt, then summary or stubs, then the live history."""
    held = HISTORY[policy][step]
    pieces, x = VGroup(), BAR_X
    for tokens, colour in ((held["system"], SYSTEM_GREY), (held["summary"], VIOLET), (held["stub"], STUB_GREY),
                           (held["action"] + held["result"], PRIMARY)):
        width = tokens * UNIT
        if width > 0:
            pieces.add(Rectangle(width=width, height=BAR_H, stroke_width=0).set_fill(colour, 1.0).move_to([x + width / 2, ROW_Y[policy], 0]))
            x += width
    size = T(f"{SIZES[policy][step]:,}", size=SIZE_LABEL).move_to([SIZE_X, ROW_Y[policy], 0], aligned_edge=RIGHT)
    assert size.get_left()[0] > BAR_X + 253_850 * UNIT + 0.1
    return VGroup(pieces, size)


class ContextPoliciesKeepClearCompact(LoopScene):
    def construct(self):
        names = VGroup(*[T(name, size=SIZE_SMALL).move_to([BAR_X - 0.25, ROW_Y[policy], 0], aligned_edge=RIGHT) for policy, name in POLICIES])
        assert names.get_left()[0] > -7.0
        axis = Line([BAR_X, ROW_Y["keep"] + 0.6, 0], [BAR_X, ROW_Y["compact"] - 0.6, 0], color=MUTED, stroke_width=2)
        limit_x = BAR_X + LIMIT * UNIT
        limit = DashedLine([limit_x, ROW_Y["keep"] + 0.6, 0], [limit_x, ROW_Y["compact"] - 0.6, 0], color=HOT, stroke_width=2.5, dash_length=0.1)
        limit_tag = T("limit: 60,000 tokens", size=SIZE_SMALL, color=HOT).move_to([limit_x, ROW_Y["compact"] - 0.85, 0])

        def step_text(step):
            return T(f"step {step + 1} of 80", size=SIZE_LABEL, color=MUTED).move_to([-6.8, 3.1, 0], aligned_edge=LEFT)

        key = VGroup()
        for text, colour in (("system prompt", SYSTEM_GREY), ("actions and tool results", PRIMARY), ("summary", VIOLET)):
            key.add(VGroup(Square(0.22, stroke_width=0).set_fill(colour, 1.0), T(text, size=SIZE_SMALL, color=MUTED)).arrange(RIGHT, buff=0.12))
        key.arrange(RIGHT, buff=0.4).move_to([6.85, 3.1, 0], aligned_edge=RIGHT)
        size_head = T("tokens", size=SIZE_SMALL, color=MUTED).move_to([SIZE_X, ROW_Y["keep"] + 0.62, 0], aligned_edge=RIGHT)
        opening = VGroup(step_text(0), *[bar(policy, 0) for policy, _ in POLICIES])
        assert key.get_left()[0] > opening[0].get_right()[0] + 0.3
        self.add(names, axis, limit, limit_tag, key, size_head, opening)
        self.mark_loop_start()

        t = ValueTracker(0)
        live = VGroup(step_text(0), *[bar(policy, 0) for policy, _ in POLICIES])
        live[0].add_updater(lambda m: m.become(step_text(int(round(t.get_value())))))
        for k, (policy, _) in enumerate(POLICIES):
            live[k + 1].add_updater(lambda m, policy=policy: m.become(bar(policy, int(round(t.get_value())))))
        opening.set_opacity(0)
        self.add(live)
        self.wait(0.5)

        # ---- 1. Growth ----
        self.say("Every step adds a 3,000-token tool result")
        self.play(t.animate.set_value(FIRST_TRIM - 1), run_time=2.6, rate_func=linear)
        self.wait(0.4)

        # ---- 2. The first trim ----
        self.say("Past the limit, two policies cut back", HOT)
        self.play(t.animate.set_value(FIRST_TRIM), run_time=0.15, rate_func=linear)
        self.wait(1.4)

        # ---- 3. The rest of the run ----
        self.say("They rise and fall; the first only grows")
        self.play(t.animate.set_value(STEPS - 1), run_time=6.5, rate_func=linear)
        for m in live:
            m.clear_updaters()
        self.wait(0.3)

        # ---- 4. Peaks ----
        self.say("Peak context: 253,850 against under 60,000", HOT)
        peaks = VGroup(*[T(f"peak {max(SIZES[policy]):,}", size=SIZE_SMALL, color=BAD if policy == "keep" else GOOD)
                         .move_to([SIZE_X, ROW_Y[policy] - 0.55, 0], aligned_edge=RIGHT) for policy, _ in POLICIES])
        self.play(FadeIn(peaks), run_time=0.5)
        self.wait(2.2)

        # ---- Run back to step 1 so that the loop closes ----
        live[0].add_updater(lambda m: m.become(step_text(int(round(t.get_value())))))
        for k, (policy, _) in enumerate(POLICIES):
            live[k + 1].add_updater(lambda m, policy=policy: m.become(bar(policy, int(round(t.get_value())))))
        self.play(t.animate.set_value(0), FadeOut(peaks), run_time=0.9)
        for m in live:
            m.clear_updaters()
        self.loop_back(hold=0.2, run_time=0.6)
