"""Diagrams for theory/04-generation/reasoning-models-and-test-time-compute.md."""

from common.diagram import *


def serial_and_parallel():
    """DT56: the same twelve steps of thinking spent in four ways, with time running to the right."""
    page = Page(height=450)
    x0, pitch, lane = 200, 30, 26                          # first dot; between steps; between attempts
    for x, heading in ((x0 - 5, "time →"), (604, "wait"), (696, "pay for")):
        page.text(x, 24, heading, SMALL, MUTED)

    def step(x, y, kept=True):
        page.dot(x, y, PRIMARY if kept else MUTED, 5, hollow=not kept)

    def link(x1, y1, x2, y2, color=PRIMARY):
        page.line([(x1, y1), (x2, y2)], color)

    def answer(x, y, text="42"):
        page.arrow([(x - 30, y), (x - 15, y)], HOT, head=7)
        page.circle(x, y, 15, text, HOT, tint(HOT, 0.14))

    def gate(x, y, color):
        """The place where the attempts meet: a vote or a verifier."""
        page.box(x, y - lane - 11, 10, 2 * lane + 22, None, color, color, radius=3)

    def row(y, name, wait, pay):
        page.text(MARGIN, y, name, SMALL)
        page.text(604, y, wait, SMALL)
        page.text(696, y, pay, SMALL)

    y = 66
    row(y, "one long chain", "12 steps", "12 steps")
    link(x0, y, x0 + 11 * pitch, y)
    for i in range(12):
        step(x0 + i * pitch, y)
    answer(x0 + 11 * pitch + 37, y)

    for y, name, ends, color, wait, pay in (
            (152, "three chains,\nthen a vote", ("42", "17", "42"), MUTED, "4 steps", "12 steps"),
            (272, "three chains,\nthen a verifier", ("17", "42", "36"), VIOLET, "4 steps\n1 check",
             "12 steps\n3 checks")):
        row(y, name, wait, pay)
        for k, end in enumerate(ends):
            level, wins = y + (k - 1) * lane, end == "42"
            link(x0, level, x0 + 3 * pitch, level)
            for i in range(4):
                step(x0 + i * pitch, level)
            page.text(x0 + 3 * pitch + 14, level, end, SMALL, HOT if wins else MUTED)
        gate(x0 + 3 * pitch + 42, y, color)
        answer(x0 + 3 * pitch + 84, y)

    y, kept = 392, (0, 2, 1, 1)                            # which of the three candidates survives each check
    row(y, "a tree, checked\nafter each step", "4 steps\n4 checks", "12 steps\n12 checks")
    for i, best in enumerate(kept):
        x = x0 + i * 2 * pitch
        for k in range(3):
            level = y + (k - 1) * lane
            if i:
                link(x - 22, y + (kept[i - 1] - 1) * lane, x - 5, level, PRIMARY if k == best else MUTED)
            link(x + 6, level, x + 24, level, PRIMARY if k == best else MUTED)
            step(x, level, k == best)
        gate(x + 26, y, VIOLET)
    answer(x0 + 6 * pitch + 68, y)
    return page
