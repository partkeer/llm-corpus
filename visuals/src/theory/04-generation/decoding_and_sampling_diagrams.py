"""Diagrams for theory/04-generation/decoding-and-sampling.md."""

from common.diagram import *


def beam_search_tree():
    """DT52: two steps from "The", with every height to scale, so that the better sentence is the taller one."""
    # The probabilities in the note. "Other words" is what they leave over.
    words = [("nice", 0.5, "woman", 0.4, "greedy", PRIMARY), ("dog", 0.4, "has", 0.9, "second beam", HOT)]
    assert [f"{p * q:.2f}" for _, p, _, q, *_ in words] == ["0.20", "0.36"]

    page = Page(height=420)
    unit, gap, w, top = 280, 30, 112, 50                   # pixels for a probability of 1; spaces; box width
    x0, x1, x2 = MARGIN, 244, 490
    for x, heading in ((x1, "first word"), (x2, "second word"), (x2 + w + 16, "both together")):
        page.text(x, 24, heading, SMALL, MUTED)
    page.box(x0, top + gap, 88, unit, "The")

    def share(x, y, end, there, p, chance, label, color):
        """A ribbon, the box it leads to, and the chance of that step. The box is p of the unit tall."""
        page.ribbon(x + 1, y, end, there, p * unit, tint(color, 0.12 if color == MUTED else 0.24))
        page.box(end, there, w, p * unit, None, color, tint(color, 0.14), radius=4)
        middle, ink = there + p * unit / 2, MUTED if color == MUTED else INK
        if p * unit > 20:
            page.text(end + w / 2, middle, label, SMALL if color == MUTED else BODY, ink, "center")
            page.text(end - 12, middle, chance, SMALL, ink, "right")
        else:                                              # too thin for any words of its own
            page.text(end + w + 16, middle, label, SMALL, MUTED)
            page.text(end - 12, there + p * unit + 12, chance, SMALL, ink, "right")

    start, y = top + gap, top                              # where the ribbon leaves "The", and where it arrives
    for first, p, second, q, name, color in words:
        share(x0 + 88, start, x1, y, p, f"{p}", first, color)
        share(x1 + w, y, x2, y, p * q, f"{q}", second, color)
        share(x1 + w, y + p * q * unit, x2, y + p * q * unit + gap / 2, p * (1 - q), f"{1 - q:.1f}", "other words",
              MUTED)
        page.text(x2 + w + 16, y + p * q * unit / 2, f"{name}\n{p} × {q} = {p * q:.2f}", SMALL, color)
        start, y = start + p * unit, y + p * unit + gap
    share(x0 + 88, start, x1, y, 0.1, "0.1", "other words", MUTED)
    return page
