"""Diagrams for theory/05-capabilities/context-engineering-and-memory.md."""

from common.diagram import *


def four_context_moves():
    """DT65: the context window, and the four ways to control what is in it."""
    page = Page(height=486)
    left, window, right = Box(24, 0, 190, 0), Box(282, 60, 236, 402), Box(586, 0, 190, 0)

    def part(y, h, label, color=PRIMARY, frame=window):
        """One stretch of the text in a window."""
        return page.box(frame.x + 10, y, frame.w - 20, h, label, color, tint(color, 0.14), SMALL, radius=4)

    def move(side, y, verb, meaning):
        """The name of a move, with what it does underneath."""
        page.text(side.x, y, verb, BODY, HOT)
        page.text(side.x, y + 22, meaning)

    # The window and what it holds.
    page.text(window.cx, 38, "context window", BODY, INK, "center")
    page.box(*window, color=PRIMARY, width=2.5)
    part(70, 40, "system prompt", MUTED)
    history = part(120, 150, "old turns and\ntool results")
    summary = part(280, 44, "short summary")
    loaded = part(334, 60, "one document")
    result = part(404, 48, "sub-agent's result")

    # Write and select, on the left: storage outside the window.
    store = page.box(left.x, history.cy - 30, left.w, 60, "notes and files", size=SMALL)
    move(left, store.y - 42, "write", "keep it outside")
    page.arrow([(history.x, store.cy), store.right], HOT, 2.5)
    search = page.box(left.x, loaded.y, left.w, 60, "search and memory", size=SMALL)
    move(left, search.y - 42, "select", "only what is needed")
    page.arrow([search.right, loaded.left], HOT, 2.5)

    # Compress, on the right: a short block takes the place of a long one.
    move(right, history.cy, "compress", "swap long for short")
    page.arrow([history.right, (window.x2 + 36, history.cy), (window.x2 + 36, summary.cy), summary.right], HOT, 2.5)

    # Isolate, on the right: a second window that sends back only its result.
    other = page.box(right.x, loaded.y - 10, right.w, window.y2 - loaded.y + 10, None, PRIMARY, width=2.5)
    move(right, other.y - 42, "isolate", "a window of its own")
    part(loaded.y, loaded.h, "tens of thousands\nof tokens", MUTED, other)
    answer = part(result.y, result.h, "summary of 1,000\nto 2,000 tokens", PRIMARY, other)
    page.arrow([answer.left, result.right], HOT, 2.5)
    return page
