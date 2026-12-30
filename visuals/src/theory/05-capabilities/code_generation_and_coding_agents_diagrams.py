"""Diagrams for theory/05-capabilities/code-generation-and-coding-agents.md."""

from common.diagram import *


def fill_in_the_middle():
    """DT68: a line of code in file order, and the order in which a fill-in-the-middle model reads it."""
    page = Page(height=346)
    height, gap = 44, 4
    before, missing, after = "def mean(xs): return", "sum(xs)", "/ max(len(xs), 1)"
    order = [("<PRE>", VIOLET), (before, MUTED), ("<SUF>", VIOLET), (after, HOT), ("<MID>", VIOLET), (missing, PRIMARY)]
    words = sum(text_width(text, BODY) for text, _ in order)
    padding = (WIDTH - 2 * MARGIN - words - 5 * gap) / 6           # so that the longer row fills the page

    def row(y, parts):
        """A line of code in pieces. Returns their boxes."""
        return page.strip(MARGIN, y, height, [(text, color, text_width(text, BODY) + padding) for text, color in parts],
                          gap, BODY)

    # The line as it stands in the file, cut into three.
    page.text(MARGIN, 24, "in the file", BODY)
    file = row(72, [(before, MUTED), (missing, PRIMARY), (after, HOT)])
    for cell, name, color in zip(file, ("prefix", "middle", "suffix"), (MUTED, PRIMARY, HOT)):
        page.text(cell.cx, cell.y - 14, name, SMALL, color, "center")
    x = file[1].x - gap / 2
    page.line([(x, 64), (x, 128)], INK, 3)
    page.text(x, 140, "cursor", SMALL, INK, "center")

    # The same pieces in the order the model reads them, with a marker token before each.
    page.text(MARGIN, 190, "as the model reads it", BODY)
    read = row(238, order)
    x = read[5].x - gap / 2
    page.line([(x, 226), (x, 290)], INK, 3)
    page.text(x, 212, "cursor", SMALL, INK, "center")
    page.arrow([file[2].bottom, (file[2].cx, 190), (read[3].cx, 190), read[3].top], HOT, 2.5)
    page.bracket(read[0].x, read[4].x2 - 4, 300, "given to the model")
    page.bracket(read[5].x + 4, read[5].x2, 300, "written", color=PRIMARY)
    return page


def agent_harness():
    """DT69: the model writes text in the middle of a loop, and the harness does everything else."""
    page = Page(height=404)
    harness = page.box(24, 24, 752, 360, None, PRIMARY, tint(PRIMARY, 0.06))
    page.text(harness.x + 20, harness.y + 22, "harness", BODY, PRIMARY)
    top, bottom = 72, 312                                       # the loop's parts all fit between these
    middle = (top + bottom) / 2

    def part(x, w, name, items):
        """A part of the harness, with its pieces inside it."""
        box = page.box(x, top, w, bottom - top, None, PRIMARY, BG)
        page.text(box.cx, top + 20, name, BODY, INK, "center")
        step = (bottom - top - 42) / len(items)
        for i, item in enumerate(items):
            page.box(x + 10, top + 40 + i * step, w - 20, step - 8, item, None, tint(PRIMARY, 0.24), SMALL, radius=4)
        return box

    context = part(44, 150, "context", ["the task", "list of tools", "conversation\nso far"])
    tools = part(616, 140, "tools", ["read file", "search", "edit file", "shell", "sub-agent"])
    model = page.box(244, middle - 45, 110, 90, "model", HOT, tint(HOT, 0.2), HEAD)
    check = page.box(462, middle - 32, 112, 64, "permission\ncheck", PRIMARY, BG)
    page.arrow([context.right, model.left], PRIMARY, 2)
    page.arrow([model.right, check.left], HOT, 2.5)
    page.text((model.x2 + check.x) / 2, middle - 24, "tool call\nas text", SMALL, HOT, "center")
    page.arrow([check.right, tools.left], PRIMARY, 2)
    page.arrow([tools.bottom, (tools.cx, 362), (context.cx, 362), context.bottom], PRIMARY, 2)
    page.text((context.cx + tools.cx) / 2, 346, "file contents, errors, test results", SMALL, INK, "center")
    return page
