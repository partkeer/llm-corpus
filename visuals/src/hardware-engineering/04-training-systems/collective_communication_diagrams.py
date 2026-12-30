"""Diagrams for hardware-engineering/04-training-systems/collective-communication.md."""

from common.diagram import *


def six_collectives():
    """DH66: what three ranks hold before and after each of the six collectives."""
    before = [[1, 2, 3], [10, 20, 30], [100, 200, 300]]
    owner = {n: color for row, color in zip(before, (PRIMARY, VIOLET, MUTED)) for n in row}      # who had it first
    total = [sum(column) for column in zip(*before)]
    assert total == [111, 222, 333]                    # as in the note
    empty = [None] * 3
    after = [
        ("broadcast", "rank 0's, copied", [before[0]] * 3),
        ("reduce", "the sum, at rank 0", [total, empty, empty]),
        ("all-reduce", "the sum, everywhere", [total] * 3),
        ("reduce-scatter", "the sum, split", [[total[c] if c == r else None for c in range(3)] for r in range(3)]),
        ("all-to-all", "one for each rank", [list(column) for column in zip(*before)]),
        ("all-gather", "everything, everywhere", [sum(before, [])] * 3),
    ]

    page = Page(height=500)
    left, cell_w, cell_h, pitch = 88, 40, 28, 184      # x of the first buffer, size of a cell, step between panels

    def buffers(x, y, name, what, rows, labels):
        """What every rank holds, one rank per row."""
        page.text(x, y, name, BODY)
        page.text(x, y + 22, what, SMALL, MUTED)
        grid = page.grid(x, y + 40, [[owner.get(n, HOT) if n else None for n in row] for row in rows], cell_w, cell_h)
        for r, row in enumerate(rows):
            if labels:
                page.text(MARGIN, grid.cell(r, 0).cy, f"rank {r}", SMALL, MUTED)
            for c, n in enumerate(row):
                if n:
                    page.text(*grid.cell(r, c).middle, str(n), SMALL, BG, "center")
        return grid

    start = buffers(left, 28, "before", "the same every time", before, True)
    for r, (color, meaning) in enumerate(((None, "one row: what one rank holds"), (HOT, "numbers added together"),
                                          (tint(INK, 0.06), "nothing received"))):
        y = start.cell(r, 0).cy
        if color:
            page.box(left + pitch, y - 9, 26, 18, None, tint(MUTED, 0.6), color, radius=0, width=1)
        page.text(left + pitch + (38 if color else 0), y, meaning, SMALL, MUTED)
    for y in (192, 356):
        page.text(MARGIN, y, "after", SMALL, MUTED)
    for i, panel in enumerate(after):
        buffers(left + i % 4 * pitch, 192 + i // 4 * 164, *panel, labels=i % 4 == 0)
    return page


def all_reduce_shapes():
    """DH67: eight GPUs joined in four ways, and the longest chain of messages in each."""
    page = Page(height=552)
    n, radius = 8, 13                                  # GPUs, and the size of the circle that stands for one

    def gpu(x, y, name, amount=0.14):
        return page.circle(x, y, radius, str(name), PRIMARY, tint(PRIMARY, amount))

    def message(a, b, chain=False, both=False):
        """An arrow from one GPU to another. Yellow ones belong to the longest chain."""
        page.arrow(join(a, b, 2), HOT if chain else MUTED, 2.5 if chain else 1.5, both=both)

    def panel(x, y, name, bandwidth, delay, foot):
        page.text(x, y, name, BODY)
        page.text(x, foot, f"bandwidth: {bandwidth}", SMALL, MUTED)
        page.text(x, foot + 22, f"delay: {delay}", SMALL)

    def around(cx, cy, r):
        """The eight GPUs in a circle, with GPU 0 at the top."""
        return [gpu(cx + r * math.sin(math.tau * i / n), cy - r * math.cos(math.tau * i / n), i) for i in range(n)]

    first, second, third = page.columns(3)
    cy, ring = 138, 76

    # The number of steps is twice the longest chain: the sum is collected, then handed out again.
    panel(first.x, 28, "parameter server", "limited by server", f"{2 * 1} steps, constant", 248)
    server = page.circle(first.cx, cy, 31, "server", VIOLET, tint(VIOLET, 0.14))
    for i, g in enumerate(around(first.cx, cy, ring)):
        message(g, server, chain=i == 1)

    panel(second.x, 28, "ring", "optimal", f"{2 * (n - 1)} steps, grows as N", 248)
    gpus = around(second.cx, cy, ring)
    for i, g in enumerate(gpus):
        message(g, gpus[(i + 1) % n], chain=i < n - 1)

    panel(third.x, 28, "hierarchical rings", "good", f"{2 * (n // 2 - 1) + 2 * (2 - 1)} steps, in between", 248)
    rows = []
    for y, bow in ((100, 1), (176, -1)):              # one server, and the other one upside down
        page.box(third.x, y - (38 if bow > 0 else 20), third.w, 58, fill=tint(INK, 0.04), color=tint(MUTED, 0.6))
        row = [gpu(third.cx + (i - 1.5) * 54, y, i + (0 if bow > 0 else 4)) for i in range(4)]
        for a, b in zip(row, row[1:]):
            message(a, b, chain=bow > 0)
        page.arrow([(row[3].cx, y - bow * 15), (row[3].cx, y - bow * 27), (row[0].cx, y - bow * 27),
                    (row[0].cx, y - bow * 15)])
        rows.append(row)
    for i, (a, b) in enumerate(zip(*rows)):
        message(a, b, chain=i == 3, both=i < 3)

    # Two trees over the same GPUs. The second is the first one flipped, so each GPU passes data on in only one.
    parent = {1: 2, 3: 2, 5: 6, 7: 6, 2: 4, 6: 4, 4: 0}
    level = {0: 0, 4: 1, 2: 2, 6: 2, 1: 3, 3: 3, 5: 3, 7: 3}
    assert max(level.values()) == math.log2(n)
    panel(first.x, 320, "double binary tree", "full, as each tree carries half the data",
          f"{2 * 3} steps, grows as log N", 508)
    for area, flip in zip(page.columns(2), (False, True)):
        places = {i: (n - 1 - i if flip else i) for i in range(n)}
        nodes = {i: gpu(area.cx + (places[i] - 3.5) * 44, 354 + 40 * level[i], places[i],
                        0.14 if i % 2 else 0.4) for i in range(n)}
        for child, up in parent.items():
            message(nodes[child], nodes[up], chain=child in (7, 6, 4))
    return page
