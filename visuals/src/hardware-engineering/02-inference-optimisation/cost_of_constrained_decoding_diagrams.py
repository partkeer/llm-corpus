"""Diagrams for hardware-engineering/02-inference-optimisation/cost-of-constrained-decoding.md."""

from common.diagram import *


def vocabulary_trie():
    """DH35: seven tokens checked one at a time, and the same seven sharing their beginnings in a tree.

    The tokens and the format, which allows only the fields "note" and "number", were made up for this picture.
    """
    words = ['"nap', '"nav', '"name', '"nation', '"native', '"note', '"num']
    fields = ('"note"', '"number"')

    def state(beginning):
        """What happens to the last character: it passes, it is rejected, or nobody looks at it."""
        if any(f.startswith(beginning) for f in fields):
            return "pass"
        return "reject" if any(f.startswith(beginning[:-1]) for f in fields) else "unseen"

    beginnings = {w[:n] for w in words for n in range(1, len(w) + 1)}
    in_list = sum(state(w[:n]) != "unseen" for w in words for n in range(1, len(w) + 1))
    in_tree = sum(state(b) != "unseen" for b in beginnings)
    assert (in_list, in_tree) == (24, 8)

    page = Page(height=356)
    size, pitch, top = 26, 38, 80

    def letter(x, row, beginning):
        kind = state(beginning)
        color = {"pass": PRIMARY, "reject": HOT, "unseen": tint(MUTED, 0.6)}[kind]
        fill = {"pass": tint(PRIMARY, 0.14), "reject": HOT, "unseen": None}[kind]
        ink = {"pass": INK, "reject": ink_on(HOT), "unseen": MUTED}[kind]
        return page.box(x, top + row * pitch, size, size, beginning[-1], color, fill, SMALL, ink, radius=4)

    # Left: every token is read from its first character until it fails.
    page.text(MARGIN, 24, "one at a time", BODY)
    page.text(MARGIN, 48, f"{in_list} characters checked", SMALL, MUTED)
    for row, word in enumerate(words):
        for i in range(len(word)):
            box = letter(MARGIN + i * (size + 3), row, word[:i + 1])
        mark = page.cross if row < 5 else page.tick
        mark(MARGIN + 7 * (size + 3) + 14, box.cy, size=12)

    # Right: a beginning that several tokens share is one box.
    left, step = 316, 55
    page.text(left, 24, "as a tree", BODY)
    page.text(left, 48, f"{in_tree} characters checked", SMALL, MUTED)
    rows = {'"': 2, '"n': 2, '"na': 2, '"nat': 3, '"nati': 3, '"no': 5, '"nu': 6}
    for row, word in enumerate(words):
        rows.update({word[:n]: row for n in range(1, len(word) + 1) if word[:n] not in rows})
    boxes = {b: letter(left + (len(b) - 1) * step, rows[b], b) for b in sorted(beginnings)}
    for b in sorted(beginnings, key=lambda b: (state(b) != "unseen", b)):   # the checked ways go on top
        if len(b) > 1:
            a, z = boxes[b[:-1]].right, boxes[b].left
            turn = (a[0] + z[0]) / 2
            page.line([a, (turn, a[1]), (turn, z[1]), z], tint(MUTED, 0.6) if state(b) == "unseen" else PRIMARY, 2)
    end = left + 6 * step + size + 12
    page.bracket(boxes['"nap'].y, boxes['"native'].y2, end, "rejected\ntogether", "right", HOT)
    for row in (5, 6):
        page.tick(end + 6, top + row * pitch + size / 2, size=12)
        page.text(end + 22, top + row * pitch + size / 2, "allowed", SMALL, GOOD)
    return page


def masks_per_batch():
    """DH36: two steps of a batch of 64, with the masks made in three ways."""
    step, mask, batch, threads = 10, 0.040, 64, 16         # milliseconds, but for the last two
    serial, spread = mask * batch, mask * math.ceil(batch / threads)
    assert (f"{serial:.2f} {serial / step:.0%}", f"{spread:.2f} {spread / step:.0%}") == ("2.56 26%", "0.16 2%")

    page = Page(height=478)
    left, height, pitch = 76, 32, 134
    scale = (WIDTH - MARGIN - left) / 25.5
    ways = [("one after another", serial, serial, f"adds {serial:.2f} ms to each step"),
            (f"on {threads} threads", spread, spread, f"adds {spread:.2f} ms to each step"),
            ("during the model step", serial, 0, "adds almost nothing")]
    for i, (name, busy, wait, cost) in enumerate(ways):
        y = 24 + i * pitch
        page.text(left, y, name, BODY)
        page.text(WIDTH - MARGIN, y, cost, SMALL, HOT if wait else GOOD, "right")
        gpu, cpu = y + 22, y + 22 + height + 6
        for row, label in ((gpu, "GPU"), (cpu, "CPU")):
            page.text(left - 14, row + height / 2, label, SMALL, MUTED, "right")
            page.line([(left, row + height), (WIDTH - MARGIN, row + height)], tint(MUTED, 0.4), 1)
        for n in (0, 1):
            start = n * (step + wait)
            page.lane(left, gpu, height, [(start, start + step, f"model step {n + 1}", PRIMARY)], scale)
            begin = start + step if wait else start        # overlapped masks are made while the model runs
            page.lane(left, cpu, height, [(begin, begin + busy, "masks" if busy > 1 else "", VIOLET)], scale)
            if wait:
                page.lane(left, gpu, height, [(start + step, start + step + wait, "waits" if wait > 1 else "", HOT)],
                          scale)
    page.axis(left, 24 + 2 * pitch + 22 + 2 * height + 24, 25.5 * scale, (0, 25.5), [0, 5, 10, 15, 20, 25],
              "milliseconds")
    return page
