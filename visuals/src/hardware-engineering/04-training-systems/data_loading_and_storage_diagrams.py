"""Diagrams for hardware-engineering/04-training-systems/data-loading-and-storage.md."""

import numpy as np

from common.diagram import *


def padding_against_packing():
    """DH68: eight documents laid into rows of equal length, one per row and end to end."""
    lengths = [9, 32, 14, 21, 26, 6, 30, 22]           # made up, so that 38% of the padded rows is blank
    window, names = 32, "ABCDEFGH"
    blank = 1 - sum(lengths) / (window * len(lengths))
    assert round(100 * blank) == 38 and sum(lengths) % window == 0

    page = Page(height=418)
    padded, packed = page.columns(2)
    top, tall, pitch, cell = 50, 24, 28, padded.w / window

    def document(area, i, row, start, length, before="", after=""):
        """All or part of a document. Neighbours differ in shade, so that the boundary can be seen."""
        page.box(area.x + start * cell, top + row * pitch, length * cell - 2, tall, before + names[i] + after, None,
                 PRIMARY if i % 2 else tint(PRIMARY, 0.4), SMALL, radius=0)

    def padding(x, y, w, h, label):
        """Space that holds no text and is computed all the same."""
        page.box(x, y, w, h, label, HOT, tint(HOT, 0.12), SMALL, HOT, radius=0, width=1)

    page.text(padded.x, 28, "padded", BODY)
    page.text(padded.x + 74, 28, "one document per row", SMALL, MUTED)
    page.text(packed.x, 28, "packed", BODY)
    page.text(packed.x + 74, 28, "end to end, then cut", SMALL, MUTED)

    position = 0
    for i, length in enumerate(lengths):
        document(padded, i, i, 0, length)
        if length < window:
            padding(padded.x + length * cell, top + i * pitch, (window - length) * cell - 2, tall,
                    "blank" if length < 25 else None)
        (row, start), first = divmod(position, window), min(length, window - position % window)
        document(packed, i, row, start, first, after=" →" if first < length else "")
        if first < length:                             # the rest of the document opens the next row
            document(packed, i, row + 1, 0, length - first, before="→ ")
        position += length
    used = position // window
    for row in range(used, len(lengths)):
        page.box(packed.x, top + row * pitch, packed.w - 2, tall, color=tint(MUTED, 0.6), radius=0, width=1,
                 dashed=True)
    page.text(packed.cx, top + (used + 1) * pitch + tall / 2, "rows not needed", SMALL, MUTED, "center", backed=True)

    # The shares of padding that the note quotes.
    page.text(MARGIN, 310, "padding measured on real documents, by row length", BODY)
    left = 146
    scale = (WIDTH - MARGIN - left) / 100              # pixels per per cent
    for y, size, share in ((332, "1,024", 38), (368, "4,096", 78)):
        page.text(MARGIN, y + 14, f"{size} tokens", SMALL, MUTED)
        page.bar(left, y, 28, [(100 - share, f"text {100 - share}%", PRIMARY)], scale)
        padding(left + (100 - share) * scale + 2, y, share * scale - 2, 28, f"blank {share}%")
    return page


def step_to_batch():
    """DH69: from the seed and the step number to the windows that each rank reads."""
    # The numbers are those of the note's code: a million tokens, windows of 256, seed 1234, step 7.
    windows, step, batch, world = (1_000_000 - 1) // 256, 7, 8, 2
    order = np.random.default_rng([1234, 0]).permutation(windows)
    mine = order[step * batch:(step + 1) * batch]
    assert windows == 3906 and not set(mine[0::world]) & set(mine[1::world])

    page = Page(height=446)
    # The windows as they lie in the file. Only the first and the last few are drawn.
    page.text(MARGIN, 28, "3,906 windows, in file order", BODY)
    shown = [*range(12), "…", windows - 2, windows - 1]
    pitch = (WIDTH - 2 * MARGIN + 4) / len(shown)
    page.strip(MARGIN, 48, 32, [(str(n), MUTED if n != "…" else None, pitch - 4) for n in shown], gap=4)
    page.arrow([(WIDTH / 2, 90), (WIDTH / 2, 134)])
    page.text(WIDTH / 2 + 16, 112, "shuffle with seed 1234", SMALL, MUTED)

    # The same windows in the seeded order, cut into steps. Step 7 is opened up.
    page.text(MARGIN, 154, "the same windows, shuffled, 8 per step", BODY)
    y, first, wide = 184, 392, 46                      # y of the cells, x of the first one, distance between two
    for x, name in ((MARGIN, f"… step {step - 2}"), (156, f"step {step - 1}")):
        page.box(x, y - 8, 118, 48, name, MUTED, tint(MUTED, 0.14), SMALL)
    page.box(288, y - 8, WIDTH - MARGIN - 288, 48, color=HOT, fill=tint(HOT, 0.06), width=2.5)
    page.text(336, y + 16, f"step {step}", BODY, HOT, "center")

    # Its windows are dealt out in turn.
    rows = [272, 340]
    for place, window in enumerate(mine):
        rank, x = place % world, first + place * wide
        color = (PRIMARY, VIOLET)[rank]
        for top in (y, rows[rank]):
            page.strip(x, top, 32, [(str(window), color, wide - 4)])
        page.arrow([(x + wide / 2 - 2, y + 43), (x + wide / 2 - 2, rows[rank] - 2)], tint(color, 0.7))
    for rank, top in enumerate(rows):
        page.text(first - 10, top + 16, f"rank {rank}", SMALL, (PRIMARY, VIOLET)[rank], "right")

    # What happens to the run: it stops after step 6 and asks for step 7 again.
    done = page.box(MARGIN, 262, 200, 34, color=MUTED)
    page.text(done.x + 16, done.cy, f"step {step - 1} finished", SMALL)
    page.tick(done.x2 - 22, done.cy)
    crash = page.box(MARGIN, 324, 200, 34, color=BAD)
    page.text(crash.x + 16, crash.cy, f"crash in step {step}", SMALL)
    page.cross(crash.x2 - 22, crash.cy)
    restart = page.box(MARGIN, 386, 200, 34, f"restart at step {step}", HOT, tint(HOT, 0.06), SMALL)
    page.arrow([done.bottom, crash.top])
    page.arrow([crash.bottom, restart.top])
    page.arrow([restart.right, (308, restart.cy), (308, y + 43)], HOT, 2.5)
    page.text(324, restart.cy, "the same slice, so the same windows", SMALL, HOT)
    return page
