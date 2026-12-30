"""Diagrams for hardware-engineering/03-gpu-kernels/shared-memory-bank-conflicts-and-coalescing.md."""

from common.diagram import *

BANKS = 32


def padded_tile():
    """DH41: the bank of every word in a tile 32 wide and in one 33 wide, and the measured bandwidths."""
    ROWS, COLUMN = 8, 3                                         # rows drawn, and the column that is written
    left, cell, row = 116, 20, 19
    page = Page(height=558)
    page.text(WIDTH - MARGIN, 24, f"first {ROWS} of 32 rows", SMALL, MUTED, "right")
    y = 24
    for width, name, result, cycles in ((32, "32 wide", "one column, one bank", 32),
                                        (33, "33 wide", "one column, 32 banks", 1)):
        bank = [[(r * width + c) % BANKS for c in range(width)] for r in range(ROWS)]
        met = {(r * width + COLUMN) % BANKS for r in range(32)}
        assert len(met) == 32 // cycles                         # what the note's code finds for the whole tile
        page.text(MARGIN, y, name, BODY)
        page.text(left + COLUMN * cell, y, f"{result}: {cycles} cycle{'s' if cycles > 1 else ''}", BODY, HOT)
        y += 18
        # The 33rd column only fills space, so it stays empty.
        grid = page.grid(left, y, [[shade(b, 0, BANKS - 1) if c < 32 else None for c, b in enumerate(line)]
                                   for line in bank], cell, row)
        if width == 33:
            page.text(WIDTH - MARGIN, y - 18, "unused column ↓", SMALL, MUTED, "right")
        for r in range(ROWS):
            page.text(MARGIN, y + row * (r + 0.5), f"row {r}", SMALL, MUTED)
            page.text(*grid.cell(r, COLUMN).middle, str(bank[r][COLUMN]), SMALL,
                      ink_on(shade(bank[r][COLUMN], 0, BANKS - 1)), "center")
        page.box(*span(grid.cell(0, COLUMN), grid.cell(ROWS - 1, COLUMN)), color=HOT, width=2.5, radius=0)
        y = grid.y2 + 34

    page.text(MARGIN, y, "measured bandwidth, GB/s", BODY)
    y += 18
    for name, speed in (("no tile", 12.8), ("32 wide", 140.2), ("33 wide", 199.4)):
        page.text(MARGIN, y + 11, name, SMALL, MUTED)
        end = page.bar(left, y, 22, [(speed, "", PRIMARY)], 600 / 199.4)[0].x2
        page.text(end + 10, y + 11, str(speed), SMALL)
        y += 30
    return page


def cache_dimension_order():
    """DH42: the same keys in memory in the two orders that FlashInfer offers, with one head picked out."""
    TOKENS, HEADS, PICKED = 6, 4, 1
    cell = 28
    page = Page(height=284)
    y = 24
    for name, outer, inner, pieces in (
            ("token first (NHD)", ("token", TOKENS), ("h", HEADS), f"{TOKENS} separate pieces"),
            ("head first (HND)", ("head", HEADS), ("t", TOKENS), "one piece")):
        gap = (WIDTH - 2 * MARGIN - TOKENS * HEADS * cell) / (outer[1] - 1)
        page.text(MARGIN, y, name, BODY)
        page.text(WIDTH - MARGIN, y, f"head {PICKED} is in {pieces}", BODY, HOT, "right")
        for o in range(outer[1]):
            x = MARGIN + o * (inner[1] * cell + gap)
            for i in range(inner[1]):
                mine = PICKED == (i if outer[0] == "token" else o)
                page.box(x + i * cell, y + 20, cell, 40, f"{inner[0]}{i}", BG, HOT if mine else tint(PRIMARY, 0.3),
                         SMALL, radius=0)
            page.bracket(x + 1, x + inner[1] * cell - 1, y + 72, f"{outer[0]} {o}")
        y += 148
    return page
