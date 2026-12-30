"""Diagrams for hardware-engineering/03-gpu-kernels/tensor-core-instructions.md."""

from common.diagram import *


def operand_paths():
    """DH43: where each generation of tensor core reads its inputs, keeps its total, and who starts it."""
    page = Page(height=460)
    generations = [("mma.sync", "from Volta", "registers", 32, "32 threads: one warp"),
                   ("wgmma", "from Hopper", "registers", 128, "128 threads: four warps"),
                   ("tcgen05", "from Blackwell", "tensor memory", 1, "1 thread")]
    for column, (name, since, store, threads, who) in zip(page.columns(3, gap=40), generations):
        x, w = column.x, column.w
        direct = store != "registers" or name == "wgmma"        # the inputs do not pass through the registers
        page.text(x, 24, name, BODY)
        page.text(x + w, 24, since, SMALL, MUTED, "right")
        shared = page.box(x, 48, w, 40, "shared memory", PRIMARY, tint(PRIMARY, 0.14))
        middle = page.box(x, 148, 140, 60, None, PRIMARY, tint(PRIMARY, 0.14))
        page.text(middle.cx, middle.cy, store, BODY, INK, "center")
        core = page.box(x, 288, w, 44, "tensor core", INK, tint(INK, 0.08))

        # The inputs A and B: through the registers, or past them.
        lane = x + 178 if direct else x + 106
        if direct:
            page.arrow([(lane, shared.y2), (lane, core.y)], HOT, 3, head=11)
            page.text(lane + 12, 118, "A, B", SMALL, HOT)
        else:
            page.arrow([(lane, shared.y2), (lane, middle.y)], HOT, 3, head=11)
            page.arrow([(lane, middle.y2), (lane, core.y)], HOT, 3, head=11)
            page.text(lane + 12, 118, "A, B", SMALL, HOT)
            page.text(lane + 12, 248, "A, B", SMALL, HOT)
        # The running total, read and written back.
        page.arrow([(x + 24, middle.y2), (x + 24, core.y)], INK, both=True)
        page.text(x + 34, 248, "total", SMALL, INK)

        # The threads that start it, one square each and one row per warp.
        cell = w / 32
        page.arrow([(core.cx, 372), core.bottom])
        page.text(core.cx + 12, 354, "start", SMALL, MUTED)
        page.grid(x if threads > 1 else core.cx - cell / 2, 376, [[PRIMARY] * min(threads, 32)] * max(threads // 32, 1),
                  cell, cell)
        page.text(core.cx, 436, who, SMALL, INK, "center")
    return page


def instruction_name():
    """DH44: the pieces of one instruction name, and the shape it stands for."""
    pieces = [("mma", "multiply,\nthen add"), (".sync", "threads\nmeet first"), (".aligned", "whole\nwarp"),
              (".m16n8k16", "shape"), (".row.col", "A by row,\nB by column"),
              (".f32.f16.f16.f32", "types of\nD, A, B, C"), ("d, a, b, c", "each thread's\nregisters")]
    SHAPE = ".m16n8k16"
    m, n, k = 16, 8, 16
    page = Page(height=392)
    gap = 5
    widths = [max(text_width(piece), text_width(label)) + 8 for piece, label in pieces]
    spare = (WIDTH - 2 * MARGIN - gap * (len(pieces) - 1) - sum(widths)) / len(pieces)
    cells = page.strip(MARGIN, 24, 38, [(piece, HOT if piece == SHAPE else PRIMARY, w + spare)
                                        for (piece, _), w in zip(pieces, widths)], gap)
    for cell, (piece, label) in zip(cells, pieces):
        page.text(cell.cx, cell.y2 + 14 + text_height(label) / 2, label, SMALL,
                  HOT if piece == SHAPE else MUTED, "center")

    # The three matrices, one square per number.
    size, top = 11, 196
    x = 128
    grids = []
    for name, rows, columns, down, across in (("A", m, k, "m", "k"), ("B", k, n, "k", "n"),
                                              ("C and D", m, n, "m", "n")):
        grid = page.grid(x, top, [[tint(PRIMARY, 0.45)] * columns] * rows, size, size)
        page.text(grid.cx, top - 38, name, BODY, INK, "center")
        page.text(grid.cx, top - 14, f"{across} = {columns}", SMALL, HOT, "center")
        page.text(grid.x - 10, grid.cy, f"{down} = {rows}", SMALL, HOT, "right")
        grids.append(grid)
        x = grid.x2 + 124
    page.text(grids[0].x2 + 24, grids[0].cy, "×", HEAD, INK, "center")
    page.text(grids[1].x2 + 24, grids[1].cy, "→", HEAD, INK, "center")
    return page
