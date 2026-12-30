"""Diagrams for hardware-engineering/01-compute-fundamentals/memory-technology.md."""

from common.diagram import *


def hbm_cross_section():
    """DH7: a side view of a stack of high-bandwidth memory beside a processor. Not to scale."""
    page = Page(height=412)
    top, floor = 82, 326              # the stack and the processor stand on the shared base and are equally tall

    # The parts. The stack is twelve memory dies on a base die.
    board = page.box(MARGIN, 366, WIDTH - 2 * MARGIN, 26, radius=2)
    shared = page.box(180, floor + 4, 420, 32, radius=2)
    cooler = page.box(180, top - 26, 420, 22, radius=2)
    processor = page.box(384, top, 206, floor - top, fill=tint(INK, 0.06), radius=2)
    base_die = page.box(190, floor - 24, 150, 24, color=VIOLET, fill=tint(VIOLET, 0.14), radius=2)
    dies = [page.box(190, top + 18 * i, 150, 13, color=PRIMARY, fill=tint(PRIMARY, 0.14), radius=1, width=1.2)
            for i in range(12)]
    page.text(processor.cx, top + 26, "processor", BODY, INK, "center")

    # Eight of the wires. Each runs down through the stack, across the shared base and up into the processor.
    for i in range(8):
        down, across, up = 230 + 10 * i, floor + 30 - 3 * i, 472 - 10 * i
        if i < 7:
            page.line([(down, dies[0].cy), (down, across), (up, across), (up, floor - 14)], PRIMARY)
    page.dot(down, dies[3].cy, HOT)
    page.arrow([(down, dies[3].cy), (down, across), (up, across), (up, 262)], HOT, 2.5, corner=0)
    page.text(up + 14, 256, "1,024 data wires", SMALL, HOT)
    page.text(up + 14, 277, "(2,048 in HBM4)", SMALL, HOT)

    # An ordinary module on the same board, for contrast.
    module = page.box(636, 300, 130, 48, radius=2)
    for i in range(8):
        page.box(module.x + 7 + 15 * i, 308, 11, 22, color=PRIMARY, fill=tint(PRIMARY, 0.14), radius=1, width=1.2)
    page.arrow([module.bottom, (module.cx, board.cy), (540, board.cy), (540, floor - 14)], INK, corner=0)
    page.text(module.cx, 240, "ordinary\nmemory module", BODY, INK, "center")
    page.text(module.cx, 277, "64 data wires", SMALL, INK, "center")

    # The height limit, beside the processor that sets it.
    page.line([(608, top), (618, top)])
    page.line([(608, floor), (618, floor)])
    page.line([(613, top), (613, floor)])
    page.text(626, 122, "a stack may be\nno taller than\nthe processor:\n775 µm in HBM4", SMALL, MUTED)

    # The names of the parts.
    for y, name in ((cooler.cy, "cooler"), (118, "12 memory dies"), (base_die.cy, "base die"),
                    (shared.cy, "shared base"), (board.cy, "circuit board")):
        page.text(166, y, name, SMALL, MUTED, "right")
    gap = (dies[6].y2 + dies[7].y) / 2
    page.text(166, gap, "vertical wires", SMALL, MUTED, "right")
    page.line([(172, gap), (230, gap)])
    page.text(WIDTH - MARGIN, 24, "side view, not to scale", SMALL, MUTED, "right")
    return page


def _transistor(page, x, y, lying=False):
    """The usual symbol for a transistor. Its control wire starts at (x, y) and runs right, or down if it is lying.

    Returns the ends of its other two wires.
    """
    def at(along, across):
        return (x + across, y + along) if lying else (x + along, y + across)

    page.line([at(0, 0), at(12, 0)], PRIMARY)
    page.line([at(12, -9), at(12, 9)], PRIMARY, 2.5)
    page.line([at(17, -11), at(17, 11)], PRIMARY, 2.5)
    for side in (-1, 1):
        page.line([at(17, 8 * side), at(28, 8 * side), at(28, 17 * side)], PRIMARY)
    return at(28, -17), at(28, 17)


def three_cells():
    """DH6: one bit stored in SRAM, DRAM and flash, and how many cells of each kind fit on the same silicon."""
    # Zahoor et al. (2020), Table 1. One unit of area is the square of the smallest feature a factory can make.
    # A patch is 30 by 20 features. The cells are 10 x 10 (SRAM), 3 x 2 (DRAM) and 2 x 2 (flash).
    unit, patch_w, patch_h = 7.5, 30, 20
    page = Page(height=456)
    kinds = [("SRAM", "6 transistors", 10, 10, "under 6 bits", "fastest"),
             ("DRAM", "1 transistor, 1 capacitor", 3, 2, "100 bits", "fast"),
             ("flash", "1 transistor", 2, 2, "over 150 bits", "slow")]
    frames = []
    for column, (name, parts, cell_w, cell_h, count, speed) in zip(page.columns(3, 38.5), kinds):
        x, middle = column.x, column.cx
        page.text(middle, 24, name, BODY, INK, "center")
        page.text(middle, 47, parts, SMALL, PRIMARY, "center")
        frames.append(page.box(x, 66, column.w, 124, color=HOT))
        rows = [[tint(PRIMARY, 0.6)] * (patch_w // cell_w) for _ in range(patch_h // cell_h)]
        rows[0][0] = HOT
        patch = page.grid(x, 238, rows, cell_w * unit, cell_h * unit)
        assert (patch.w, patch.h) == (225, 150) and len(rows) * len(rows[0]) == int(count.split()[-2])
        page.text(middle, 410, count, BODY, INK, "center")
        page.text(middle, 433, speed, SMALL, MUTED, "center")
    page.text(MARGIN, 214, "the same area of silicon", SMALL, MUTED)

    # SRAM: two pairs of transistors hold each other in place, and one more on each side opens the way in.
    sram, dram, flash = frames
    for left in (sram.x + 52, sram.x2 - 52 - 40):
        page.box(left, sram.y + 14, 40, 96, None, tint(PRIMARY, 0.5), radius=3)
        for y in (sram.y + 38, sram.y + 86):
            _transistor(page, left + 6, y)
    page.arrow([(sram.x + 96, sram.y + 44), (sram.x2 - 96, sram.y + 44)], INK)
    page.arrow([(sram.x2 - 96, sram.y + 80), (sram.x + 96, sram.y + 80)], INK)
    for x, inner in ((sram.x + 25, sram.x + 52), (sram.x2 - 25, sram.x2 - 52)):
        ends = _transistor(page, x, sram.cy - 28, lying=True)
        page.line([min(ends, key=lambda end: abs(end[0] - inner)), (inner, sram.cy)], PRIMARY)

    # DRAM: one transistor opens the way to a capacitor, which holds the charge.
    x, y = dram.x + 40, dram.y + 40
    _, (wire, low) = _transistor(page, x, y)
    page.line([(wire, low), (wire, dram.y + 72)], PRIMARY)
    page.line([(wire - 22, dram.y + 72), (wire + 22, dram.y + 72)], PRIMARY, 3)
    page.line([(wire - 22, dram.y + 92), (wire + 22, dram.y + 92)], PRIMARY, 3)
    page.line([(wire, dram.y + 92), (wire, dram.y + 108)], PRIMARY)
    for i in range(4):
        page.dot(wire - 15 + 10 * i, dram.y + 82, INK, 2.5)
    page.text(wire + 38, dram.y + 82, "charge", SMALL)

    # Flash: the charge sits inside the transistor, in a layer that nothing conducts into.
    x = flash.x + 24
    page.box(x + 16, flash.y + 18, 74, 20, None, PRIMARY, tint(PRIMARY, 0.3), radius=1)
    page.box(x + 16, flash.y + 46, 74, 24, None, INK, radius=1)
    page.box(x, flash.y + 78, 106, 24, None, PRIMARY, tint(PRIMARY, 0.3), radius=1)
    for i in range(6):
        page.dot(x + 25 + 11.2 * i, flash.y + 58, INK, 2.5)
    page.text(x + 114, flash.y + 58, "trapped\ncharge", SMALL)
    return page


def where_data_lives():
    """DH8: which data is kept in which memory, from the closest memory to the furthest. Not to scale."""
    page = Page(height=456)
    left, tall, gap = 196, 32, 12
    # Each memory holds rows of (what is kept, its width, its colour), and each row is read at its own rate.
    memories = [
        ("registers, SRAM", "on the chip", [("constantly", [("values being computed", 290, PRIMARY)])]),
        ("HBM", "beside the chip",
         [("every token", [("KV cache, active", 194, HOT), ("model weights", 124, PRIMARY)])]),
        ("host DRAM", "and CXL memory", [("minutes apart", [("KV cache, paused", 194, HOT)])]),
        ("flash", "and disk", [("now and then", [("KV cache, rarely used", 194, HOT), ("idle models", 124, PRIMARY)]),
                               ("rarely, in bulk", [("checkpoints", 194, PRIMARY), ("datasets", 124, PRIMARY)])]),
    ]
    page.text(652, 40, "how often", SMALL, MUTED)
    above = page.box(left, 24, 314, 32, "arithmetic units", INK, size=SMALL)
    top, caches = above.y2 + 28, []
    for step, (name, place, rows) in enumerate(memories):
        rung = page.box(left, top, 314 + 40 * step, gap + (tall + gap) * len(rows))
        page.text(MARGIN, top + 18, name, BODY)
        page.text(MARGIN, top + 40, place, SMALL, MUTED)
        for row, (rate, items) in enumerate(rows):
            x, y = left + gap, top + gap + row * (tall + gap)
            page.text(652, y + tall / 2, rate, SMALL)
            for label, wide, color in items:
                item = page.box(x, y, wide, tall, label, color, tint(color, 0.16), SMALL, INK, radius=3)
                x += wide + gap
                if color == HOT:
                    caches.append(item)
        top = rung.y2 + 28
    for a, b in zip(caches, caches[1:]):
        page.arrow([(caches[0].cx, a.y2), (caches[0].cx, b.y)], HOT, 2)
    return page
