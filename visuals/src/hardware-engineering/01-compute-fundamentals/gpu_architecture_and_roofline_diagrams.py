"""Diagrams for hardware-engineering/01-compute-fundamentals/gpu-architecture-and-roofline.md."""

from common.diagram import *


def inside_the_gpu():
    """DH1: the memories of an H100, from the arithmetic units outwards, with one processing unit enlarged."""
    # The figures are those of the note's two tables. Speeds are in TB/s.
    sms, tensor_cores, cuda_cores = 132, 4, 4 * 32
    l2_speed, hbm_speed = 5.5, 3.35
    assert sms * cuda_cores == 16896

    page = Page(height=420)
    top, cell = 56, 13                       # top of the drawing, and the size of one SM in the grid
    rows, columns = 22, 6
    assert rows * columns == sms
    tall, thick = rows * cell, 20            # height of the drawing, and pixels of width per TB/s
    memory = dict(color=PRIMARY, fill=tint(PRIMARY, 0.14))

    # The chip: the grid of SMs, then the L2 cache. The main memory is outside it.
    chip = page.box(338, top - 12, 248, tall + 24)
    grid = page.grid(350, top, [[tint(INK, 0.3)] * columns] * rows, cell, cell)
    l2 = page.box(512, top, 62, tall, **memory)
    hbm = page.box(680, top, 96, tall, **memory)
    page.text(l2.cx, l2.cy - 10, "L2\ncache", BODY, INK, "center")
    page.text(l2.cx, l2.cy + 24, "50 MB", SMALL, INK, "center")
    page.text(hbm.cx, l2.cy - 14, "HBM", BODY, INK, "center")
    page.text(hbm.cx, l2.cy + 10, "80 GB", SMALL, INK, "center")

    # The two paths, as thick as they are fast.
    for start, end, inside, speed, color in ((grid.x2, l2.x, grid.x2, l2_speed, PRIMARY),
                                             (l2.x2, hbm.x, chip.x2, hbm_speed, HOT)):
        page.box(start, l2.cy - speed * thick / 2, end - start, speed * thick, None, None, color, radius=0)
        page.text((inside + end) / 2, l2.cy, f"{speed} TB/s", SMALL, BG, "center")
    page.line([(chip.x2, l2.cy - hbm_speed * thick / 2), (chip.x2, l2.cy + hbm_speed * thick / 2)], BG)

    # One SM, enlarged. The units that do the arithmetic are grey and the memories are blue.
    sm = page.box(MARGIN, top, 278, tall)
    one = grid.cell(rows // 2, 0)
    page.line([(sm.x2, sm.y + 6), (one.x, one.y)])
    page.line([(sm.x2, sm.y2 - 6), (one.x, one.y2)])
    page.box(*one, color=INK, radius=0)
    left, wide = sm.x + 14, sm.w - 28
    quarter = (wide - 3 * 8) / 4
    lefts = [left + i * (quarter + 8) for i in range(tensor_cores)]
    for y, name, size in ((top + 20, "4 tensor cores", ""), (top + 92, "128 CUDA cores", ""),
                          (top + 158, "registers", "256 kB"), (top + 224, "shared memory", "256 kB")):
        page.text(left, y, name)
        page.text(left + wide, y, size, align="right")
    for x in lefts:
        page.box(x, top + 34, quarter, 38, color=MUTED, fill=tint(INK, 0.3), radius=3)
        page.grid(x, top + 106, [[tint(INK, 0.3)] * 8] * 4, quarter / 8, 8)
        page.box(x, top + 172, quarter, 32, radius=3, **memory)
    page.box(left, top + 238, wide, 32, radius=3, **memory)

    # Names above, and the direction of travel below.
    page.text(sm.x, 24, "one SM, enlarged", BODY)
    page.text(chip.x, 24, "H100 chip: 132 SMs", BODY)
    y = top + tall + 38
    page.arrow([(MARGIN, y), (WIDTH - MARGIN, y)])
    page.text(WIDTH / 2, y + 20, "further from the arithmetic: holds more, delivers less", SMALL, INK, "center")
    return page
