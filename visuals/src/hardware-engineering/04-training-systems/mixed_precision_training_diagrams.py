"""Diagrams for hardware-engineering/04-training-systems/mixed-precision-training.md."""

from common.diagram import *


def precision_through_a_step():
    """DH57: one training step as a loop between two bands, one for each number format."""
    page = Page(height=402)
    full = Box(MARGIN, 24, WIDTH - 2 * MARGIN, 190)              # the band of 32-bit work
    half = Box(MARGIN, 270, WIDTH - 2 * MARGIN, 112)             # the band of 16-bit work
    for band, name, color in ((full, "32 bits", HOT), (half, "16 bits", PRIMARY)):
        page.box(*band, color=None, fill=tint(color, 0.07))
        page.text(band.x + 16, band.y + 20, name, BODY, color)

    def step(band, x, w, y, h, label):
        color = HOT if band is full else PRIMARY
        return page.box(x, y, w, h, label, color, tint(color, 0.16), text_color=INK)

    row, tall = 102, 76                                          # the 32-bit boxes
    master = step(full, 40, 150, row, tall, "master\nweights")
    reductions = step(full, 230, 170, row, tall, "softmax,\nnormalisation,\nloss")
    update = step(full, 620, 140, row, tall, "optimiser\nupdate")
    forward = step(half, 40, 360, 312, 50, "matrix multiplications")
    backward = step(half, 424, 336, 312, 50, "backward pass")
    up, down = [page.circle(x, master.cy, 24, label, HOT, tint(HOT, 0.16), text_color=INK)
                for x, label in ((456, "× S"), (560, "÷ S"))]

    page.arrow([master.bottom, (master.cx, forward.y)])
    page.arrow([(reductions.cx, forward.y), reductions.bottom])
    page.arrow([reductions.right, up.left])
    page.arrow([up.bottom, (up.cx, backward.y)])
    page.arrow([(down.cx, backward.y), down.bottom])
    page.arrow([down.right, update.left])
    page.arrow([update.top, (update.cx, 66), (master.cx, 66), master.top])

    # What travels along the arrows.
    between = (full.y2 + half.y) / 2
    page.text(master.cx + 12, between, "16-bit copy", SMALL, MUTED)
    page.text(up.cx - 12, between, "scaled loss", SMALL, MUTED, "right")
    page.text(down.cx + 12, between, "scaled gradients", SMALL, MUTED)
    page.text((master.cx + update.cx) / 2, 48, "new weights for the next step", SMALL, MUTED, "center")
    return page
