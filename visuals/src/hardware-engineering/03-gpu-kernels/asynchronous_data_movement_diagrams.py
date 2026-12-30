"""Diagrams for hardware-engineering/03-gpu-kernels/asynchronous-data-movement.md."""

from common.diagram import *


def loaders_and_multipliers():
    """DH47: every warp loads and multiplies, or some warps only load while the others only multiply.

    Both timelines start in the middle of a run with two buffers. During step n, tile n is multiplied and
    tile n + 1 is copied. The buffer that tile n frees at the end of its step then receives tile n + 2.
    """
    left, steps, lane = 160, 4, 30
    step = (WIDTH - MARGIN - left) / steps
    start = 24                                   # the width of the moment in which a warp starts a load
    copy_fill = tint(HOT, 0.2)

    page = Page(height=462)

    def row(y, name, blocks, color=INK):
        """One named lane on a faint track. Each block is (from, to, label, colour), in pixels."""
        page.text(MARGIN, y + lane / 2, name, SMALL, color)
        page.box(left, y, steps * step, lane, color=None, fill=tint(INK, 0.06), radius=0)
        return page.lane(left, y, lane, blocks)

    def title(y, name, meaning):
        page.text(MARGIN, y, name, BODY)
        page.text(MARGIN + text_width(name, BODY) + 14, y, meaning, SMALL, MUTED)

    def load_names(y):
        for n in range(steps):
            page.text(left + n * step, y, f"load {n + 1}", SMALL, HOT)

    starts = [(n * step, n * step + start, "", HOT) for n in range(steps)]
    copies = [(n * step + start, (n + 1) * step, f"copying tile {n + 1}", copy_fill) for n in range(steps)]

    # Every warp starts its share of the next load, then multiplies the current tile.
    title(24, "multistage", "every warp loads and multiplies")
    load_names(56)
    shorter = [(n * step + start, (n + 1) * step, f"multiply {n}", PRIMARY) for n in range(steps)]
    both = [block for pair in zip(starts, shorter) for block in pair]
    row(70, "warp 0", both)
    row(106, "warp 1", both)
    row(142, "background", copies, MUTED)

    # Producers only start loads. Consumers only multiply. The buffers' barriers link the two.
    title(222, "warp specialisation", "some warps only load, the others only multiply")
    load_names(254)
    loads = row(268, "producer warps", starts)
    copying = row(304, "background", copies, MUTED)
    products = row(382, "consumer warps", [(n * step, (n + 1) * step, f"multiply {n}", PRIMARY) for n in range(steps)])

    # The two signals of tile 1: its buffer is full, and later its buffer is empty.
    middle = (copying[0].y2 + products[0].y) / 2
    full = [(copying[0].x2 - 14, copying[0].y2), (copying[0].x2 - 14, middle), (products[1].x + 14, middle),
            (products[1].x + 14, products[1].y)]
    page.arrow(full, INK)
    page.text(full[-1][0] + 12, middle, "buffer full", SMALL)
    empty = [(products[1].x2 - 14, products[1].y), (products[1].x2 - 14, middle), (loads[2].cx, middle),
             loads[2].bottom]
    page.arrow(empty, INK)
    page.text(loads[2].cx + 12, middle, "buffer empty", SMALL)

    # Time runs to the right. The widths are chosen for clarity.
    page.text(MARGIN, 436, "time", SMALL, MUTED)
    page.arrow([(left, 436), (WIDTH - MARGIN - text_width("not to scale") - 12, 436)])
    page.text(WIDTH - MARGIN, 436, "not to scale", SMALL, MUTED, "right")
    return page
