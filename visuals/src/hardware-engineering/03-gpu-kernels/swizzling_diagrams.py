"""Diagrams for hardware-engineering/03-gpu-kernels/swizzling.md."""

from common.diagram import *


def swizzle_address_bits():
    """DH45: one byte address before and after the note's swizzle, bit by bit."""
    BBITS, MBASE, SSHIFT = 3, 4, 3
    row, sector = 5, 6                                          # the last case in the note's code
    before = row * 128 + sector * 16
    mask = ((1 << BBITS) - 1) << (MBASE + SSHIFT)
    after = before ^ ((before & mask) >> SSHIFT)
    moved = after // 16 % 8
    assert (before, after, moved) == (736, 688, sector ^ row)

    page = Page(height=352)
    left, cell, gap, high = 148, 60, 14, 38

    def x_of(bit):
        """The left edge of a bit's cell. Bit 9 is on the left, and a gap separates the three groups."""
        return left + (9 - bit) * cell + gap * ((bit < 7) + (bit < 4))

    def bits(y, value, which, colors):
        for bit in which:
            color = colors[(bit < 7) + (bit < 4)]
            page.box(x_of(bit) + 1, y, cell - 2, high, str(value >> bit & 1), color, tint(color, 0.14), radius=4)

    def middle(high_bit, low_bit):
        return (x_of(high_bit) + x_of(low_bit) + cell) / 2

    def banks(place):
        """The four banks that a 16-byte sector covers, in 4-byte words."""
        return f"banks {4 * place}–{4 * place + 3}"

    # What each group of bits stands for, with the two parameters that set the group sizes.
    page.bracket(x_of(9), x_of(7) + cell, 50, "BBits = 3", "above", INK)
    page.bracket(x_of(3), x_of(0) + cell, 50, "MBase = 4: left alone", "above", INK)
    page.text(MARGIN, 72, "bit", SMALL, MUTED)
    for bit in range(10):
        page.text(x_of(bit) + cell / 2, 72, str(bit), SMALL, MUTED, "center")

    top, copy, bottom = 88, 192, 270
    page.text(MARGIN, top + high / 2, f"byte {before}", BODY)
    bits(top, before, range(10), (PRIMARY, MUTED, MUTED))
    page.text(middle(9, 7), top + high + 16, f"row {row}", SMALL, PRIMARY, "center")
    page.text(middle(6, 4), top + high + 16, f"sector {sector}: {banks(sector)}", SMALL, INK, "center")
    page.text(middle(3, 0), top + high + 16, "place in the sector", SMALL, MUTED, "center")

    # The row bits, copied three places to the right.
    bits(copy, before >> SSHIFT, (6, 5, 4), (PRIMARY, PRIMARY, PRIMARY))
    turn = middle(9, 7)
    page.arrow([(turn, top + high + 30), (turn, copy + high / 2), (x_of(6) - 4, copy + high / 2)], PRIMARY, 2)
    page.text(turn - 12, copy + high / 2, "SShift = 3", SMALL, INK, "right")
    page.text(x_of(3) + 8, copy + high / 2, "XOR into the sector", SMALL, INK)

    page.text(MARGIN, bottom + high / 2, f"byte {after}", BODY)
    bits(bottom, after, range(10), (PRIMARY, HOT, MUTED))
    page.text(middle(9, 7), bottom + high + 16, f"row {row}", SMALL, PRIMARY, "center")
    page.text(middle(6, 4), bottom + high + 16, f"sector {moved}: {banks(moved)}", SMALL, HOT, "center")
    return page


def pointer_swizzling():
    """DH46: three linked objects in memory, in a file, and in memory again at new addresses."""
    SIZE = 100                                                  # bytes per object; all numbers are made up
    old = {"A": 5000, "C": 5200, "B": 5400}
    links = {"A": "B", "B": "C"}
    offset = {name: i * SIZE for i, name in enumerate("ABC")}
    BASE = 9000
    new = {name: BASE + at for name, at in offset.items()}

    page = Page(height=332)
    high, wide, top = 44, 136, 84                               # pixels per object, and where the first one starts
    columns = []
    for x, title, places, start in ((68, "in memory", old, 5000), (340, "in the file", offset, 0),
                                    (604, "in memory again", new, BASE)):
        page.text(x, 24, title, BODY)
        page.text(x, 46, "offsets" if places is offset else "addresses", SMALL, MUTED)
        boxes = {}
        for name, at in places.items():
            box = boxes[name] = page.box(x, top + (at - start) / SIZE * high, wide, high - 4, None, PRIMARY,
                                         tint(PRIMARY, 0.14))
            page.text(x - 8, box.cy, str(at), SMALL, MUTED, "right")
            page.text(x + 12, box.cy, name, BODY)
            page.text(x + wide - 12, box.cy, f"next {places[links[name]]}" if name in links else "last", SMALL,
                      HOT if name in links else INK, "right")
        columns.append(boxes)

    # The links that work: an address leads straight to the next object.
    for boxes in (columns[0], columns[2]):
        for (start, end), out in zip(links.items(), (28, 14)):
            a, b = boxes[start], boxes[end]
            # Two links touch B. They are kept apart so that they do not cross.
            down = 1 if b.y > a.y else -1
            leave = a.cy + (8 * down if start == "B" else 0)
            meet = b.cy + (8 if boxes is columns[0] else -8) * (end == "B")
            page.arrow([(a.x2, leave), (a.x2 + out, leave), (a.x2 + out, meet), (b.x2, meet)], PRIMARY)

    # Saving and loading.
    y = columns[1]["B"].cy
    for start, end, label in ((240, 302, "save"), (columns[1]["B"].x2 + 12, 558, "load")):
        page.arrow([(start, y), (end, y)], INK, 2)
        page.text((start + end) / 2 - 4, y - 18, label, SMALL, INK, "center")
    return page
