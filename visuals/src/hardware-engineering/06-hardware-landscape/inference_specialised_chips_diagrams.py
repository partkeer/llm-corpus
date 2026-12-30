"""Diagrams for hardware-engineering/06-hardware-landscape/inference-specialised-chips.md."""

from common.diagram import *


def balance_points():
    """DH101: decoding and six chips on one axis of operations per byte, and the two ways to close the gap."""
    # name, peak operations per second, bytes read per second, the balance point printed in the note
    gpus = [("H100 GPU", 0.99e15, 3.35e12, 295.5), ("Rubin GPU", 35e15, 22e12, 1590.9)]
    sram = [("d-Matrix", 2.4e15, 150e12, 16.0), ("Groq 3 LPU", 1.23e15, 150e12, 8.2),
            ("Cerebras", 125e15, 21e15, 6.0), ("Groq LPU v1", 0.188e15, 80e12, 2.4)]
    one_user = 2                                       # operations for each byte of weights, at 8 bits
    h100 = 0.99e15 / 3.35e12
    users = round(h100 / one_user)
    assert users == 148
    page = Page(height=430)
    foot = 366
    at = page.axis(56, foot, 720, (1, 3000), (1, 10, 100, 1000), "operations per byte read, log scale", log=True)
    start, end = at(one_user), at(h100)
    for x in (start, end):
        page.line([(x, 74), (x, foot)], tint(MUTED, 0.7), 1.2, dashed=True)
    page.bracket(start, end, 58, f"{users}× apart", "above", HOT, BODY)

    # The work: more users in one batch means more arithmetic for the same bytes.
    y = 108
    page.arrow([(start, y), (end - 6, y)], PRIMARY, 3, head=13)
    page.dot(start, y, PRIMARY, 6)
    page.dot(end, y, PRIMARY, 6, hollow=True)
    page.text((start + end) / 2, y - 16, "batching", SMALL, PRIMARY, "center")
    page.text(start - 12, y, "1 user", SMALL, INK, "right")
    page.text(end + 14, y, f"{users} users", SMALL)

    # The chips, one to a row.
    y = 164
    for i, (name, operations, read, printed) in enumerate(gpus + sram):
        balance = operations / read
        assert abs(balance - printed) < 0.05
        color = MUTED if i < 2 else VIOLET
        row = y + 30 * i + (8 if i > 1 else 0)
        page.dot(at(balance), row, color, 6)
        side = -1 if name == "Rubin GPU" else 1
        page.text(at(balance) + 14 * side, row, name, SMALL, INK, "right" if side < 0 else "left")
    page.arrow([(end - 10, y), (at(16) + 6, y)], VIOLET, 3, head=13)
    page.text((at(16) + end) / 2, y - 16, "faster memory", SMALL, VIOLET, "center")
    page.bracket(y + 60, y + 166, 412, "weights in\non-chip SRAM", "right")
    return page


def where_weights_sit():
    """DH102: five designs as side views, with how much of the weights each one holds and how fast it reads them."""
    # name, example, what it holds, how fast that is read
    rows = [("GPU and HBM", "H100", "80 GB", "3.35 TB/s"), ("whole wafer", "Cerebras", "44 GB", "21,000 TB/s"),
            ("linked chips", "Groq 3 LPX", "128 GB\nin 256 chips", "150 TB/s\nper chip"),
            ("two tiers", "d-Matrix", "2 GB\n256 GB", "150 TB/s\n0.4 TB/s"),
            ("fixed wiring", "Taalas", "one 8B model", "not stated")]
    left, first, pitch, tall = 172, 102, 84, 28        # where the side views start, and the height of a chip
    page = Page(height=490)
    page.key(left, 34, [(PRIMARY, "arithmetic"), (HOT, "weights")])
    page.text(626, 34, "holds", SMALL, MUTED, "right")
    page.text(WIDTH - MARGIN, 34, "reads at", SMALL, MUTED, "right")

    def cells(x, y, parts, height=tall):
        """Neighbouring blocks of silicon, each a width and a colour."""
        for w, color in parts:
            page.box(x, y - height / 2, w, height, color=None, fill=color, radius=0)
            x += w

    def board(x, y, w):
        """What the parts of one package stand on."""
        page.box(x, y + tall / 2, w, 7, color=None, fill=tint(MUTED, 0.6), radius=0)

    middle = [first + pitch * i for i in range(5)]
    for i, (y, (name, example, holds, speed)) in enumerate(zip(middle, rows)):
        page.text(MARGIN, y - 10, name, BODY)
        page.text(MARGIN, y + 12, example, SMALL, MUTED)
        page.text(626, y, holds, SMALL, INK, "right")
        page.text(WIDTH - MARGIN, y, speed, SMALL, MUTED if speed == "not stated" else INK, "right")
        page.line([(MARGIN, y - pitch / 2), (WIDTH - MARGIN, y - pitch / 2)], tint(MUTED, 0.4), 1)

    gpu, wafer, chips, tiers, wiring = middle
    board(left, gpu, 220)                              # the weights stand beside the processor
    cells(left + 10, gpu, [(100, PRIMARY)])
    for i in range(4):
        cells(left + 150, gpu + 10 - 10 * i, [(60, HOT)], 8)
    page.arrow([(left + 148, gpu), (left + 112, gpu)], INK, 2)

    cells(left, wafer, [(9, PRIMARY), (6, HOT)] * 22)  # memory beside every core

    page.line([(left + 20, chips), (left + 310, chips)], MUTED, 2)
    for i in range(8):
        cells(left + 42 * i, chips, [(21, PRIMARY), (14, HOT)])

    board(left, tiers, 330)                            # a little memory in the chip, a lot next to it
    cells(left + 10, tiers, [(14, PRIMARY), (6, HOT)] * 5)
    for i in range(3):
        cells(left + 150 + 58 * i, tiers - 4, [(52, HOT)], tall + 8)
    page.arrow([(left + 148, tiers), (left + 112, tiers)], INK, 2)

    cells(left + 10, wiring, [(100, PRIMARY)], 34)     # the weights are part of the circuit
    for i in range(3):
        cells(left + 10, wiring - 10 + 10 * i, [(100, HOT)], 4)
    return page
