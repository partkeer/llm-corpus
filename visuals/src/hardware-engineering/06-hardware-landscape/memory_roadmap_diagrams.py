"""Diagrams for hardware-engineering/06-hardware-landscape/memory-roadmap.md."""

from common.diagram import *


def pins_times_speed():
    """DH98: one rectangle for each HBM generation, as wide as its pins and as tall as its speed per pin."""
    # name, data pins, Gb/s per pin, the speed as printed, GB/s in the note, the bandwidth as printed
    stacks = [("HBM", 1024, 1.0, "1 Gb/s", 128, "128 GB/s"), ("HBM2", 1024, 2.4, "2.4 Gb/s", 307, "307 GB/s"),
              ("HBM2E", 1024, 3.6, "3.6 Gb/s", 461, "461 GB/s"), ("HBM3", 1024, 6.4, "6.4 Gb/s", 819, "819 GB/s"),
              ("HBM3E", 1024, 9.6, "about\n9.6 Gb/s", 1200, "about\n1.2 TB/s"),
              ("HBM4", 2048, 8.0, "8 Gb/s", 2000, "2 TB/s")]
    base, gap, tall = 322, 27, 25                      # tall is the number of pixels per Gb/s
    wide = (WIDTH - 2 * MARGIN - gap * 5) / sum(pins for _, pins, *_ in stacks)
    page = Page(height=392)

    # What the two sides and the area stand for.
    sample = page.box(MARGIN + 124, 32, 128, 62, "bandwidth", dashed=True, size=SMALL, radius=0)
    page.text(sample.x - 10, sample.cy, "speed per pin", SMALL, MUTED, "right")
    page.text(sample.cx, sample.y2 + 16, "data pins", SMALL, MUTED, "center")

    x = MARGIN
    for name, pins, speed, printed, bandwidth, area in stacks:
        assert abs(pins * speed / 8 / bandwidth - 1) < 0.03
        color = HOT if pins == 2048 else PRIMARY
        box = page.box(x, base - speed * tall, pins * wide, speed * tall, area, None, color, SMALL, radius=0)
        page.text(box.cx, box.y - (24 if "\n" in printed else 14), printed, SMALL, INK, "center")
        page.text(box.cx, base + 18, name, BODY, INK, "center")
        page.text(box.cx, base + 42, f"{pins:,} pins", SMALL, color if color == HOT else MUTED, "center")
        x = box.x2 + gap
    page.line([(MARGIN, base), (WIDTH - MARGIN, base)])
    return page


def stack_height_limit():
    """DH99: 12 layers under the old height limit and 16 under the new one, with one die of each enlarged."""
    # The limits are from the note. The split between die, gap and base die is an estimate that keeps to what
    # is reported: with 16 layers the dies are 10% thinner and the gaps half as high.
    stacks = [("12 layers", "up to HBM3E", 12, 720, 40, 10), ("16 layers", "HBM4", 16, 775, 36, 5)]
    assert stacks[1][4] == 0.9 * stacks[0][4] and stacks[1][5] == stacks[0][5] / 2
    ground, scale, zoom, wide = 446, 0.5, 3, 150       # scale and zoom are pixels per micrometre
    page = Page(height=534)
    silicon, filler = tint(PRIMARY, 0.5), tint(MUTED, 0.25)

    def stack(x, name, used, layers, limit, die, gap, chosen):
        """A stack and the cooler on it. Returns the box of the chosen die, counted from the bottom."""
        top = ground - limit * scale
        page.box(x, top - 24, wide, 24, "cooler", MUTED, tint(MUTED, 0.3), SMALL, radius=0)
        page.box(x, top, wide, limit * scale, color=None, fill=filler, radius=0)
        base = limit - layers * (die + gap)
        page.box(x, ground - base * scale, wide, base * scale, color=None, fill=tint(MUTED, 0.42), radius=0)
        dies = [page.box(x, top + i * (die + gap) * scale, wide, die * scale, color=None,
                         fill=HOT if i == chosen else silicon, radius=0) for i in range(layers)]
        for i in range(5):
            page.line([(x + 18 + 12 * i, top + 3), (x + 18 + 12 * i, ground - base * scale / 2)], BG, 2)
        page.arrow([(x + 112, ground - 12), (x + 112, top)], INK, 3, head=13)
        page.text(x + 42, ground + 15, "wires", SMALL, MUTED, "center")
        page.text(x + 112, ground + 15, "heat", SMALL, INK, "center")
        page.text(x + wide / 2, ground + 40, name, BODY, INK, "center")
        page.text(x + wide / 2, ground + 61, used, SMALL, MUTED, "center")
        return dies[chosen]

    def closer(x, small, die, gap, near, far, label):
        """The chosen die and the gap below it, enlarged. near and far are the facing edges of the two views."""
        big = Box(x, 300 - die * zoom, 96, die * zoom)
        page.line([(near(small), small.y), (far(big), big.y)], HOT, 1, dashed=True)
        page.line([(near(small), small.y2), (far(big), big.y2)], HOT, 1, dashed=True)
        page.box(x, big.y2, 96, gap * zoom, color=None, fill=filler, radius=0)
        page.box(x, big.y2 + gap * zoom, 96, 34, color=None, fill=silicon, radius=0)
        page.box(*big, label, None, HOT, SMALL, radius=0)
        return big

    def left(box):
        return box.x

    def right(box):
        return box.x2

    first = stack(94, *stacks[0], 5)
    second = stack(WIDTH - 94 - wide, *stacks[1], 7)
    page.bracket(ground - 720 * scale, ground, 78, "720 µm", "left")
    page.bracket(ground - 775 * scale, ground, WIDTH - 78, "775 µm", "right")
    page.text(first.x2 + 10, ground - 30, "base die", SMALL, MUTED)
    page.text(second.x - 10, ground - 30, "base die", SMALL, MUTED, "right")
    a = closer(294, first, 40, 10, right, left, "one die")
    b = closer(410, second, 36, 5, left, right, "10%\nthinner")
    page.line([(a.x2, a.y), (b.x2, a.y)], INK, 1.5, dashed=True)
    page.text(a.cx, a.y2 + 15, "gap", SMALL, INK, "center")
    page.text(b.cx, b.y2 + 66, "half the gap", SMALL, INK, "center")
    return page


def bump_or_bond():
    """DH100: a close-up of the joints between two dies, made with solder balls and with copper on copper."""
    page = Page(height=412)
    scale, top, die = 5, 92, 104                       # scale is pixels per micrometre, sideways only
    silicon, copper = tint(PRIMARY, 0.3), tint(MUTED, 0.85)
    ends = []
    # name, micrometres from joint to joint, its label, joints drawn, height of the gap
    joints = [("microbumps of solder", 30, "30 µm", 2, 76), ("hybrid bond, copper on copper", 18, "under 18 µm", 4, 0)]
    for panel, (name, pitch, label, count, gap) in zip(page.columns(2, 48), joints):
        page.text(panel.x, 34, name, BODY)
        upper = page.box(panel.x, top, panel.w, die, color=None, fill=silicon, radius=0)
        page.box(panel.x, upper.y2, panel.w, gap, color=None, fill=tint(MUTED, 0.25), radius=0)
        lower = page.box(panel.x, upper.y2 + gap, panel.w, die, color=None, fill=silicon, radius=0)
        if not gap:
            page.line([(panel.x, upper.y2), (panel.x2, upper.y2)], BG, 2)
        middles = [panel.cx + (i - (count - 1) / 2) * pitch * scale for i in range(count)]
        for x in middles:
            page.box(x - 5, upper.y, 10, die, color=None, fill=copper, radius=0)
            page.box(x - 5, lower.y, 10, die, color=None, fill=copper, radius=0)
            if gap:                                    # a pad on each die, and a ball of solder between them
                page.box(x - 30, upper.y2, 60, 10, color=None, fill=copper, radius=0)
                page.box(x - 30, lower.y - 10, 60, 10, color=None, fill=copper, radius=0)
                page.box(x - 38, upper.y2 + 10, 76, gap - 20, "solder", None, HOT, SMALL, radius=24)
            else:                                      # the pads lie flush in the dies and touch
                page.box(x - 20, upper.y2 - 14, 40, 28, color=None, fill=HOT, radius=0)
        if gap:
            page.text(panel.cx, upper.y2 + gap / 2, "filler", SMALL, INK, "center")
        between = count // 2 - 1
        for box in (upper, lower):
            page.text(panel.cx, box.cy, "die", SMALL, INK, "center")
        page.bracket(middles[between], middles[between + 1], top - 10, label, "above")
        warm = middles[-1] + 71 if gap else (middles[-1] + middles[-2]) / 2
        page.arrow([(warm, lower.y2 - 8), (warm, top + 6)], INK, 3, head=13)
        page.text(warm, lower.y2 + 16, "heat", SMALL, INK, "center")
        ends.append((panel, lower.y2))

    (first, low), (second, high) = ends
    page.line([(first.x2, low), (second.x + 184, low)], INK, 1.5, dashed=True)
    page.arrow([(second.x + 64, low), (second.x + 64, high)], INK, both=True)
    page.text(second.x + 78, (low + high) / 2, "height saved", SMALL)
    return page
