"""Diagrams for hardware-engineering/05-serving-systems/disaggregated-prefill-and-decode.md."""

from common.diagram import *


def split_pools():
    """DH75: a pool of prefill workers and a pool of decode workers, and the cost of the move between them."""
    # The note's example: a 4,000-token prompt on a model with 80 layers of width 8,192, at 16 bits.
    size = 2 * 80 * 8192 * 2 * 4000
    slow, fast = (size * 8 / (gbit * 1e9) * 1000 for gbit in (25, 400))       # milliseconds
    assert (f"{size / 1e9:.1f}", round(slow), round(fast)) == ("10.5", 3355, 210)

    page = Page(height=392)
    wide, tall, top = 216, 196, 140
    router = page.box(WIDTH / 2 - 80, 60, 160, 40, "router")
    page.text(router.cx, 26, "request", BODY, INK, "center")
    page.arrow([(router.cx, 38), router.top])

    def pool(x, number, name, does, color):
        """Three workers in a frame. The router has chosen the middle one, which is returned."""
        frame = page.box(x, top, wide, tall, None, color)
        page.text(frame.x + 16, frame.y + 24, f"{number}  {name}", BODY)
        page.text(frame.x + 16, frame.y + 47, does, SMALL, MUTED)
        for i in (0, 2):
            page.box(frame.x + 16, frame.y + 68 + 40 * i, wide - 32, 32, "GPU", tint(color, 0.6), size=SMALL,
                     text_color=MUTED)
        chosen = page.box(frame.x + 16, frame.y + 108, wide - 32, 32, "chosen GPU", None, color, SMALL)
        return frame, chosen

    left, prefill = pool(MARGIN, 1, "prefill workers", "read the prompt", VIOLET)
    right, decode = pool(WIDTH - MARGIN - wide, 3, "decode workers", "write the answer", PRIMARY)
    page.arrow([router.left, (left.cx, router.cy), left.top])
    page.arrow([router.right, (right.cx, router.cy), right.top])
    page.arrow([right.bottom, (right.cx, 362)])
    page.text(right.cx, 374, "tokens", BODY, INK, "center")

    # The move. The two bars are times on one scale.
    page.arrow([prefill.right, decode.left], HOT, 5, head=15)
    x = left.x2 + 28
    page.text(x, left.y + 24, "2  move the KV cache", BODY)
    page.text(x, left.y + 47, "4,000-token prompt", SMALL, MUTED)
    page.text(x, prefill.cy - 26, f"{size / 1e9:.1f} GB", BODY, HOT)
    scale = (right.x - 28 - x) / slow
    for y, link, time in ((prefill.cy + 30, "25 Gb Ethernet", slow), (prefill.cy + 80, "400 Gb RDMA", fast)):
        page.text(x, y, link, SMALL, INK)
        page.text(right.x - 28, y, f"{time:,.0f} ms", SMALL, HOT, "right")
        page.box(x, y + 13, time * scale, 12, None, None, HOT, radius=0)
    return page


def chunked_prefill():
    """DH76: when tokens reach the users while a long prompt is read in one piece, in chunks or on another GPU."""
    step, whole, chunks, arrival = 25, 4000 * 0.05, 16, 50      # milliseconds, with the note's 0.05 ms per token
    piece = whole / chunks
    assert (whole, piece) == (200, 12.5)
    end = arrival + chunks * (step + piece) + 2 * step          # the time the timeline covers
    assert end == 700

    def steps(extras):
        """Decode steps until the end. extras holds the prefill time added to each step after the arrival."""
        found, now = [], 0
        while now < end:
            extra = extras.pop(0) if now >= arrival and extras else 0
            found.append((now, now + step, now + step + extra))
            now += step + extra
        return found

    page = Page(height=458)
    reading = tint(VIOLET, 0.5)                                 # darker than decode, so that it also shows in grey
    scale = (WIDTH - 2 * MARGIN) / end
    x = lambda time: MARGIN + time * scale

    def row(y, name, rhythm, gap):
        """One GPU's steps, with a dot for each moment at which every running request gets a token."""
        page.text(MARGIN, y, name, BODY)
        page.text(WIDTH - MARGIN, y, f"longest wait {gap:g} ms", BODY, HOT, "right")
        page.lane(MARGIN, y + 38, 30, [(a, b, "", PRIMARY) for a, b, _ in rhythm], scale)
        page.lane(MARGIN, y + 38, 30, [(b, c, "", reading) for _, b, c in rhythm if c > b], scale)
        page.line([(x(arrival), y + 25), (x(arrival + gap), y + 25)], HOT, 4)
        for _, _, now in rhythm:
            page.dot(x(now), y + 25, INK)

    row(64, "whole prompt in one step", steps([whole]), step + whole)
    row(168, f"prompt cut into {chunks} chunks", steps([piece] * chunks), step + piece)
    row(272, "prompt on another GPU", steps([]), step)
    page.text(x(arrival + step) + whole * scale / 2, 117, "4,000-token prompt", SMALL, INK, "center")
    other, = page.lane(MARGIN, 350, 30, [(arrival, arrival + whole, "4,000-token prompt", reading)], scale)
    page.text(other.x2 + 12, other.cy, "the other GPU", SMALL, MUTED)
    page.axis(MARGIN, 394, WIDTH - 2 * MARGIN, (0, end), ticks=range(0, 701, 100), label="time (ms)")
    for left, color, name in ((MARGIN, PRIMARY, "decode"), (120, reading, "prefill of the new prompt")):
        page.box(left, 18, 12, 12, None, None, color, radius=0)
        page.text(left + 20, 24, name, SMALL, MUTED)
    page.dot(386, 24, INK)
    page.text(400, 24, "each user gets a token", SMALL, MUTED)
    return page
