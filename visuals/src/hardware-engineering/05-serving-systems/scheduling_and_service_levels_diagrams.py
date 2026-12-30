"""Diagrams for hardware-engineering/05-serving-systems/scheduling-and-service-levels.md."""

from math import factorial

from common.diagram import *


def pooled_queues():
    """DH80: the mean wait against load, for pools of 1, 4, 16 and 64 slots that share one queue."""
    def wait(slots, load):
        """The note's Erlang C formula: the mean time in the queue, in service times."""
        offered = load * slots
        top = offered**slots / factorial(slots) / (1 - load)
        busy = top / (sum(offered**k / factorial(k) for k in range(slots)) + top)
        return busy / (slots * (1 - load))

    pools = (1, 4, 16, 64)
    ends = [wait(slots, 0.95) for slots in pools]
    assert [f"{end:.3f}" for end in ends] == ["19.000", "4.457", "0.975", "0.184"]

    page = Page(height=450)
    plot = page.plot(70, 48, 546, 340, (50, 95), (0, 20), yticks=(0, 5, 10, 15, 20),
                     xticks={v: f"{v}%" for v in (50, 60, 70, 80, 90, 95)},
                     xlabel="load", ylabel="mean wait (service times)")
    shades = (PRIMARY, tint(PRIMARY, 0.75), tint(PRIMARY, 0.55), HOT)
    for slots, end, color, lift in zip(pools, ends, shades, (0, 0, 7, -1)):
        plot.curve(lambda load: wait(slots, load / 100), 50, 95, color, 3)
        plot.points([95], [end], color)
        x, y = plot.at(95, end)
        ink = HOT if color == HOT else INK
        page.text(x + 16, y - lift, f"{slots} slot{'s' * (slots > 1)}", BODY, ink)
        page.text(WIDTH - MARGIN, y - lift, f"{end:.3f}", BODY, ink, "right")
    return page


def ordering_policies():
    """DH81: eight waiting requests on one slot, served in three different orders."""
    # The note's queue: 800 or 50 tokens at 100 tokens per second. Each entry is a client and its seconds of work.
    long, short = ("A", 8.0), ("B", 0.5)
    rows = (("first come, first served", [long] * 3 + [short] + [long] * 3 + [short], ("36.75", "30.38")),
            ("shortest first", [short] * 2 + [long] * 6, ("0.75", "21.94")),
            ("fair by client", [long] + [short] * 2 + [long] * 5, ("8.75", "23.81")))

    page = Page(height=404)
    scale = 11.5
    right = (WIDTH - MARGIN - 84, WIDTH - MARGIN)
    page.text((right[0] - 66 + right[1]) / 2, 24, "mean finish", SMALL, MUTED, "center")
    page.text(right[0], 48, "client B", SMALL, HOT, "right")
    page.text(right[1], 48, "all 8", SMALL, INK, "right")
    for i, (name, order, printed) in enumerate(rows):
        y, now, blocks = 82 + 94 * i, 0, []
        for client, work in order:
            blocks.append((now, now + work, client))
            now += work
        ends = [end for _, end, client in blocks if client == "B"]
        means = [sum(ends) / len(ends), sum(end for _, end, _ in blocks) / len(blocks)]
        assert tuple(f"{mean:.2f}" for mean in means) == printed

        page.text(MARGIN, y - 20, name, BODY)
        for start, end, client in blocks:
            page.box(MARGIN + start * scale + 1, y, (end - start) * scale - 2, 36, "A" if client == "A" else None,
                     None, PRIMARY if client == "A" else HOT, SMALL, radius=0)
        middles = [MARGIN + (end - 0.25) * scale for end in ends]
        if middles[1] - middles[0] < 14:                        # keeps the letters of neighbours apart
            first = max(MARGIN + 5, sum(middles) / 2 - 7)
            middles = [first, first + 14]
        for middle in middles:
            page.text(middle, y + 49, "B", SMALL, HOT, "center")
        for x, mean, color in zip(right, printed, (HOT, INK)):
            page.text(x, y + 18, f"{mean} s", BODY, color, "right")
    page.axis(MARGIN, 340, 49 * scale, (0, 49), ticks=range(0, 50, 10), label="time on the one slot (s)")
    return page


def endpoint_picker():
    """DH82: one request, three replicas, and the replica that each of two routing rules chooses."""
    # Made-up states: requests queued, share of cache memory in use, stored prefix, adapter loaded.
    states = ((0, 0.3, "other chats", False), (6, 0.9, "nothing", False), (2, 0.6, "this conversation", True))

    page = Page(height=476)
    top, tall = 170, 250
    frames = [page.box(x, top, w, tall, None, HOT if i == 2 else MUTED)
              for i, (x, w) in enumerate((column.x, column.w) for column in page.columns(3))]
    for i, (frame, (queued, used, stored, adapter)) in enumerate(zip(frames, states)):
        left, right, best = frame.x + 16, frame.x2 - 16, i == 2
        page.text(left, top + 26, f"replica {i + 1}", BODY)
        page.text(left, top + 64, "queue", SMALL, MUTED)
        for k in range(queued):
            page.box(right - 14 - 18 * k, top + 57, 14, 14, None, None, INK, radius=0)
        if not queued:
            page.text(right, top + 64, "empty", SMALL, INK, "right")
        page.text(left, top + 98, "cache in use", SMALL, MUTED)
        page.text(right, top + 98, f"{used:.0%}", SMALL, INK, "right")
        page.box(left, top + 112, right - left, 12, None, None, tint(MUTED, 0.4), radius=0)
        page.box(left, top + 112, (right - left) * used, 12, None, None, VIOLET, radius=0)
        page.text(left, top + 154, "stored prefix", SMALL, MUTED)
        page.box(left, top + 168, right - left, 30, stored, HOT if best else MUTED, HOT if best else None, SMALL)
        page.text(left, top + 226, "adapter", SMALL, MUTED)
        page.text(right, top + 226, "loaded" if adapter else "not loaded", SMALL, INK, "right")

    request = page.box(frames[1].cx - 75, 20, 150, 36, "request")
    turns = page.box(frames[1].cx - 85, 90, 170, 40, "take turns", MUTED, tint(MUTED, 0.14))
    picker = page.box(frames[2].cx - 85, 90, 170, 40, "endpoint picker", HOT, tint(HOT, 0.14))
    page.arrow([request.bottom, turns.top])
    page.arrow([request.right, (picker.cx, request.cy), picker.top], HOT, 2)
    page.arrow([turns.bottom, frames[1].top])
    page.arrow([picker.bottom, frames[2].top], HOT, 2)
    page.text(frames[0].cx, top - 20, "had the last turn", SMALL, MUTED, "center")
    page.cross(frames[1].x + 8, top + tall + 26)
    page.text(frames[1].x + 24, top + tall + 26, "reads it all again", SMALL, BAD)
    page.tick(frames[2].x + 8, top + tall + 26)
    page.text(frames[2].x + 24, top + tall + 26, "reads only the new part", SMALL, GOOD)
    return page
