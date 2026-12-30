"""Diagrams for hardware-engineering/03-gpu-kernels/profiling-and-utilisation.md."""

from common.diagram import *


def busy_is_not_used():
    """DH53: the reported figure says that something was running, not how much of the chip it used."""
    sms = 132                                    # streaming multiprocessors in an H100
    jobs = [("one tiny kernel", [(0, 1)], 0.01, "100%", "1%"),
            ("big kernels, stalled", [(i / 4 + 0.15, i / 4 + 0.25) for i in range(4)], 0.9, "40%", "36%"),
            ("big kernels, steady", [(0, 1)], 0.9, "100%", "90%")]
    page = Page(height=440)
    left, wide, gap, top, tall = 116, 200, 30, 98, 200
    base = top + tall
    page.text(MARGIN, 66, "busy", SMALL, HOT)
    page.text(MARGIN, top + 40, "SMs\nin use", SMALL, PRIMARY)
    for count in (0, sms // 2, sms):
        page.text(left - 8, base - tall * count / sms, str(count), SMALL, MUTED, "right")
    page.text(MARGIN, base + 17, "seconds", SMALL, MUTED)
    page.text(MARGIN, 372, "reported", BODY, HOT)
    page.text(MARGIN, 404, "real", BODY, PRIMARY)

    for i, (name, runs, share, reported, real) in enumerate(jobs):
        busy = sum(end - start for start, end in runs)
        assert (f"{busy:.0%}", f"{busy * share:.0%}") == (reported, real)
        x = left + i * (wide + gap)
        page.text(x + wide / 2, 34, name, BODY, INK, "center")
        page.box(x, 60, wide, 12, None, None, tint(INK, 0.08), radius=0)
        page.box(x, top, wide, tall, None, None, tint(INK, 0.08), radius=0)
        for start, end in runs:
            page.box(x + start * wide, 60, (end - start) * wide, 12, None, None, HOT, radius=0)
            page.box(x + start * wide, base - share * tall, (end - start) * wide, share * tall, None, None, PRIMARY,
                     radius=0)
        page.axis(x, base, wide, (0, 1), (0, 0.5, 1))
        page.text(x + wide / 2, 372, reported, HEAD, HOT, "center")
        page.text(x + wide / 2, 404, real, HEAD, PRIMARY, "center")
    return page


def timeline_patterns():
    """DH54: each common problem leaves its own shape on the timeline."""
    page = Page(height=500)
    grey, long, tall = tint(INK, 0.5), 316, 24
    page.key(MARGIN, 28, [(PRIMARY, "kernels"), (HOT, "what the GPU waits for"), (grey, "launching")])
    page.text(page.width - MARGIN, 28, "not to scale", SMALL, MUTED, "right")

    def panel(column, row, name, cause, cpu, gpu, stretches):
        """One timeline. Blocks are (start, end, label, colour) and stretches are (start, end, label), in pixels."""
        x, y = MARGIN + column * 396, 76 + row * 148
        page.text(x, y, name, BODY)
        page.text(x + text_width(name, BODY) + 14, y, cause, SMALL, MUTED)
        for lane, blocks, lane_y in (("CPU", cpu, y + 20), ("GPU", gpu, y + 48)):
            page.text(x, lane_y + tall / 2, lane)
            page.box(x + 40, lane_y, long, tall, None, None, tint(INK, 0.08), radius=0)
            page.lane(x + 40, lane_y, tall, blocks)
        for start, end, label in stretches:
            page.bracket(x + 40 + start, x + 39 + end, y + 84, label)
        return x + 40, y + 20

    panel(0, 0, "gaps between steps", "data loading",
          [b for t in (0, 80, 160) for b in ((t, t + 72, "load", HOT), (t + 72, t + 80, "", grey))]
          + [(240, 312, "load", HOT)],
          [(t + 78, t + 116, "", PRIMARY) for t in (0, 80, 160)], [(t + 78, t + 116, "step") for t in (0, 80, 160)])
    panel(1, 0, "many tiny kernels", "unfused operations",
          [(t, t + 14, "", HOT) for t in range(0, 308, 22)], [(t + 14, t + 20, "", PRIMARY) for t in range(0, 308, 22)],
          [(0, 306, "one step")])
    panel(0, 1, "communication waits", "other chips",
          [(t, t + 8, "", grey) for t in (0, 158)],
          [b for t in (0, 158) for b in ((t + 6, t + 86, "", PRIMARY), (t + 86, t + 156, "wait", HOT))],
          [(t + 6, t + 156, "one step") for t in (0, 158)])
    x, y = panel(1, 1, "copies inside a step", "wrong device",
                 [(t, t + 8, "", grey) for t in (0, 130, 260)],
                 [(6, 78, "", PRIMARY), (136, 208, "", PRIMARY), (266, 316, "", PRIMARY)], [(6, 316, "one step")])
    for t in (78, 208):                          # a copy takes up both sides
        page.lane(x, y, 28 + tall, [(t, t + 52, "", HOT)])
        page.text(x + t + 26, y + tall / 2, "copy", SMALL, ink_on(HOT), "center")
    panel(0, 2, "CPU between GPU stages", "sampling",
          [b for t in (0, 105, 210) for b in ((t, t + 8, "", grey), (t + 44, t + 105, "sample", HOT))],
          [(t + 6, t + 44, "", PRIMARY) for t in (0, 105, 210)], [(t + 6, t + 105, "one token") for t in (0, 105, 210)])
    steps = [t + 22 * i for t in (0, 158) for i in range(4)]
    panel(1, 2, "regular long pauses", "checkpoint writes",
          [(t, t + 6, "", grey) for t in steps] + [(t + 90, t + 156, "write", HOT) for t in (0, 158)],
          [(t + 4, t + 22, "", PRIMARY) for t in steps], [(t + 4, t + 88, "many steps") for t in (0, 158)])
    return page
