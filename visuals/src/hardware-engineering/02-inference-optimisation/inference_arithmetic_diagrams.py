"""Diagrams for hardware-engineering/02-inference-optimisation/inference-arithmetic.md."""

from common.diagram import *


def request_timeline():
    """DH17: what each speed metric measures, on one request and then on a batch of four."""
    # Times are counted in decode steps. All of them are made up.
    left, steps = 146, 15
    step = (WIDTH - MARGIN - left) / steps
    at = lambda time: left + time * step
    # name, then where its queue, prefill and decode start, and where it ends (None: already past that phase)
    requests = [("request 1", 0, 3, 6, 15), ("request 2", None, None, 0, 11), ("request 3", None, None, 0, 15),
                ("request 4", 5, 8, 10, 15)]
    window = (9.5, 12.5)

    def tokens(request):
        """When its tokens arrive: the first at the end of prefill, then one at the end of each decode step."""
        _, _, prefill, decode, end = request
        return range(decode if prefill is not None else decode + 1, end + 1)

    def draw(request, y, height, words):
        _, queue, prefill, decode, end = request
        if queue is not None:
            page.lane(left, y, height, [(queue, prefill, "queue" if words else "", tint(MUTED, 0.45)),
                                        (prefill, decode, "prefill" if words else "", VIOLET)], step)
        page.lane(left, y, height, [(t, t + 1, "", PRIMARY) for t in range(decode, end)], step)
        for time in tokens(request):
            page.dot(at(time), y + height / 2, BG, 8)
            page.dot(at(time), y + height / 2, HOT, 5.5)

    page = Page(height=386)
    # One request, with the metrics as brackets.
    page.bracket(at(0), at(15), 46, "end-to-end latency", "above", INK)
    page.text(MARGIN, 77, "one request", BODY)
    draw(requests[0], 60, 34, True)
    page.bracket(at(0), at(6), 108, "time to first token", "below", INK)
    page.bracket(at(7), at(8), 108, "inter-token latency", "below", INK)
    page.text(at(12.5), 122, "one token per decode step", SMALL, HOT, "center")
    page.arrow([(at(12), 115), (at(12), 102)], HOT)

    # Several requests in one batch, on the same time axis.
    top, pitch = 210, 30
    page.text(MARGIN, top - 27, "a batch", BODY)
    count = sum(window[0] < time < window[1] for request in requests for time in tokens(request))
    assert count == 11
    for i, request in enumerate(requests):
        page.text(MARGIN, top + i * pitch + 9, request[0], SMALL, MUTED)
        draw(request, top + i * pitch, 18, False)
    page.box(at(window[0]), top - 10, at(window[1]) - at(window[0]), 4 * pitch + 8, color=INK, width=2, radius=4)
    page.text(at(11), top - 27, f"throughput: {count} tokens in this time", SMALL, INK, "center")
    page.arrow([(left, 346), (WIDTH - MARGIN, 346)])
    page.text((left + WIDTH - MARGIN) / 2, 364, "time, not to scale", SMALL, MUTED, "center")
    return page
