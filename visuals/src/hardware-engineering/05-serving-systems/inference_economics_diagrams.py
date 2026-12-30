"""Diagrams for hardware-engineering/05-serving-systems/inference-economics.md."""

from common.diagram import *

# The model, the GPU and the price of the note's worked example.
PARAMS, LAYERS, KV_HEADS, HEAD_DIM, BYTES = 8.03e9, 32, 8, 128, 2
BANDWIDTH, OPERATIONS = 3.35e12, 990e12
DOLLARS_PER_HOUR, CONTEXT = 2.62, 2000


def _step(batch):
    """Seconds for one decode step, which gives each request in the batch one token."""
    per_token = 2 * BYTES * LAYERS * KV_HEADS * HEAD_DIM
    return max((PARAMS * BYTES + batch * CONTEXT * per_token) / BANDWIDTH, batch * 2 * PARAMS / OPERATIONS)


def _cost(batch):
    """Dollars per million output tokens, with the GPU always busy."""
    return DOLLARS_PER_HOUR / (batch / _step(batch) * 3600) * 1e6


def speed_against_cost():
    """DH87: the cost of a million output tokens against the speed each user sees."""
    batches = (1, 8, 32, 64, 128)
    speeds, costs = [1 / _step(b) for b in batches], [_cost(b) for b in batches]
    assert [f"{v:.0f}" for v in speeds] == ["205", "185", "137", "102", "68"]
    assert [f"{v:.3f}" for v in costs] == ["3.546", "0.493", "0.166", "0.111", "0.084"]

    page = Page(height=460)
    page.text(MARGIN, 24, "Llama 3.1 8B on one H100 at $2.62 an hour, always busy", SMALL, MUTED)
    plot = page.plot(84, 88, 692, 300, (0, 240), (0.05, 5), ylog=True, xticks=[0, 50, 100, 150, 200],
                     yticks={0.05: "$0.05", 0.1: "$0.10", 0.5: "$0.50", 1: "$1", 5: "$5"},
                     xlabel="tokens per second for each user", ylabel="cost per million output tokens (log scale)")
    # From one user at a time to 64 at once: half the speed at a small part of the cost.
    top, corner, end = (plot.at(speeds[i], costs[j]) for i, j in ((0, 0), (0, 3), (3, 3)))
    page.arrow([(top[0], top[1] + 12), corner, (end[0] + 9, end[1])], HOT, 2.5, corner=0)
    page.text(top[0] + 12, (top[1] + corner[1]) / 2, f"{costs[0] / costs[3]:.0f} times\ncheaper", SMALL, HOT)
    page.text((corner[0] + end[0]) / 2 + 12, end[1] + 18, "half the speed", SMALL, HOT, "center")
    steps = [128 ** (i / 160) for i in range(161)]
    plot.line([1 / _step(b) for b in steps], [_cost(b) for b in steps])
    plot.points(speeds, costs)
    for batch, x, y in zip(batches, speeds, costs):
        px, py = plot.at(x, y)
        price = f"${y:.3f}"
        if batch >= 32:                        # above the point, where the curve is nearly flat
            page.text(px - 14, py - 38, f"batch {batch}\n{price}", SMALL, PRIMARY, "center")
        else:
            page.text(px - 14, py - 6, f"batch {batch}\n{price}", SMALL, PRIMARY, "right")
    return page


def one_request_cost():
    """DH88: one request split by its tokens and by what they cost."""
    prompt, output = 2000, 500
    times = prompt * 2 * PARAMS / OPERATIONS, output * _step(64) / 64          # seconds of GPU time
    dollars = [t * DOLLARS_PER_HOUR / 3600 * 1e6 for t in times]               # for a million such requests
    assert [f"{t * 1e3:.1f}" for t in times] == ["32.4", "76.6"]
    assert [f"{d:.1f}" for d in dollars] == ["23.6", "55.7"]

    page = Page(height=274)
    whole = WIDTH - 2 * MARGIN
    rows = []
    for y, title, values, words in (
            (24, "tokens", (prompt, output), ("prompt, 2,000", "output, 500")),
            (178, "cost", dollars, (f"prompt, ${dollars[0]:.1f}", f"output, ${dollars[1]:.1f}"))):
        page.text(MARGIN, y, title, BODY)
        first = values[0] / sum(values) * whole
        parts = [page.box(MARGIN, y + 18, first, 58, None, None, VIOLET, radius=0),
                 page.box(MARGIN + first, y + 18, whole - first, 58, None, None, HOT, radius=0)]
        for part, value, word in zip(parts, values, words):
            page.text(part.x + 12, part.cy - 11, f"{value / sum(values):.0%}", BODY, BG)
            page.text(part.x + 12, part.cy + 12, word, SMALL, BG)
        rows.append(parts)
    (_, above), (_, below) = rows
    page.shape([(above.x, above.y2 + 4), (above.x2, above.y2 + 4), (below.x2, below.y - 4), (below.x, below.y - 4)],
               None, tint(HOT, 0.16))
    page.text(((above.x + below.x) / 2 + above.x2) / 2, (above.y2 + below.y) / 2, "the same 500 tokens", SMALL, HOT,
              "center")
    page.text(MARGIN + text_width("cost", BODY) + 12, 178, "per million requests", SMALL, MUTED)
    return page


def rent_or_pay():
    """DH89: the cost of a day against the tokens made that day, for a rented GPU and for three API prices."""
    day = DOLLARS_PER_HOUR * 24
    capacity = 64 / _step(64) * 86400 / 1e6                                    # million tokens a day
    prices = (0.50, 0.20, 0.10)
    even = {price: day / price for price in prices}
    assert f"{day:.2f}" == "62.88" and round(capacity) == 564
    assert [round(even[p]) for p in prices] == [126, 314, 629]

    page = Page(height=430)
    plot = page.plot(76, 62, 700, 300, (0, 720), (0, 90), xticks=[0, 200, 400, 600],
                     yticks={v: f"${v}" for v in (0, 20, 40, 60, 80)}, xlabel="million output tokens per day",
                     ylabel="cost per day")
    limit = plot.at(capacity, day)
    page.box(limit[0], plot.box.y, plot.box.x2 - limit[0], plot.box.h - 1, None, None, tint(INK, 0.06), radius=0)
    page.text((limit[0] + plot.box.x2) / 2, plot.box.y2 - 48, f"above {capacity:.0f}: more\nthan one GPU\ncan make",
              SMALL, MUTED, "center")
    for price in prices:
        end = min(90 / price, 720)
        plot.line((0, end), (0, price * end), MUTED, 2)
    for price, x, y in ((0.50, 172, 80), (0.20, 432, 80), (0.10, 440, 32)):     # each one just below its line
        page.text(*plot.at(x, y), f"API, ${price:.2f}\nper million", SMALL, MUTED)
    plot.line((0, capacity), (day, day), PRIMARY, 3)
    plot.line((capacity, even[0.10]), (day, day), PRIMARY, 2, dashed=True)
    page.text(plot.at(350, 0)[0], limit[1] + 18, f"rented GPU ${day:.2f}", SMALL, PRIMARY)
    page.text(plot.at(even[0.50], 0)[0] - 12, limit[1] - 40, "break-even", SMALL, HOT, "right")
    for price in prices:
        x, y = plot.at(even[price], day)
        page.dot(x, y, HOT, 6, hollow=price == 0.10)
        page.text(x - 12, y - 18, f"{even[price]:.0f}", BODY, HOT, "right")
    return page
