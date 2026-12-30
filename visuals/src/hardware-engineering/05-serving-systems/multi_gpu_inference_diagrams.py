"""Diagrams for hardware-engineering/05-serving-systems/multi-gpu-inference.md."""

from common.diagram import *

# The model and the hardware of the note's worked example.
GB = 1e9
LAYERS, WIDTH_OF_MODEL, KV_HEADS, HEAD_DIM, BYTES = 80, 8192, 8, 128, 2
PARAMS = 70.6e9
MEMORY, RESERVED = 80, 6                      # GB on each GPU, and how much of it is set aside
READ_SPEED, OPERATIONS = 3.35e12, 990e12      # bytes and operations per second
LINKS = {"NVLink": 450e9, "PCIe": 63e9}       # bytes per second in one direction
WEIGHTS = PARAMS * BYTES / GB


def room_for_cache():
    """DH83: what fills each GPU's 80 GB when a 70B model is split over 1, 2, 4 and 8 of them."""
    per_token = 2 * LAYERS * KV_HEADS * HEAD_DIM * BYTES
    counts = (1, 2, 4, 8)
    free = {n: MEMORY - RESERVED - WEIGHTS / n for n in counts}           # GB on each GPU
    tokens = {n: f"{n * free[n] * GB / per_token:,.0f}" for n in counts[1:]}
    assert [round(n * free[n], 1) for n in counts[1:]] == [6.8, 154.8, 450.8]
    assert list(tokens.values()) == ["20,752", "472,412", "1,375,732"]

    page = Page(height=424)
    base, scale = 370, 2.4                    # the foot of the columns, and pixels per GB
    wide, gap = 33, 4                         # one GPU, and the space to the next
    full = base - MEMORY * scale
    between = (WIDTH - 2 * MARGIN - 92 - sum(n * (wide + gap) - gap for n in counts)) / 3
    x = MARGIN + 8
    page.line([(x, full), (WIDTH - MARGIN - 84, full)], INK, dashed=True)      # the size of one GPU
    for n in counts:
        group = Box(x, full, n * (wide + gap) - gap, MEMORY * scale)
        page.text(group.cx, base + 24, f"{n} GPU{'s' if n > 1 else ''}", BODY, INK, "center")
        for i in range(n):
            left = x + i * (wide + gap)
            if n == 1:                        # the weights reach past the top of the GPU
                page.column(left, base, wide, [(MEMORY, "", PRIMARY)], scale)
                over = page.box(left, base - WEIGHTS * scale, wide, (WEIGHTS - MEMORY) * scale, None, BAD,
                                tint(BAD, 0.3), radius=0, dashed=True)
                page.cross(over.cx, over.cy)
                page.text(over.x2 + 14, over.y + 20, f"{WEIGHTS:.0f} GB of weights\ndo not fit", SMALL, BAD)
            else:
                parts = page.column(left, base, wide, [(WEIGHTS / n, "", PRIMARY), (RESERVED, "", MUTED),
                                                       (free[n], "", HOT)], scale)
        if n > 1:
            page.text(group.cx, full - 38, f"{n * free[n]:.1f} GB\n{tokens[n]} tokens", SMALL, HOT, "center")
        x = group.x2 + between
    for part, name, color in zip(parts, ("weights", "reserved", "free for\nthe cache"), (PRIMARY, MUTED, HOT)):
        page.text(part.x2 + 10, part.cy, name, SMALL, color)
    page.text(parts[0].x2 + 10, full, "80 GB", SMALL, INK)
    return page


def _share(tokens, gpus, link, reads_weights):
    """Communication's share of one step, with the note's formulas."""
    compute = WEIGHTS * GB / gpus / READ_SPEED if reads_weights else 2 * PARAMS * tokens / (gpus * OPERATIONS)
    payload = LAYERS * 2 * tokens * WIDTH_OF_MODEL * BYTES
    talk = 2 * (gpus - 1) / gpus * payload / LINKS[link]
    return talk / (talk + compute)


def link_share():
    """DH84: communication's share of a step, for two links and two stages."""
    counts = (2, 4, 8)
    share = {(link, stage): [_share(tokens, n, link, stage == "decode") for n in counts]
             for link in LINKS for stage, tokens in (("decode", 64), ("prefill", 4096))}
    printed = {key: [f"{v:.0%}" for v in values] for key, values in share.items()}
    assert printed == {("NVLink", "decode"): ["2%", "5%", "11%"], ("NVLink", "prefill"): ["8%", "20%", "36%"],
                       ("PCIe", "decode"): ["11%", "27%", "47%"], ("PCIe", "prefill"): ["37%", "64%", "80%"]}

    page = Page(height=410)
    for x, link in ((68, "NVLink"), (456, "PCIe")):
        page.text(x - 10, 24, link, BODY)
        page.text(x - 10 + text_width(link, BODY) + 12, 24, f"{LINKS[link] / GB:.0f} GB/s", SMALL, MUTED)
        plot = page.plot(x, 84, 250, 258, (0.6, 3.1), (0, 1), xticks={1: "2", 2: "4", 3: "8"},
                         yticks={v / 100: f"{v}%" for v in (0, 25, 50, 75, 100)}, xlabel="GPUs sharing the model",
                         ylabel="share of the step spent communicating")
        plot.hline(0.5, HOT)
        if link == "NVLink":
            page.text(plot.box.x + 12, plot.at(1, 0.5)[1] - 15, "half of the step", SMALL, HOT)
        for stage, color in (("prefill", VIOLET), ("decode", PRIMARY)):
            ys, words = share[link, stage], printed[link, stage]
            plot.line((1, 2, 3), ys, color)
            plot.points((1, 2, 3), ys, color)
            points = [plot.at(i, y) for i, y in enumerate(ys, 1)]
            if words[0] == "2%":              # no room above it, so it goes to the left
                page.text(points[0][0] - 10, points[0][1] - 2, words[0], SMALL, color, "right")
            else:
                page.text(points[0][0], points[0][1] - 17, words[0], SMALL, color, "center")
            page.text(points[1][0] - 4, points[1][1] - 17, words[1], SMALL, color, "center")
            page.text(plot.box.x2 + 6, points[2][1], f"{stage}\n{words[2]}", SMALL, color)
    return page
