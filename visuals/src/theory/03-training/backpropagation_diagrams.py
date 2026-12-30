"""Diagrams for theory/03-training/backpropagation.md."""

from common.diagram import *


def forward_and_reverse_mode():
    """DT37: what one sweep reaches on the same graph, going forwards from a weight or backwards from the loss."""
    page = Page(height=432)
    layers = [[92 + 36 * i for i in range(8)]]             # heights of the 8 weights, then of the steps between
    while len(layers[-1]) > 1:                             # every step combines two values from the layer before
        layers.append([(a + b) / 2 for a, b in zip(layers[-1][::2], layers[-1][1::2])])
    chosen = 2                                             # the weight that the forward sweep starts from

    for panel, name in zip(page.columns(2, gap=56), ("forward mode", "reverse mode")):
        forward = name == "forward mode"
        xs = [panel.x + 34, panel.x + 134, panel.x + 226, panel.x + 312]
        page.text(panel.x, 24, name, BODY)
        page.text(xs[0], 60, "weights", SMALL, MUTED, "center")
        nodes = []
        for depth, (x, heights) in enumerate(zip(xs, layers)):
            row = []
            for i, y in enumerate(heights):
                lit = not forward or i == chosen >> depth
                if depth == 0:
                    row.append(page.circle(x, y, 12, None, HOT if lit else MUTED, HOT if lit else None))
                elif depth == 3:
                    row.append(page.circle(x, y, 27, "loss", PRIMARY, tint(PRIMARY, 0.14)))
                else:
                    row.append(page.circle(x, y, 12, None, PRIMARY if lit else MUTED,
                                           tint(PRIMARY, 0.14) if lit else None))
            nodes.append(row)
        for depth in range(3):
            for i, node in enumerate(nodes[depth]):
                ends = join(node, nodes[depth + 1][i // 2], 4)
                if not forward:
                    page.arrow(ends[::-1], PRIMARY, 2.5)
                elif i == chosen >> depth:
                    page.arrow(ends, PRIMARY, 2.5)
                else:
                    page.line(ends, tint(MUTED, 0.6))
        page.text(panel.x, 386, f"one sweep: {1 if forward else 8} of 8 weights", SMALL, HOT)
        page.text(panel.x, 410, f"sweeps for all of them: {8 if forward else 1}", SMALL, INK)
    return page


def activation_memory():
    """DT38: what one layer keeps for the backward pass, and 32 such layers."""
    # The note's worked estimate: sequence length, hidden size, heads, layers, with one sequence in the batch.
    s, h, a, layers = 2048, 4096, 32, 32
    GB = 1e9
    parts = [("attention pattern", 5 * a * s ** 2 / GB, HOT),
             ("other attention", 11 * s * h / GB, PRIMARY),
             ("feed-forward", 19 * s * h / GB, tint(PRIMARY, 0.72)),
             ("layer norms", 4 * s * h / GB, tint(PRIMARY, 0.5))]
    one = sum(size for _, size, _ in parts)
    assert (f"{one:.2f}", f"{one * layers:.0f}") == ("0.96", "31")
    assert [f"{size:.2f}" for _, size, _ in parts] == ["0.67", "0.09", "0.16", "0.03"]

    page = Page(height=310)
    full = WIDTH - 2 * MARGIN
    # One layer, as wide as the page.
    page.text(MARGIN, 62, f"one layer: {one:.2f} GB", BODY)
    boxes = page.bar(MARGIN, 84, 64, [(size, "", color) for _, size, color in parts], full / one)
    for box, (name, size, color) in zip(boxes, parts):
        words = f"{name}\n{size:.2f} GB"
        if text_width(words) + 12 < box.w:
            page.text(box.cx, box.cy, words, SMALL, ink_on(color), "center")
        else:
            end = min(box.cx + text_width(words) / 2, WIDTH - MARGIN)
            page.text(end - text_width(words) / 2, 48, words, SMALL, INK, "center")
            page.line([(box.cx, 68), (box.cx, 80)])
    # All the layers on a scale 32 times smaller. The first one is the bar above.
    small = (full + 2) / layers
    for x, corner in ((MARGIN, MARGIN), (WIDTH - MARGIN, MARGIN + small - 2)):
        page.line([(x, 152), (corner, 214)], tint(MUTED, 0.6), dashed=True)
    for i in range(layers):
        page.bar(MARGIN + i * small, 218, 40, [(size, "", color) for _, size, color in parts], (small - 2) / one)
    page.text(MARGIN, 280, f"{layers} layers: {one * layers:.0f} GB", BODY)
    return page
