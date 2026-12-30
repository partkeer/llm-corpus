"""Diagrams for hardware-engineering/02-inference-optimisation/graph-compilation-and-operator-fusion.md."""

from common.diagram import *


def launch_gaps():
    """DH22: the same stretch of a decode step as separate kernels, after fusion and as one CUDA graph."""
    # Lengths are in pixels and made up. The small kernels between the large ones have no name here. The GPU needs a
    # moment to start any kernel, about 1 microsecond in the study the note cites, whose step ran as a CUDA graph.
    large, small, start_up = {"matmul": 78, "attention": 96}, 22, 4
    order = ["matmul", 2, "attention", 2, "matmul", 3, "matmul", 2]      # a number is a run of small kernels
    separate = [k for item in order for k in ([""] * item if isinstance(item, int) else [item])]
    fused = ["" if isinstance(item, int) else item for item in order]
    launch = (WIDTH - 2 * MARGIN - sum(large.get(k, small) + start_up for k in separate)) / len(separate)
    faint, high = tint(PRIMARY, 0.6), 36

    page = Page(height=328)

    def row(y, name, meaning, kernels, launches, narrow):
        """A row of kernels, with a launch before each of the first `launches` of them."""
        page.text(MARGIN, y, name, BODY)
        page.text(MARGIN + text_width(name, BODY) + 14, y, meaning, SMALL, MUTED)
        page.text(WIDTH - MARGIN, y, f"{launches} launch{'es' * (launches > 1)}", BODY, HOT, "right")
        x = MARGIN
        for i, kernel in enumerate(kernels):
            if i < launches:
                page.box(x + (3 if i else 0), y + 17, launch - (3 if i else 0), high, None, None, HOT, radius=0)
                x += launch
            x += start_up
            w = large.get(kernel, narrow)
            page.box(x, y + 17, w, high, kernel, None, PRIMARY if kernel else faint, SMALL, radius=0)
            x += w
        return x

    row(24, "separate kernels", "the CPU launches every one", separate, len(separate), small)
    page.text(MARGIN, 90, "waiting for a launch", SMALL, HOT)
    row(130, "after fusion", "each run of small kernels becomes one", fused, len(fused), 1.4 * small)
    end = row(226, "CUDA graph", "the same kernels as at the top, recorded", separate, 1, small)
    page.bracket(MARGIN + launch + start_up, end, 289, "replayed with one call", "below", MUTED)
    note = "time, not to scale"
    page.arrow([(end + 32, 289), (WIDTH - MARGIN, 289)])
    page.text(WIDTH - MARGIN, 303, note, SMALL, MUTED, "right")
    return page


def graph_break():
    """DH23: a chain of operations as one compiled graph, and as two with a line of ordinary Python between them."""
    operations = ["matmul", "add", "gelu", "matmul", "add", "norm"]
    before = 2                                  # how many of them come before the line that cannot be captured
    w, h, gap, pad = 74, 36, 24, 14
    page = Page(height=316)

    def graph(x, y, chain, height):
        """A compiled graph with its operations. Returns its frame and their boxes."""
        frame = page.box(x, y, 2 * pad + len(chain) * w + (len(chain) - 1) * gap, height, None, PRIMARY, radius=8)
        boxes = [page.box(x + pad + i * (w + gap), y + pad, w, h, name, PRIMARY, tint(PRIMARY, 0.14), SMALL)
                 for i, name in enumerate(chain)]
        for a, b in zip(boxes, boxes[1:]):
            page.arrow([a.right, b.left])
        return frame, boxes

    def heading(y, name, count):
        page.text(MARGIN, y, name, BODY)
        page.text(WIDTH - MARGIN, y, count, BODY, PRIMARY, "right")

    heading(30, "every line captured", "1 compiled graph")
    _, boxes = graph(MARGIN, 52, operations, 94)
    page.bracket(boxes[before - 1].x, boxes[before].x2, 112, "can be fused", "below", MUTED)

    heading(192, "one line not captured", "2 compiled graphs")
    first, _ = graph(MARGIN, 214, operations[:before], h + 2 * pad)
    rest = 2 * pad + (len(operations) - before) * (w + gap) - gap
    second, _ = graph(WIDTH - MARGIN - rest, 214, operations[before:], h + 2 * pad)
    python = page.box(first.x2 + 28, first.cy - h / 2, second.x - first.x2 - 56, h, "print(x)", HOT, tint(HOT, 0.14),
                      SMALL)
    page.arrow([first.right, python.left])
    page.arrow([python.right, second.left])
    page.text(python.cx, first.y2 + 16, "ordinary Python", SMALL, HOT, "center")
    return page
