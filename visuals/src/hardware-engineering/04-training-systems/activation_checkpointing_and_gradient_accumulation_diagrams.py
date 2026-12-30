"""Diagrams for hardware-engineering/04-training-systems/activation-checkpointing-and-gradient-accumulation.md."""

from common.diagram import *


def selective_recomputation():
    """DH58: what one layer stores under three schemes, and what each scheme costs in extra compute."""
    # The note's formulas for one layer, in units of sbh bytes, for the GPT-3 of Korthikanti et al.
    heads, tokens, hidden = 96, 2048, 12288
    rest, internals, inputs = 34, 5 * heads * tokens / hidden, 2
    total = rest + internals
    assert internals == 80 and round(internals / total, 2) == 0.70      # the 70% saving in the note

    page = Page(height=316)
    memory, compute = Box(MARGIN, 0, 480, 0), Box(560, 0, 216, 0)       # the two columns
    share, percent = memory.w / total, compute.w / 40                   # pixels per unit in each
    page.text(memory.x, 30, "activations stored for one layer", SMALL, MUTED)
    page.text(compute.x, 30, "extra compute", SMALL, MUTED)

    rows = [("keep everything", [(rest, "everything else", PRIMARY), (internals, "attention internals", HOT)]),
            ("selective recomputation", [(rest, "everything else", PRIMARY)]),
            ("full recomputation", [(inputs, "the layer's input", PRIMARY)])]
    y, tall = 68, 34
    bars = []
    for name, parts in rows:
        page.text(memory.x, y, name, BODY)
        page.text(memory.x2, y, f"{sum(v for v, *_ in parts) / total:.0%}", BODY, INK, "right")
        bars.append(page.bar(memory.x, y + 16, tall, parts, share))
        y += 84
    everything, selective, full = (row[0] for row in bars)
    page.box(selective.x2, selective.y, memory.x2 - selective.x2, tall, "dropped, then recomputed", HOT, size=SMALL,
             text_color=HOT, radius=0, dashed=True)

    page.text(compute.x, everything.cy, "none", SMALL, VIOLET)
    page.bar(compute.x, selective.y, tall, [(2.7, "2.7%", VIOLET)], percent)
    page.bar(compute.x, full.y, tall, [(30, "30–40%", VIOLET), (10, "", tint(VIOLET, 0.5))], percent)
    return page


def accumulation_timeline():
    """DH59: activation memory and the running gradient total over four micro-batches and one update."""
    count, forward, backward = 4, 68, 82                         # micro-batches, and the widths of their two halves
    each = forward + backward
    starts = [MARGIN + i * each for i in range(count)]
    end = MARGIN + count * each                                  # where the optimiser step begins
    page = Page(height=414)

    # What the GPU is doing.
    for i, x in enumerate(starts):
        page.text(x + each / 2, 30, f"micro-batch {i + 1}", SMALL, INK, "center")
        page.lane(x, 46, 32, [(0, forward, "forward", tint(PRIMARY, 0.45)), (forward, each, "backward", PRIMARY)])
    page.lane(end, 46, 32, [(0, WIDTH - MARGIN - end, "optimiser step", VIOLET)])

    # Activations build up in the forward pass and are freed in the backward pass.
    peak, base = 30, 270
    page.text(MARGIN, 112, "activation memory", BODY)
    page.line([(MARGIN, base - count * peak), (WIDTH - MARGIN, base - count * peak)], dashed=True)
    page.text(WIDTH - MARGIN, base - count * peak + 18, "peak with the whole batch at once", SMALL, MUTED, "right")
    for x in starts:
        page.shape([(x, base), (x + forward, base - peak), (x + each, base)], None, PRIMARY)
    page.line([(MARGIN, base - peak), (WIDTH - MARGIN, base - peak)], PRIMARY, dashed=True)
    page.text(WIDTH - MARGIN, base - peak - 16, "actual peak", SMALL, PRIMARY, "right")
    page.line([(MARGIN, base), (WIDTH - MARGIN, base)])

    # The gradient total takes the same room all along. What grows is the number of micro-batches in it.
    page.text(MARGIN, 310, "gradient total", BODY)
    boxes = []
    for i, x in enumerate([*starts, end]):
        filled = (i + 1) % (count + 1)
        cells = [HOT if c < filled else None for c in range(count)]
        boxes.append(page.grid(x + each - 112, 330, [cells], 28, 32))
        page.text(boxes[-1].cx, 380, f"{filled} of {count}" if filled else "back to zero", SMALL, MUTED, "center")
    for before, after in zip(boxes, boxes[1:]):
        page.arrow([(before.x2 + 4, before.cy), (after.x - 4, after.cy)])
    return page
