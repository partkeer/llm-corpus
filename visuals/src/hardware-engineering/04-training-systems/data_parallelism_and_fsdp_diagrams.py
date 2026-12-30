"""Diagrams for hardware-engineering/04-training-systems/data-parallelism-and-fsdp.md."""

from common.diagram import *


def bucket_overlap():
    """DH60: the end of one training step, with the gradients sent after the backward pass and during it."""
    layers = [4, 3, 2, 1]                                        # the backward pass starts at the last layer
    left, compute, send, update = 104, 82, 70, 64                # x of time zero, then the widths of the blocks
    done = len(layers) * compute                                 # when the backward pass ends
    ready = [(i + 1) * compute for i in range(len(layers))]      # when each layer's bucket is full
    timelines = [("send after the backward pass", [done + i * send for i in range(len(layers))]),
                 ("send each bucket when it is full", ready)]
    ends = [starts[-1] + send + update for _, starts in timelines]
    page = Page(height=376)

    y, tall = 34, 34
    for (name, starts), end in zip(timelines, ends):
        gpu, network = y + 50, y + 50 + tall + 6
        page.text(MARGIN, y, name, BODY)
        page.text(MARGIN, gpu + tall / 2, "GPU", SMALL, MUTED)
        page.text(MARGIN, network + tall / 2, "network", SMALL, MUTED)
        page.bracket(left, left + done, gpu - 8, "backward pass", "above")
        page.lane(left, gpu, tall, [(i * compute, (i + 1) * compute, f"layer {n}", PRIMARY)
                                    for i, n in enumerate(layers)])
        page.box(left + done + 1, gpu, starts[-1] + send - done - 3, tall, "waiting", BAD, size=SMALL,
                 text_color=BAD, radius=0, dashed=True)
        page.lane(left, gpu, tall, [(end - update, end, "update", MUTED)])
        page.lane(left, network, tall, [(start, start + send, f"layer {n}", HOT) for start, n in zip(starts, layers)])
        y += 158
    saved = gpu + tall / 2
    page.line([(left + ends[0], 74), (left + ends[0], network + tall)], INK, dashed=True)
    page.arrow([(left + ends[0], saved), (left + ends[1] + 6, saved)], INK)
    page.text((left + sum(ends) / 2), saved - 20, "time saved", SMALL, INK, "center")
    page.arrow([(left, network + tall + 22), (left + ends[0], network + tall + 22)])
    page.text(MARGIN, network + tall + 22, "time", SMALL, MUTED)
    return page


def zero_stages():
    """DH61: the model states each GPU holds under plain data parallelism and ZeRO's three stages, on one scale."""
    # The note's model and its zero_gb: 2 + 2 + 12 bytes per parameter. A stage divides one more of them by 64.
    billions, gpus = 7.5, 64
    copies = [("weights", 2 * billions), ("gradients", 2 * billions),
              ("optimiser state, with the master weights", 12 * billions)]             # name, GB in full
    stages = ["plain data parallelism", "stage 1: split the optimiser state", "stage 2: split the gradients too",
              "stage 3: split the weights too"]
    page = Page(height=396)
    gap = 14
    scale = (WIDTH - 2 * MARGIN - 2 * gap) / sum(full for _, full in copies)           # pixels per GB
    places, x = [], MARGIN
    for name, full in copies:
        places.append(x)
        page.text(x, 30, name, SMALL, MUTED)
        x += full * scale + gap

    y, tall, totals = 68, 34, []
    for stage, name in enumerate(stages):
        total = 0
        for i, (x, (_, full)) in enumerate(zip(places, copies)):
            newest = len(copies) - stage                         # the copy that this stage is the first to split
            if i < newest:
                page.bar(x, y + 16, tall, [(full, f"{full:g} GB", PRIMARY)], scale)
                total += full
                continue
            color = HOT if i == newest else MUTED
            page.box(x, y + 16, full * scale, tall, color=color, radius=0, dashed=True)
            page.box(x, y + 16, full / gpus * scale, tall, color=None, fill=color, radius=0)
            page.text(x + full / gpus * scale + 12, y + 16 + tall / 2, f"1/{gpus}", SMALL, color)
            total += full / gpus
        page.text(MARGIN, y, name, BODY)
        page.text(WIDTH - MARGIN, y, f"{total:.1f} GB".replace(".0 GB", " GB"), BODY, INK, "right")
        totals.append(round(total, 1))
        y += 84
    assert totals == [120, 31.4, 16.6, 1.9]                      # the output printed in the note
    return page
