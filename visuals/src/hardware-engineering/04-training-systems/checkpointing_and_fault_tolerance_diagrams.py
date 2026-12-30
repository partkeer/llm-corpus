"""Diagrams for hardware-engineering/04-training-systems/checkpointing-and-fault-tolerance.md."""

from common.diagram import *


def failure_time_against_size():
    """DH70: mean time to failure against job size, as observed, as projected and from the formula."""
    def formula(gpus):
        """The note's MTTF in hours, at 8 GPUs per server and 6.50 failures per 1,000 node-days."""
        return 24 / (gpus / 8 * 6.5 / 1000)

    day = 24
    observed = [(8, 47.7 * day, "47.7 days"), (1024, 7.9, "7.9 hours")]
    projected = [(16384, 1.8, "1.8 hours"), (131072, 14 / 60, "14 minutes")]
    assert round(formula(1024), 2) == 28.85                      # the calculator's output further down the note
    assert all(round(formula(gpus) / hours, 1) == 1 for gpus, hours, _ in projected)

    page = Page(height=470)
    plot = page.plot(110, 60, 620, 340, (5, 200000), (0.1, 6000), xlog=True, ylog=True,
                     xticks=[8, 128, 1024, 16384, 131072],
                     yticks={1 / 6: "10 min", 1: "1 hour", day: "1 day", 10 * day: "10 days", 100 * day: "100 days"},
                     xlabel="GPUs in the job (log scale)", ylabel="mean time to failure (log scale)")
    plot.curve(formula, 5.2, 180000, PRIMARY)
    x, y = plot.at(170, formula(170))
    page.text(x + 14, y - 22, "formula: 6.50 failures\nper 1,000 node-days", SMALL, PRIMARY)

    for points, kind in ((observed, "observed"), (projected, "projected")):
        for gpus, hours, label in points:
            plot.points([gpus], [hours], HOT, 6, hollow=kind == "projected")
            x, y = plot.at(gpus, hours)
            down = 32 if kind == "observed" else -34                 # below the line or above it
            page.text(x - 6, y + down, f"{label}\n{kind}", SMALL, HOT)
    return page


def async_checkpoint():
    """DH71: two checkpoints written while training waits, and the same two written alongside it."""
    left, end = 104, WIDTH - MARGIN - 104                        # x of time zero, and the length of both timelines
    first, write, copy = 110, 170, 24                            # training before the first save, a write, a snapshot
    page = Page(height=356)
    tall, step = 34, 40                                          # the height of a lane, and from one to the next

    def timeline(y, gpu, name, pause):
        """Two checkpoints, each of which stops training for `pause`. Returns where they start."""
        page.text(MARGIN, y, name, BODY)
        storage = gpu + step
        page.text(MARGIN, gpu + tall / 2, "GPU", SMALL, MUTED)
        page.text(MARGIN, storage + tall / 2, "storage", SMALL, MUTED)
        stops = [first, first + pause + write]
        begins = [0, *(stop + pause for stop in stops)]
        page.lane(left, gpu, tall, [(a, b, "train", PRIMARY) for a, b in zip(begins, [*stops, end])])
        for i, stop in enumerate(stops):
            started = stop if pause == write else stop + pause   # a snapshot has to be complete before it is written
            page.lane(left, storage, tall, [(started, started + write, f"write checkpoint {i + 1}", VIOLET)])
        return [left + stop for stop in stops]

    gpu = 56
    stops = timeline(34, gpu, "blocking", write)
    for x in stops:
        page.box(x + 1, gpu, write - 3, tall, "waiting", BAD, size=SMALL, text_color=BAD, radius=0, dashed=True)

    gpu = 214
    stops = timeline(168, gpu, "asynchronous", copy)
    for x in stops:
        page.lane(x, gpu, tall, [(0, copy, "", HOT)])
        page.text(x + copy / 2, gpu - 16, "snapshot", SMALL, HOT, "center")
    foot = gpu + step + tall
    page.line([(stops[1], gpu + tall), (stops[1], foot + 12)], INK, dashed=True)
    page.text(stops[1], foot + 24, "write 1 finished", SMALL, INK, "center")
    page.arrow([(left, foot + 46), (left + end, foot + 46)])
    page.text(MARGIN, foot + 46, "time", SMALL, MUTED)
    return page
