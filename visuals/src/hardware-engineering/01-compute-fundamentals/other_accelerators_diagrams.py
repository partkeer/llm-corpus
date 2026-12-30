"""Diagrams for hardware-engineering/01-compute-fundamentals/other-accelerators.md."""

from common.diagram import *

MODEL_GB = 40                     # the model in the note's code
CHIPS = {                         # capacity in GB and bandwidth in TB/s, from the note's code
    "NVIDIA H100": (80, 3.35), "AWS Trainium3": (144, 4.9), "Microsoft Maia 200": (216, 7.0),
    "Google TPU 8i": (288, 8.601), "Cerebras WSE-3": (44, 21_000), "Groq LPU v1": (0.23, 80),
    "Apple M5 Max": (128, 0.614)}


def capacity_and_bandwidth():
    """DH10: seven chips by how much memory they have and how fast it can be read."""
    needed = {name: math.ceil(MODEL_GB / capacity) for name, (capacity, _) in CHIPS.items()}
    assert needed.pop("Groq LPU v1") == 174 and set(needed.values()) == {1}

    page = Page(height=486)
    plot = page.plot(84, 54, 640, 372, (0.1, 1000), (0.1, 100_000), xticks=[0.1, 1, 10, 100, 1000],
                     yticks=[0.1, 10, 1000, 100_000], xlabel="memory per chip (GB), log scale",
                     ylabel="read speed (TB/s), log scale", xlog=True, ylog=True)

    # The model that has to fit. Chips to the right of the line hold it alone.
    plot.vline(MODEL_GB, HOT, 2)
    line = plot.at(MODEL_GB, 1)[0]
    page.text(line, 34, "a 40 GB model", SMALL, HOT, "center")
    page.text(line - 12, 408, "too small for it", SMALL, MUTED, "right")
    page.text(line + 12, 408, "one chip is enough", SMALL, MUTED)

    # Three chips with room beside them for their kind of memory and their name.
    for name, kind, color in (("Cerebras WSE-3", "on-chip SRAM", VIOLET), ("Groq LPU v1", "on-chip SRAM", VIOLET),
                              ("Apple M5 Max", "laptop memory", MUTED)):
        x, y = plot.at(*CHIPS[name])
        page.dot(x, y, color, 5)
        page.text(x + 14, y, name, SMALL, INK)
        page.text(x + 14, y - 23, kind, BODY, color)
        if name == "Groq LPU v1":
            page.text(x + 14, y + 21, "174 chips to hold the model", SMALL, HOT)

    # The four HBM chips are close together, so each name hangs on a stalk, the leftmost one highest.
    for i, name in enumerate(list(CHIPS)[:4]):
        x, y = plot.at(*CHIPS[name])
        top = 206 + 23 * i
        page.line([(x, y), (x, top)], tint(PRIMARY, 0.6), 1.2)
        page.text(x + 8, top + 5, name, SMALL, INK)
        page.dot(x, y, PRIMARY, 5)
        if i == 0:
            page.text(x + 8, top - 18, "HBM", BODY, PRIMARY)
    return page
