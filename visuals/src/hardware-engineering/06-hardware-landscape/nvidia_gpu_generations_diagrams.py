"""Diagrams for hardware-engineering/06-hardware-landscape/nvidia-gpu-generations.md."""

from common.diagram import *

# NVIDIA's published figures for one GPU, as in the note's worked example.
# name, year, memory GB, bandwidth TB/s, 16-bit PFLOPS, bits of the narrowest format, its PFLOPS, watts
CHIPS = [
    ("A100", 2020, 80, 2.0, 0.312, 16, 0.312, 400),
    ("H100", 2022, 80, 3.35, 0.99, 8, 1.98, 700),
    ("H200", 2023, 141, 4.8, 0.99, 8, 1.98, 700),
    ("B200", 2024, 186, 8.0, 2.5, 4, 10.0, 1200),
    ("Rubin", 2026, 288, 19.4, 4.0, 4, 35.0, 1800),
]


def six_years_of_growth():
    """DH97: five quantities for five GPUs, each divided by its value for the A100, on a logarithmic axis."""
    names, years, *columns = zip(*CHIPS)
    memory, bandwidth, wide, bits, narrow, power = columns
    page = Page(height=498)
    plot = page.plot(66, 56, 500, 366, (2019.1, 2026), (0.9, 150), yticks={v: f"{v}×" for v in (1, 3, 10, 30, 100)},
                     ylog=True, ylabel="growth since the A100, log scale")
    for name, year in zip(names, years):
        x = plot.at(year, 1)[0]
        page.line([(x, plot.box.y2), (x, plot.box.y2 + 5)])
        page.text(x, plot.box.y2 + 19, name, BODY, INK, "center")
        page.text(x, plot.box.y2 + 40, str(year), SMALL, MUTED, "center")

    # Drawn from the slowest to the fastest. The last number moves a label off its neighbour.
    lines = [("memory size", memory, 3.6, VIOLET, True, 3), ("power", power, 4.5, MUTED, False, -3),
             ("memory bandwidth", bandwidth, 9.7, VIOLET, False, 2), ("16-bit compute", wide, 12.8, PRIMARY, False, -2),
             ("narrowest format", narrow, 112.2, HOT, False, 0)]
    for name, values, printed, color, dashed, nudge in lines:
        growth = [v / values[0] for v in values]
        assert round(growth[-1], 1) == printed
        plot.line(years, growth, color, 3.5 if color == HOT else 2.5, dashed)
        plot.points(years, growth, color, 6 if color == HOT else 4.5)
        y = plot.at(2026, growth[-1])[1] + nudge
        page.text(632, y, f"{growth[-1]:.1f}×", SMALL, color, "right")
        page.text(640, y, name, SMALL, color)
    for year, value, size in zip(years, narrow, bits):
        x, y = plot.at(year, value / narrow[0])
        page.text(x - 6, y - 18, f"{size}-bit", SMALL, HOT, "right")
    return page
