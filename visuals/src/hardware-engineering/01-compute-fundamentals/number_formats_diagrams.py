"""Diagrams for hardware-engineering/01-compute-fundamentals/number-formats.md."""

import numpy as np

from common.diagram import *


def bit_layouts():
    """DH4: seven number formats with one cell per bit, and what the bits buy."""
    # Name, exponent bits, fraction bits, largest value, and the relative step of the note as a percentage.
    formats = [("FP32", 8, 23, "3.4 × 10³⁸", "0.00001%"), ("BF16", 8, 7, "3.4 × 10³⁸", "0.8%"),
               ("FP16", 5, 10, "65,504", "0.1%"), ("FP8 E4M3", 4, 3, "448", "13%"), ("FP8 E5M2", 5, 2, "57,344", "25%"),
               ("FP4 E2M1", 2, 1, "6", "50%"), ("INT8", 0, 7, "127", "always 1")]
    for name, exponent, fraction, largest, step in formats[:-1]:
        # With e exponent bits, the largest power of two is 2^(e-1) - 1. The two smallest formats use one more,
        # because they do not set the top exponent aside, and E4M3 gives up its last value to NaN.
        whole = name in ("FP8 E4M3", "FP4 E2M1")
        power, lost = 2 ** (exponent - 1) - 1 + whole, 1 + (name == "FP8 E4M3")
        value = (2 - lost * 2.0 ** -fraction) * 2.0 ** power
        assert (f"{value:.1e}" == "3.4e+38") if "×" in largest else (f"{value:,.0f}" == largest)
        assert math.isclose(100 * 2 ** -fraction, float(step[:-1]), rel_tol=0.2)

    page = Page(height=430)
    left, cell, tall, pitch, top = 120, 13.75, 30, 54, 50
    range_at, step_at = 676, WIDTH - MARGIN              # the right-hand edges of the two columns of numbers
    page.text(left + cell, 26, "sign", SMALL, MUTED, "right")
    page.text(left + 5 * cell, 26, "exponent", SMALL, HOT, "center")
    page.text(left + 20.5 * cell, 26, "fraction", SMALL, PRIMARY, "center")
    page.text(range_at, 26, "largest", SMALL, HOT, "right")
    page.text(step_at, 26, "step", SMALL, PRIMARY, "right")

    for i, (name, exponent, fraction, largest, step) in enumerate(formats):
        y = top + i * pitch
        colors = [MUTED] + [HOT] * exponent + [PRIMARY if exponent else VIOLET] * fraction
        bits = page.grid(left, y, [colors], cell, tall)
        page.text(MARGIN, y + 5, name, BODY)
        page.text(MARGIN, y + 26, f"1 + {exponent} + {fraction}" if exponent else f"1 + {fraction}", SMALL, MUTED)
        page.text(range_at, bits.cy, largest, SMALL, INK, "right")
        page.text(step_at, bits.cy, step, SMALL, INK, "right")
        if name == "BF16":
            page.box(bits.x2 + 2, y, 16 * cell - 2, tall, "16 bits cut off", MUTED, None, SMALL, MUTED, radius=0,
                     dashed=True)
        if name == "INT8":
            page.text(bits.x2 + 12, bits.cy, "a whole number", SMALL, VIOLET)
    return page


def scale_per_block():
    """DH5: 32 numbers rounded to a 4-bit float, with one shared scale and with one scale per block of 16."""
    # The numbers, the rounding and the errors are those of block 6 of the note's code.
    values = np.random.default_rng(0).normal(size=32)
    values[:16] *= 0.05
    magnitudes = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    steps = np.array(sorted({sign * m for m in magnitudes for sign in (1, -1)}))

    def stored(block):
        scale = np.abs(block).max() / 6
        return steps[np.abs(block[:, None] / scale - steps).argmin(axis=1)] * scale

    small, large = slice(0, 16), slice(16, 32)
    shared = stored(values)
    separate = np.concatenate([stored(values[small]), stored(values[large])])
    errors = [np.linalg.norm(y[small] - values[small]) / np.linalg.norm(values[small]) for y in (shared, separate)]
    assert [f"{e:.2f}" for e in errors] == ["0.68", "0.09"]
    lost = int((shared[small] == 0).sum())

    page = Page(height=450)
    wide, tall, zoom = 322, 132, 10
    lefts = (MARGIN + 40, WIDTH - MARGIN - wide)
    page.text(lefts[0], 24, f"the small half, drawn {zoom} times taller", SMALL, MUTED)
    page.text(lefts[1], 24, "the large half", SMALL, MUTED)
    for top, name, rounded, error in ((84, "one scale for all 32 numbers", shared, errors[0]),
                                      (274, "one scale for each half", separate, errors[1])):
        page.text(MARGIN, top - 24, name, BODY)
        for left, half, limit in ((lefts[0], small, 1.45 / zoom), (lefts[1], large, 1.45)):
            wiped = half is small and rounded is shared
            tick = 1 / zoom if half is small else 1
            plot = page.plot(left, top, wide, tall, (0, 16), (-limit, limit), yticks=[-tick, 0, tick])
            for i, (before, after) in enumerate(zip(values[half], rounded[half])):
                for start, value, color in ((0.08, before, tint(MUTED, 0.75)), (0.5, after, HOT if wiped else PRIMARY)):
                    (x, y), (_, zero) = plot.at(i + start, value), plot.at(i, 0)
                    if value == 0:  # a thin mark, centred on the line, so that a zero can be seen
                        y, zero = zero - 1, zero + 1
                    page.box(x, min(y, zero), 8, max(abs(y - zero), 1), None, None, color, radius=0)
            if half is small:
                note = f"{lost} of 16 become 0\nerror {error:.2f}" if wiped else f"error {error:.2f}"
                page.text(left + wide, top + 14 + 9 * wiped, note, SMALL, HOT if wiped else PRIMARY, "right")
    page.key(lefts[0], 424, [(MUTED, "before rounding"), (PRIMARY, "after rounding")])
    return page
