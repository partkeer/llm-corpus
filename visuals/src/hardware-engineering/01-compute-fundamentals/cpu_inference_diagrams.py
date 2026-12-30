"""Diagrams for hardware-engineering/01-compute-fundamentals/cpu-inference.md."""

from common.diagram import *


def vector_lanes():
    """DH9: how many multiplications one instruction does in ordinary code, VNNI and AMX, drawn as areas to scale."""
    pair = 3                                    # one multiplication is a square of 3 x 3 pixels
    vnni_pairs, results = 64, 16                # VNNI: 64 pairs of bytes. AMX: 16 x 16 results of 64 pairs each.
    block = 8 * pair                            # 64 pairs make a block of 8 x 8
    assert 8 * 8 == vnni_pairs and results * results * vnni_pairs == 16_384

    page = Page(height=470)
    page.text(MARGIN, 24, "area shows multiplications", SMALL, MUTED)

    # One instruction of each kind, on one scale.
    page.box(MARGIN, 72, pair, pair, None, None, INK, radius=0)
    page.text(72, 64, "ordinary code", BODY)
    page.text(72, 86, "1 pair", SMALL)
    vnni = page.box(MARGIN, 124, block, block, None, None, HOT, radius=0)
    page.text(72, 126, "VNNI", BODY)
    page.text(72, 148, "64 pairs", SMALL, HOT)
    rows = [[tint(PRIMARY, 0.6)] * results for _ in range(results)]
    rows[0][0] = HOT
    amx = page.grid(WIDTH - MARGIN - results * block, 62, rows, block, block)
    page.text(amx.x, 24, "AMX", BODY)
    page.text(amx.x, 46, "16 × 16 results", SMALL, PRIMARY)
    page.text(amx.x2, 24, "16,384 pairs", BODY, PRIMARY, "right")

    # The VNNI block again, six times larger: each group of 2 x 2 pairs is added into one total.
    pairs = page.grid(MARGIN, 250, [[HOT] * 8 for _ in range(8)], 18, 18)
    for i in (2, 4, 6):
        page.line([(pairs.x + 18 * i, pairs.y), (pairs.x + 18 * i, pairs.y2)], BG, 4)
        page.line([(pairs.x, pairs.y + 18 * i), (pairs.x2, pairs.y + 18 * i)], BG, 4)
    for x, wide in ((vnni.x, pairs.x), (vnni.x2, pairs.x2)):
        page.line([(x, vnni.y2 + 4), (wide, pairs.y - 4)], dashed=True)
    totals = page.grid(pairs.x2 + 36, pairs.y, [[tint(INK, 0.55)] * 4 for _ in range(4)], 36, 36)
    page.arrow([(pairs.x2 + 4, pairs.cy), (totals.x - 4, pairs.cy)], INK, 2)
    page.text(pairs.cx, pairs.y2 + 20, "64 pairs", SMALL, HOT, "center")
    page.text(totals.cx, pairs.y2 + 20, "16 totals", SMALL, INK, "center")
    page.text((pairs.x + totals.x2) / 2, pairs.y2 + 44, "added in fours", SMALL, MUTED, "center")
    page.text(132, 200, "enlarged 6 times", SMALL, MUTED)
    return page
