"""Diagrams for hardware-engineering/01-compute-fundamentals/power-and-datacentre-constraints.md."""

from common.diagram import *


def power_path():
    """DH11: the way to the chips of a 1 MW rack at two voltages, with the current as the thickness of the bar."""
    watts, amps_per_pixel = 1_000_000, 500
    amps = {volts: watts / volts for volts in (54, 800)}
    assert [f"{a:,.0f}" for a in amps.values()] == ["18,519", "1,250"]

    page = Page(height=380)
    # Only the bar and the left edge of the rack differ. At 54 V the first converter is inside the rack.
    for y, volts, when, rack_x in ((24, 54, "as today", 152), (214, 800, "as planned", 328)):
        page.text(MARGIN, y, f"{volts} volts, {when}", BODY, INK)
        rack = page.box(rack_x, y + 18, WIDTH - MARGIN - rack_x, 122, dashed=True)
        page.text(rack.x2 - 14, rack.y + 20, "1 MW rack", SMALL, MUTED, "right")
        middle = rack.y + 72
        supply, first, last, chips = [
            page.box(x, middle - 28, w, 56, label, color, fill)
            for x, w, label, color, fill in (
                (MARGIN, 96, "building\nsupply", MUTED, None), (184, 112, f"convert\nto {volts} V", MUTED, None),
                (556, 104, "convert\ndown", MUTED, None),
                (694, 66, "chips", PRIMARY, tint(PRIMARY, 0.14)))]
        page.arrow([supply.right, first.left])
        page.arrow([last.right, chips.left])

        # The bar that carries the full megawatt, as thick as its current.
        thick = amps[volts] / amps_per_pixel
        page.box(first.x2, middle - thick / 2, last.x - first.x2, thick, color=None, fill=HOT, radius=0)
        inside = thick > 20
        page.text((first.x2 + last.x) / 2, middle if inside else middle - 18, f"{amps[volts]:,.0f} amps", BODY,
                  BG if inside else HOT, "center")
        page.text((first.x2 + last.x) / 2, middle + 34, "thickness shows current" if inside else "same scale", SMALL,
                  MUTED, "center")
    return page


def energy_boundaries():
    """DH12: four boundaries around one request, filled in with Google's figures for its median text prompt."""
    total_wh = 0.24
    # Shares of the total from figure 3 of Elsworth et al. (2025), from the innermost box outwards.
    parts = [("accelerator only", "chips at work", 58), ("whole machine", "CPU and memory", 24),
             ("idle capacity", "machines kept ready", 10), ("site overhead", "cooling and power conversion", 8)]
    assert sum(share for *_, share in parts) == 100

    page = Page(height=350)
    band, step = 64, 14
    counted = 100
    for depth, (name, adds, share) in enumerate(reversed(parts)):
        # The width is the energy counted so far. Each box starts a little further in than the one around it.
        x, y = MARGIN + step * depth, 24 + band * depth
        w = counted / 100 * (WIDTH - 2 * MARGIN)
        h = 350 - 22 - step * depth - y
        page.box(x, y, w, h, color=tint(PRIMARY, 0.45 + 0.18 * depth), radius=0,
                 fill=tint(PRIMARY, 0.05 + 0.07 * depth))
        page.line([(x + w, y), (x + w, y + h)], HOT, 3)
        left = MARGIN + step * 3 + 16
        page.text(left, y + 22, name if counted == share else "+ " + name, BODY, INK)
        page.text(left, y + 45, f"{adds}, {share}%", SMALL, tint(INK, 0.7))
        page.text(x + w - 12, y + 22, f"{total_wh * counted / 100:.2f} Wh", BODY, HOT, "right")
        counted -= share
    return page
