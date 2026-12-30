"""Diagrams for theory/08-safety/memorisation-and-privacy.md."""

from common.diagram import *


def generate_and_rank():
    """DT98: samples placed by how much they surprise two models, and the corner that the attack reads first."""
    # Each sample is (surprise of the big model, surprise of the reference). All of them are placed by hand.
    ordinary = [(3.2, 3.6), (3.7, 3.3), (3.9, 4.4), (4.3, 4.0), (4.5, 5.0), (4.9, 4.5), (5.0, 5.6), (5.3, 5.1),
                (5.6, 6.1), (5.8, 5.4), (6.0, 6.6), (6.2, 6.0), (6.5, 6.4), (6.6, 7.2), (6.9, 6.7), (7.1, 7.6),
                (7.4, 7.1), (7.6, 8.0), (7.9, 7.7), (8.2, 8.6), (8.5, 8.2), (8.8, 9.1), (4.1, 5.5), (5.2, 6.9)]
    repetitive = [(0.7, 0.9), (1.1, 0.7), (1.0, 1.5), (1.5, 1.2), (1.6, 1.8), (2.0, 1.5), (2.1, 2.2)]
    false_alarms = [(3.0, 7.1), (4.1, 8.5), (3.5, 7.7)]
    memorised = [(0.6, 5.6), (1.0, 6.7), (1.6, 6.2), (0.7, 7.7), (2.0, 7.5), (1.4, 8.1)]
    gap = 3.6                                              # how much harder it must be for the reference
    assert all(y - x > gap for x, y in memorised + false_alarms)
    assert all(y - x < gap for x, y in ordinary + repetitive)

    page = Page(height=470)
    plot = page.plot(84, 54, 692, 350, (0, 10), (0, 10), xticks={0.5: "low", 9.5: "high"},
                     yticks={0.5: "low", 9.5: "high"}, xlabel="surprise of the big model",
                     ylabel="surprise of the reference")
    corner = [plot.at(0, gap), plot.at(0, 10), plot.at(10 - gap, 10)]
    page.shape(corner, None, tint(HOT, 0.12))
    page.line([corner[0], corner[2]], HOT, dashed=True)
    page.line(corner[:2])
    plot.line([0, 10], [0, 10], tint(MUTED, 0.7), 1.5, dashed=True)
    for samples, color in ((ordinary, PRIMARY), (repetitive, PRIMARY), (false_alarms, PRIMARY), (memorised, HOT)):
        plot.points(*zip(*samples), color, 5.5)
    page.text(corner[2][0], plot.box.y - 20, "inspected first", SMALL, HOT, "right")
    page.text(*plot.at(0.35, 9.2), "memorised text\neasy only for the big model", SMALL, HOT)
    page.text(*plot.at(2.45, 1.4), "repetitive text\neasy for both", SMALL, PRIMARY)
    page.text(*plot.at(7.2, 5.6), "ordinary text\nequally hard for both", SMALL, PRIMARY)
    return page


def canary_exposure():
    """DT99: how exposed a planted secret is, against how often it was repeated, for the note's four models."""
    # The table printed by the note's worked example: exposure in bits for each number of copies.
    copies = [1, 4, 16, 64]
    most = math.log2(4096)
    ordinary, noise_1, noise_2, never = [6.3, 12, 12, 12], [3.2, 11.0, 12, 12], [2.1, 9.2, 12, 12], [2.1, 1.2, 1.0, 0.8]
    assert most == 12 and noise_2[0] == never[0]

    page = Page(height=466)
    plot = page.plot(64, 50, 712, 350, (0.42, 80), (0, 13), xticks=copies, yticks=[0, 3, 6, 9, 12], xlog=True,
                     xlabel="copies of the secret in the training data (log scale)", ylabel="exposure (bits)")
    plot.hline(most, tint(MUTED, 0.7))
    page.text(plot.box.x + 12, plot.at(1, 12.6)[1], "maximum", SMALL, MUTED)
    plot.line(copies, never, MUTED)
    plot.line(copies, noise_1, VIOLET, 2, dashed=True)
    plot.line(copies, noise_2, VIOLET)
    plot.line(copies, ordinary, PRIMARY)
    top, bottom = plot.at(1, ordinary[0]), plot.at(1, noise_2[0])
    page.arrow([(top[0], top[1] + 8), (bottom[0], bottom[1] - 8)], HOT, 3, head=11)
    page.text(top[0] - 14, (top[1] + bottom[1]) / 2, "noise 2\nhides it", SMALL, HOT, "right")
    for values, color in ((never, MUTED), (noise_1, VIOLET), (noise_2, VIOLET), (ordinary, PRIMARY)):
        plot.points(copies, values, color, 5)
    page.text(*plot.at(0.85, 9.3), "ordinary\ntraining", SMALL, PRIMARY)
    page.text(*plot.at(5.6, 9.2), "privacy noise 1 (dashed)", SMALL, VIOLET)
    page.text(*plot.at(5.6, 8.3), "privacy noise 2", SMALL, VIOLET)
    page.text(*plot.at(8, 2.1), "trained without the secrets", SMALL, MUTED)
    for count in (16, 64):                                 # greedy decoding gives the secret from here on
        page.text(*plot.at(count, 12.6), "recited", SMALL, INK, "center")
    return page


def clip_and_noise():
    """DT100: gradients cut to a fixed length, added up and blurred, with and without the longest one."""
    # One made-up gradient per example, as (length, angle in degrees). A length of 1 is the clip length.
    others = [(1.4, 8), (1.3, 36), (0.7, 66), (0.6, 128), (0.9, 94)]
    longest = (3.6, -35)
    unit = 46                                              # pixels per clip length, the same in all three panels

    def move(start, length, angle):
        """The point that a gradient reaches from a starting point."""
        turn = math.radians(angle)
        return start[0] + length * unit * math.cos(turn), start[1] - length * unit * math.sin(turn)

    def clip(length, angle):
        return min(length, 1), angle

    page = Page(height=344)
    raw, clipped, added = page.columns(3)
    for column, heading, below in ((raw, "raw gradients", "one arrow per example"),
                                   (clipped, "1. clip", "none longer than the circle"),
                                   (added, "2. add, then blur", "noise hides the difference")):
        page.text(column.x, 32, heading, BODY)
        page.text(column.x, 54, below, SMALL, MUTED)

    # The first two panels: every gradient starts at the same point.
    for column, change in ((raw, lambda *gradient: gradient), (clipped, clip)):
        start = (column.x + unit + 2, 170)
        page.circle(*start, unit, color=MUTED, dashed=True)
        if column is clipped:
            page.line([start, move(start, *longest)], tint(HOT, 0.45), 1.5, dashed=True)
        for gradient in others:
            page.arrow([start, move(start, *change(*gradient))], PRIMARY, 2.5)
        page.arrow([start, move(start, *change(*longest))], HOT, 3)
        page.dot(*start, INK, 3)
        page.text(start[0], start[1] + unit + 16, "clip length", SMALL, MUTED, "center")

    # The third: the clipped gradients end to end. The noise is a Gaussian whose spread is one clip length.
    path = [(added.x + 14, 308)]
    for gradient in others:
        path.append(move(path[-1], *clip(*gradient)))
    without, total = path[-1], move(path[-1], *clip(*longest))
    rings = 30
    for centre, color in ((without, PRIMARY), (total, HOT)):
        for ring in range(rings, 0, -1):
            spread = 2.2 * ring / rings
            veil = glass(color, 0.05 * spread * math.exp(-spread ** 2 / 2))
            page.wash(Path.circle(centre, spread * unit), veil)
    for start, end in zip(path, path[1:]):
        page.arrow([start, end], PRIMARY, 2)
    page.arrow([without, total], HOT, 3)
    page.dot(*path[0], INK, 3)
    page.text(without[0] - 20, without[1] - 66, "total without it", SMALL, PRIMARY, "center")
    page.text(total[0] + 48, total[1] + 82, "total with it", SMALL, HOT, "center")
    return page


def unlearning_undone():
    """DT101: two weights that differ until both are rounded, and the knowledge that comes back with them."""
    # Two made-up weights, in units of the 4-bit step. Both are nearest to the same step.
    original, unlearned = 3.30, 2.86
    assert round(original) == round(unlearned) == 3
    kept = {"before": 21, "after": 83}                     # % of the knowledge, averages from Zhang et al. (2024)

    page = Page(height=316)
    left, right = Box(MARGIN, 0, 440, 0), Box(536, 0, 240, 0)
    page.text(left.x, 30, "one weight", BODY)
    page.text(right.x, 30, "knowledge that remains", BODY)
    page.text(right.x, 52, "of what was to be forgotten", SMALL, MUTED)
    rows = {"before": 132, "after": 250}
    for name, y in rows.items():
        page.text(left.x, y - 52, {"before": "after unlearning", "after": "then rounded to 4 bits"}[name], SMALL, MUTED)
        if name == "before":                               # everything in this band rounds to the step in its middle
            band = left.w / 4.8
            page.box(left.x + (2.5 - 0.6) * band, y - 13, band, 26, color=None, fill=tint(MUTED, 0.3), radius=0)
        at = page.axis(left.x, y, left.w, (0.6, 5.4))
        for step in range(1, 6):
            page.line([(at(step), y - 7), (at(step), y + 7)], MUTED, 2)
        page.box(right.x, y - 17, right.w, 34, color=None, fill=tint(MUTED, 0.2), radius=0)
        page.bar(right.x, y - 17, 34, [(kept[name], f"{kept[name]}%", HOT if name == "after" else PRIMARY)],
                 right.w / 100, BODY)
    same = (at(3), rows["after"])
    for value, color in ((original, INK), (unlearned, PRIMARY)):
        page.arrow([(at(value), rows["before"] + 15), (same[0] + (at(value) - same[0]) * 0.3, same[1] - 14)], color)
        page.dot(at(value), rows["before"], color, 7)
    page.dot(*same, HOT, 8)
    page.text(at(unlearned) - 8, rows["before"] - 26, "unlearned", SMALL, PRIMARY, "right")
    page.text(at(original) + 4, rows["before"] - 26, "original", SMALL, INK)
    page.text(same[0], same[1] + 26, "both land here", SMALL, HOT, "center")
    page.bracket(at(4), at(5), rows["after"] + 20, "one 4-bit step")
    return page
