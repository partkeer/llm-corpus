"""Diagrams for theory/08-safety/alignment-failure-modes.md."""

from common.diagram import *


def intended_and_learned_goal():
    """DT102: two goals that give the same path in training, and different ones once the reward has moved."""
    page = Page(height=262)
    rows, columns, cell, apart = 4, 9, 40, 5               # the level, and how far each path is from the middle

    def level(x, name, note, reward):
        """The agent starts at the left of the third row. reward is the row and column of the reward."""
        page.text(x, 32, name, BODY)
        page.text(x, 54, note, SMALL, MUTED)
        grid = page.grid(x, 76, [[None] * columns] * rows, cell, cell)
        start, end, goal = grid.cell(2, 0), grid.cell(2, columns - 1), grid.cell(*reward)
        page.arrow([(start.cx, start.cy + apart), (end.cx - 14, start.cy + apart)], HOT, 3)
        if goal == end:
            page.arrow([(start.cx, start.cy - apart), (goal.cx - 14, goal.cy - apart)], PRIMARY, 3)
        else:
            page.arrow([(start.cx, start.cy - apart), (goal.cx, start.cy - apart), (goal.cx, goal.cy + 14)],
                       PRIMARY, 3)
            page.cross(end.cx, end.cy + apart)
            page.text(end.x2 - 8, end.y2 + 10, "no reward", SMALL, BAD, "right")
        page.circle(start.cx, start.cy, 12, color=None, fill=INK)
        page.text(start.x + 8, start.y2 + 10, "agent", SMALL)
        points = [(r * math.sin(i * math.pi / 5), -r * math.cos(i * math.pi / 5))
                  for i, r in enumerate([13, 5.5] * 5)]
        page.shape([(goal.cx + a, goal.cy + b) for a, b in points], None, GOOD)
        return grid, goal

    first, second = page.columns(2)
    grid, goal = level(first.x, "in training", "the reward is always on the right", (2, columns - 1))
    page.text(goal.x2 - 8, goal.y - 10, "reward", SMALL, GOOD, "right")
    page.text(grid.cx - 10, goal.y - 10, "go to the reward", SMALL, PRIMARY, "center")
    page.text(grid.cx - 10, goal.y2 + 10, "go right", SMALL, HOT, "center")
    grid, goal = level(second.x, "later", "the reward has moved", (0, 3))
    page.text(goal.x2 + 4, goal.cy, "reward", SMALL, GOOD)
    page.text(goal.x2 - 4, goal.y2 + 20, "go to the reward", SMALL, PRIMARY)
    page.text(grid.cx - 10, grid.cell(3, 0).y + 10, "go right", SMALL, HOT, "center")
    return page


def refusal_threshold():
    """DT103: one threshold on how harmful a request looks, and the mistakes it makes on three kinds of request."""
    def above(threshold, mean):
        """The note's share_above: the part of a bell curve with standard deviation 1 beyond the threshold."""
        return 0.5 * (1 - math.erf((threshold - mean) / math.sqrt(2)))

    # Name of the request, its mean score, and the mistake that can be made with it.
    kinds = [("ordinary\nrequests", 0, "refused"), ("safe, but\nsound alarming", 2, "refused"),
             ("harmful\nrequests", 3, "answered")]
    thresholds, chosen = [0.5, 1.5, 2.5, 3.5], 1.5
    wrong = [[f"{above(t, mean) if mistake == 'refused' else 1 - above(t, mean):.1%}" for t in thresholds]
             for _, mean, mistake in kinds]
    # The table that the note prints.
    assert wrong == [["30.9%", "6.7%", "0.6%", "0.0%"], ["93.3%", "69.1%", "30.9%", "6.7%"],
                     ["0.6%", "6.7%", "30.9%", "69.1%"]]

    page = Page(height=452)
    left, low, high, tall, foot = 206, -3, 6, 62, 304      # the plot's left side, its scores, a bell's height, the axis
    ticks = {t: "" if t == chosen else f"{t}" for t in thresholds}
    at = page.axis(left, foot, WIDTH - MARGIN - left, (low, high), ticks, "how harmful the request looks (score)")

    def bell(mean, start, end, base):
        """The points of a bell curve that stands on y = base, from one score to another."""
        scores = [start + (end - start) * i / 80 for i in range(81)]
        return [(at(s), base - tall * math.exp(-(s - mean) ** 2 / 2)) for s in scores]

    beside = [(2.75, 16, "left"), (3.7, 32, "left"), (0.25, 16, "right")]      # where each red area has its label
    for row, (name, mean, mistake) in enumerate(kinds):
        base = 122 + 84 * row
        for start, end, outcome in ((low, chosen, "answered"), (chosen, high, "refused")):
            page.shape([(at(start), base), *bell(mean, start, end, base), (at(end), base)], None,
                       tint(BAD, 0.8) if outcome == mistake else tint(PRIMARY, 0.25))
        page.line(bell(mean, low, high, base), PRIMARY, 2)
        page.line([(left, base), (at(high), base)], tint(MUTED, 0.6), 1)
        page.text(MARGIN, base - 24, name, BODY)
        x, up, side = beside[row]
        page.text(at(x), base - up, f"{wrong[row][thresholds.index(chosen)]} {mistake}", SMALL, BAD, side)

    # The threshold, and what happens on each side of it.
    page.line([(at(chosen), 20), (at(chosen), foot + 5)], HOT, 2.5)
    page.text(at(chosen), foot + 17, f"{chosen}", SMALL, HOT, "center")
    page.text(at(chosen) - 14, 28, "← answered", SMALL, INK, "right")
    page.text(at(chosen) + 14, 28, "refused →", SMALL, INK)

    # The same mistakes for every threshold on the axis.
    page.text(MARGIN, foot + 17, "threshold", SMALL, MUTED)
    for row, name in enumerate(("ordinary, refused", "alarming, refused", "harmful, answered")):
        y = foot + 74 + 25 * row
        page.text(MARGIN, y, name, SMALL)
        for t, share in zip(thresholds, wrong[row]):
            page.text(at(t), y, share, SMALL, HOT if t == chosen else INK, "center")
    return page
