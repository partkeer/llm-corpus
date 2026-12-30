"""Diagrams for theory/08-safety/watermarking-and-provenance.md."""

from common.diagram import *


def where_each_check_acts():
    """DT104: the life of a text from left to right, where each approach acts, and what defeats it."""
    page = Page(height=400)
    stages, x = {}, 186
    for name in ("generated", "saved", "shared", "edited", "checked"):
        stages[name] = page.box(x, 24, 98, 38, name)
        x += 98 + 25
    boxes = list(stages.values())
    for before, after in zip(boxes, boxes[1:]):
        page.arrow([before.right, after.left])
    for box in boxes:
        page.line([(box.cx, box.y2 + 10), (box.cx, 376)], tint(MUTED, 0.3), 1)

    def row(y, name, acts, does, fails, reason, align="center"):
        """One approach: a dot where it acts, a line for as long as it lasts, and a cross where it is defeated."""
        start, stop, end = stages[acts].cx, stages[fails].cx, boxes[-1].cx
        page.text(MARGIN, y, name, BODY)
        page.line([(start, y), (stop - 12, y)], PRIMARY, 4)
        if stop < end:
            page.line([(stop + 12, y), (end - 4, y)], tint(MUTED, 0.7), dashed=True)
        page.dot(start, y, HOT, 8)
        page.cross(stop, y, size=14)
        page.text(start, y + 26, does, SMALL, HOT, "center", backed=True)
        page.text(boxes[-1].x2 if align == "right" else stop, y + 26, reason, SMALL, BAD, align, backed=True)

    row(106, "watermark", "generated", "plants a pattern", "edited", "rewriting")
    row(182, "provider's log", "generated", "stores a copy", "checked", "another provider's text", "right")
    row(258, "signed metadata", "saved", "signs a record", "shared", "copy-paste")
    y, last = 334, boxes[-1]
    page.text(MARGIN, y, "detector", BODY)
    page.line([(last.x + 14, y), (last.x2 - 26, y)], PRIMARY, 4)
    page.dot(last.x + 14, y, HOT, 8)
    page.cross(last.x2 - 14, y, size=14)
    page.text(last.x - 6, y, "guesses from the text", SMALL, HOT, "right", backed=True)
    page.text(last.x2, y + 26, "often wrong", SMALL, BAD, "right", backed=True)
    return page


def one_edit_three_scores():
    """DT105: every run of three tokens that gives a score, the runs one edit spoils, and the total effect."""
    # The hash covers two earlier tokens, as in the note's script, so each score needs a run of three.
    words = ["the", "river", "rose", "after", "a", "month", "of", "heavy", "rain", "in", "May"]
    replaced = words.index("month")
    spoilt = [end for end in range(2, len(words)) if end - 2 <= replaced <= end]
    assert len(spoilt) == 3 and f"{0.8 ** 3:.0%}" == "51%"

    page = Page(height=408)
    gap = 5
    w = (WIDTH - 2 * MARGIN - gap * (len(words) - 1)) / len(words)
    top, row, step = 58, 116, 38
    left, foot = MARGIN + replaced * (w + gap), row + 3 * step - 4
    # The column under the replaced token.
    page.wash([(left, top), (left + w, top), (left + w, foot), (left, foot)], tint(HOT, 0.22))
    tokens = page.strip(MARGIN, top, 38, [(word, HOT if i == replaced else MUTED, w) for i, word in enumerate(words)],
                        gap)
    page.text(tokens[replaced].cx, 34, "was “week”", SMALL, HOT, "center")

    # The runs, in three rows so that they do not cover each other. A run gives the score of its last token.
    for end in range(2, len(words)):
        run = span(tokens[end - 2], tokens[end])
        y = row + (end - 2) % 3 * step
        lost = end in spoilt
        page.box(run.x, y, run.w, 28, None, MUTED if lost else PRIMARY, None if lost else tint(PRIMARY, 0.14),
                 dashed=lost, radius=4)
        page.text(run.x + 12, y + 14, f"score of “{words[end]}”", SMALL, INK)
        (page.cross if lost else page.tick)(run.x2 - 16, y + 14)

    # The note's block C, green list: the average score of texts of 200 tokens.
    page.text(MARGIN, 268, "average z-score of a 200-token text", BODY)
    x, scale = 160, (WIDTH - MARGIN - 160) / 9.9
    for y, name, score in ((290, "unedited", 9.9), (334, "20% replaced", 5.2)):
        page.text(MARGIN, y + 16, name, SMALL, MUTED)
        page.bar(x, y, 32, [(score, f"{score}", PRIMARY)], scale)
    limit = x + 4 * scale
    for start, end, color in ((284, 290, INK), (290, 322, BG), (322, 334, INK), (334, 366, BG), (366, 376, INK)):
        page.line([(limit, start), (limit, end)], color, 2)
    page.text(limit, 388, "flagged above 4", SMALL, INK, "center")
    return page


def detector_base_rates():
    """DT106: 10,000 essays, and the ones that the note's three detectors flag, right and wrong."""
    # Block E of the note's script: name, share of AI essays caught, share of honest ones flagged.
    detectors = [("classifier: catches 26%, 9% false alarms", 0.26, 0.09),
                 ("classifier: catches 90%, 1% false alarms", 0.90, 0.01),
                 ("watermark test, z > 4, catches 90%", 0.90, 0.5 * math.erfc(4 / math.sqrt(2)))]
    counts = [(1000 * hit, 9000 * alarm) for _, hit, alarm in detectors]
    assert [f"{r:.0f} {w:.1f} {w / (r + w):.2%}" for r, w in counts] == [
        "260 810.0 75.70%", "900 90.0 9.09%", "900 0.3 0.03%"]

    page = Page(height=476)
    cell, each = 9, 10                                     # pixels per square, essays per square

    def squares(places, color):
        """Many small squares as one shape. places are their top left corners."""
        side = cell - 1
        corners = (0, 0), (side, 0), (side, side), (0, side), (0, 0)
        page.wash(Path([(x + a, y + b) for x, y in places for a, b in corners],
                       [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY] * len(places)), color)

    # All the essays, 25 squares to a row, with those written with AI at the top.
    top = 78
    crowd = [(MARGIN + i % 25 * cell, top + i // 25 * cell) for i in range(10_000 // each)]
    page.text(MARGIN, 30, "10,000 essays", BODY)
    page.text(MARGIN, 58, "1,000 written with AI", SMALL, PRIMARY)
    squares(crowd[:1000 // each], PRIMARY)
    squares(crowd[1000 // each:], tint(MUTED, 0.55))
    page.text(MARGIN, top + 40 * cell + 16, "9,000 by honest writers", SMALL, MUTED)

    # What each detector flags, filled column by column at the same scale.
    x, deep = 310, 6
    page.text(x, 30, "flagged by each detector", BODY)
    page.text(x, 58, "one square is 10 essays", SMALL, MUTED)
    for i, ((name, *_), (right, wrong)) in enumerate(zip(detectors, counts)):
        y = 98 + i * 134
        page.text(x, y, name, SMALL, INK)
        y += 18
        places = [(x + n // deep * cell, y + n % deep * cell) for n in range(round((right + wrong) / each) + 1)]
        caught, flagged = round(right / each), round((right + wrong) / each)
        squares(places[:caught], PRIMARY)
        if flagged > caught:
            squares(places[caught:flagged], HOT)
        else:                                              # less than one essay: a speck of the right area
            side = cell * math.sqrt(wrong / each)
            page.box(places[caught][0] + 3, places[caught][1] + 3, side, side, color=None, fill=HOT, radius=0)
        middle = y + deep * cell / 2
        page.text(x + 190, middle - 11, f"{right:.0f} caught", SMALL, PRIMARY)
        page.text(x + 190, middle + 11, f"{wrong:.0f} accused" if wrong > 1 else f"{wrong:.1f} accused", SMALL, HOT)
        share = wrong / (right + wrong)
        page.text(WIDTH - MARGIN, middle - 11, f"{share:.1%}" if share > 0.01 else f"{share:.2%}", BODY, INK, "right")
        page.text(WIDTH - MARGIN, middle + 11, "of flags wrong", SMALL, MUTED, "right")
    return page
