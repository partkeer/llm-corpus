"""Diagrams for theory/07-evaluation/intrinsic-metrics.md."""

import math

from common.diagram import *

TOKENS, WINDOW = 24, 8             # the made-up text and context window of the second diagram


def one_loss_many_units():
    """DT82: one total surprise, divided by four different counts, gives every metric in the note's table."""
    # A made-up text. The rest follows from the note's formulas.
    total, tokens, words, characters, size = 1000, 500, 375, 2000, 2100
    nats = [total / count for count in (tokens, words, characters, size)]
    per_token, per_word, per_character, per_byte = nats
    bits_per_byte = per_byte / math.log(2)
    metrics = [("bits per token", per_token / math.log(2)), ("perplexity", math.exp(per_token)),
               ("word perplexity", math.exp(per_word)), ("bits per character", per_character / math.log(2)),
               ("bits per byte", bits_per_byte), ("compression ratio", bits_per_byte / 8)]
    # The note: one nat is about 1.44 bits, and perplexity is the exponential of the loss.
    assert f"{metrics[0][1] / per_token:.2f}" == "1.44" and math.isclose(math.log(metrics[1][1]), per_token)

    page = Page(height=408)
    top, pitch, tall = 56, 54, 38                             # the first row, the step between rows, a box
    middle = [top + pitch * row + tall / 2 for row in range(5)]
    middle.append(middle[4] + pitch + 20)                     # more room for the last arrow and its label
    columns = [Box(24, 0, 100, 0), Box(148, 0, 168, 0), Box(340, 0, 106, 0), Box(518, 0, 258, 0)]
    count_at, share_at, metric_at = columns[1:]
    for column, heading in zip(columns, ("one text", "its length", "per unit", "the metric")):
        page.text(column.cx, 30, heading, SMALL, MUTED, "center")

    metric = dict(color=PRIMARY, fill=tint(PRIMARY, 0.14))      # the look of the total and of every metric
    whole = page.box(24, top, 100, middle[4] + tall / 2 - top, **metric)
    page.text(whole.cx, whole.cy - 13, "total\nsurprise", BODY, INK, "center")
    page.text(whole.cx, whole.cy + 28, f"{total:,} nats", SMALL, INK, "center")
    results = []
    for y, (name, value) in zip(middle, metrics):
        box = page.box(metric_at.x, y - tall / 2, metric_at.w, tall, **metric)
        page.text(box.x + 12, y, name, BODY)
        page.text(box.x2 - 12, y, f"{value:.2f}" if value > 0.1 else f"{value:.1%}", SMALL, INK, "right")
        results.append(box)

    # Each row: divide by a count, then change the unit. The first count leads to two metrics.
    rows = [((middle[0] + middle[1]) / 2, "tokens", tokens, per_token), (middle[2], "words", words, per_word),
            (middle[3], "characters", characters, per_character), (middle[4], "bytes", size, per_byte)]
    for y, unit, count, share in rows:
        divide = page.box(count_at.x, y - tall / 2, count_at.w, tall, f"÷ {count:,} {unit}", HOT, tint(HOT, 0.14),
                          SMALL)
        page.arrow([(whole.x2, y), divide.left])
        if unit == "tokens":
            each = page.box(share_at.x, top, share_at.w, pitch + tall, **metric)
            page.text(each.cx, y - 13, "loss", BODY, INK, "center")
            page.text(each.cx, y + 13, f"{share:.2f} nats", SMALL, INK, "center")
        else:
            each = page.box(share_at.x, y - tall / 2, share_at.w, tall, f"{share:.2f} nats", size=SMALL)
        page.arrow([divide.right, each.left])
    for y, change in zip(middle, ("÷ ln 2", "exp", "exp", "÷ ln 2", "÷ ln 2")):
        page.arrow([(share_at.x2, y), (metric_at.x, y)])
        page.text((share_at.x2 + metric_at.x) / 2 - 4, y - 13, change, SMALL, MUTED, "center")
    page.arrow([results[4].bottom, results[5].top])
    page.text(results[4].cx + 14, (middle[4] + middle[5]) / 2, "÷ 8", SMALL, MUTED)
    return page


def windows_and_stride():
    """DT83: the same 24 tokens scored in three ways, and what one of them can see each time."""
    marked = 16                                                # the token to follow, counting from 0
    context_only = tint(MUTED, 0.5)
    recipes = [("separate chunks", WINDOW), ("sliding, step 1", 1), ("sliding, step 4", 4)]
    page = Page(height=510)
    left, cell_w, cell_h = 236, (WIDTH - MARGIN - 236) / TOKENS, 13
    page.text(MARGIN, 24, f"a text of {TOKENS} tokens, a window of {WINDOW}, one row per pass", SMALL, MUTED)
    page.key(left, 50, [(PRIMARY, "scored"), (MUTED, "context only"), (HOT, f"token {marked + 1}, scored")])

    y, summary = 72, []
    for name, step in recipes:
        rows, scored_before = [], 0
        for start in range(0, TOKENS - WINDOW + 1, step):
            end = start + WINDOW
            rows.append([None if not start <= t < end else context_only if t < scored_before else
                         HOT if t == marked else PRIMARY for t in range(TOKENS)])
            if scored_before <= marked < end:
                context = marked - start
            scored_before = end
        assert scored_before == TOKENS and sum(row.count(HOT) for row in rows) == 1
        summary.append((len(rows), context))
        height = max(cell_h * len(rows), 64)
        grid = page.grid(left, y + (height - cell_h * len(rows)) / 2, rows, cell_w, cell_h)
        page.text(MARGIN, grid.cy - 24, name, BODY)
        page.text(MARGIN, grid.cy, f"{len(rows)} passes", SMALL, MUTED)
        page.text(MARGIN, grid.cy + 22, f"token {marked + 1} sees {context}", SMALL, HOT)
        y += height + 26
    assert summary == [(3, 0), (17, 7), (5, 4)]
    return page
