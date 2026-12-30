"""Diagrams for theory/03-training/pretraining-data-pipeline.md."""

import numpy as np

from common.diagram import *


def refinedweb_funnel():
    """DT35: how much of Common Crawl is left after each step that made RefinedWeb."""
    # The kept shares printed in the chart of Figure 2, https://arxiv.org/pdf/2306.01116
    counted = {
        "counted in documents": [("Common Crawl", 100), ("URL filter", 97.76), ("text extraction", 96.31),
                                 ("language filter", 47.51)],
        "counted in tokens": [("repetition", 35.97), ("document filter", 30.15), ("line filter", 23.34),
                              ("fuzzy duplicates", 14.50), ("exact duplicates", 11.67)],
    }
    left, pitch, tall = 256, 32, 22                        # start of the bars, row spacing, bar height
    scale = (WIDTH - MARGIN - 20 - left) / 100             # pixels per percentage point

    page = Page(height=440)
    y, before = 24, 100
    for unit, steps in counted.items():
        page.text(MARGIN, y, unit, SMALL, MUTED)
        y += 28
        for name, kept in steps:
            page.text(MARGIN, y, name, BODY)
            page.text(left - 14, y, "100%" if kept == 100 else f"{kept:.2f}%", align="right")
            page.bar(left, y - tall / 2, tall, [(kept, "", PRIMARY)], scale)
            if kept < before:                              # what this step took away
                biggest = name == "language filter"
                page.bar(left + kept * scale, y - tall / 2, tall,
                         [(before - kept, "removed: not English" if biggest else "",
                           HOT if biggest else tint(MUTED, 0.45))], scale)
            if name == "repetition":
                page.text(left + before * scale + 10, y, "removed by this step", SMALL, MUTED)
            before = kept
            y += pitch
        y += 12
    page.axis(left, y - 16, 100 * scale, (0, 100), {v: f"{v}%" for v in range(0, 101, 25)},
              "share of Common Crawl kept")
    return page


def minhash_buckets():
    """DT36: two pages that differ by one word, their MinHash signatures, and the chance of being flagged."""
    shared_start = "the quick brown fox jumps over the lazy dog near the".split()
    shared_end = ("river bank then it trots home along the muddy path through the quiet village "
                  "to sleep beside a warm fire until the early morning").split()
    first, second = shared_start + shared_end, shared_start + ["old"] + shared_end

    # The note's settings: 5-word shingles and 112 hash functions in 14 buckets of 8.
    def shingles(words):
        return {" ".join(words[i:i + 5]) for i in range(len(words) - 4)}

    def flagged(s):
        return 1 - (1 - s ** 8) ** 14

    a, b = shingles(first), shingles(second)
    pieces = sorted(a | b)
    similarity = len(a & b) / len(pieces)
    assert (len(first), len(a & b), len(pieces), similarity) == (35, 27, 36, 0.75)
    assert [f"{flagged(s):.0%}" for s in (0.5, 0.75, 0.8)] == ["5%", "77%", "92%"]

    # Each hash function gives every shingle a random number. A page's minimum is the smallest among its own.
    numbers = np.random.default_rng(0).random((112, len(pieces)))
    minimums = [np.where([p in page_set for p in pieces], numbers, 1).argmin(axis=1) for page_set in (a, b)]
    agree = (minimums[0] == minimums[1]).reshape(14, 8)
    full = agree.all(axis=1)

    page = Page(height=480)
    # The two pages, word by word, with a gap where the first one lacks a word.
    x, words = MARGIN, []
    for word in shared_start + ["old"] + shared_end[:4]:
        wide = text_width(word) + 10
        extra = word == "old"
        page.strip(x, 24, 28, [("" if extra else word, None if extra else MUTED, wide)])
        words += page.strip(x, 58, 28, [(word, VIOLET if extra else MUTED, wide)])
        x += wide + 3
    page.text(x + 4, 38, "…")
    page.text(x + 4, 72, "…")
    page.bracket(words[0].x, words[4].x2, 96, "one shingle: 5 words")
    page.text(WIDTH - MARGIN, 113, f"{len(a & b)} of {len(pieces)} shingles in both: similarity {similarity}",
              SMALL, INK, "right")

    # The two signatures laid over each other: one column per bucket, one cell per minimum.
    top, wide, tall, step = 224, 20, 22, 24
    buckets = []
    for c in range(14):
        color = HOT if full[c] else PRIMARY
        buckets.append(page.grid(MARGIN + c * step, top, [[color if same else None] for same in agree[c]], wide, tall))
    whole = span(buckets[0], buckets[-1])
    page.arrow([(whole.cx, 134), (whole.cx, 176)])
    page.text(whole.cx + 14, 154, "112 hash functions", SMALL, MUTED)
    page.text(whole.cx, 198, "14 buckets of 8 minimums", SMALL, INK, "center")
    matches = [bucket for bucket, all_same in zip(buckets, full) if all_same]
    page.bracket(matches[0].x, matches[-1].x2, whole.y2 + 12, color=HOT)
    page.text(whole.x2, whole.y2 + 30, "whole bucket the same: flagged", SMALL, HOT, "right")
    for x, color, meaning in ((whole.x, PRIMARY, "same minimum"), (whole.x + 160, tint(INK, 0.06), "different")):
        page.box(x, whole.y2 + 52, 12, 12, None, tint(MUTED, 0.6), color, radius=0, width=1)
        page.text(x + 20, whole.y2 + 58, meaning, SMALL, MUTED)

    # How likely one full bucket is, for every similarity.
    plot = page.plot(480, top, 280, whole.h, (0, 1), (0, 1), xticks=[0, 0.25, 0.5, 0.75, 1],
                     yticks={0: "0%", 0.5: "50%", 1: "100%"}, xlabel="similarity", ylabel="chance of being flagged")
    plot.curve(flagged, 0, 1)
    for s in (0.5, 0.75, 0.8):
        plot.points([s], [flagged(s)])
        x, y = plot.at(s, flagged(s))
        name = "these two: " if s == similarity else ""
        page.text(x - 10, y - 8, f"{name}{flagged(s):.0%}", SMALL, INK if name else PRIMARY, "right")
    return page
