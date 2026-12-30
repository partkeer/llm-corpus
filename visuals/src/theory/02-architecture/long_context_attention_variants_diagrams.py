"""Diagrams for theory/02-architecture/long-context-attention-variants.md."""

import numpy as np

from common.diagram import *


def attention_pattern_gallery():
    """DT21: which earlier tokens each token reads, for six patterns over the same 16 tokens."""
    n, near = 16, 4
    query, key = np.indices((n, n))
    causal = key <= query
    window = causal & (query - key < near)
    everywhere = causal & (np.isin(key, (0, 8)) | np.isin(query, (0, 8)))      # tokens 0 and 8 are global
    stride = causal & ((query - key) % near == 0)                              # every 4th token back
    rng = np.random.default_rng(3)
    links = np.zeros((n, n), dtype=bool)                                       # one random distant link per row
    for row in range(n):
        free = np.flatnonzero(causal[row] & ~window[row] & ~everywhere[row])
        links[row, rng.choice(free, min(1, len(free)))] = True
    scores = np.where(causal, rng.normal(size=(n, n)) + rng.normal(size=n), -np.inf)    # made-up scores
    best = causal & (np.argsort(np.argsort(-scores, axis=1), axis=1) < near)
    none = np.zeros((n, n), dtype=bool)
    patterns = [("full", causal, none), ("sliding window", window, none), ("window + global", window, everywhere),
                ("strided", window, stride), ("BigBird", window, everywhere | links), ("top-scoring", none, best)]

    page = Page(height=602)
    page.text(MARGIN, 24, "one row per token, one column per token it could read", SMALL, MUTED)
    page.text(WIDTH - MARGIN, 24, "share of full attention", SMALL, MUTED, "right")
    columns = page.columns(3, gap=40)
    cell = columns[0].w / n
    for i, (name, nearby, chosen) in enumerate(patterns):
        column, y = columns[i % 3], 80 + 276 * (i // 3)
        share = (nearby | chosen).sum() / causal.sum()
        page.text(column.x, y - 18, name, BODY)
        page.text(column.x2, y - 18, f"{share:.0%}", BODY, INK, "right")
        colors = [[PRIMARY if nearby[r, c] else HOT if chosen[r, c] else None if causal[r, c] else BG
                   for c in range(n)] for r in range(n)]
        page.grid(column.x, y, colors, cell, cell, empty=tint(INK, 0.13))
    return page


def latent_cache():
    """DT22: numbers kept per token and layer by three designs, and what is rebuilt from the smallest."""
    # Part 3 of the note's code, with DeepSeek-V2's sizes.
    heads, d_head, latent, position = 128, 128, 512, 64
    standard, grouped, small = 2 * heads * d_head, 2 * 8 * d_head, latent + position
    assert (standard, grouped, small) == (32768, 2048, 576)
    page = Page(height=396)
    scale = (WIDTH - 2 * MARGIN) / standard                # pixels per number: the longest bar fills the page
    half = standard / 2
    page.text(MARGIN, 24, "numbers stored per token, per layer", SMALL, MUTED)
    y = 62
    for name, total, parts in (
            ("multi-head attention", standard, [(half, "keys", VIOLET), (half, "values", tint(VIOLET, 0.75))]),
            ("grouped-query attention, 8 groups", grouped, [(grouped, "keys and values", VIOLET)]),
            ("multi-head latent attention", small, [(latent, "", HOT), (position, "", INK)])):
        page.text(MARGIN, y, name, BODY)
        page.text(WIDTH - MARGIN, y, f"{total:,}", BODY, INK, "right")
        bars = page.bar(MARGIN, y + 16, 36, parts, scale)
        y += 84
    stored = bars[0]
    page.text(bars[1].x2 + 10, stored.cy, "latent vector 512", SMALL, HOT)
    page.text(bars[1].x2 + 10 + text_width("latent vector 512 "), stored.cy, "+ position 64", SMALL)
    rebuilt = page.box(MARGIN, 336, standard * scale, 36, "keys and values for all 128 heads", MUTED, size=SMALL,
                       radius=0, dashed=True)
    page.arrow([stored.bottom, (stored.cx, rebuilt.y)], HOT, 2)
    page.text(bars[1].x2 + 10, (stored.y2 + rebuilt.y) / 2, "rebuilt when needed, not stored", SMALL, HOT)
    return page


def pairs_against_length():
    """DT23: pairs scored by three patterns as the sequence grows, on logarithmic axes."""
    # The formulas and the table are Part 1 of the note's code.
    def capped(n, limit):
        return limit * n - limit * (limit - 1) // 2 if n > limit else n * (n + 1) // 2

    lengths = [4_096, 32_768, 131_072, 1_048_576]
    last = lengths[-1]
    # name, colour, the point its label ends at, how it grows once past the cap, and the count itself
    lines = [("full attention", PRIMARY, (150_000, 1.2e11), 4, lambda n: n * (n + 1) // 2),
             ("window 4,096", MUTED, (980_000, 1.15e10), 2, lambda n: capped(n, 4096)),
             ("top-k 2,048", VIOLET, (980_000, 3.2e8), 2, lambda n: capped(n, 2048))]
    printed = [f"{count(n):.2e}" for *_, count in lines for n in lengths]
    assert printed == ["8.39e+06", "5.37e+08", "8.59e+09", "5.50e+11", "8.39e+06", "1.26e+08", "5.28e+08", "4.29e+09",
                       "6.29e+06", "6.50e+07", "2.66e+08", "2.15e+09"]
    page = Page(height=460)
    plot = page.plot(120, 46, 530, 346, (4096, last), (3e6, 1e12), xlog=True, ylog=True,
                     xticks={n: f"{n:,}" for n in lengths},
                     yticks={1e7: "10 million", 1e9: "1 billion", 1e11: "100 billion"},
                     xlabel="tokens in the sequence (log scale)", ylabel="pairs scored (log scale)")
    for name, color, end, growth, count in lines:
        assert round(count(last) / count(last // 2), 1) == growth
        plot.curve(lambda n: count(round(n)), 4096, last, color)
        plot.points(lengths, [count(n) for n in lengths], color)
        page.text(*plot.at(*end), name, SMALL, color, "right")
    page.text(*plot.at(150_000, 5.2e10), "tokens × 2 → pairs × 4", SMALL, INK, "right")
    page.text(*plot.at(980_000, 1.4e8), "tokens × 2 → pairs × 2", SMALL, INK, "right")
    # The gap at the right-hand end, drawn just outside the axes.
    (x, top), (_, bottom) = plot.at(last, lines[0][-1](last)), plot.at(last, lines[2][-1](last))
    page.arrow([(x + 18, top), (x + 18, bottom)], HOT, 2.5, both=True)
    page.text(x + 30, (top + bottom) / 2, f"{lines[0][-1](last) / lines[2][-1](last):.0f} times", SMALL, HOT)
    return page
