"""Diagrams for theory/02-architecture/mixture-of-experts.md."""

import numpy as np

from common.diagram import *


def total_vs_active():
    """DT19: total and active parameters of two models, as bars on one scale."""
    # The table in the note: billions of parameters in total, and used for any one token.
    models = [("Mixtral 8x7B", 47, 13), ("DeepSeek-V3", 671, 37)]
    page = Page(height=356)
    scale = (WIDTH - 2 * MARGIN) / 671                    # pixels per billion: the longer bar fills the page
    y = 32
    for name, total, active in models:
        page.text(MARGIN, y, name, BODY)
        page.text(MARGIN, y + 28, f"compute: {active} billion per token ({active / total:.1%})", SMALL, HOT)
        used, idle = page.bar(MARGIN, y + 42, 48, [(active, "", HOT), (total - active, "", tint(PRIMARY, 0.62))], scale)
        page.bracket(used.x, idle.x2, used.y2 + 14, color=PRIMARY)
        page.text(MARGIN, used.y2 + 31, f"memory: all {total} billion", SMALL, PRIMARY)
        y += 174
    return page


def expert_capacity():
    """DT20: how many tokens the router sends to each expert, and which of them are over the capacity."""
    # The router of the note's code, with the same seed. The experts' weights are drawn first, as they are there.
    rng = np.random.default_rng(0)
    d, d_ff, experts, k, tokens = 16, 32, 8, 2, 1000
    rng.normal(size=(experts, d, d_ff))
    rng.normal(size=(experts, d_ff, d))
    router = rng.normal(size=(d, experts)) / np.sqrt(d)
    scores = rng.normal(size=(tokens, d)) @ router
    loads = np.bincount(np.argsort(-scores, axis=1)[:, :k].ravel(), minlength=experts).tolist()
    assert loads == [212, 227, 227, 252, 263, 310, 225, 284]
    capacity = tokens * k // experts                      # each token takes two places, so 2,000 / 8
    larger = int(1.25 * capacity)
    assert (capacity, larger) == (250, 312) and max(loads) <= larger

    page = Page(height=480)
    for left, factor, limit in ((64, "1", capacity), (466, "1.25", larger)):
        plot = page.plot(left, 124, 310, 292, (-0.6, 7.6), (0, 330), yticks=[0, 100, 200, 300],
                         xticks={i: f"{i}" for i in range(experts)}, xlabel="expert")
        page.text(left - 10, 24, f"capacity factor {factor}", BODY)
        page.text(left - 10, 50, "tokens sent to each expert", SMALL, MUTED)
        page.text(plot.box.x2, 73, "residual path, past the expert", SMALL, MUTED, "right")
        page.arrow([(left, 86), (plot.box.x2, 86)], MUTED, 2)
        plot.bars(range(experts), [min(load, limit) for load in loads], PRIMARY, 26)
        plot.hline(limit, HOT, 2.5, dashed=False)
        page.text(left + 8, plot.at(0, limit)[1] - 14, f"capacity {limit}", SMALL, HOT)
        for i, load in enumerate(loads):                  # what does not fit goes round the expert
            if load > limit:
                (x, foot), (_, head) = plot.at(i, limit), plot.at(i, load)
                page.box(x - 13, head, 26, foot - head, None, None, BAD, radius=0)
                page.arrow([(x, head - 3), (x, 89)], BAD)
                page.text(x + 7, 106, f"{load - limit}", SMALL, BAD)
    return page
