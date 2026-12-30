"""Diagrams for hardware-engineering/02-inference-optimisation/kv-cache-compression-and-tiering.md."""

from common.diagram import *


def _top(scores, count, before):
    """The positions of the largest scores among the first `before` tokens."""
    return set(sorted(range(before), key=lambda t: -scores[t])[:count])


def which_tokens_stay():
    """DH27: what four methods keep of the same 40 cached tokens, and the evidence each one goes by.

    The attention weights were made up for this picture. As in real models, the first tokens get a lot of them.
    The rules are those of the papers: H2O gives half of its budget to recent tokens, and SnapKV keeps the
    end of the prompt as well as the tokens it looks at.
    """
    tokens, budget = 40, 12
    so_far = [1.0, 0.72, 0.40, 0.17, 0.08, 0.12, 0.07, 0.10, 0.09, 0.62, 0.16, 0.08, 0.11, 0.06, 0.09, 0.13, 0.07, 0.12,
              0.08, 0.10, 0.14, 0.06, 0.50, 0.33, 0.10, 0.07, 0.11, 0.05, 0.12, 0.08, 0.06, 0.13, 0.07, 0.09, 0.06,
              0.08, 0.05, 0.06, 0.04, 0.03]
    from_end = [0.90, 0.55, 0.12, 0.08, 0.05, 0.09, 0.04, 0.07, 0.06, 0.13, 0.05, 0.08, 0.06, 0.10, 0.05, 0.48, 0.70,
                0.52, 0.11, 0.05, 0.07, 0.09, 0.12, 0.06, 0.08, 0.05, 0.10, 0.07, 0.42, 0.13, 0.06, 0.08, 0.10, 0.05]
    recent = tokens - budget // 2                # H2O and SnapKV: the newest six, and six chosen by attention
    # Name, the evidence it goes by, the tokens that evidence picks, the first of the recent tokens, the weights.
    methods = [
        ("sliding window", "the newest, and nothing else", set(), tokens - budget, None),
        ("StreamingLLM", "plus the first few", {0, 1, 2, 3}, tokens - budget + 4, None),
        ("H2O", "plus those with the most attention so far", _top(so_far, 6, recent), recent, so_far),
        ("SnapKV", "plus those the end of the prompt attends to", _top(from_end, 6, recent), recent, from_end),
    ]
    page = Page(height=444)
    pitch = (WIDTH - 2 * MARGIN + 3) / tokens
    page.box(MARGIN, 18, 12, 12, fill=PRIMARY, color=None, radius=2)
    page.text(MARGIN + 20, 24, "kept: newest", SMALL, PRIMARY)
    page.box(168, 18, 12, 12, fill=HOT, color=None, radius=2)
    page.text(188, 24, "kept: guessed to matter later", SMALL, HOT)
    page.box(456, 18, 12, 12, color=tint(MUTED, 0.7), radius=2, width=1.2)
    page.text(476, 24, "dropped", SMALL, MUTED)

    y = 66
    for name, evidence, chosen, first, weights in methods:
        assert len(chosen) + tokens - first == budget
        page.text(MARGIN, y, name, BODY)
        page.text(MARGIN + text_width(name, BODY) + 14, y, evidence, SMALL, MUTED)
        top = y + 16
        if weights:                              # one bar per token: how much attention it got
            top += 46
            for t, weight in enumerate(weights[:recent]):
                page.box(MARGIN + t * pitch, top - 4 - 40 * weight, pitch - 3, 40 * weight, None, None,
                         HOT if t in chosen else tint(MUTED, 0.6), radius=0)
        for t in range(tokens):
            kept = HOT if t in chosen else PRIMARY if t >= first else None
            page.box(MARGIN + t * pitch, top, pitch - 3, 20, None, kept or tint(MUTED, 0.7), kept, radius=2, width=1.2)
        if not chosen:
            page.cross(488, y)
            page.text(WIDTH - MARGIN, y, "fails: the first tokens are gone", SMALL, BAD, "right")
        y = top + 50
    page.text(MARGIN, top + 36, "oldest token", SMALL, MUTED)
    page.text(WIDTH - MARGIN, top + 36, "newest token", SMALL, MUTED, "right")
    return page


def load_or_recompute():
    """DH28: the time to load a stored cache from three places, against the time to compute it again."""
    # The note's block 5. The speeds are its assumptions.
    tokens = 8_000
    size = 524_288 * tokens / 1e9                # GB
    load = [(name, speed, size / speed) for name, speed in
            (("CPU memory", 20.0), ("local SSD", 3.0), ("10 Gbit network", 1.25))]
    recompute = [(speed, tokens / speed) for speed in (10_000, 2_000)]
    assert f"{size:.1f}" == "4.2" and [f"{t:.2f}" for *_, t in load] == ["0.21", "1.40", "3.36"]
    assert [t for _, t in recompute] == [0.8, 4.0]

    page = Page(height=326)
    left, row, thick = 186, 58, 34
    base = 76 + row * len(load) - 6
    at = page.axis(left, base, WIDTH - MARGIN - left, (0, 4.2), [0, 1, 2, 3, 4], "time to bring it back (s)")
    page.text(MARGIN, 34, f"load {size:.1f} GB,\n{tokens:,} tokens", SMALL, PRIMARY)
    for (speed, seconds), align in zip(recompute, ("left", "right")):
        x = at(seconds) if align == "left" else WIDTH - MARGIN
        page.text(x, 34, f"recompute in {seconds:.2f} s\nat {speed:,} tokens/s", SMALL, HOT, align)
        page.line([(at(seconds), 54), (at(seconds), base)], HOT, 2.5)

    y = 76
    for name, speed, seconds in load:
        page.text(MARGIN, y + 7, name, BODY)
        page.text(MARGIN, y + 28, f"{speed:g} GB/s", SMALL, MUTED)
        page.bar(left, y, thick, [(seconds, "", PRIMARY)], at(1) - at(0))
        page.text(at(seconds) + 10, y + thick / 2, f"{seconds:.2f} s", SMALL, PRIMARY)
        for _, limit in recompute:               # is loading faster than this GPU?
            page.circle(at(limit), y + thick / 2, 12, color=HOT, fill=BG)
            mark = page.tick if seconds < limit else page.cross
            mark(at(limit), y + thick / 2, size=11)
        y += row
    return page
