"""Diagrams for hardware-engineering/04-training-systems/training-memory-accounting.md."""

from common.diagram import *


def seven_billion_budget():
    """DH56: the note's worked estimate as bars, all on one scale."""
    # The formulas and the model are the note's own, in "A worked estimate".
    GB = 1e9
    params, layers, hidden, heads = 7e9, 32, 4096, 32
    tokens, batch = 2048, 8
    weights, states = 2 * params / GB, 16 * params / GB
    linear, pairs = 34 * tokens * batch * hidden, 5 * heads * tokens ** 2 * batch     # bytes per layer
    full = layers * (linear + pairs) / GB
    selective = layers * linear / GB
    recompute = layers * 2 * tokens * batch * hidden / GB
    assert [round(v, 1) for v in (weights, states, full, selective, recompute)] == [14, 112, 244.8, 73.0, 4.3]

    rows = [
        ("inference", [(weights, "weights 14", PRIMARY)]),
        ("training, keeping every activation",
         [(states, "model states 112", PRIMARY), (full, "activations 244.8", HOT)]),
        ("training, recomputing the attention scores",
         [(states, "model states 112", PRIMARY), (selective, "activations 73.0", HOT)]),
        ("training, recomputing every layer",
         [(states, "model states 112", PRIMARY), (recompute, "activations 4.3", HOT)]),
    ]
    page = Page(height=384)
    scale = (WIDTH - 2 * MARGIN) / (states + full)          # pixels per GB: the longest bar fills the page
    limit = MARGIN + 80 * scale
    page.text(limit, 24, "one 80 GB GPU", SMALL, INK, "center")
    page.line([(limit, 38), (limit, 370)], INK, dashed=True)

    y = 66
    for name, parts in rows:
        total = sum(value for value, *_ in parts)
        page.text(MARGIN, y, name, BODY, backed=True)
        page.text(WIDTH - MARGIN, y, f"{total:.1f} GB".replace(".0 GB", " GB"), BODY, INK, "right")
        page.bar(MARGIN, y + 16, 32, parts, scale)
        if total > 80:
            page.line([(limit, y + 16), (limit, y + 48)], BG, width=2, dashed=True)     # the limit, seen on the bar
        y += 82
    return page


def bytes_per_parameter():
    """DH55: what each source counts, copy by copy, on one scale. Every kind of copy has its own place in the row."""
    # The table in the note. FP8-LM's equation 8 counts the master weights and not the 8-bit copy in use.
    copies = [("weights\nin use", 2, PRIMARY), ("weights,\nmaster copy", 4, PRIMARY), ("gradients", 4, HOT),
              ("optimiser state", 8, VIOLET)]                       # name, the most any source counts, colour
    sources = [("ZeRO", 16, [2, 4, 2, 8]), ("Hugging Face guide", 18, [2, 4, 4, 8]),
               ("How to Scale Your Model", 10, [2, 0, 0, 8]), ("FP8-LM", 6, [0, 2, 1, 3])]
    page = Page(height=418)
    gap = 14
    scale = (WIDTH - 2 * MARGIN - 3 * gap) / sum(most for _, most, _ in copies)       # pixels per byte
    places, x = [], MARGIN
    for name, most, color in copies:
        places.append(x)
        page.text(x, 42 - text_height(name) / 2, name, SMALL, color)
        x += most * scale + gap

    y = 82
    for source, total, counted in sources:
        assert sum(counted) == total
        page.text(MARGIN, y, source, BODY)
        page.text(WIDTH - MARGIN, y, f"{total} bytes", BODY, INK, "right")
        for x, value, (_, most, color) in zip(places, counted, copies):
            if value:
                page.bar(x, y + 16, 34, [(value, f"{value}", color)], scale)
            else:
                page.box(x, y + 16, most * scale, 34, "left out", color, size=SMALL, text_color=color, radius=0,
                         dashed=True)
        y += 86
    return page
