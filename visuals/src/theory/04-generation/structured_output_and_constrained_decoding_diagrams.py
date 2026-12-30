"""Diagrams for theory/04-generation/structured-output-and-constrained-decoding.md."""

from common.diagram import *


def mask_distortion():
    """DT55: how much of each branch is valid, and the mix of branches with and without the mask."""
    first = {"A": 0.6, "B": 0.4}
    valid = {"A": first["A"] * 0.1, "B": first["B"] * 1.0}
    wanted = {name: share / sum(valid.values()) for name, share in valid.items()}
    assert [f"{v:.0%}" for v in wanted.values()] == ["13%", "87%"]

    page = Page(height=410)
    unit, base, gap = 270, 386, 28                         # pixels for a probability of 1; foot of the picture
    top = base - unit
    x0, x1, x2, w = MARGIN, 144, 310, 76
    for x, heading in ((x1, "first\ntoken"), (x2, "is the\nrest valid?"), (530, "the model\nwants"),
                       (660, "the mask\ngives")):
        page.text(x, 34, heading, SMALL, MUTED)

    # The tree. The valid parts of both branches sit together, so their sizes can be compared.
    y = {"A": top - gap, "B": top + first["A"] * unit}
    wrong = first["A"] - valid["A"]
    page.box(x0, top, 40, unit)
    page.text(x0 + 20, top + unit / 2, "start", SMALL, INK, "center", angle=90)
    for name, color, source in (("A", HOT, top), ("B", PRIMARY, y["B"])):
        page.ribbon(x0 + 41, source, x1, y[name], first[name] * unit, tint(color, 0.24))
        page.box(x1, y[name], w, first[name] * unit, f"{name}\n{first[name]:.0%}", color, tint(color, 0.14), radius=4)
    page.ribbon(x1 + w + 1, y["A"], x2, y["A"], wrong * unit, tint(BAD, 0.24))
    page.box(x2, y["A"], w, wrong * unit, None, BAD, tint(BAD, 0.14), radius=4)
    page.cross(x2 + w / 2, y["A"] + wrong * unit / 2)
    page.text(x2 + w + 12, y["A"] + wrong * unit / 2, "90% invalid", SMALL, BAD)
    for name, color, part in (("A", HOT, "10% valid"), ("B", PRIMARY, "100% valid")):
        at = y[name] + (wrong * unit if name == "A" else 0)
        page.ribbon(x1 + w + 1, at, x2, at, valid[name] * unit, tint(color, 0.24))
        page.box(x2, at, w, valid[name] * unit, None, color, tint(color, 0.14), radius=4)
        page.text(x2 + w + 12, at + valid[name] * unit / 2, part, SMALL, color)
    page.tick(x2 + w / 2, y["B"] + valid["B"] * unit / 2)

    for x, mix in ((530, wanted), (660, first)):
        page.column(x, base, 90, [(mix[name], f"{name} {mix[name]:.0%}", color)
                                  for name, color in (("B", PRIMARY), ("A", HOT))], unit)
    return page
