"""Diagrams for theory/06-interpretability/attribution-graphs.md."""

from common.diagram import *


def branch(page, stream, y, label, w, h, reach, color=MUTED):
    """A part of a layer: it reads the stream just below itself and writes back just above. Returns its box."""
    part = page.box(stream + 24, y - h / 2, w, h, label, color, tint(color, 0.14), SMALL)
    page.line([(stream, y + reach), (part.cx, y + reach), part.bottom], MUTED, 1.5)
    page.line([part.top, (part.cx, y - reach), (stream, y - reach)], MUTED, 1.5)
    return part


def replacement_layers():
    """DT80: what a sparse autoencoder, a transcoder and a cross-layer transcoder read and reproduce."""
    page = Page(height=500)
    levels = [380, 244, 108]                                    # the middle of each layer's MLP, layer 1 first
    reach, h = 32, 40                                           # how far above and below it the MLP joins the stream
    names = ("sparse autoencoder", "transcoder", "cross-layer transcoder")
    dictionaries = []

    for panel, name in zip(page.columns(3, 28), names):
        page.text(panel.cx, 28, name, BODY, INK, "center")
        stream = panel.x + 40
        page.arrow([(stream, 446), (stream, 56)], MUTED, 3)
        page.text(panel.x, 464, "residual stream", SMALL, MUTED)
        for layer, y in enumerate(levels, 1):
            mlp = branch(page, stream, y, "MLP", 56, h, reach)
            page.text(stream - 14, y, str(layer), SMALL, MUTED, "right")
        first = (levels[0] + levels[1]) / 2 if name == names[0] else levels[0]
        dictionaries.append(page.box(panel.x2 - 84, first - h / 2, 84, h, "features", PRIMARY, tint(PRIMARY, 0.14),
                                     SMALL))
    whole, single, cross = dictionaries
    port = mlp.cx - cross.x2                                    # from a dictionary's right edge to its MLP's middle

    # The autoencoder reads one point of the stream and rebuilds that same point.
    ring = page.circle(MARGIN + 40, whole.cy, 12, color=PRIMARY, fill=BG)
    page.arrow([(ring.x2, whole.cy - 7), (whole.x, whole.cy - 7)], PRIMARY, 2.5)
    page.arrow([(whole.x, whole.cy + 7), (ring.x2, whole.cy + 7)], HOT, 2.5)
    page.text(whole.x - 12, whole.cy - 20, "reads", SMALL, PRIMARY, "right")
    page.text(whole.x - 10, whole.cy + 22, "reproduces", SMALL, HOT, "right")

    # The transcoders read what goes into an MLP and rebuild what comes out of one, or of several.
    for box, written in ((single, levels[:1]), (cross, levels)):
        x = box.x2 + port
        page.arrow([(x, levels[0] + reach), (box.cx, levels[0] + reach), box.bottom], PRIMARY, 2.5)
        page.dot(x, levels[0] + reach, PRIMARY)
        page.text((x + box.cx) / 2, levels[0] + reach + 15, "reads", SMALL, PRIMARY, "center")
        page.arrow([box.top, (box.cx, written[-1] - reach), (x, written[-1] - reach)], HOT, 2.5)
        for y in written[:-1]:
            page.arrow([(box.cx, y - reach), (x, y - reach)], HOT, 2.5)
        page.text((x + box.cx) / 2, written[-1] - reach - 15, "reproduces", SMALL, HOT, "center")
    return page


def local_replacement_model():
    """DT81: the real model, the model with its MLPs replaced, and the version that is exact for one prompt."""
    page = Page(height=560)
    levels = [440, 306, 172]                                    # the middle of each layer, layer 1 first
    offset, reach, h = 33, 24, 32                               # attention sits below the middle, the MLP above it
    top, bottom = 92, 516
    real, replaced, local = page.columns(3, 28)
    names = ("real model", "MLPs replaced", "errors added back")
    outputs = ("output", "different", "identical")

    for panel, name, output in zip((real, replaced, local), names, outputs):
        page.text(panel.cx, 28, name, BODY, INK, "center")
        stream = panel.x + 44
        color = BAD if panel is replaced else MUTED
        end = page.box(panel.x, top - 40, panel.w, 34, output, color, tint(color, 0.14))
        if panel is not real:
            mark = page.cross if panel is replaced else page.tick
            mark(end.x2 - 24, end.cy, BAD if panel is replaced else PRIMARY)

        # The gap between the stand-in's stream and the real one, wider after every layer.
        if panel is replaced:
            for y, above, wide in zip(levels, [*levels[1:], None], (6, 14, 24)):
                start, stop = y - offset - reach, above - offset - reach if above else end.y2 + 12
                page.box(stream - 1 - wide, stop, wide, start - stop, None, None, tint(BAD, 0.6), radius=0)
            page.text(stream - 10, levels[0] - offset - reach + 16, "error", SMALL, BAD, "right")
        page.arrow([(stream, bottom), (stream, end.y2)], MUTED, 3)
        page.text(panel.x, bottom + 18, "one token position", SMALL, MUTED)

        for y in levels:
            branch(page, stream, y + offset, "attention", 88, h, reach)
            kind = ("MLP", MUTED) if panel is real else ("features", PRIMARY)
            part = branch(page, stream, y - offset, kind[0], 88, h, reach, kind[1])
            if panel is local:
                page.text(part.x2 + 12, y + offset, "fixed", SMALL, INK)
                node = page.box(panel.x2 - 52, y - offset - h / 2, 52, h, "error", HOT, tint(HOT, 0.2), SMALL)
                page.arrow([node.top, (node.cx, y - offset - reach), (part.cx, y - offset - reach)], HOT, 2.5)
    return page
