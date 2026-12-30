"""Diagrams for theory/02-architecture/transformer-overview.md."""

from common.diagram import *


def decoder_only_transformer():
    """DT9: the whole model as one stream of vectors that every layer reads from and adds to."""
    page = Page(height=704)
    lane = 300                                             # x of the stream, which runs straight down the page

    def step(y, label, note=None):
        """A box that sits on the stream, so everything passes through it."""
        box = page.box(lane - 90, y, 180, 36, label)
        if note:
            page.text(box.x2 + 20, box.cy, note, SMALL, MUTED)
        return box

    def half_layer(y, label, note):
        """Read from the stream, normalise, compute, and add the result back to the stream."""
        page.dot(lane, y, PRIMARY, 5)
        normalise = page.box(370, y - 18, 110, 36, "normalise")
        block = page.box(520, y - 18, 210, 36, label, PRIMARY, tint(PRIMARY, 0.14))
        page.text(block.cx, block.y - 15, note, SMALL, MUTED, "center")
        page.arrow([(lane, y), normalise.left])
        page.arrow([normalise.right, block.left])
        page.arrow([block.bottom, (block.cx, y + 62), (lane + 12, y + 62)], HOT)
        page.plus(lane, y + 62, HOT)
        page.text(lane + 40, y + 48, "add back", SMALL, HOT)

    # One layer, with the edges of the others showing behind it.
    layer = Box(230, 146, 530, 300)
    for back in (16, 8):
        page.box(layer.x + back, layer.y + back, layer.w, layer.h, color=tint(MUTED, 0.6), fill=BG)
    page.box(*layer, fill=BG)
    page.text(layer.x2 - 16, layer.y2 - 20, "× L layers", BODY, INK, "right")

    # From top to bottom.
    page.text(lane, 28, "token IDs", BODY, INK, "center")
    page.arrow([(lane, 42), (lane, 74)])
    embedding = step(74, "embedding table", "IDs → vectors")
    final = step(484, "final normalise")
    unembedding = step(546, "unembedding", "vectors → one score per vocabulary entry")
    softmax = step(608, "softmax")
    page.line([embedding.bottom, final.top], PRIMARY, 5)
    page.line([final.bottom, unembedding.top], PRIMARY, 5)
    half_layer(212, "self-attention", "tokens exchange information")
    half_layer(346, "feed-forward (MLP)", "each token is processed alone")
    page.arrow([unembedding.bottom, softmax.top])
    page.arrow([softmax.bottom, (lane, 668)])
    page.text(lane, 682, "probabilities for the next token", BODY, INK, "center")

    # The shape of the data at each stage, down the left side.
    page.line([(198, 114), (190, 114), (190, 542), (198, 542)], tint(MUTED, 0.6))
    page.text(MARGIN, 288, "residual stream", BODY, PRIMARY)
    for y, shape, meaning in ((24, "T", "tokens"), (312, "T × D", "tokens × width"),
                              (592, "T × V", "tokens × vocabulary")):
        page.text(MARGIN, y, shape, BODY)
        page.text(MARGIN, y + 21, meaning, SMALL, MUTED)
    return page
