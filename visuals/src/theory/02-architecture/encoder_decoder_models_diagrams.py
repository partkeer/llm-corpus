"""Diagrams for theory/02-architecture/encoder-decoder-models.md."""

from common.diagram import *


def three_transformer_shapes():
    """DT18: encoder-only, decoder-only and encoder-decoder, drawn as the same two halves."""
    tokens, followed = 4, 1                                # positions per text, and the one drawn in bright lines
    wide, inner = 146, 138                                 # a half, and the parts inside it
    starts = [MARGIN, 216, 408, WIDTH - MARGIN - wide - 6]
    page = Page(height=542)
    # The same heights in every column.
    own, cross, forward, foot = 142, 266, 390, 434         # self-attention, cross-attention, feed-forward, frame end
    part = 98                                              # height of an attention part

    def attention(x, y, name, sees, color=PRIMARY):
        """An attention part. A line joins each position (below) to every position it may look at (above)."""
        box = page.box(x, y, inner, part, color=color, fill=tint(color, 0.14))
        page.text(box.cx, y + 17, name, SMALL, INK, "center")
        xs = [box.cx + (i - (tokens - 1) / 2) * 32 for i in range(tokens)]
        above, below = y + 38, y + part - 14
        for bright in (False, True):
            for r in range(tokens):
                for c in range(tokens):
                    if sees(r, c) and bright == (r == followed):
                        page.line([(xs[r], below), (xs[c], above)], color if bright else tint(color, 0.45),
                                  2.5 if bright else 1.2)
        for i, at in enumerate(xs):
            page.dot(at, above, color)
            page.dot(at, below, color if i == followed else tint(color, 0.6))
        return box

    def half(x, name, text_in, text_out, causal, reads=False):
        """One encoder or decoder. The space for cross-attention stays empty where there is none."""
        page.box(x + 6, 124, wide, foot - 118, color=tint(MUTED, 0.6), fill=BG)
        frame = page.box(x, 118, wide, foot - 118, fill=BG)
        page.text(frame.cx, 92, text_in, SMALL, MUTED, "center")
        page.arrow([(frame.cx, 102), (frame.cx, own)])
        left = x + (wide - inner) / 2
        first = attention(left, own, "self-attention", (lambda r, c: c <= r) if causal else (lambda r, c: True))
        last = page.box(left, forward, inner, 32, "feed-forward", PRIMARY, tint(PRIMARY, 0.14), SMALL)
        if reads:
            second = attention(left, cross, "cross-attention", lambda r, c: True, HOT)
            page.arrow([first.bottom, second.top])
            page.arrow([second.bottom, last.top])
        else:
            page.arrow([first.bottom, last.top])
        if text_out:
            page.arrow([last.bottom, (frame.cx, foot + 36)])
            page.text(frame.cx, foot + 52, text_out, SMALL, MUTED, "center")
        page.text(frame.cx, foot + 82, name, BODY, INK, "center")
        return frame

    for x, name, example in ((starts[0], "encoder-only", "BERT"), (starts[1], "decoder-only", "GPT"),
                             (starts[2], "encoder-decoder", "the original, T5")):
        page.text(x, 30, name, BODY)
        page.text(x, 52, example, SMALL, MUTED)
    half(starts[0], "encoder", "whole text", "token vectors", False)
    half(starts[1], "decoder", "text so far", "next token", True)
    encoder = half(starts[2], "encoder", "source text", None, False)
    decoder = half(starts[3], "decoder", "output so far", "next token", True, reads=True)

    # The one link between the halves: the encoder's output goes into every decoder layer.
    turn, enter = (encoder.x2 + 6 + decoder.x) / 2, cross + 38
    page.arrow([(encoder.cx, forward + 32), (encoder.cx, foot + 34), (turn, foot + 34), (turn, enter),
                (decoder.x + (wide - inner) / 2, enter)], HOT, 2.5)
    page.text(encoder.cx, foot + 52, "token vectors", SMALL, HOT, "center")
    return page
