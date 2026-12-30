"""Diagrams for theory/02-architecture/multimodal-architectures.md."""

import numpy as np

from common.diagram import *


def _picture(page, x, y, size, color=MUTED):
    """A small stand-in for an image: a sun over two hills."""
    def at(points):
        return [(x + a * size, y + b * size) for a, b in points]
    page.box(x, y, size, size, None, None, tint(color, 0.14), radius=0)
    page.shape(at([(0.02, 0.98), (0.36, 0.42), (0.70, 0.98)]), None, tint(color, 0.45))
    page.shape(at([(0.42, 0.98), (0.70, 0.60), (0.98, 0.98)]), None, tint(color, 0.7))
    page.circle(x + 0.72 * size, y + 0.26 * size, 0.1 * size, None, None, tint(color, 0.9))
    return page.box(x, y, size, size, None, color, radius=0)


def three_vision_connectors():
    """DT29: one encoder and one LLM, connected in three ways, with every image vector drawn."""
    page = Page(height=580)
    side, pitch, deep = 30, 5, 8                           # lane beside each LLM; size of a vector; vectors per column
    text = 32                                              # text tokens in the picture
    designs = [("cross-attention", "Flamingo", "resampler", "any number", 64),
               ("query network", "BLIP-2", "Q-Former", "257 features", 32),
               ("projection", "LLaVA", "linear layer", "256 features", 256)]
    for column, (name, model, connector, features, count) in zip(page.columns(3, 12), designs):
        from_side = name == "cross-attention"
        trained = name == "projection"                     # LLaVA trains its LLM in the second stage
        x, w = column.x + side, column.w - side
        mid = x + w / 2
        page.text(x, 24, name, BODY)
        page.text(x, 45, model, SMALL, MUTED)

        # Image, encoder and connector.
        picture = _picture(page, mid - 22, 66, 44)
        encoder = page.box(x, 134, w, 34, "vision encoder")
        joint = page.box(x, 200, w, 34, connector, PRIMARY, tint(PRIMARY, 0.14))
        page.arrow([picture.bottom, encoder.top])
        page.arrow([encoder.bottom, joint.top])
        page.text(mid - 8, 184, features, SMALL, MUTED, "right")

        # The image's vectors, and the text's. Both are drawn in columns of eight.
        wide, words = count // deep * pitch, text // deep * pitch
        start = x if from_side else mid - (wide + 6 + words) / 2
        image = page.grid(start, 296, [[HOT] * (count // deep)] * deep, pitch, pitch)
        page.arrow([(image.cx, joint.y2), (image.cx, image.y - 4)], HOT)
        page.text(image.cx + 10, 252, f"{count} vectors", SMALL, HOT)
        tokens = page.grid(mid - words / 2 if from_side else image.x2 + 6, 296,
                           [[tint(INK, 0.6)] * (text // deep)] * deep, pitch, pitch)
        page.text(tokens.cx, 284, "text", SMALL, MUTED, "center")

        # The LLM: three of its layers, with room between them for the ones Flamingo adds.
        top, tall, step = 382, 28, 64
        layers = [page.box(x, top + i * step, w, tall, "LLM layer", PRIMARY if trained else MUTED,
                           tint(PRIMARY, 0.14) if trained else None, SMALL) for i in range(3)]
        stack = layers
        if from_side:
            page.arrow([(tokens.cx, tokens.y2 + 6), layers[0].top])
            added = [page.box(x, top + i * step + 32, w, tall, "cross-attention", PRIMARY, tint(PRIMARY, 0.14), SMALL)
                     for i in range(2)]
            stack = [layers[0], added[0], layers[1], added[1], layers[2]]
            for layer in added:
                lane = column.x + 8
                page.arrow([(image.x - 4, image.cy), (lane, image.cy), (lane, layer.cy), layer.left], HOT)
        else:
            page.bracket(image.x, tokens.x2, tokens.y2 + 12)
            page.arrow([(mid, tokens.y2 + 12), layers[0].top])
        for above, below in zip(stack, stack[1:]):
            page.line([above.bottom, below.top])
    # A key in the same two styles as the boxes, so that it also works without colour.
    for x, style, meaning in ((MARGIN + side, (MUTED, None), "frozen"),
                              (MARGIN + side + 100, (PRIMARY, tint(PRIMARY, 0.3)), "trained")):
        page.box(x, 551, 18, 12, None, *style, radius=2)
        page.text(x + 26, 557, meaning, SMALL, MUTED)
    return page


def _landscape(n):
    """A made-up image of n x n brightness values between 0 and 1: a sun over two hills."""
    y, x = (np.mgrid[:n, :n] + 0.5) / n
    image = 0.42 - 0.3 * y
    image[np.hypot(x - 0.72, y - 0.24) < 0.17] = 1.0
    image[y > 0.42 + 1.1 * abs(x - 0.3)] = 0.62
    image[y > 0.62 + 0.9 * abs(x - 0.74)] = 0.82
    return image


def _codebook(vectors, size):
    """A codebook fitted to the vectors by k-means: each entry is the average of the vectors nearest to it."""
    book = vectors[np.linspace(0, len(vectors) - 1, size).astype(int)]
    for _ in range(20):
        nearest = np.linalg.norm(vectors[:, None] - book, axis=2).argmin(axis=1)
        book = np.array([vectors[nearest == k].mean(axis=0) if (nearest == k).any() else book[k] for k in range(size)])
    return book


def _pixels(page, x, y, side, values):
    """An image drawn from its brightness values, without lines between the pixels."""
    size = side / len(values)
    for r, row in enumerate(values):
        starts = [c for c in range(len(row)) if c == 0 or row[c] != row[c - 1]]
        for start, end in zip(starts, [*starts[1:], len(row)]):        # one box per run of equal pixels
            page.box(x + start * size, y + r * size, (end - start) * size, size, None, None, shade(row[start]),
                     radius=0)


def vq_codebook():
    """DT30: every patch of a small image replaced by the number of its nearest codebook entry."""
    patches, entries = 6, 8                                # patches along each side; entries in the codebook
    n = 4 * patches
    pixels = _landscape(n)
    # The stand-in for an encoder: the mean brightness of each quarter of a patch, so four numbers per patch.
    quarters = pixels.reshape(n // 2, 2, n // 2, 2).mean(axis=(1, 3))
    vectors = quarters.reshape(patches, 2, patches, 2).swapaxes(1, 2).reshape(-1, 4)
    book = _codebook(vectors, entries)
    book[[5, 7]] = book[[7, 5]]                            # the order is arbitrary, so the entry followed sits at 5
    distances = np.linalg.norm(vectors[:, None] - book, axis=2)
    ids = distances.argmin(axis=1)
    rebuilt = book[ids].reshape(patches, patches, 2, 2).swapaxes(1, 2).reshape(n // 2, n // 2)
    marked = patches ** 2 - 1                              # the patch followed through the picture, in the bottom row

    page = Page(height=420)
    side, top = 132, 52
    cell = side / patches
    gap = (WIDTH - 2 * MARGIN - 4 * side) / 3
    xs = [MARGIN + i * (side + gap) for i in range(4)]

    def glyph(x, y, w, h, vector):
        """A vector as a row of four shaded cells."""
        page.grid(x, y, [[shade(v) for v in vector]], w / 4, h)

    _pixels(page, xs[0], top, side, np.round(pixels, 2))
    _pixels(page, xs[3], top, side, rebuilt)
    for x in xs:                                           # the edges of the patches
        for i in range(1, patches):
            page.line([(x + i * cell, top), (x + i * cell, top + side)], BG, 1)
            page.line([(x, top + i * cell), (x + side, top + i * cell)], BG, 1)
    image, before, numbers, after = [page.box(x, top, side, side, None, tint(MUTED, 0.6), radius=0, width=1)
                                     for x in xs]
    for k in range(patches ** 2):
        row, column = divmod(k, patches)
        glyph(xs[1] + column * cell + 3, top + row * cell + 5, cell - 6, cell - 10, vectors[k])
        page.text(xs[2] + (column + 0.5) * cell, top + (row + 0.5) * cell, f"{ids[k]}", SMALL,
                  HOT if k == marked else INK, "center")
    row, column = divmod(marked, patches)
    for x in xs:
        page.box(x + column * cell, top + row * cell, cell, cell, None, HOT, radius=0, width=2)
    for x, name in zip(xs, ("image", "vectors", "token numbers", "rebuilt image")):
        page.text(x, 28, name, BODY)
    for a, b, name in ((image, before, "encoder"), (numbers, after, "decoder")):
        page.arrow([(a.x2 + 6, a.cy), (b.x - 6, b.cy)])
        page.text((a.x2 + b.x) / 2, a.cy - 16, name, SMALL, MUTED, "center")

    # The codebook, with the distance from the marked vector to every entry.
    frame = page.box(MARGIN, 256, WIDTH - 2 * MARGIN, 140)
    page.text(frame.x + 14, 278, "codebook", BODY)
    pitch, left = 78, 138
    for y, name in ((306, "number"), (336, "entry"), (370, "distance")):
        page.text(frame.x + 14, y, name, SMALL, MUTED)
    chosen = ids[marked]
    for k in range(entries):
        x = left + k * pitch
        page.text(x + 30, 306, f"{k}", SMALL, HOT if k == chosen else INK, "center")
        glyph(x, 325, 60, 22, book[k])
        page.text(x + 30, 370, f"{distances[marked][k]:.2f}", SMALL, HOT if k == chosen else MUTED, "center")
    down, up = [x + (column + 0.5) * cell for x in xs[1:3]]
    assert chosen == 5 and abs(up - (left + chosen * pitch + 30)) < 1        # the arrow up starts at that entry
    page.arrow([(down, top + side + 6), (down, frame.y - 4)], HOT)
    page.arrow([(up, 292), (up, top + side + 6)], HOT)
    page.text(down - 10, 222, "find the nearest", SMALL, HOT, "right")
    page.text(up + 10, 222, "keep its number", SMALL, HOT)
    return page


def three_routes_for_pixels():
    """DT31: one image reaching one model in three ways, and the size of the encoder that the third leaves out."""
    page = Page(height=430)
    lanes, tall = (68, 166, 264), 40                       # the middle of each lane, and the height of its boxes
    first, second, third = Box(150, 0, 152, 0), Box(334, 0, 120, 0), Box(486, 0, 112, 0)     # the three stages
    picture = _picture(page, MARGIN, lanes[1] - 40, 80)
    model = page.box(632, lanes[0] - tall / 2, 144, lanes[2] - lanes[0] + tall, "LLM")

    def stage(place, y, label, color=PRIMARY):
        return page.box(place.x, y - tall / 2, place.w, tall, label, color, tint(color, 0.14))

    def vectors(y):
        """Six vectors of four numbers, with shades that stand for no particular values."""
        values = [[0.3, 0.9, 0.5, 0.2, 0.7, 0.4], [0.8, 0.4, 0.1, 0.9, 0.3, 0.6],
                  [0.1, 0.6, 0.9, 0.5, 0.2, 0.8], [0.6, 0.2, 0.4, 0.7, 1.0, 0.3]]
        for column in range(6):
            page.grid(third.x + column * 19, y - 18, [[shade(row[column])] for row in values], 15, 9)

    for y, name, example in zip(lanes, ("vectors from an encoder", "numbers from a codebook", "nearly raw pixels"),
                                ("LLaVA, Gemma 3", "Chameleon", "Gemma 4 12B")):
        page.text(first.x, y - 36, name, BODY)
        page.text(first.x + text_width(name, BODY) + 16, y - 36, example, SMALL, MUTED)
        trunk = [picture.right] if y == lanes[1] else [picture.right, (124, picture.cy), (124, y)]
        page.arrow([*trunk, (second.x if y == lanes[2] else first.x, y)])
        if y == lanes[2]:
            joint = stage(second, y, "one matrix", HOT)
            page.text((first.x + second.x) / 2 - 6, y + 18, "48 × 48 patches", SMALL, MUTED, "center")
        else:
            encoder = stage(first, y, "vision encoder" if y == lanes[0] else "encoder")
            joint = stage(second, y, "connector" if y == lanes[0] else "codebook")
            page.arrow([encoder.right, joint.left])
        page.arrow([joint.right, (third.x - 6, y)])
        if y == lanes[1]:
            page.strip(third.x, y - 14, 28, [(number, PRIMARY, 35) for number in ("451", "413", "920")])
        else:
            vectors(y)
        page.arrow([(third.x2 + 6, y), (model.x, y)])

    # Gemma 4's vision encoder and the matrix that takes its place, in millions of parameters.
    page.text(MARGIN, 332, "parameters in Gemma 4", BODY)
    scale = (WIDTH - 2 * MARGIN) / 550
    page.bar(MARGIN, 350, 26, [(550, "vision encoder, 550 million", PRIMARY)], scale)
    page.bar(MARGIN, 384, 26, [(35, "one matrix, 35 million", HOT)], scale)
    return page
