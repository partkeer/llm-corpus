"""Diagrams for theory/06-interpretability/residual-stream-and-circuits.md."""

import numpy as np

from common.diagram import *


def paths_through_the_model():
    """DT70: every separate route from input to output, for models with zero, one and two attention layers."""
    page = Page(height=447)
    embed_w, head_w, head_h, pitch = 104, 124, 30, 40
    head_x = {1: 188, 2: 372}                               # one column per layer, the same in every model
    add_x, unembed_x = 556, 654

    def model(y, layers, name, ability, routes):
        """One model: its name, what it can compute, and its routes. A route is the list of layers it stops in."""
        assert len(routes) == 2 ** layers                   # the note's sum: through or around each layer
        page.text(MARGIN, y, name, BODY)
        page.text(MARGIN + text_width(name, BODY) + 20, y, ability, SMALL, MUTED)
        count = f"{len(routes)} route{'s' * (len(routes) > 1)}"
        page.text(WIDTH - MARGIN, y, count, BODY, INK, "right")
        lanes = [y + 38 + i * pitch for i in range(len(routes))]
        top, tall = lanes[0] - head_h / 2, lanes[-1] - lanes[0] + head_h
        embed = page.box(MARGIN, top, embed_w, tall, "embedding")
        end = page.box(unembed_x, top, WIDTH - MARGIN - unembed_x, tall, "unembedding")
        if len(routes) > 1:
            add = page.box(add_x, top, 34, tall, "+", size=HEAD)
            page.arrow([add.right, end.left])
            end = add
        for lane, route in zip(lanes, routes):
            color = HOT if len(route) == 2 else PRIMARY
            x = embed.x2
            for layer in route:
                page.arrow([(x, lane), (head_x[layer], lane)], color, 2)
                box = page.box(head_x[layer], lane - head_h / 2, head_w, head_h, f"layer {layer} head", color,
                               tint(color, 0.14), SMALL)
                x = box.x2
            page.arrow([(x, lane), (end.x, lane)], color, 2)
        if not layers:
            page.text((embed.x2 + end.x) / 2, lanes[0], "direct path", SMALL, PRIMARY, "center", backed=True)
        return lanes[-1] + head_h / 2 + 42                  # where the next model starts

    y = model(24, 0, "zero layers", "pairs: current token → next token", [[]])
    y = model(y, 1, "one layer", "adds skip-trigrams: A … B C", [[], [1]])
    model(y, 2, "two layers", "adds composition: one head reads another's output", [[], [1], [2], [1, 2]])
    return page


WORDS = ["<bos>", "the", "dog", "sat", "on", "the"]         # the prompt of the note's worked example


def previous_token_head():
    """Head 1 of the note's worked example: where each position looks, and whether anything is copied from there."""
    vocab = ["<bos>", "the", "dog", "cat", "sat", "on"]
    ids, places = [vocab.index(w) for w in WORDS], len(WORDS)
    scores = 20 * np.eye(places, k=-1)                       # query: my position; key: the position before
    scores[np.triu_indices(places, k=1)] = -np.inf           # no looking ahead
    pattern = np.exp(scores) / np.exp(scores).sum(1, keepdims=True)
    assert [WORDS[i] for i in pattern.argmax(1)] == ["<bos>", "<bos>", "the", "dog", "sat", "on"]
    copied = np.array([0, 1, 1, 1, 1, 1])[ids]               # the OV matrix copies every token except <bos>
    return pattern, copied


def qk_and_ov():
    """DT71: the four matrices of one head as two lanes, one for where to look and one for what to move."""
    page = Page(height=404)
    pattern, copied = previous_token_head()
    count, cell_w, cell_h = len(WORDS), 54, 24
    table_x = WIDTH - MARGIN - count * cell_w                # the grid and the two rows of tokens share this edge
    chosen = (3, 2)                                          # the example pair: destination "sat", source "dog"

    def lane(middle, first, second, job, name, color):
        """Two matrices that join into one job."""
        joined = page.box(180, middle - 48, 158, 96, None, color, tint(color, 0.14))
        for box_y, matrix in ((middle - 48, first), (middle + 8, second)):
            box = page.box(MARGIN, box_y, 126, 40, matrix, color)
            page.arrow([box.right, (joined.x, box.cy)], color)
        page.text(joined.cx, middle - 12, job, BODY, INK, "center")
        page.text(joined.cx, middle + 14, name, SMALL, color, "center")
        page.arrow([joined.right, (table_x - 62, middle)], color)

    # Where to look: one score for every pair of positions.
    grid = page.grid(table_x, 68, [[shade(v) if v > 0.01 else None for v in row] for row in pattern], cell_w, cell_h)
    page.box(*grid.cell(*chosen), color=None, fill=HOT, radius=0)
    page.text(grid.cx, 24, "source", SMALL, MUTED, "center")
    page.text(grid.x - 10, 52, "destination", SMALL, MUTED, "right")
    for i, word in enumerate(WORDS):
        page.text(grid.cell(0, i).cx, 52, word, SMALL, INK, "center")
        page.text(grid.x - 10, grid.cell(i, 0).cy, word, SMALL, INK, "right")
    lane(grid.cy, "query W_Q", "key W_K", "where to look", "QK circuit", PRIMARY)

    # What to move: one arrow for every pair the head looks at and copies from.
    rows = {}
    for y, name, lit in ((262, "source", chosen[1]), (354, "destination", chosen[0])):
        rows[name] = page.strip(table_x + 1, y, 30, [(w, HOT if i == lit else MUTED, cell_w - 3)
                                                    for i, w in enumerate(WORDS)])
        page.text(table_x - 10, y + 15, name, SMALL, MUTED, "right")
    for destination, source in enumerate(pattern.argmax(1)):
        if copied[source]:
            hot = (destination, source) == chosen
            page.arrow([rows["source"][source].bottom, rows["destination"][destination].top],
                       HOT if hot else VIOLET, 2.5 if hot else 1.5)
    lane(323, "value W_V", "output W_O", "what to move", "OV circuit", VIOLET)
    return page


def three_compositions():
    """DT72: the same two heads three times, with the earlier one feeding a different input of the later one."""
    page = Page(height=322)
    inputs = ("query", "key", "value")
    cases = (("Q-composition", "changes what it\nsearches for", None),
             ("K-composition", "changes how sources\nadvertise themselves", "example: induction head"),
             ("V-composition", "changes what\ngets moved", None))
    pad = 10                                                # the later head's three inputs stand on it like sockets
    for fed, (panel, (name, effect, example)) in enumerate(zip(page.columns(3), cases)):
        page.text(panel.cx, 26, name, BODY, INK, "center")
        earlier = page.box(panel.x, 48, panel.w, 40, "earlier head", PRIMARY, tint(PRIMARY, 0.14))
        later = page.box(panel.x, 180, panel.w, 44, "later head", PRIMARY, tint(PRIMARY, 0.14))
        port_w = (panel.w - 4 * pad) / 3
        for i, word in enumerate(inputs):
            color = HOT if i == fed else MUTED
            port = page.box(panel.x + pad + i * (port_w + pad), later.y - 32, port_w, 32, word, color,
                            tint(color, 0.14), SMALL)
            if i == fed:
                page.arrow([(port.cx, earlier.y2), port.top], HOT, 3, head=11)
            else:
                page.text(port.cx, 112, "stream", SMALL, MUTED, "center")
                page.arrow([(port.cx, 124), port.top])
        page.text(panel.cx, 254, effect, SMALL, INK, "center")
        if example:
            page.text(panel.cx, 296, example, SMALL, PRIMARY, "center")
    return page
