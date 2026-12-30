"""Diagrams for theory/06-interpretability/attention-head-roles.md."""

from common.diagram import *

import numpy as np

# The circuit in GPT-2 small, from the table in the note.
CIRCUIT = {
    "previous-token": ["2.2", "4.11"], "duplicate-token": ["0.1", "0.10", "3.0"],
    "induction": ["5.5", "5.8", "5.9", "6.9"], "S-inhibition": ["7.3", "7.9", "8.6", "8.10"],
    "name mover": ["9.6", "9.9", "10.0"], "negative": ["10.7", "11.10"],
    "backup": ["9.0", "9.7", "10.1", "10.2", "10.6", "10.10", "11.2", "11.9"]}
assert sum(len(heads) for heads in CIRCUIT.values()) == 26


def ioi_circuit():
    """DT78: the 26 heads that find the right name in GPT-2 small, each at its layer, and what they pass on."""
    page = Page(height=708)
    pitch, chip, chip_height = 42, 52, 26
    floor = 624                                                 # the bottom of layer 0
    left = 84
    right = page.width - MARGIN

    def level(layer):
        """The height on the page of the middle of a layer."""
        return floor - (layer + 0.5) * pitch

    for layer in range(12):
        if layer % 2 == 0:
            page.box(left - 14, level(layer) - pitch / 2, right - left + 14, pitch, None, None, tint(INK, 0.05),
                     radius=0)
        page.text(56, level(layer), str(layer), SMALL, MUTED, "right")
    page.text(28, level(5.5), "layer", SMALL, MUTED, "center", angle=90)

    def group(name, x, color, dashed=False):
        """The heads of one class, each at the height of its layer, with a frame round them."""
        layers = {}
        for head in CIRCUIT[name]:
            layers.setdefault(int(head.split(".")[0]), []).append(head)
        w = max(len(heads) for heads in layers.values()) * (chip + 6) + 10
        top = level(max(layers)) - 18
        frame = page.box(x, top, w, level(min(layers)) + 18 - top, None, color, BG, dashed=dashed)
        for layer, heads in layers.items():
            for i, head in enumerate(heads):
                page.box(x + 8 + i * (chip + 6), level(layer) - chip_height / 2, chip, chip_height, head, None,
                         tint(color, 0.24), SMALL, radius=4)
        return frame

    previous = group("previous-token", left, PRIMARY)
    induction = group("induction", 196, PRIMARY)
    duplicate = group("duplicate-token", 432, PRIMARY)
    inhibition = group("S-inhibition", 432, PRIMARY)
    mover = group("name mover", right - 126, GOOD)
    negative = group("negative", 432, BAD)
    backup = group("backup", left, GOOD, dashed=True)

    page.text(previous.x2 + 12, level(3), "previous-token", SMALL, PRIMARY)
    page.text(induction.x2 + 12, level(5), "induction", SMALL, PRIMARY)
    page.text(duplicate.x2 + 12, level(1), "duplicate-token", SMALL, PRIMARY)
    page.text(inhibition.x2 + 12, level(7), "S-inhibition", SMALL, PRIMARY)
    page.text(mover.x - 12, level(10), "name mover", SMALL, GOOD, "right")
    page.text(negative.x2 + 12, level(11), "negative", SMALL, BAD)
    page.text(backup.x2 + 12, level(10), "backup", SMALL, GOOD)

    # The message, from the first heads to the name movers.
    page.arrow([previous.top, (previous.cx, level(5.5)), (induction.x, level(5.5))], HOT, 2.5)
    page.arrow([induction.top, (induction.cx, level(7.5)), (inhibition.x, level(7.5))], HOT, 2.5)
    page.arrow([duplicate.top, inhibition.bottom], HOT, 2.5)
    page.arrow([inhibition.top, (inhibition.cx, level(9)), (mover.x, level(9))], HOT, 2.5)
    page.text(induction.x - 14, level(5.5) - 13, "after John", SMALL, HOT, "right")
    page.text(inhibition.x - 14, level(7.5) - 13, "John is repeated", SMALL, HOT, "right")
    page.text(duplicate.cx + 14, level(5), "John is repeated", SMALL, HOT)
    page.text(mover.x - 12, level(9) - 13, "skip John", SMALL, HOT, "right")

    # What reaches the output, and the sentence that goes in.
    out = page.box(left - 14, 24, right - left + 14, 36, "next word: Mary", MUTED, tint(MUTED, 0.14))
    page.box(left - 14, floor + 20, right - left + 14, 40, "When Mary and John went to the store, John gave a drink to",
             MUTED, tint(MUTED, 0.14))
    for heads, words, color, dashed in ((backup, "Mary, if movers fail", GOOD, True),
                                        (negative, "not Mary", BAD, False), (mover, "Mary", GOOD, False)):
        page.arrow([heads.top, (heads.cx, out.y2)], color, 2.5, dashed=dashed)
        page.text(heads.cx + 12, 88, words, SMALL, color)
    return page


def head_model():
    """The note's six hand-built heads. Returns their patterns on one sequence, their scores and the loss changes."""
    rng = np.random.default_rng(0)
    V, N = 11, 6
    T = 1 + 2 * N
    TOK, POS, PREV, OUT = slice(0, V), slice(V, V + T), slice(V + T, 2 * V + T), slice(2 * V + T, 3 * V + T)
    d = 3 * V + T
    ident = np.diag([0.0] + [1.0] * (V - 1))

    def softmax(z):
        e = np.exp(z - z.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)

    def make_head(qk_blocks, ov_blocks):
        QK, OV = np.zeros((d, d)), np.zeros((d, d))
        for q, k, m in qk_blocks:
            QK[q, k] = m
        for r, w, m in ov_blocks:
            OV[r, w] = m
        return QK, OV

    to_bos = (TOK, TOK.start, 10)
    match_prev_note = (TOK, PREV, 20 * np.eye(V))
    one_back = (POS, POS, 20 * np.eye(T, k=-1))
    layers = [{"1.0": make_head([one_back], [(TOK, PREV, ident)]),
               "1.1": make_head([(TOK, TOK, 20 * ident), (POS, POS, -40 * np.eye(T)), to_bos], []),
               "1.2": make_head([(TOK, TOK.start, 20)], [])},
              {"2.0": make_head([match_prev_note, to_bos], [(TOK, OUT, ident)]),
               "2.1": make_head([match_prev_note, to_bos], [(TOK, OUT, -0.4 * ident)]),
               "2.2": make_head([one_back], [])}]
    W_U = np.zeros((d, V))
    W_U[OUT] = 5 * np.eye(V)

    def run(ids, removed=None):
        stream = np.zeros((T, d))
        stream[np.arange(T), ids] = 1
        stream[np.arange(T), V + np.arange(T)] = 1
        patterns, outputs = {}, {}
        for layer in layers:
            added = np.zeros_like(stream)
            for name, (QK, OV) in layer.items():
                scores = stream @ QK @ stream.T
                scores[np.triu_indices(T, k=1)] = -np.inf
                patterns[name] = softmax(scores)
                outputs[name] = patterns[name] @ stream @ OV * (name != removed)
                added += outputs[name]
            stream = stream + added
        return patterns, outputs, stream @ W_U

    second = np.arange(N + 1, T)
    ask = second[:-1]
    samples = [np.concatenate([[0], h, h]) for h in (rng.permutation(np.arange(1, V))[:N] for _ in range(200))]

    def loss(removed=None):
        return np.mean([-np.log(softmax(run(ids, removed)[2]))[ask, ids[ask + 1]].mean() for ids in samples])

    score = {name: np.zeros(5) for layer in layers for name in layer}
    for ids in samples:
        patterns, outputs, _ = run(ids)
        for name, p in patterns.items():
            direct = outputs[name] @ W_U
            hit = direct[ask, ids[ask + 1]]
            score[name] += np.array([p[np.arange(1, T), np.arange(T - 1)].mean(), p[second, second - N].mean(),
                                     p[second, second - N + 1].mean(), p[:, 0].mean(),
                                     (hit - (direct[ask].sum(1) - hit) / (V - 1)).mean()]) / len(samples)
    base = loss()
    assert round(base, 2) == 0.40
    return patterns, score, {name: loss(name) - base for name in score}


def head_pattern_thumbnails():
    """DT79: the attention patterns of the note's six heads, with what each one does written underneath."""
    patterns, score, change = head_model()
    printed = {"1.0": [1.00, 0.00, 0.00, 0.15, 0.00, 1.99], "1.1": [0.08, 1.00, 0.00, 0.54, 0.00, 0.00],
               "1.2": [0.08, 0.00, 0.00, 1.00, 0.00, 0.00], "2.0": [0.08, 0.00, 1.00, 0.54, 5.00, 3.91],
               "2.1": [0.08, 0.00, 1.00, 0.54, -2.00, -0.34], "2.2": [1.00, 0.00, 0.00, 0.15, 0.00, 0.00]}
    for name, row in printed.items():
        assert np.allclose([*score[name], change[name]], row, atol=0.0051), name

    page = Page(height=668)
    cell, side = 16, 13 * 16
    letters = [None, *"ABCDEF" * 2]                             # None is <bos>, drawn as a dot
    kinds = {"1.0": "previous token", "1.1": "earlier copy", "1.2": "rests on start",
             "2.0": "induction", "2.1": "induction", "2.2": "previous token"}
    effects = {"1.0": "leaves a note for 2.0", "1.1": "writes nothing", "1.2": "writes nothing",
               "2.0": f"right token +{score['2.0'][4]:.2f}", "2.1": f"right token −{-score['2.1'][4]:.2f}",
               "2.2": "writes nothing"}
    gap = (page.width - 2 * MARGIN - 3 * (side + 18)) / 2
    for i, (name, pattern) in enumerate(patterns.items()):
        x = MARGIN + 18 + i % 3 * (side + 18 + gap)
        y = 74 + i // 3 * 318
        page.text(x, y - 40, name, BODY)
        page.text(x + side, y - 40, kinds[name], SMALL, PRIMARY, "right")
        frame = page.grid(x, y, [[shade(pattern[r, c]) if pattern[r, c] > 0.005 else None for c in range(13)]
                                 for r in range(13)], cell, cell)
        for c, letter in enumerate(letters):
            middle = (c + 0.5) * cell
            if letter:
                page.text(x + middle, y - 12, letter, SMALL, MUTED, "center")
                page.text(x - 11, y + middle, letter, SMALL, MUTED, "center")
            else:
                page.dot(x + middle, y - 12, MUTED, 2.5)
                page.dot(x - 11, y + middle, MUTED, 2.5)
        half = 7 * cell                                         # where the second copy of the letters starts
        page.line([(x + half, y), (x + half, frame.y2)], MUTED, 1)
        page.line([(x, y + half), (frame.x2, y + half)], MUTED, 1)
        voting = name in ("2.0", "2.1")
        page.text(frame.cx, frame.y2 + 22, effects[name], BODY if voting else SMALL, HOT if voting else INK, "center")
    return page
