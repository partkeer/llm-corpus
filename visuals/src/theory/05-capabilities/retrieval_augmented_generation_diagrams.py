"""Diagrams for theory/05-capabilities/retrieval-augmented-generation.md."""

from common.diagram import *


def _fraction(times, k1, length=1, b=0.75):
    """The fraction in the BM25 formula. length is the document's length divided by the average."""
    return times / (times + k1 * (1 - b + b * length))


def bm25_saturation():
    """DT59: what each repeat of a word adds to its BM25 score, and what a long document loses."""
    def score(k1, length=1):
        return lambda times: _fraction(times, k1, length)

    usual, slower, long = score(1.2), score(2), score(1.2, length=3)
    first, tenth = usual(1), usual(10) - usual(9)
    assert (f"{first:.2f}", f"{tenth:.2f}") == ("0.45", "0.01")

    page = Page(height=416)
    left, right = [page.plot(x, 78, 312, 272, (0, 10.4), (0, 1.12), xticks=[0, 2, 4, 6, 8, 10],
                             yticks={0: "0", 0.5: "0.5", 1: "1"}, xlabel="times the word appears (tf)",
                             ylabel="fraction of the word's IDF") for x in (64, 456)]
    for panel, heading in ((left, "how fast repeats stop counting"), (right, "a long document")):
        page.text(panel.box.x - 10, 24, heading, BODY)
        panel.hline(1)

    # Left: a document of average length, beside a line on which every repeat counts as much as the first.
    left.line([0, 1.12 / first], [0, 1.12], MUTED, 2)
    page.text(*left.at(2.8, 1.07), "plain counting", SMALL, MUTED)
    left.curve(slower, 0, 10, tint(PRIMARY, 0.75), 2, dashed=True)
    left.curve(usual, 0, 10)
    left.interval((1, 0), (1, first), HOT, 3, cap=0.01)
    left.points(range(1, 11), [usual(n) for n in range(1, 11)], radius=3.5)
    left.points([1, 10], [first, usual(10)], HOT)
    page.text(*left.at(1.35, 0.17), f"1st adds {first:.2f}", SMALL, HOT)
    page.text(left.at(10, 0)[0], left.at(0, usual(10))[1] - 16, f"10th adds {tenth:.2f}", SMALL, HOT, "right")
    page.text(*left.at(4.3, 0.56), "k₁ = 2", SMALL, PRIMARY)
    page.text(*left.at(2.55, 0.89), "k₁ = 1.2", SMALL, PRIMARY)

    # Right: the same word in a document of average length and in one three times as long.
    right.curve(usual, 0, 10)
    right.curve(long, 0, 10, VIOLET)
    page.arrow([right.at(4, usual(4) - 0.02), right.at(4, long(4) + 0.02)])
    page.text(*right.at(2.0, 0.88), "average length", SMALL, PRIMARY)
    page.text(*right.at(4.6, 0.48), "3 × average length", SMALL, VIOLET)
    return page


def rank_fusion():
    """DT60: the note's two queries, each with its BM25 list and its dense list merged by rank."""
    page = Page(height=444)
    sparse_side, middle, dense_side = page.columns(3, gap=112)
    tall, pitch = 46, 62
    for column, name in ((sparse_side, "BM25"), (middle, "merged"), (dense_side, "dense")):
        page.text(column.cx, 26, name, BODY, INK, "center")

    def row(column, y, rank, name, score=None, color=MUTED):
        """One place in a ranked list."""
        box = page.box(column.x, y, column.w, tall, color=color, fill=tint(color, 0.14))
        page.text(box.x + 11, box.cy, str(rank), SMALL, MUTED if color == MUTED else color)
        page.text(box.x + 31, box.cy - (10 if score else 0), name)
        if score:
            page.text(box.x + 31, box.cy + 10, f"{score:.4f}", SMALL, color)
        return box

    def query(top, words, sparse, dense, right):
        """One query. The lists hold the documents in the order the note's code returns them."""
        page.text(middle.cx, top, f'"{words}"', SMALL, MUTED, "center")
        places = [(names, name, rank) for names in (sparse, dense) for rank, name in enumerate(names, 1)]
        scores = {}
        for _, name, rank in places:
            scores[name] = scores.get(name, 0) + 1 / (60 + rank)
        merged = sorted(scores, key=scores.get, reverse=True)       # in a tie, the order of the BM25 list stays
        y = [top + 20 + pitch * i for i in range(3)]
        colors = {name: HOT if name == right else MUTED for name in merged}
        ends = {name: row(middle, y[i], i + 1, name, scores[name], colors[name]) for i, name in enumerate(merged)}
        lines = []
        for names, name, rank in places:
            start = row(sparse_side if names is sparse else dense_side, y[rank - 1], rank, name, None, colors[name])
            lines.append((start.right, ends[name].left) if names is sparse else (start.left, ends[name].right))
            lines[-1] += (rank, colors[name])
        for a, b, rank, color in sorted(lines, key=lambda line: line[3] == HOT):
            page.arrow([a, b], color, 2.5 if color == HOT else 1.5)
        for a, b, rank, color in lines:
            at = [p + (q - p) * 0.24 for p, q in zip(a, b)]
            page.text(*at, f"1/{60 + rank}", SMALL, INK if color == MUTED else color, "center", backed=True)
        return merged, y

    merged, _ = query(64, "what does error E4071 mean", ["E4071: expired", "E4017: disk full"],
                      ["E4017: disk full", "E4071: expired"], "E4071: expired")
    assert merged.index("E4071: expired") == 0
    merged, y = query(232, "I forgot my password", ["password rules"],
                      ["recover login", "password rules", "reset router"], "recover login")
    assert merged == ["password rules", "recover login", "reset router"]
    page.box(sparse_side.x, y[1], sparse_side.w, tall, "recover login:\nmissed", tint(MUTED, 0.6), size=SMALL,
             text_color=MUTED, dashed=True)
    return page


# Forty-six made-up vectors, as points on a map 352 wide and 412 tall. The first 4 are in all three layers
# of the graph, the first 13 in the lower two and all of them in the bottom one.
VECTORS = [
    (138, 144), (41, 270), (318, 102), (268, 370), (197, 153), (283, 270), (105, 301), (191, 319), (315, 211),
    (211, 266), (97, 42), (49, 151), (275, 73), (274, 225), (55, 297), (34, 342), (316, 129), (14, 154),
    (258, 128), (75, 96), (204, 358), (220, 329), (171, 178), (149, 44), (234, 31), (28, 224), (337, 148),
    (175, 119), (270, 41), (264, 193), (102, 185), (215, 105), (139, 183), (72, 349), (74, 257), (40, 93),
    (326, 186), (226, 198), (154, 299), (98, 70), (98, 118), (190, 86), (80, 218), (205, 388), (229, 73),
    (230, 157)]
CENTRES = [(282, 214), (175, 156), (63, 303), (82, 84), (208, 333), (296, 104), (55, 186), (203, 68)]
QUERY = (241, 221)
MAP_W, MAP_H = 352, 412


def _nearest(points, place):
    """The numbers of the points, nearest to the place first."""
    return sorted(range(len(points)), key=lambda i: math.dist(points[i], place))


def _cell(centre):
    """The part of the map that is nearer to this centre than to any other, as the corners of its outline."""
    corners = [(0, 0), (MAP_W, 0), (MAP_W, MAP_H), (0, MAP_H)]
    for other in CENTRES:
        if other == centre:
            continue

        def inside(p):                                     # above zero on this centre's side of the halfway line
            return math.dist(p, other) ** 2 - math.dist(p, centre) ** 2

        kept = []
        for p, q in zip(corners, corners[1:] + corners[:1]):
            if inside(p) >= 0:
                kept.append(p)
            if inside(p) * inside(q) < 0:
                share = inside(p) / (inside(p) - inside(q))
                kept.append((p[0] + (q[0] - p[0]) * share, p[1] + (q[1] - p[1]) * share))
        corners = kept
    return corners


def _links(count):
    """Links among the first `count` vectors: two are linked if no other lies in the circle between them."""
    pairs = [(a, b) for b in range(count) for a in range(b)]
    middle = {(a, b): [(p + q) / 2 for p, q in zip(VECTORS[a], VECTORS[b])] for a, b in pairs}
    return [pair for pair in pairs
            if all(math.dist(VECTORS[k], middle[pair]) >= math.dist(VECTORS[pair[0]], middle[pair])
                   for k in range(count) if k not in pair)]


def _walk(start, links):
    """Move to the linked vector nearest the query until none is nearer. Returns the stops and all it looked at."""
    stops, seen = [start], {start}
    while True:
        around = [b if a == stops[-1] else a for a, b in links if stops[-1] in (a, b)]
        seen.update(around)
        best = min([stops[-1], *around], key=lambda i: math.dist(VECTORS[i], QUERY))
        if best == stops[-1]:
            return stops, seen
        stops.append(best)


def ivf_and_hnsw():
    """DT61: the same vectors searched with a clustered index (left) and with a layered graph (right)."""
    page = Page(height=536)
    top, x_left, x_right = 100, MARGIN, WIDTH - MARGIN - MAP_W
    for x, name, how in ((x_left, "IVF", "opens the 2 nearest clusters"),
                         (x_right, "HNSW", "follows links, layer by layer")):
        page.text(x, 24, name, BODY)
        page.text(x, 47, how, SMALL, MUTED)
    truth = _nearest(VECTORS, QUERY)[:4]                   # the four vectors that an exact search would return

    def query(x, y):
        """The query, as a diamond so that it does not look like one of the vectors."""
        page.shape([(x, y - 9), (x + 7, y), (x, y + 9), (x - 7, y)], BG, INK, 1)

    # IVF: every vector belongs to the cluster with the nearest centre, and two clusters are opened.
    def flat(p):
        return x_left + p[0], top + p[1]

    opened = _nearest(CENTRES, QUERY)[:2]
    cluster = [_nearest(CENTRES, v)[0] for v in VECTORS]
    for i, centre in enumerate(CENTRES):
        page.shape([flat(p) for p in _cell(centre)], None, tint(HOT, 0.14) if i in opened else None)
    for centre in CENTRES:
        page.shape([flat(p) for p in _cell(centre)], tint(PRIMARY, 0.7))
    for i, v in enumerate(VECTORS):
        page.dot(*flat(v), HOT if cluster[i] in opened else MUTED, 4)
    for i in truth:
        page.circle(*flat(VECTORS[i]), 9.5, color=GOOD if cluster[i] in opened else BAD, width=2)
    missed, = [i for i in truth if cluster[i] not in opened]
    query(*flat(QUERY))
    for (x, y), word, color in ((flat(QUERY), "query", INK), (flat(VECTORS[missed]), "missed", BAD),
                                (flat((QUERY[0] + 55, QUERY[1])), "found", GOOD)):
        page.text(x, y + 23, word, SMALL, color, "center")
    page.text(*flat((168, 212)), "compared", SMALL, HOT, "center")

    # HNSW: three layers, seen from an angle. The walk starts at the top, at the dot farthest from the query.
    tall, lean, gap = 112, 56, 38
    here, before, compared = _nearest(VECTORS[:4], QUERY)[-1], None, set()
    for level, (count, name) in enumerate(((4, "4 dots, long links"), (13, "13 dots"),
                                           (len(VECTORS), "all 46, short links"))):
        y = top + level * (tall + gap)

        def tilted(p):
            down = p[1] / MAP_H
            return x_right + lean * (1 - down) + p[0] / MAP_W * (MAP_W - lean), y + down * tall

        page.text(x_right, y - 17, name, SMALL, PRIMARY)
        page.shape([tilted(p) for p in ((0, 0), (MAP_W, 0), (MAP_W, MAP_H), (0, MAP_H))], tint(PRIMARY, 0.7))
        links = _links(count)
        for a, b in links:
            page.line([tilted(VECTORS[a]), tilted(VECTORS[b])], tint(PRIMARY, 0.6), 1)
        stops, seen = _walk(here, links)
        compared |= seen
        if before:
            page.arrow([before, tilted(VECTORS[here])], HOT, 2, dashed=True)
        for i in range(count):
            page.dot(*tilted(VECTORS[i]), HOT if i in seen else MUTED, 3.5)
        for a, b in zip(stops, stops[1:]):
            page.arrow([tilted(VECTORS[a]), tilted(VECTORS[b])], HOT, 3)
        query(*tilted(QUERY))
        if level == 0:
            page.text(tilted(VECTORS[here])[0], tilted(VECTORS[here])[1] + 18, "start", SMALL, HOT, "center")
        here, before = stops[-1], tilted(VECTORS[stops[-1]])
    assert here == truth[0] and compared.issuperset(truth)
    for i in truth:
        page.circle(*tilted(VECTORS[i]), 7, color=GOOD, width=2)
    return page


def encoders_compared():
    """DT62: three ways to score a passage against a query, and where the two texts first meet in each."""
    page = Page(height=482)
    panels = page.columns(3, gap=28)
    cell, step = 20, 24                                    # the width of a token, and from one token to the next
    tokens, encoder, vectors, score = 98, 142, 242, 366    # the top edge of each stage, the same in every panel
    meeting = 326                                          # where two texts encoded apart meet
    deep, tall = 74, 44                                    # the height of an encoder and of a vector

    def tokens_of(x, count, name, color):
        """The tokens of one text, with its name above. Returns the middle of each token."""
        cells = page.strip(x, tokens, cell, [("", color, cell)] * count, gap=step - cell)
        page.text(span(cells[0], cells[-1]).cx, tokens - 15, name, SMALL, color, "center")
        return [c.cx for c in cells]

    def encode(xs, color, name_at=0.5):
        """An encoder that reads the tokens at xs, with its name part of the way down. Returns its box."""
        box = page.box(xs[0] - 12, encoder, xs[-1] - xs[0] + 24, deep, color=color, fill=tint(color, 0.14))
        page.text(box.cx, box.y + deep * name_at, "encoder", SMALL, INK, "center")
        for x in xs:
            page.arrow([(x, tokens + cell), (x, encoder)], head=7)
        return box

    def vector(x, color):
        """One vector, as a column of four numbers. Returns its box."""
        page.arrow([(x, encoder + deep), (x, vectors)], head=7)
        numbers = [0.35 + 0.6 * ((5 * i + x / step) % 7) / 6 for i in range(4)]        # illustrative values
        return page.grid(x - 7, vectors, [[shade(v, color=color)] for v in numbers], 14, tall / 4)

    def meet(points, bend):
        """A yellow curve between two places where the texts meet."""
        page.line(arc(*points, bend), HOT, 1.5)

    for panel, name, kept in zip(panels, ("bi-encoder", "late interaction", "cross-encoder"),
                                 ("1 vector per passage", "1 vector per token", "nothing")):
        left, middle = panel.x + 4, panel.cx
        page.text(middle, 24, name, BODY, INK, "center")
        apart = name != "cross-encoder"
        if apart:
            page.box(left + 100, 68, 132, 230, None, tint(MUTED, 0.6), tint(INK, 0.05), dashed=True)
            page.text(left + 166, 54, "in advance", SMALL, MUTED, "center")
        query = tokens_of(left, 3, "query", PRIMARY)
        passage = tokens_of(left + 108, 5, "passage", VIOLET)
        result = page.box(middle - 38, score, 76, 32, "score")
        page.text(middle, score + 50, f"stored: {kept}", SMALL, MUTED, "center")

        if name == "bi-encoder":                           # they meet as two finished vectors
            ends = [vector(encode(xs, color).cx, color).bottom for xs, color in ((query, PRIMARY), (passage, VIOLET))]
            for x, y in ends:
                page.line([(x, y), (x, meeting), (middle, meeting)], HOT, 2.5, corner=8)
            page.arrow([(middle, meeting), result.top])
            page.dot(middle, meeting, HOT, 6)
            page.text(middle + 12, meeting + 20, "at the end", SMALL, HOT)
        elif apart:                                        # each query token finds its best partner
            for xs, color in ((query, PRIMARY), (passage, VIOLET)):
                encode(xs, color)
                for x in xs:
                    vector(x, color)
            for q, p in zip(query, (passage[4], passage[2], passage[0])):
                sag = (meeting - vectors - tall) * (p - q) / (passage[4] - query[0])       # the longest reaches down
                meet([(q, vectors + tall), (p, vectors + tall)], -sag)
            page.arrow([(middle, meeting), result.top])
            page.text(middle + 12, meeting + 20, "token by token", SMALL, HOT)
        else:                                              # they meet inside, in every layer
            box = encode(query + passage, MUTED, 0.8)
            for q in query:
                for p in passage:
                    meet([(q, encoder + 14), (p, encoder + 14)], -(p - q) * 0.17)
            for x, color in [(q, PRIMARY) for q in query] + [(p, VIOLET) for p in passage]:
                page.dot(x, encoder + 14, color, 4)
            page.arrow([(middle, box.y2), result.top])
            page.text(middle + 12, box.y2 + 20, "every layer", SMALL, HOT)

    page.arrow([(170, 456), (WIDTH - 210, 456)], both=True)
    page.text(MARGIN, 456, "faster search", BODY)
    page.text(WIDTH - MARGIN, 456, "sharper judgement", BODY, align="right")
    return page


def seven_failure_points():
    """DT63: the pipeline from question to answer, with each known failure pinned to one of its stages."""
    page = Page(height=350)
    middle, deep = 176, 50                                 # the top edge and the height of the stages
    places = page.columns(5, gap=38)

    def stage(place, y, name, color):
        fill = tint(color, 0.14) if color != MUTED else None
        return page.box(place.x, y, place.w, deep, name, color, fill)

    question, search, prompt, model, answer = [
        stage(place, middle, name, color) for place, name, color in zip(
            places, ("question", "retrieve,\nrerank", "assemble\nprompt", "generate", "answer"),
            (MUTED, PRIMARY, PRIMARY, VIOLET, VIOLET))]
    documents = stage(places[1], 88, "documents", PRIMARY)

    # The question that tells the two kinds of failure apart, on the border between them.
    border = (prompt.x2 + model.x) / 2
    page.line([(border, 66), (border, 326)], HOT, 2, dashed=True)
    page.text(border, 26, "is the right text in the prompt?", SMALL, HOT, "center")
    page.text(border - 14, 50, "no: retrieval problem", SMALL, PRIMARY, "right")
    page.text(border + 14, 50, "yes: generation problem", SMALL, VIOLET)

    for start, end in ((question, search), (search, prompt), (prompt, model), (model, answer)):
        page.arrow([start.right, end.left])
    page.arrow([documents.bottom, search.top])

    def pin(start, x, y, number, name, color):
        """A numbered failure, joined to the stage it belongs to."""
        badge = page.circle(x, y, 12, str(number), None, color)
        page.line([start, badge.left if start[1] == y else badge.top], color)
        page.text(x + 20, y, name)

    pin(documents.right, documents.x2 + 32, documents.cy, 1, "missing\ncontent", PRIMARY)
    for box, failures, color in ((search, {2: "missed the\ntop ranked"}, PRIMARY),
                                 (prompt, {3: "not in\ncontext"}, PRIMARY),
                                 (model, {4: "not\nextracted", 5: "wrong\nformat"}, VIOLET),
                                 (answer, {6: "incorrect\nspecificity", 7: "incomplete"}, VIOLET)):
        for i, (number, name) in enumerate(failures.items()):
            x, y = box.x + 12, box.y2 + 36 + 52 * i
            pin((x, y - 36 if i == 0 else y - 40), x, y, number, name, color)
    return page
