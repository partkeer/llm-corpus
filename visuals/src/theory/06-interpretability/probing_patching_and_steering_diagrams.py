"""Diagrams for theory/06-interpretability/probing-patching-and-steering.md."""

import numpy as np

from common.diagram import *


def denoising_and_noising():
    """DT75: patching one part of two small circuits, in both directions, and whether the behaviour appears."""
    page = Page(height=356)
    box_w, box_h, gate_w, gap, step = 116, 36, 44, 12, 28
    columns = page.columns(2, gap=40)
    # Each run has its own state. The patch gives part A the other one.
    experiments = (("denoising", "corrupted run, A made clean", False), ("noising", "clean run, A corrupted", True))
    circuits = (("the behaviour needs A and B", "and", all), ("the behaviour needs A or B", "or", any))

    for column, (name, what, _) in zip(columns, experiments):
        page.text(column.x, 26, name, BODY)
        page.text(column.x + text_width(name, BODY) + 14, 26, what, SMALL, MUTED)
    for y, (needs, gate, rule) in zip((72, 220), circuits):
        page.text(MARGIN, y, needs, BODY)
        for column, (_, _, run_is_clean) in zip(columns, experiments):
            before, after = rule([run_is_clean] * 2), rule([not run_is_clean, run_is_clean])
            both = page.box(column.x + box_w + step, y + 22, gate_w, 2 * box_h + gap, gate)
            for i, (part, clean) in enumerate((("A", not run_is_clean), ("B", run_is_clean))):
                color = HOT if part == "A" else PRIMARY if clean else MUTED
                box = page.box(column.x, both.y + i * (box_h + gap), box_w, box_h,
                               f"{part} {'clean' if clean else 'corrupted'}", color,
                               tint(color, 0.14) if clean else None, SMALL, dashed=not clean)
                page.arrow([box.right, (both.x, box.cy)], color)
            page.arrow([both.right, (both.x2 + step, both.cy)])
            mark = page.tick if after else page.cross
            mark(both.x2 + step + 16, both.cy)
            words = {(False, False): "still absent", (True, False): "lost",
                     (False, True): "restored", (True, True): "still there"}[before, after]
            page.text(both.x2 + step + 34, both.cy - 10, words, SMALL, GOOD if after else BAD)
            effect = ("no change", MUTED) if before == after else ("changed", INK)
            page.text(both.x2 + step + 34, both.cy + 11, effect[0], SMALL, effect[1])
    return page


def steering_vector():
    """DT76: the difference between two averages, and the same difference added to a new activation."""
    page = Page(height=356)
    rng = np.random.default_rng(5)
    left, right = (Box(c.x, 48, c.w, 288) for c in page.columns(2, gap=40))      # two views of the same plane
    without = rng.normal((108, 182), (26, 22), (30, 2))
    shown = rng.normal((226, 100), (26, 22), (30, 2))
    start, end = without.mean(0), shown.mean(0)
    vector = end - start

    def on(frame, point):
        return frame.x + point[0], frame.y + point[1]

    for frame, title, faint in ((left, "subtract the averages", 1), (right, "add to a new activation", 0.35)):
        page.text(frame.x, 26, title, BODY)
        page.box(*frame, color=tint(MUTED, 0.6))
        for cloud, color, hollow in ((without, MUTED, True), (shown, PRIMARY, False)):
            for point in cloud:
                page.dot(*on(frame, point), tint(color, 0.8 * faint), 3.5, hollow)

    # The two averages, and the vector between them. Arrows stop at the edge of the marker they point to.
    radius = 8
    short = vector * (1 - (radius + 3) / np.linalg.norm(vector))
    page.arrow([on(left, start), on(left, start + short)], HOT, 3.5, head=13)
    for point, color in ((start, MUTED), (end, PRIMARY)):
        page.circle(*on(left, point), radius, color=INK, fill=color, width=2)
    page.text(left.x + 16, left.y2 - 20, "behaviour absent", SMALL, MUTED)
    page.text(left.x2 - 16, left.y + 20, "behaviour shown", SMALL, PRIMARY, "right")
    page.text(*on(left, start + vector / 2 + (22, 22)), "steering vector", SMALL, HOT)

    # The same vector, added to a new activation once with each sign.
    new = (start + end) / 2 + (24, 26)
    for sign in (1, -1):
        page.arrow([on(right, new), on(right, new + sign * short)], HOT, 3.5, head=13)
        page.circle(*on(right, new + sign * vector), radius, color=INK, fill=BG, width=2)
    page.circle(*on(right, new), radius, color=INK, fill=INK, width=2)
    page.text(*on(right, new + (20, 14)), "new activation", SMALL)
    page.text(right.x2 - 16, on(right, new + vector)[1] - 24, "strength +1", SMALL, HOT, "right")
    page.text(right.x + 16, on(right, new - vector)[1] + 25, "strength −1", SMALL, HOT)
    return page


def toy_network_results():
    """The note's script up to its patching step: probe accuracy and share restored, for "a > b" and "c > 0"."""
    rng = np.random.default_rng(0)

    def data(n):
        x = rng.uniform(-1, 1, size=(n, 3))
        return x, (x[:, 0] > x[:, 1]).astype(float)

    sizes = [3, 16, 16, 1]
    weights = [rng.normal(size=(i, o)) * np.sqrt(2 / i) for i, o in zip(sizes, sizes[1:])]
    biases = [np.zeros(o) for o in sizes[1:]]

    def rest(h1):
        """From the first hidden layer to the output."""
        h2 = np.maximum(h1 @ weights[1] + biases[1], 0)
        return (h2 @ weights[2] + biases[2])[:, 0], h2

    def first(x):
        return np.maximum(x @ weights[0] + biases[0], 0)

    for _ in range(3000):
        x, y = data(256)
        h1 = first(x)
        logit, h2 = rest(h1)
        g = ((1 / (1 + np.exp(-logit))) - y)[:, None] / len(x)
        g2 = (g @ weights[2].T) * (h2 > 0)
        g1 = (g2 @ weights[1].T) * (h1 > 0)
        for w, b, inputs, grad in zip(weights, biases, (x, h1, h2), (g1, g2, g)):
            w -= 0.5 * inputs.T @ grad
            b -= 0.5 * grad.sum(0)

    x, y = data(4000)
    h1, positive = first(x), (x[:, 2] > 0).astype(float)
    clean, corrupt = first(x[(y == 1) & (positive == 1)][:400]), first(x[(y == 0) & (positive == 0)][:400])

    def probe(target):
        inputs = np.c_[h1, np.ones(len(h1))]
        w = np.linalg.lstsq(inputs[:2000], 2 * target[:2000] - 1, rcond=None)[0]
        return ((inputs[2000:] @ w > 0) == target[2000:]).mean()

    def restored(target):
        u = h1[target == 1].mean(0) - h1[target == 0].mean(0)
        u /= np.linalg.norm(u)
        patched = corrupt + ((clean - corrupt) @ u)[:, None] * u
        return (rest(patched)[0] - rest(corrupt)[0]).mean() / (rest(clean)[0] - rest(corrupt)[0]).mean()

    return [probe(t) for t in (y, positive)], [restored(t) for t in (y, positive)]


def represented_is_not_used():
    """DT77: probe accuracy and the share restored by patching, for the two facts in the note's small network."""
    probed, restored = toy_network_results()
    assert [f"{v:.1%}" for v in probed] == ["96.7%", "96.3%"] and [f"{v:.0%}" for v in restored] == ["97%", "-1%"]

    page = Page(height=312)
    zero, scale, bar_h = 204, 5.1, 34                        # x of 0%, pixels per percentage point
    facts = ("a > b, the task", "c > 0, irrelevant")
    groups = (("is it represented?", "probe accuracy", probed, ".1f"),
              ("is it used?", "share of the logit gap restored by patching", restored, ".0f"))
    for y, (question, measure, values, digits) in zip((26, 186), groups):
        page.text(MARGIN, y, question, BODY)
        page.text(MARGIN + text_width(question, BODY) + 16, y, measure, SMALL, MUTED)
        for i, (fact, value) in enumerate(zip(facts, values)):
            top = y + 24 + i * (bar_h + 10)
            color = HOT if value < 0 else PRIMARY
            page.box(zero + min(value, 0) * 100 * scale, top, abs(value) * 100 * scale, bar_h, None, None, color,
                     radius=0)
            page.text(zero - 16, top + bar_h / 2, fact, SMALL, INK, "right")
            page.text(zero + max(value, 0) * 100 * scale + 10, top + bar_h / 2,
                      f"{value * 100:{digits}}%".replace("-", "−"), BODY, color)
        page.line([(zero, y + 18), (zero, y + 24 + 2 * bar_h + 16)])

    # What a probe scores by guessing, seen on its two bars.
    half = zero + 50 * scale
    page.text(half, 26, "guessing: 50%", SMALL, INK, "center")
    for top in (50, 50 + bar_h + 10):
        page.line([(half, top), (half, top + bar_h)], BG, width=2, dashed=True)
    return page
