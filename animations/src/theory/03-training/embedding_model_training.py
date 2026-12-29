"""Contrastive training with in-batch negatives: every other passage in the batch is a free negative.

ContrastiveInBatchNegatives: a batch of 8 query-passage pairs. On the left is the 8 x 8 table the
loss is computed from: row i holds query i's probabilities over all 8 passages, so the true pairs
lie on the diagonal and the other 56 entries are negatives. On the right the 16 embeddings are
drawn as points on a circle (a filled dot for a query, a ring for a passage). They start bunched
together, where every passage looks alike and the loss is close to that of a blind guess,
ln 8 = 2.079. Gradient descent on the loss spreads the pairs around the circle while keeping each
query on its own passage; the diagonal lights up and the loss falls to about 0.01.

The loss is the note's info_nce with its temperature of 0.05. The two-dimensional embeddings and
their starting angles are illustrative (the note uses 32 dimensions); the loss values shown come
from running the note's function on them.

Embedded in theory/03-training/embedding-model-training.md
Render with:  python animations/render.py contrastive-in-batch-negatives
"""

import numpy as np

from common.style import *

B, TEMPERATURE = 8, 0.05


def info_nce(queries, passages, temperature=TEMPERATURE):
    """The note's loss, also returning the table of probabilities."""
    q = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    p = passages / np.linalg.norm(passages, axis=1, keepdims=True)
    sims = q @ p.T / temperature
    sims -= sims.max(axis=1, keepdims=True)
    log_probs = sims - np.log(np.exp(sims).sum(axis=1, keepdims=True))
    return -np.diag(log_probs).mean(), np.exp(log_probs)


def check_against_note():
    rng = np.random.default_rng(0)
    passages = rng.normal(size=(8, 32))
    good = passages + 0.1 * rng.normal(size=(8, 32))
    bad = rng.normal(size=(8, 32))
    assert (info_nce(good, passages)[0].round(3), info_nce(bad, passages)[0].round(3)) == (0.0, 5.847)   # the note's output


def unit(angles):
    return np.stack([np.cos(angles), np.sin(angles)], axis=1)


def loss_of(angles):
    return info_nce(unit(angles[:B]), unit(angles[B:]))[0]


def train(steps=4000, rate=0.02, keep=(0, 12, 40, 120, 400, 4000)):
    """Gradient descent on the 16 angles (8 queries, then 8 passages), keeping a few snapshots."""
    rng = np.random.default_rng(0)
    passages = np.pi / 2 + np.deg2rad(rng.permutation(np.linspace(-4, 4, B)))
    queries = passages + np.deg2rad(rng.normal(0, 0.4, B))
    angles, shots = np.concatenate([queries, passages]), []
    for step in range(steps + 1):
        if step in keep:
            shots.append(angles.copy())
        slope = np.zeros(2 * B)
        for k in range(2 * B):
            nudge = np.zeros(2 * B); nudge[k] = 1e-5
            slope[k] = (loss_of(angles + nudge) - loss_of(angles - nudge)) / 2e-5
        angles = angles - rate * slope
    return shots


check_against_note()
SHOTS = train()
LOSSES = [loss_of(a) for a in SHOTS]
TABLES = [info_nce(unit(a[:B]), unit(a[B:]))[1] for a in SHOTS]
assert abs(LOSSES[0] - np.log(B)) < 0.1 and LOSSES[-1] < 0.02 and all(a > b for a, b in zip(LOSSES, LOSSES[1:]))

CELL = 0.58
GRID_X, GRID_Y = -3.55, 0.25                  # centre of the table
CENTRE, RADIUS = np.array([3.5, 0.25, 0.0]), 2.2


def cell_at(r, c):
    return np.array([GRID_X + (c - (B - 1) / 2) * CELL, GRID_Y + ((B - 1) / 2 - r) * CELL, 0])


def on_circle(angle):
    return CENTRE + RADIUS * np.array([np.cos(angle), np.sin(angle), 0])


class ContrastiveInBatchNegatives(LoopScene):
    def construct(self):
        # ---- Opening picture: an undecided table, and sixteen bunched embeddings ----
        cells = [[Square(CELL - 0.05, stroke_width=1, color=MUTED).set_fill(shade(TABLES[0][r, c], 0, 1), 1).move_to(cell_at(r, c))
                  for c in range(B)] for r in range(B)]
        table = VGroup(*[sq for line in cells for sq in line])
        heads = VGroup(*[T(f"p{c + 1}", size=SIZE_SMALL, color=VIOLET).move_to(cell_at(0, c) + 0.5 * UP) for c in range(B)],
                       *[T(f"q{r + 1}", size=SIZE_SMALL, color=PRIMARY).move_to(cell_at(r, 0) + 0.6 * LEFT) for r in range(B)])
        table_name = T("each row: one query's probabilities", size=SIZE_SMALL, color=MUTED).move_to(
            [GRID_X, GRID_Y - B * CELL / 2 - 0.4, 0])
        ring = Circle(radius=RADIUS, color=MUTED, stroke_width=1.5).move_to(CENTRE)
        key_dot = Dot(radius=0.09, color=PRIMARY)
        key_ring = Circle(radius=0.15, color=VIOLET, stroke_width=3)
        key = VGroup(key_dot, T("query", size=SIZE_SMALL, color=PRIMARY), key_ring, T("passage", size=SIZE_SMALL, color=VIOLET))
        key.arrange(RIGHT, buff=0.18).move_to([CENTRE[0], GRID_Y - B * CELL / 2 - 0.4, 0])
        key[2].shift(0.25 * RIGHT); key[3].shift(0.25 * RIGHT)
        points = [VGroup(Line(CENTRE, on_circle(a), color=PRIMARY if k < B else VIOLET, stroke_width=1.5, stroke_opacity=0.45),
                         Dot(on_circle(a), radius=0.09, color=PRIMARY) if k < B else
                         Circle(radius=0.15, color=VIOLET, stroke_width=3).move_to(on_circle(a)))
                  for k, a in enumerate(SHOTS[0])]

        def loss_text(value):
            return T(f"loss {value:.2f}", size=SIZE_BODY).move_to([CENTRE[0], 3.4, 0])

        loss = loss_text(LOSSES[0])
        guess = T("blind guess among 8: loss 2.08", size=SIZE_SMALL, color=MUTED).move_to([GRID_X, 3.55, 0])
        self.add(table, heads, table_name, ring, key, *points[B:], *points[:B], loss, guess)
        self.mark_loop_start()
        self.wait(0.7)

        # ---- 1. One table holds every comparison ----
        self.say("8 pairs in a batch: one table of 64 scores")
        sweep = SurroundingRectangle(VGroup(*cells[0]), color=HOT, buff=0.03, stroke_width=3)
        self.play(Create(sweep), run_time=0.4)
        self.play(sweep.animate.move_to(VGroup(*cells[B - 1]).get_center()), run_time=1.0, rate_func=linear)
        self.play(FadeOut(sweep), run_time=0.2)

        # ---- 2. Diagonal and negatives ----
        self.say("Diagonal: true pairs. The rest: free negatives")
        marks = VGroup(*[Square(CELL - 0.05, color=HOT, stroke_width=3).move_to(cell_at(i, i)) for i in range(B)])
        self.play(LaggedStart(*[Create(m) for m in marks], lag_ratio=0.1), run_time=0.9)
        self.wait(1.0)

        # ---- 3. Training spreads the pairs out ----
        self.say("Training pulls pairs together, pushes others apart")
        self.wait(0.3)
        for n in range(1, len(SHOTS)):
            turn = SHOTS[n] - SHOTS[n - 1]
            new_loss = loss_text(LOSSES[n])
            self.remove(loss)
            self.add(new_loss)
            loss = new_loss
            self.play(*[Rotate(points[k], angle=turn[k], about_point=CENTRE) for k in range(2 * B)],
                      *[cells[r][c].animate.set_fill(shade(TABLES[n][r, c], 0, 1), 1) for r in range(B) for c in range(B)],
                      run_time=0.9)
            self.wait(0.25)

        # ---- 4. The result ----
        self.say("Each query now picks out its own passage", color=GOOD)
        self.play(*[cells[i][i].animate.set_fill(GOOD, 1) for i in range(B)], marks.animate.set_stroke(GOOD),
                  loss.animate.set_color(GOOD), run_time=0.5)
        self.loop_back(hold=2.6)
