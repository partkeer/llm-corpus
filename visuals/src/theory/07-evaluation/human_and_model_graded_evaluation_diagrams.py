"""Diagrams for theory/07-evaluation/human-and-model-graded-evaluation.md."""

from functools import lru_cache

import numpy as np

from common.diagram import *

MODELS, VOTES, OUTPUTS, LABELLED = 5, 3000, 20_000, 400      # the sizes in the note's code


@lru_cache
def _simulation():
    """The note's worked example, run in the same order with the same seed, so that it gives the same numbers."""
    rng = np.random.default_rng(0)
    out = {"true": np.array([1000.0, 1040.0, 1100.0, 1120.0, 1250.0])}
    mean = out["true"].mean()

    def win_prob(r_a, r_b):
        return 1 / (1 + 10 ** ((r_b - r_a) / 400))

    def fit(a, b, a_wins):
        """The Bradley-Terry ratings that best explain each row of votes. The rows are fitted side by side."""
        wins = np.zeros((len(a), MODELS, MODELS))
        row = np.arange(len(a))[:, None]
        np.add.at(wins, (row, a, b), a_wins)
        np.add.at(wins, (row, b, a), ~a_wins)
        games, s = wins + wins.transpose(0, 2, 1), np.ones((len(a), MODELS))
        for _ in range(200):
            s = wins.sum(2) / (games / (s[:, :, None] + s[:, None, :])).sum(2)
            s /= s.mean(1, keepdims=True)
        r = 400 * np.log10(s)
        return r - r.mean(1, keepdims=True) + mean

    def online(a, b, a_wins):
        """Chess-style Elo, with an update after every vote."""
        r = [1000.0] * MODELS
        for i, j, won in zip(a.tolist(), b.tolist(), a_wins.tolist()):
            change = 32 * (won - win_prob(r[i], r[j]))
            r[i] += change
            r[j] -= change
        return np.array(r) - np.mean(r) + mean

    # 1. The arena.
    a = rng.integers(0, MODELS, VOTES)
    b = (a + rng.integers(1, MODELS, VOTES)) % MODELS
    a_wins = rng.random(VOTES) < win_prob(out["true"][a], out["true"][b])
    out["fitted"] = fit(a[None], b[None], a_wins[None])[0]
    again = rng.integers(0, VOTES, (200, VOTES))               # the votes resampled 200 times, for the intervals
    out["low"], out["high"] = np.percentile(fit(a[again], b[again], a_wins[again]), [2.5, 97.5], axis=0)
    order = rng.permutation(VOTES)
    out["online"] = online(a, b, a_wins), online(a[order], b[order], a_wins[order])

    # 2. The judge that leans towards the answer it reads first.
    quality_a = rng.normal(size=2000)
    quality_b = quality_a + 0.5 * rng.normal(size=2000)
    a_first = quality_a - quality_b + 0.4 + 0.7 * rng.normal(size=2000) > 0
    b_first = quality_b - quality_a + 0.4 + 0.7 * rng.normal(size=2000) > 0
    out["a_wins"] = 100 * a_first.mean(), 100 * (1 - b_first.mean())

    # 3. The pass/fail judge, and the outputs that a person also labelled.
    out["human"] = rng.random(OUTPUTS) < 0.08
    out["judge"] = np.where(out["human"], rng.random(OUTPUTS) < 0.80, rng.random(OUTPUTS) < 0.02)
    out["labelled"] = rng.choice(OUTPUTS, LABELLED, replace=False)
    return out


def ratings_and_order():
    """DT86: five models rated from the same votes, by one fit and by online Elo in two orders."""
    sim = _simulation()
    first, second = sim["online"]
    # The table in the note's output.
    assert [f"{v:.0f}" for v in sim["fitted"]] == ["1010", "1025", "1098", "1126", "1251"]
    assert [f"{v:.0f}" for v in sim["low"]] == ["992", "1008", "1084", "1111", "1235"]
    assert [f"{v:.0f}" for v in sim["high"]] == ["1029", "1041", "1112", "1142", "1268"]
    assert [f"{v:.0f}" for v in first] == ["1109", "953", "1067", "1102", "1279"]
    assert [f"{v:.0f}" for v in second] == ["1020", "947", "1124", "1114", "1305"]

    page = Page(height=444)
    row = 66
    plot = page.plot(120, 44, 656, row * MODELS, (920, 1320), (MODELS, 0),
                     xticks=[1000, 1100, 1200, 1300], xlabel="rating")
    for i in range(MODELS):
        page.text(MARGIN, plot.at(1000, i + 0.5)[1], f"model {i + 1}", BODY)
        plot.line([sim["true"][i]] * 2, [i + 0.14, i + 0.86], INK, 2.5)
        plot.interval((sim["low"][i], i + 0.32), (sim["high"][i], i + 0.32), PRIMARY)
        plot.points([sim["fitted"][i]], [i + 0.32], PRIMARY)
        plot.line([first[i], second[i]], [i + 0.68] * 2, HOT, 2)
        plot.points([first[i]], [i + 0.68], HOT, 5)
        plot.points([second[i]], [i + 0.68], HOT, 5, hollow=True)
    page.text(plot.at(sim["true"][0], 0)[0], 30, "true", SMALL, INK, "center")
    page.text(plot.at(sim["high"][0], 0)[0] + 14, plot.at(1000, 0.32)[1], "fitted to all votes, 95% interval", SMALL,
              PRIMARY)
    page.text(plot.at(first[0], 0)[0] + 14, plot.at(1000, 0.68)[1], "online Elo, two orders", SMALL, HOT)
    return page


def judge_position_bias():
    """DT87: how often a judge prefers A to an equally good B, for each order of the two answers."""
    shown_first, shown_second = _simulation()["a_wins"]
    both = (shown_first + shown_second) / 2
    assert [f"{v:.0f}" for v in (shown_first, shown_second, both)] == ["67", "31", "49"]

    page = Page(height=282)
    left, tall, pitch, scale = 208, 44, 72, (WIDTH - MARGIN - 208) / 100
    page.text(MARGIN, 30, "the judge reads", SMALL, MUTED)
    rows = [("A", "B", shown_first, PRIMARY), ("B", "A", shown_second, PRIMARY), (None, None, both, HOT)]
    for i, (one, two, wins, color) in enumerate(rows):
        y = 54 + pitch * i
        if one:
            shown = page.strip(MARGIN, y, tall, [(name, PRIMARY if name == "A" else MUTED, 48) for name in (one, two)],
                               gap=34, size=BODY)
            page.text((shown[0].x2 + shown[1].x) / 2, y + tall / 2, "→", BODY, MUTED, "center")
        else:
            page.text(MARGIN, y + tall / 2, "both orders,\naveraged", BODY, HOT)
        page.bar(left, y, tall, [(wins, f"A wins {wins:.0f}%", color), (100 - wins, "", tint(MUTED, 0.35))], scale)
        page.text(WIDTH - MARGIN - 8, y + tall / 2, "B wins", SMALL, INK, "right")
    middle = left + 50 * scale
    page.line([(middle, 44), (middle, 54 + pitch * 2 + tall + 8)], INK, 2, dashed=True)
    page.line([(middle, 54), (middle, 54 + tall)], PRIMARY, 2)              # dark dashes where the bar is bright
    page.line([(middle, 58), (middle, 54 + tall)], BG, 2, dashed=True)
    page.text(middle, 30, "50%: equally good", SMALL, INK, "center")
    return page


def _kappa(x, y):
    """Cohen's kappa for two lists of pass/fail verdicts, as in the note's code."""
    observed = (x == y).mean()
    by_chance = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    return (observed - by_chance) / (1 - by_chance)


def agreement_against_kappa():
    """DT88: right and wrong calls of a judge that passes everything and of a real one, on 200 outputs."""
    sim = _simulation()
    bad, real = sim["human"], sim["judge"]
    squares, rows = 200, 8

    def of_200(mask):
        return round(squares * mask.mean())

    # How many of 200 outputs fall in each group, from the 20,000 of the note.
    failing, missed, alarms = of_200(bad), of_200(bad & ~real), of_200(~bad & real)
    assert (failing, missed, alarms) == (16, 3, 4) and failing == 2 * rows
    judges = [("always says pass", np.zeros_like(bad), range(failing), ()),
              ("a real judge", real, (3, 8, 14), (37, 78, 101, 164))]       # the cells of the wrong calls
    assert (len(judges[1][2]), len(judges[1][3])) == (missed, alarms)

    right, wrong = tint(GOOD, 0.55), BAD
    page = Page(height=316)

    def calls(x, y, columns, wrong_cells, cell):
        """A block of outputs, one square each, with a cross on every wrong call."""
        colors = [[wrong if r + rows * c in wrong_cells else right for c in range(columns)] for r in range(rows)]
        grid = page.grid(x, y, colors, cell, cell)
        for n in wrong_cells:
            page.cross(*grid.cell(n % rows, n // rows).middle, BG, 7)
        return grid

    for i, (fill, meaning) in enumerate(((right, "right call"), (wrong, "wrong call"))):
        x = MARGIN + 136 * i
        page.box(x, 20, 14, 14, color=None, fill=fill, radius=0)
        page.text(x + 22, 27, meaning, SMALL, MUTED)
    page.cross(MARGIN + 143, 27, BG, 7)

    for column, (name, verdict, missed_cells, alarm_cells) in zip(page.columns(2, gap=48), judges):
        cell = (column.w - 12) / (squares / rows)
        page.text(column.x, 68, name, BODY)
        page.text(column.x2, 68, f"{failing} bad outputs", SMALL, HOT, "right")
        calls(column.x, 86, (squares - failing) // rows, alarm_cells, cell)
        block = calls(column.x2 - 2 * cell, 86, 2, missed_cells, cell)
        page.box(block.x - 3, block.y - 3, block.w + 6, block.h + 6, color=HOT, width=2, radius=2)
        caught = 100 * verdict[bad].mean()
        for y, label, value, color in (
                (block.y2 + 32, "agrees with people", f"{100 * (verdict == bad).mean():.1f}%", INK),
                (block.y2 + 58, "kappa", f"{_kappa(verdict, bad):.2f}", INK),
                (block.y2 + 84, "bad outputs caught", f"{caught:.0f}%", HOT)):
            page.text(column.x, y, label, SMALL, MUTED if color == INK else color)
            page.text(column.x2, y, value, BODY, color, "right")
    # The table in the note's output.
    assert [f"{100 * (v == bad).mean():.1f} {_kappa(v, bad):.2f} {v[bad].mean():.2f}" for _, v, *_ in judges] == [
        "92.1 0.00 0.00", "96.6 0.77 0.80"]
    return page


def judge_plus_humans():
    """DT89: the judge's average on everything plus the people's correction on a sample, and what it gains."""
    sim = _simulation()
    human, judge, labelled = sim["human"].astype(float), sim["judge"].astype(float), sim["labelled"]
    people, gap = human[labelled], human[labelled] - judge[labelled]
    fix = gap.mean()
    together = judge.mean() + fix
    # Half the width of each 95% interval, with the formulas in the note's code.
    half_people = 1.96 * np.sqrt(people.var() / people.size)
    half_together = 1.96 * np.sqrt(judge.var() / judge.size + gap.var() / gap.size)
    assert [f"{100 * v:.1f}" for v in (human.mean(), judge.mean(), people.mean(), half_people, together,
                                       half_together)] == ["7.9", "8.2", "7.0", "2.5", "8.2", "2.1"]
    assert fix == 0 and (gap > 0).sum() == (gap < 0).sum() == 9          # the judge's two kinds of error cancel here

    page = Page(height=456)
    flow = {"color": PRIMARY, "fill": tint(PRIMARY, 0.14)}
    rows, h = (24, 128), 58
    everything, sample = (page.box(24, y, 148, h, label)
                          for y, label in zip(rows, ("20,000\noutputs", "400 of\nthem")))
    alone, both = (page.box(216, y, 148, h, label, **flow)
                   for y, label in zip(rows, ("judge", "people\nand judge")))
    volume = page.box(408, rows[0], 184, h, f"judge's average\n{100 * judge.mean():.1f}% fail", **flow)
    correction = page.box(408, rows[1], 184, h, f"people − judge\n{100 * fix:.1f} points", HOT, tint(HOT, 0.14))
    middle = (volume.cy + correction.cy) / 2
    plus = page.plus(628, middle)
    result = page.box(672, middle - h / 2, 104, h, f"{100 * together:.1f}%\nfail", **flow)
    for a, b in ((everything, alone), (alone, volume), (sample, both), (both, correction), (plus, result)):
        page.arrow([a.right, b.left])
    page.arrow([everything.bottom, sample.top])
    page.text(everything.cx + 14, (everything.y2 + sample.y) / 2, "at random", SMALL, MUTED)
    page.arrow([volume.right, (plus.cx, volume.cy), plus.top])
    page.arrow([correction.right, (plus.cx, correction.cy), plus.bottom])

    plot = page.plot(216, 254, 376, 132, (0, 12), (0, 3), xlabel="share of outputs that fail (%)",
                     xticks=(0, 3, 6, 9, 12), yticks=())
    truth = 100 * human.mean()
    plot.vline(truth)
    page.text(plot.at(truth, 0)[0], 238, f"truth {truth:.1f}%", SMALL, MUTED, "center")
    for y, name, value, half, color in ((2.5, "judge alone", judge.mean(), None, MUTED),
                                        (1.5, "people alone", people.mean(), half_people, VIOLET),
                                        (0.5, "judge + people", together, half_together, PRIMARY)):
        value *= 100
        words = f"{value:.1f}%, no interval"
        if half:
            half *= 100
            plot.interval((value - half, y), (value + half, y), color)
            words = f"{value:.1f} ± {half:.1f}%"
        plot.points([value], [y], color, 5.5)
        page.text(200, plot.at(0, y)[1], name, SMALL, INK, "right")
        page.text(608, plot.at(0, y)[1], words, SMALL, INK)
    return page
