"""Diagrams for theory/04-generation/logprobs-calibration-and-uncertainty.md."""

import numpy as np

from common.diagram import *


def _simulation():
    """The 20,000 simulated answers of the note's "Seeing it in numbers", with the same seed.

    Returns the confidence each model states, and whether each answer is right.
    """
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0.3, 1.0, 20_000)
    correct = rng.random(20_000) < true_p
    logit = np.log(true_p / (1 - true_p))
    return {"calibrated": true_p,
            "overconfident": 1 / (1 + np.exp(-2.5 * logit)),
            "rescaled": 1 / (1 + np.exp(-2.5 * logit / 2.5))}, correct


def _bins(conf):
    """The answers in each bin of width 0.1, as ten masks."""
    return [(conf > low) & (conf <= low + 0.1) for low in np.round(np.arange(0, 1, 0.1), 1)]


def _error(conf, correct):
    """Expected calibration error over all ten bins, as the note defines it."""
    return sum(m.mean() * abs(correct[m].mean() - conf[m].mean()) for m in _bins(conf) if m.any())


def reliability_diagram():
    """DT53: accuracy against stated confidence, for two models and for one of them after a repair."""
    models, correct = _simulation()
    error = {name: f"{_error(conf, correct):.3f}" for name, conf in models.items()}
    upper = {name: _bins(conf)[5:] for name, conf in models.items()}      # the five bins from 50% to 100%
    says = {name: [models[name][m].mean() for m in upper[name]] for name in models}
    right = {name: [correct[m].mean() for m in upper[name]] for name in models}
    # The numbers printed in the note.
    assert error == {"calibrated": "0.004", "overconfident": "0.119", "rescaled": "0.004"}
    assert [f"{v:.2f}" for v in right["calibrated"]] == ["0.55", "0.65", "0.76", "0.85", "0.95"]
    assert [f"{v:.2f}" for v in right["overconfident"]] == ["0.50", "0.58", "0.61", "0.68", "0.86"]
    # What the overconfident model says about the same five groups of answers once it is rescaled.
    says_now = [models["rescaled"][m].mean() for m in upper["overconfident"]]

    page = Page(height=460)
    ticks = {v / 100: f"{v}%" for v in range(50, 101, 10)}
    left, after = [page.plot(x, 70, 300, 330, (0.5, 1.0), (0.45, 1.0), xticks=ticks, yticks=ticks,
                             xlabel="confidence the model states", ylabel="how often it is right") for x in (64, 464)]
    for panel, heading in ((left, "two models"), (after, "after temperature scaling")):
        page.text(panel.box.x - 10, 22, heading, BODY)
        panel.line([0.5, 1.0], [0.5, 1.0], MUTED, 1.5, dashed=True)

    x, y = says["overconfident"], right["overconfident"]
    left.area(x, y, x, BAD, 0.22)
    left.line(says["calibrated"], right["calibrated"], GOOD)
    left.points(says["calibrated"], right["calibrated"], GOOD)
    left.line(x, y, BAD)
    page.line([left.at(x[3], x[3]), left.at(x[3], y[3])], HOT, 3)
    left.points(x, y, BAD)
    page.text(*left.at(0.52, 0.90), f"calibrated\nerror {error['calibrated']}", SMALL, GOOD)
    page.text(*left.at(0.62, 0.50), f"overconfident\nerror {error['overconfident']}", SMALL, BAD)
    page.text(*left.at(0.855, 0.62), f"says {x[3]:.0%}\nright {y[3]:.0%}", SMALL, HOT)

    # Rescaling changes what the model says and not which answers are right, so each group moves sideways.
    for before, now, accuracy in zip(x, says_now, y):
        after.points([before], [accuracy], tint(BAD, 0.7))
        page.arrow([after.at(before - 0.009, accuracy), after.at(now + 0.01, accuracy)], MUTED, head=7)
        after.points([now], [accuracy], GOOD)
    page.text(*after.at(x[4], y[4] - 0.035), "before", SMALL, tint(BAD, 0.9), "center")
    page.text(*after.at(says_now[4] - 0.02, y[4]), "after", SMALL, GOOD, "right")
    page.text(*after.at(0.52, 0.95), f"rescaled by T = 2.5\nerror {error['rescaled']}", SMALL, GOOD)
    return page


def semantic_entropy():
    """DT54: ten wordings that mean one thing and ten that mean five, with the entropy of each count."""
    agree = ["Paris", "It's Paris", "Paris, France", "That is Paris", "Paris, I think", "The city of Paris",
             "It must be Paris", "Surely Paris", "Paris, of course", "I'd say Paris"]
    differ = [wording for city in ("Paris", "Lyon", "Marseille", "Toulouse", "Lille")
              for wording in (city, f"It's {city}")]
    assert len(set(agree)) == len(set(differ)) == 10

    def entropy(counts):
        p = np.array(counts) / sum(counts)
        return abs(float(-(p * np.log(p)).sum()))

    page = Page(height=392)
    row, gap, top = 32, 10, 50
    for column, heading, answers, groups in zip(page.columns(2), ("one meaning", "five meanings"), (agree, differ),
                                                ([10], [2] * 5)):
        page.text(column.x, 24, heading, BODY)
        y = top
        for size in groups:                                # one outline round each group of answers
            rows = size // 2
            page.box(column.x, y, column.w, rows * row + (rows - 1) * gap, None, HOT, tint(HOT, 0.14))
            y += rows * (row + gap)
        for i, answer in enumerate(answers):
            page.text(column.x + 16 + i % 2 * 180, top + i // 2 * (row + gap) + row / 2, answer, SMALL)
        by_wording, by_meaning = entropy([1] * 10), entropy(groups)
        assert (f"{by_wording:.2f}", f"{by_meaning:.2f}") == ("2.30", "0.00" if groups == [10] else "1.61")
        page.text(column.x, 282, "entropy", SMALL, MUTED)
        for y, name, value, color in ((300, "by wording", by_wording, MUTED), (338, "by meaning", by_meaning, HOT)):
            left, width = column.x + 104, value * 86       # pixels for an entropy of 1
            page.text(column.x, y + 13, name, SMALL, color)
            page.line([(left, y - 3), (left, y + 29)], MUTED)
            if value:
                page.box(left, y, width, 26, None, color, color, radius=0)
            page.text(left + width + 10, y + 13, f"{value:.2f}", SMALL, color)
    return page
