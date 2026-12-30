"""Diagrams for theory/03-training/scaling-laws.md."""

from common.diagram import *


def power_law_straight_line():
    """DT41: one power law on ordinary axes and on logarithmic ones."""
    exponent = 0.076                                       # Kaplan et al.'s fit for parameters, from the note
    kept = 10 ** -exponent                                 # what is left of the loss after a tenfold increase
    assert f"{1 - kept:.0%}" == "16%"

    def loss(n):
        """The loss as a share of the loss at 1 billion parameters. n is in billions."""
        return n ** -exponent

    page = Page(height=420)
    sizes = [1, 10, 100, 1000]
    for column, log in zip(page.columns(2, gap=48), (False, True)):
        page.text(column.x, 24, "logarithmic axes" if log else "ordinary axes", BODY)
        plot = page.plot(column.x + 44, 84, 262, 270, (1, 1000) if log else (0, 1000), (0.58, 1.06),
                         xticks=sizes if log else [0, 500, 1000], yticks=[0.6, 0.7, 0.8, 0.9, 1],
                         xlabel="parameters (billions" + (", log scale)" if log else ")"),
                         ylabel="relative loss" + (" (log scale)" if log else ""), xlog=log, ylog=log)
        for n in sizes[:-1]:                               # ten times the parameters, then the drop that buys
            plot.line([n, 10 * n, 10 * n], [loss(n), loss(n), loss(10 * n)], HOT, 2)
            if log or n == 100:                            # the first two steps are too narrow to label on the left
                (x, y), (x2, y2) = plot.at(n, loss(n)), plot.at(10 * n, loss(10 * n))
                page.text((x + x2) / 2, y - 14, "× 10", SMALL, HOT, "center")
                page.text(x2 + 8, (y + y2) / 2, f"−{1 - kept:.0%}", SMALL, HOT)
        steps = [10 ** (i / 60) for i in range(181)]       # closer together at the left, where the curve bends most
        plot.line(steps, [loss(n) for n in steps], PRIMARY, 3)
        plot.points(sizes, [loss(n) for n in sizes])
    return page


def tokens_per_parameter():
    """DT42: training tokens against parameters for four models, with the line at 20 tokens per parameter."""
    # Parameters and training tokens in billions, from the note's table.
    models = {"GPT-3": (175, 300), "Chinchilla": (70, 1400), "LLaMA 65B": (65.2, 1400), "Llama 3 405B": (405, 15_600)}
    ratio = {name: tokens / size for name, (size, tokens) in models.items()}
    assert [f"{r:.1f}" for r in ratio.values()] == ["1.7", "20.0", "21.5", "38.5"]

    page = Page(height=452)
    plot = page.plot(76, 50, 690, 340, (30, 1000), (100, 30_000), xticks=[30, 100, 300, 1000],
                     yticks={100: "100", 1000: "1,000", 10_000: "10,000"}, xlabel="parameters (billions, log scale)",
                     ylabel="training tokens (billions, log scale)", xlog=True, ylog=True)
    ends = [plot.at(n, 20 * n) for n in (30, 1000)]
    plot.line([30, 1000], [20 * 30, 20 * 1000], MUTED, 2, dashed=True)
    tilt = math.degrees(math.atan2(ends[0][1] - ends[1][1], ends[1][0] - ends[0][0]))
    x, y = plot.at(480, 20 * 480)
    page.text(x, y + 20, "20 tokens per parameter", SMALL, MUTED, "center", angle=tilt)

    # How far a model is from the line, on this scale.
    for name in ("GPT-3", "Llama 3 405B"):
        size, tokens = models[name]
        (x, y), (_, line) = plot.at(size, tokens), plot.at(size, 20 * size)
        away = 1 if y > line else -1
        page.arrow([(x, line + 3 * away), (x, y - 8 * away)], HOT, 2.5)
    # Each name, its year and its own ratio, at an offset from the point.
    for name, year, dx, dy, align in (("GPT-3", 2020, 16, 0, "left"), ("Chinchilla", 2022, 6, 32, "left"),
                                      ("LLaMA 65B", 2023, -6, -32, "right"), ("Llama 3 405B", 2024, -16, -4, "right")):
        size, tokens = models[name]
        x, y = plot.at(size, tokens)
        page.dot(x, y, PRIMARY, 6)
        r = f"{ratio[name]:.1f}" if ratio[name] < 10 else f"{ratio[name]:.0f}"
        page.text(x + dx, y + dy, f"{name} ({year})\n{r} per parameter", SMALL, INK, align)
    return page
