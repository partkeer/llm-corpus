"""Diagrams for theory/02-architecture/context-window-behaviour.md."""

from common.diagram import *


def three_length_limits():
    """DT24: the maximum, trained and effective lengths as bars, and what happens past the end of each."""
    # The lengths are made up: only their meaning matters, and the picture has no numbers.
    accepted, trained, useful, fades = 540, 390, 150, 320         # x where each bar ends, and where the fade ends
    height, pitch, right = 40, 100, WIDTH - MARGIN
    page = Page(height=350)
    page.text(right, 24, "not to scale", SMALL, MUTED, "right")
    rows = [("maximum", "what the provider accepts"), ("trained", "the longest text seen in training"),
            ("effective", "what the model uses well, which depends on the task")]
    tops = [40 + pitch * i for i in range(3)]
    for (name, meaning), y in zip(rows, tops):
        page.text(MARGIN, y - 16, name, BODY)
        page.text(MARGIN + text_width("effective", BODY) + 14, y - 16, meaning, SMALL, MUTED)
    for end, after, y in ((accepted, "rejected or cut short", tops[0]),
                          (trained, "output can become nonsense", tops[1])):
        page.box(MARGIN, y, end - MARGIN, height, color=None, fill=PRIMARY, radius=0)
        page.box(end, y, right - end, height, after, BAD, tint(BAD, 0.14), SMALL, radius=0, dashed=True)
    # Accuracy has no edge to fall off, so the last bar fades out in thin slices.
    y, steps = tops[2], 60
    page.box(MARGIN, y, useful - MARGIN, height, color=None, fill=HOT, radius=0)
    for i in range(steps):
        x, w = useful + (fades - useful) * i / steps, (fades - useful) / steps
        page.box(x, y, w + 0.5, height, color=None, fill=tint(HOT, 1 - (i + 1) / steps), radius=0)
    page.text(fades + 12, y + height / 2, "quiet loss of accuracy", SMALL, HOT)
    # The first two can come in either order.
    y = tops[0] + height + 14
    page.arrow([(trained, y), (accepted, y)], INK, both=True)
    page.text(accepted + 12, y, "either can be longer", SMALL)
    page.arrow([(MARGIN, 310), (right, 310)], MUTED)
    page.text(WIDTH / 2, 330, "tokens in the context", SMALL, MUTED, "center")
    return page


def lost_in_the_middle():
    """DT25: accuracy against the position of the document that holds the answer, for GPT-3.5-Turbo."""
    # Liu et al. (2023), Table 6 (20 documents, indices 0, 4, 9, 14 and 19) and Table 1 (no documents).
    position, accuracy, without = [1, 5, 10, 15, 20], [75.8, 57.2, 53.8, 55.4, 63.2], 56.1
    page = Page(height=440)
    plot = page.plot(76, 54, 700, 318, (0, 21), (50, 80), yticks={v: f"{v}%" for v in (50, 60, 70, 80)},
                     xticks=position, xlabel="place of the answer among 20 documents", ylabel="correct answers")

    def crossing(i):                                  # where the line between two points meets the dashed one
        share = (without - accuracy[i]) / (accuracy[i + 1] - accuracy[i])
        return position[i] + share * (position[i + 1] - position[i])

    start, end = crossing(1), crossing(3)
    plot.hline(without)
    plot.line(position, accuracy)
    worse = [start, 10, 15, end], [without, 53.8, 55.4, without]
    plot.area(worse[0], worse[1], [without] * 4, HOT, 0.4)
    plot.line(*worse, HOT)
    for x, y in zip(position, accuracy):
        color = HOT if y < without else PRIMARY
        plot.points([x], [y], color, 5)
        at_x, at_y = plot.at(x, y)
        page.text(at_x + (30 if x == 5 else 0), at_y + (20 if y < without else -18), f"{y}%", SMALL, color, "center")
    page.text(*plot.at(20.9, without - 1.4), f"no documents {without}%", SMALL, MUTED, "right")
    page.text(*plot.at(12.5, 58.3), "worse than no documents", SMALL, HOT, "center")
    return page


def position_interpolation():
    """DT26: the positions given to the same long text when extrapolating and when interpolating."""
    trained, length, tokens = 2048, 4096, 32           # an example; one dot stands for 128 tokens
    page = Page(height=380)
    left, right = 32, WIDTH - 32                       # leaves room for the label of the last mark
    at = page.axis(left, 316, right - left, (0, length),
                   ticks={v: f"{v:,}" for v in (0, trained, length)}, label="position given to the token")
    top, bottom, first, second = 48, 316, 116, 246
    page.box(left, top, at(trained) - left, bottom - top, None, None, tint(PRIMARY, 0.14), radius=0)
    page.box(at(trained), top, right - at(trained), bottom - top, None, None, tint(BAD, 0.14), radius=0)
    page.line([(at(trained), top), (at(trained), bottom)], MUTED, dashed=True)
    page.text((left + at(trained)) / 2, 30, "angles seen in training", SMALL, PRIMARY, "center")
    page.text((at(trained) + right) / 2, 30, "angles never seen", SMALL, BAD, "center")
    places = [(i + 0.5) * length / tokens for i in range(tokens)]
    squeeze = trained / length
    for p in places:
        page.line([(at(p), first + 8), (at(p * squeeze), second - 8)], tint(MUTED, 0.55), 1)
    for p in places:
        page.dot(at(p), first, PRIMARY if p < trained else BAD, 5)
        page.dot(at(p * squeeze), second, HOT, 4)
    page.text(left + 12, first - 32, "extrapolating", BODY)
    page.text(left + 12, second + 32, "interpolating", BODY)
    return page
