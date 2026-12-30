"""Diagrams for theory/03-training/reinforcement-learning-for-reasoning.md."""

from common.diagram import *


def r1_training_stages():
    """DT46: R1-Zero is one stage of reinforcement learning; R1 puts two sets of readable examples around it.

    The DeepSeek-R1 paper says that both fine-tunes start from the base model, so the second one takes over
    only the examples that the first run wrote, not its weights.
    """
    page = Page(height=440)
    base, tune, reinforce, result = page.columns(4, gap=40)
    tall = 44

    def box(column, y, label, color=MUTED, size=BODY):
        fill = None if color == MUTED else tint(color, 0.14)
        return page.box(column.x, y, column.w, tall, label, color, fill, size)

    # R1-Zero.
    start, rl = box(base, 24, "base model"), box(reinforce, 24, "RL", PRIMARY)
    page.arrow([start.right, rl.left])
    page.arrow([rl.right, box(result, 24, "R1-Zero").left])
    page.line([(MARGIN, 92), (WIDTH - MARGIN, 92)], tint(MUTED, 0.5), 1)

    # R1: two runs from the same base model. Each begins with a fine-tune and ends with reinforcement learning.
    first, second = 200, 372
    starts = [box(base, y, "base model") for y in (first, second)]
    tunes = [box(tune, y, label, VIOLET) for y, label in ((first, "1 fine-tune"), (second, "4 fine-tune"))]
    rls = [box(reinforce, y, label, PRIMARY) for y, label in ((first, "2 RL"), (second, "5 final RL"))]
    for a, b, c in zip(starts, tunes, rls):
        page.arrow([a.right, b.left])
        page.arrow([b.right, c.left])
    page.arrow([rls[1].right, box(result, second, "R1").left])

    # The examples that feed the fine-tunes.
    cold = box(tune, 114, "a few thousand\nreadable examples", HOT, SMALL)
    page.arrow([cold.bottom, tunes[0].top], HOT)
    written = box(reinforce, 286, "about 800,000\nexamples", HOT, SMALL)
    page.arrow([rls[0].bottom, written.top], HOT)
    page.text(written.cx + 14, (rls[0].y2 + written.y) / 2, "3 generate, filter", SMALL, HOT)
    page.arrow([written.left, (tunes[1].cx, written.cy), tunes[1].top], HOT)
    page.arrow([written.right, box(result, written.y, "smaller models").left], HOT)
    return page
