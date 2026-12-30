"""Diagrams for theory/03-training/preference-and-alignment-tuning.md."""

from common.diagram import *


def rlhf_and_dpo():
    """DT45: RLHF trains a judge and learns from its scores; DPO learns from the same rankings directly."""
    page = Page(height=446)
    wide, tall = 172, 56
    first, second, third = (MARGIN + i * (WIDTH - 2 * MARGIN - wide) / 2 for i in range(3))   # the three columns

    def models(y):
        """The two boxes that both methods share: the model that tuning starts from, and the one being tuned."""
        start = page.box(first, y, wide, tall, "starting model", PRIMARY, tint(PRIMARY, 0.14))
        tuned = page.box(second, y, wide, tall, "model\nbeing tuned", PRIMARY, tint(PRIMARY, 0.14))
        page.arrow([(start.x2, y + 16), (tuned.x, y + 16)], PRIMARY)
        page.text((start.x2 + tuned.x) / 2, y, "copy", SMALL, MUTED, "center")
        page.line([(start.x2, y + 40), (tuned.x, y + 40)], INK, 2, dashed=True)
        page.text((start.x2 + tuned.x) / 2, y + 57, "leash", SMALL, INK, "center")
        return start, tuned

    # RLHF: demonstrations make the starting model, rankings make the judge, and the judge scores the answers.
    y = 170
    page.text(MARGIN, 32, "RLHF", HEAD)
    start, tuned = models(y)
    judge = page.box(third, y, wide, tall, "reward model", HOT, tint(HOT, 0.14))
    for box, step, data in ((start, "step 1", "demonstrations"), (judge, "step 2", "rankings")):
        page.text(box.x, 72, step, SMALL, MUTED)
        source = page.box(box.x, 88, wide, 40, data)
        page.arrow([source.bottom, box.top])
    page.arrow([(tuned.x2, y + 16), (judge.x, y + 16)], PRIMARY)
    page.arrow([(judge.x, y + 40), (tuned.x2, y + 40)], HOT)
    page.text((tuned.x2 + judge.x) / 2, y, "answers", SMALL, MUTED, "center")
    page.text((tuned.x2 + judge.x) / 2, y + 57, "scores", SMALL, HOT, "center")
    page.bracket(tuned.x, judge.x2, y + 76, "step 3, repeated many times")

    # DPO: the rankings stand where the judge stood.
    y = 354
    page.line([(MARGIN, 296), (WIDTH - MARGIN, 296)], tint(MUTED, 0.5), 1)
    page.text(MARGIN, 324, "DPO", HEAD)
    _, tuned = models(y)
    pairs = page.box(third, y, wide, tall, "same rankings,\nas pairs")
    page.arrow([pairs.left, tuned.right])
    page.text((tuned.x2 + pairs.x) / 2, y + 12, "directly", SMALL, MUTED, "center")
    return page
