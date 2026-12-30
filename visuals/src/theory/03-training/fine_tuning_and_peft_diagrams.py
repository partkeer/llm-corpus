"""Diagrams for theory/03-training/fine-tuning-and-peft.md."""

from common.diagram import *


def where_peft_attaches():
    """DT43: the same frozen layers four times, each with the small trained part that one method adds."""
    page = Page(height=550)
    methods = {"adapters": "a small layer after each part", "prefix tuning": "vectors at every layer",
               "prompt tuning": "vectors at the input only", "LoRA": "thin matrices beside a weight matrix"}
    frozen = {"color": MUTED, "fill": tint(MUTED, 0.14)}
    trained = {"color": None, "fill": HOT, "radius": 0}

    for panel, (method, adds) in zip(page.columns(4, gap=24), methods.items()):
        left, flow = panel.x, panel.x + 109                # flow is the x of the line that runs down the panel
        page.text(left, 24, method, BODY)
        page.text(left, 64, "input", SMALL, MUTED)
        for i in range(4):
            page.box(flow - 26 + 14 * i, 50, 10, 28, None, radius=0, **frozen)
        if method == "prompt tuning":
            for i in (1, 2):
                page.box(flow - 26 - 14 * i, 50, 10, 28, **trained)

        above = 82                                         # where the arrow into the next layer starts
        for layer, top in (("layer 1", 106), ("layer 2", 296)):
            page.box(left, top, panel.w, 166)
            page.text(left + 8, top + 150, layer, SMALL, MUTED)
            attention = page.box(flow - 55, top + 20, 110, 34, "attention", size=SMALL, **frozen)
            forward = page.box(flow - 55, top + 92, 110, 34, "feed-forward", size=SMALL, **frozen)
            page.arrow([(flow, above), attention.top])
            page.arrow([attention.bottom, forward.top])
            above = top + 166
            page.line([forward.bottom, (flow, above)])
            if method == "adapters":
                for y in (attention.y2 + 8, forward.y2 + 10):       # squeezed in the middle, like the layer itself
                    page.shape([(flow - 28, y), (flow + 28, y), (flow + 9, y + 9), (flow + 28, y + 18),
                                (flow - 28, y + 18), (flow - 9, y + 9)], None, HOT)
            elif method == "prefix tuning":
                for i in range(2):
                    page.box(left + 8 + 14 * i, attention.cy - 14, 10, 28, **trained)
                page.arrow([(left + 35, attention.cy), attention.left], HOT, head=8)
            elif method == "LoRA":
                side, start, end = left + 27, attention.y - 13, attention.y2 + 16
                page.line([(flow, start), (side, start), (side, end), (flow - 9, end)], HOT, corner=6)
                page.box(side - 15, attention.y + 1, 30, 7, **trained)
                page.box(side - 3.5, attention.y + 14, 7, 30, **trained)
                page.dot(flow, start, HOT, 3)
                page.plus(flow, end, HOT, 8)
        page.arrow([(flow, above), (flow, 486)])
        page.text(left, 522, wrap(adds, panel.w), SMALL, HOT)
    return page
