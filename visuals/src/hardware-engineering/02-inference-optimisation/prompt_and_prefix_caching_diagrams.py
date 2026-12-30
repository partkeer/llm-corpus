"""Diagrams for hardware-engineering/02-inference-optimisation/prompt-and-prefix-caching.md."""

from common.diagram import *


def radix_tree():
    """DH24: a new request beside the tree of stored prompts, with the path that they share lit."""
    x, w, h = [120, 376, 602], [200, 170, 174], 34         # the three levels of the tree
    page = Page(height=386)

    def piece(level, y, name, width=None, color=None):
        """A run of tokens: solid if it belongs to the new request, outlined if not."""
        return page.box(x[level], y, width or w[level], h, name, None if color else VIOLET, color or tint(VIOLET, 0.14))

    page.text(MARGIN, 63, "request", BODY)
    system, chat, question = [piece(i, 46, name, width, color) for i, (name, width, color) in enumerate([
        ("system prompt", x[1] - x[0] - 3, HOT), ("chat A", x[2] - x[1] - 3, HOT), ("follow-up A3", None, PRIMARY)])]
    page.text(span(system, chat).cx, 30, "already stored", SMALL, HOT, "center")
    page.text(question.cx, 30, "new work", SMALL, PRIMARY, "center")

    names = ["follow-up A1", "follow-up A2", "follow-up A3", "follow-up B1", "follow-up B2"]
    leaves = [piece(2, 132 + 46 * i + 16 * (i > 2), name, None, PRIMARY if name == "follow-up A3" else None)
              for i, name in enumerate(names)]
    page.text(MARGIN, leaves[0].cy, "stored prompts", BODY)
    chat_a = piece(1, leaves[1].y, "chat A", None, HOT)
    chat_b = piece(1, (leaves[3].y + leaves[4].y) / 2, "chat B")
    trunk = piece(0, (chat_a.y + chat_b.y) / 2, "system prompt", None, HOT)
    root = page.circle(MARGIN + 27, trunk.cy, 27, "root", HOT)

    def branch(parent, child, color=MUTED, width=1.5):
        middle = (parent.x2 + child.x) / 2
        page.arrow([parent.right, (middle, parent.cy), (middle, child.cy), child.left], color, width, corner=0)

    for parent, child in [(trunk, chat_b), (chat_a, leaves[0]), (chat_a, leaves[1]), (chat_b, leaves[3]),
                          (chat_b, leaves[4])]:
        branch(parent, child)
    branch(chat_a, leaves[2], PRIMARY, 3)
    branch(trunk, chat_a, HOT, 3)
    page.arrow([root.right, trunk.left], HOT, 3)
    return page


def cost_of_reuse():
    """DH25: the cost of a shared prefix with and without caching, for one and two requests and for up to ten."""
    write, read = 1.25, 0.1

    def cached(n):
        return write + (n - 1) * read

    assert [round(cached(n), 2) for n in (1, 2, 10)] == [1.25, 1.35, 2.15]      # the table in the note
    crossing = (write - read) / (1 - read)                 # where write + (n - 1) * read = n
    faint = shade(0.75, color=INK)
    page = Page(height=350)
    left, right = page.columns(2, gap=64)

    def panel(column, xlim, ylim, xticks, yticks, counts):
        """Both costs against the number of requests, with a marker for every whole number of them."""
        plot = page.plot(column.x + 30, 50, column.w - 30, 236, xlim, ylim, xticks=xticks, yticks=yticks,
                         xlabel="requests sharing the prefix", ylabel="cost (1 = one full read)")
        plot.line((counts[0], counts[-1]), (counts[0], counts[-1]), faint, dashed=True)
        plot.points(counts, counts, faint)
        plot.line((counts[0], counts[-1]), (cached(counts[0]), cached(counts[-1])))
        plot.points(counts, [cached(n) for n in counts])
        return plot

    near = panel(left, (0.8, 2.2), (0, 2.5), [1, 2], [0, 1, 2], [1, 2])
    for n, ours, theirs in [(1, -16, 17), (2, 17, -16)]:
        x, y = near.at(n, cached(n))
        page.text(x, y + ours, f"{cached(n):.2f}", BODY, PRIMARY, "center")
        page.text(x, near.at(n, n)[1] + theirs, f"{n:.2f}", BODY, faint, "center")
    x, y = near.at(crossing, crossing)
    page.dot(x, y, HOT, 7, hollow=True)
    page.line([(x, y + 7), (x, y + 50)], HOT)
    page.text(x, y + 64, "same cost", SMALL, HOT, "center")
    x, y = near.at(1.62, 1.86)
    page.text(x, y, "without caching", SMALL, faint, "right")
    page.text(near.at(1.6, 0)[0], near.at(1.6, cached(1.6))[1] + 23, "with caching", SMALL, PRIMARY, "center")

    far = panel(right, (0, 10.4), (0, 10.5), [1, 2, 5, 10], [0, 2, 4, 6, 8, 10], list(range(1, 11)))
    x, y = far.at(10, 10)
    page.text(x - 16, y, "10.00", BODY, faint, "right")
    x, y = far.at(5.2, 6.6)
    page.text(x, y, "without caching", SMALL, faint, "right")
    x, y = far.at(10, cached(10))
    page.text(x, y - 18, "2.15", BODY, PRIMARY, "center")
    page.text(far.at(8.6, 0)[0], y + 24, "with caching", SMALL, PRIMARY, "right")
    return page


def cache_friendly_prompt():
    """DH26: a prompt sent twice with the time at its start, and the same prompt with the time at its end."""
    stable = [("tools", 90), ("system prompt", 150), ("documents", 170), ("history", 166)]     # widths are made up
    left, h, gap = 124, 34, 3
    page = Page(height=350)

    def prompt(y, name, first):
        """The prompt sent at 10:41 and again at 10:42, with the time first or last. Only a matching start is reused."""
        page.text(MARGIN, y, name, BODY)
        reuse = 0 if first else len(stable)
        for row, time in enumerate(["10:41", "10:42"]):
            parts = [(time, 64), *stable] if first else [*stable, (time, 64)]
            top, x, boxes = y + 20 + row * (h + 8), left, []
            page.text(MARGIN, top + h / 2, f"request {row + 1}", SMALL, MUTED)
            for i, (label, w) in enumerate(parts):
                color = HOT if i < reuse else PRIMARY
                boxes.append(page.box(x, top, w, h, label, None if row else MUTED, color if row else None, SMALL,
                                      radius=4))
                x += w + gap
        assert x - gap == WIDTH - MARGIN
        clock, rest = (boxes[0], span(boxes[1], boxes[-1])) if first else (boxes[-1], span(boxes[0], boxes[-2]))
        page.bracket(clock.x, clock.x2, top + h + 12, "changed", "below", PRIMARY)
        page.bracket(rest.x, rest.x2, top + h + 12, "unchanged, computed again" if first else "unchanged, reused",
                     "below", PRIMARY if first else HOT)

    prompt(30, "time at the start", True)
    prompt(206, "time at the end", False)
    return page
