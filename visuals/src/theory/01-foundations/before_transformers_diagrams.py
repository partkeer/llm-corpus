"""Diagrams for theory/01-foundations/before-transformers.md."""

from common.diagram import *


def how_history_is_kept():
    """DT7: the ways the earlier words reach the prediction, in four designs, on the same sentence."""
    words, answer = ["the", "cat", "sat", "on", "the"], "mat"
    W, H, GAP, WINDOW = 46, 34, 10, 2                      # a word's size, the space between two, the n-gram's reach

    page = Page(height=436)
    first, second = page.columns(2, gap=48)

    def panel(x, y, name, history, chain, links):
        """chain: whether a vector is passed from word to word. links: which words feed the prediction directly."""
        page.text(x, y, name, BODY)
        page.text(x, y + 22, history, SMALL, MUTED)
        target = page.box(x + first.w - 56, y + 42, 56, H, answer, dashed=True)
        used = [chain or i in links for i in range(len(words))]
        cells = page.strip(x, y + 132, H, [(w, PRIMARY if u else None, W) for w, u in zip(words, used)], GAP, BODY)
        nodes = cells
        if chain:
            nodes = [page.circle(c.cx, y + 98, 11, color=PRIMARY, fill=tint(PRIMARY, 0.3)) for c in cells]
            for cell, node in zip(cells, nodes):
                page.arrow([cell.top, node.bottom], head=7)
            for a, b in zip(nodes, nodes[1:]):
                page.arrow([a.right, b.left], HOT, 2.5)
        for i in links:                                    # up from the word or its vector, then along to the right
            page.line([nodes[i].top, (nodes[i].cx, target.cy)], HOT, 2.5)
        page.arrow([(nodes[links[0]].cx - 1.25, target.cy), target.left], HOT, 2.5)

    everything, last = list(range(len(words))), len(words) - 1
    lower = 248
    panel(first.x, 28, "n-grams, first neural models", "only the last few words", False, everything[-WINDOW:])
    panel(second.x, 28, "RNN", "one vector, updated word by word", True, [last])
    panel(first.x, lower, "RNN with attention", "that vector, plus a look back", True, everything)
    panel(second.x, lower, "transformer", "every earlier word, directly", False, everything)
    return page


def lstm_memory_lane():
    """DT8: three steps of an LSTM's cell state and of an ordinary RNN's hidden state, one above the other."""
    STEPS, PITCH = 3, 246                                  # how many words are drawn, and the width of one step
    SCALE, ADD, SQUASH = 44, 132, 206                      # where in a step the memory is scaled, added to, squashed

    page = Page(height=418)

    def lane(top, name, memory, fate, color, first, inputs, squash):
        """The memory as a straight line, and what is done to it at every step."""
        page.text(MARGIN, top, name, BODY)
        after = MARGIN + text_width(name + "  ", BODY)
        page.text(after, top, memory + ":", SMALL, MUTED)
        page.text(after + text_width(memory + ": "), top, fate, SMALL, BAD if squash else color)
        y = top + 66
        starts, begin = [MARGIN + i * PITCH for i in range(STEPS)], MARGIN
        if squash:
            for x in starts:                               # the line runs into each squashing box and out again
                box = page.box(x + SQUASH - 29, y - 17, 58, 34, "tanh", BAD, tint(BAD, 0.3))
                page.line([(begin, y), box.left], color, 5)
                begin = box.x2
        page.arrow([(begin, y), (WIDTH - MARGIN, y)], color, 5, head=14)
        for x in starts:
            for at, sign, done, source in ((SCALE, "×", first, inputs[0]), (ADD, "+", "added to", inputs[1])):
                if sign == "+":
                    sign_box = page.plus(x + at, y)
                else:                                      # the library has no times sign in a circle
                    sign_box = page.circle(x + at, y, 11, color=INK, fill=BG, width=2)
                    page.cross(x + at, y, INK, 8)
                box = page.box(x + at - 38, y + 40, 76, 46, source, PRIMARY, tint(PRIMARY, 0.14))
                page.arrow([box.top, sign_box.bottom])
                page.text(x + at, y - 27, done, SMALL, MUTED, "center")

    lane(28, "LSTM", "cell state", "never squashed", HOT, "scaled", ("forget\ngate", "input\ngate"), False)
    lane(216, "ordinary RNN", "hidden state", "squashed at every word", MUTED, "mixed", ("same\nweights", "new\nword"),
         True)
    for i in range(STEPS):
        x = MARGIN + i * PITCH
        page.bracket(x + SCALE - 38, x + SQUASH + 29, 380, f"word {i + 1}")
    return page
