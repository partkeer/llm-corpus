"""Diagrams for theory/03-training/instruction-tuning-and-chat-templates.md."""

from common.diagram import *


def template_and_loss_mask():
    """DT44: one conversation as the model receives it, and which of its tokens count towards the loss.

    The tokens are those of the Llama 3 tokeniser, checked against its published vocabulary. The space at
    the front of a word belongs to its token and is not drawn. What counts towards the loss is the part that
    TRL's training version of the template marks: the reply and its end-of-turn token, without the header.
    """
    START, END, EOT = "<|start_\nheader_id|>", "<|end_\nheader_id|>", "<|eot_\nid|>"
    messages = [
        ("system message", ["<|begin_\nof_text|>", START, "system", END, "\\n\\n",
                            "You", "are", "a", "helpful", "assistant", ".", EOT]),
        ("user message", [START, "user", END, "\\n\\n", "What", "is", "France", "'s", "capital", "?", EOT]),
        ("assistant reply", [START, "assistant", END, "\\n\\n", "The", "capital", "is", "Paris", ".", EOT]),
    ]
    total = sum(len(tokens) for _, tokens in messages)
    assert total == 33

    page = Page(height=424)
    page.text(MARGIN, 24, f"one sequence of {total} tokens, wrapped over three lines", SMALL, MUTED)
    page.key(WIDTH - MARGIN - 20 - text_width("special token"), 24, [(VIOLET, "special token")])
    y = 64
    for role, tokens in messages:
        page.text(MARGIN, y, role, BODY)
        cells = page.strip(MARGIN, y + 16, 40, [(t, VIOLET if "<|" in t else MUTED) for t in tokens])
        first = 4 if role == "assistant reply" else len(cells)       # the first token that counts, if any
        ignored = span(cells[0], cells[first - 1])
        page.box(ignored.x, y + 62, ignored.w, 22, "read, not counted in the loss", None, tint(MUTED, 0.3), SMALL,
                 radius=0)
        y += 116
    reply = span(cells[first], cells[-1])
    page.box(reply.x, y - 54, reply.w, 22, "read and counted in the loss", None, GOOD, SMALL, radius=0)
    page.box(*cells[-1], color=HOT, width=2.5, radius=4)
    page.text(reply.x2, y - 14, "counted too, so the model learns to stop", SMALL, HOT, "right")
    return page
