"""Diagrams for theory/01-foundations/tokenisation.md."""

from common.diagram import *


def one_sentence_three_splits():
    """DT1: one sentence cut into whole words, single characters and subwords.

    The subwords are those of the Llama 3 tokeniser, checked against its published vocabulary. A space belongs
    to the front of the word that follows it, so every piece sits under the characters it covers.
    """
    sentence = "The cat is untrainable"
    words = ["The", " cat", " is", " untrainable"]
    subwords = ["The", " cat", " is", " un", "train", "able"]
    assert "".join(words) == "".join(subwords) == sentence
    rare = sentence.index(" untrainable")              # everything from here on belongs to the rare word
    PITCH, GAP = 29, 3                                 # one character of the sentence is this wide in every row

    page = Page(height=336)

    def row(y, name, pieces, shown=None):
        """One way to split the sentence: its name, its pieces and how many there are."""
        page.text(MARGIN, y, name, BODY)
        cells, at = [], 0
        for i, piece in enumerate(pieces):
            text = "␣" if piece == " " else piece.strip()
            cells.append(((shown or {}).get(i, text), HOT if at >= rare else PRIMARY, PITCH * len(piece) - GAP))
            at += len(piece)
        boxes = page.strip(MARGIN, y + 18, 36, cells, GAP, BODY)
        page.text(WIDTH - MARGIN, boxes[0].cy, f"{len(pieces)} pieces", BODY, INK, "right")

    page.text(MARGIN, 28, "the text", BODY)
    at = MARGIN
    for word in words:                                 # the sentence itself, each word above its own pieces
        page.text(at + (PITCH * len(word) - GAP) / 2, 58, word.strip(), BODY, HOT if "un" in word else INK, "center")
        at += PITCH * len(word)
    row(100, "whole words", words, {3: "<unk>"})
    row(183, "single characters", list(sentence))
    row(266, "subwords", subwords)
    return page
