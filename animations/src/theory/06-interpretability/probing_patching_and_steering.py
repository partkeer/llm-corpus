"""Activation patching: copy one clean activation into a corrupted run and see if the answer flips.

ActivationPatchingCleanToCorrupted: the note's two prompts, "The capital of France is" (clean,
answer Paris) and "The capital of Italy is" (corrupted, answer Rome). Each grid has one cell per
layer and position. One cell at a time, the clean run's activation is copied over the corrupted
run's, and the run continues from there. Patching the country token at layer 3 changes nothing:
the answer has already moved on. Patching it at layer 1 flips the answer to Paris. Repeating
this for every cell leaves a map of the cells that flip the answer.

The grids come from a toy model defined below, not from a real network. It has one job: at layer
2 an attention step copies the country from its own position to the last position, where the
answer is read off. Every result shown is computed by really patching that toy: the tinted cells
are those whose state differs between the two runs, and the four lit cells at the end are those
whose patch changes the output. The shape, early layers at the subject and late layers at the
last token, is the kind of map the note describes for real models, but the numbers of layers and
the exact cells here are illustrative.

Embedded in theory/06-interpretability/probing-patching-and-steering.md
Render with:  python animations/render.py activation-patching-clean-to-corrupted
"""

import numpy as np

from common.style import *

WORDS = ["The", "capital", "of", None, "is"]                # None is where the country goes
SUBJECT, LAST = 3, 4
ROWS = ["embed", "layer 1", "layer 2", "layer 3"]
COUNTRIES, CITIES = ["France", "Italy"], ["Paris", "Rome"]


def embed(country):
    """One state per position: [country is France, country is Italy, answer is Paris, answer is Rome]."""
    x = np.zeros((len(WORDS), 4))
    x[SUBJECT, COUNTRIES.index(country)] = 1
    return x


def layer(n, x):
    x = x.copy()
    if n == 2:                                              # the one attention step: the last position reads the country
        x[LAST, 2:] += x[SUBJECT, :2]
    return x                                                # layers 1 and 3 leave these features alone


def run(country, patch=None, donor=None):
    """The state after the embedding and after each layer. patch = (row, position) is overwritten from donor."""
    states, x = [], embed(country)
    for row in range(len(ROWS)):
        if row > 0:
            x = layer(row, x)
        if patch is not None and patch[0] == row:
            x = x.copy()
            x[patch[1]] = donor[row][patch[1]]
        states.append(x)
    return states


def answer(states):
    return CITIES[int(np.argmax(states[-1][LAST, 2:]))]


CLEAN, CORRUPT = run("France"), run("Italy")
assert (answer(CLEAN), answer(CORRUPT)) == ("Paris", "Rome")
CELLS = [(r, p) for r in range(len(ROWS)) for p in range(len(WORDS))]
PATCHED = {c: run("Italy", patch=c, donor=CLEAN) for c in CELLS}
FLIPS = [c for c in CELLS if answer(PATCHED[c]) == "Paris"]
assert FLIPS == [(0, SUBJECT), (1, SUBJECT), (2, LAST), (3, LAST)]
TOO_LATE, EARLY = (3, SUBJECT), (1, SUBJECT)                # the two patches shown slowly

W, H = 1.1, 0.7
GRID_X = {"clean": -4.85, "corrupt": 1.45}                  # centre of each grid's first column
ROW_Y = [-1.7, -1.0, -0.3, 0.4]
SHADES = {"clean": PRIMARY, "corrupt": VIOLET}


def at(side, row, pos):
    return np.array([GRID_X[side] + W * pos, ROW_Y[row], 0.0])


def kind(states, row, pos):
    """Which run a state matches, where the two runs differ at all."""
    if np.array_equal(CLEAN[row][pos], CORRUPT[row][pos]):
        return None
    return "clean" if np.array_equal(states[row][pos], CLEAN[row][pos]) else "corrupt"


def paint(box, which):
    """Give a cell the look of the run its state matches."""
    if which is None:
        return box.set_stroke(MUTED, 2).set_fill(MUTED, 0.0)
    return box.set_stroke(SHADES[which], 2.5).set_fill(SHADES[which], 0.45)


class ActivationPatchingCleanToCorrupted(LoopScene):
    def construct(self):
        # ---- Opening picture: the two runs ----
        grids, outs = {}, {}
        frame = VGroup()
        for side, states, country, title in (("clean", CLEAN, "France", "clean run"), ("corrupt", CORRUPT, "Italy", "corrupted run")):
            grids[side] = {(r, p): paint(cell(W - 0.1, H - 0.1), kind(states, r, p)).move_to(at(side, r, p)) for r, p in CELLS}
            mid = GRID_X[side] + W * 2
            frame.add(T(title, size=SIZE_LABEL).move_to([mid, 2.45, 0]))
            for p, word in enumerate(WORDS):
                slot = Rectangle(width=W, height=0.4).move_to([GRID_X[side] + W * p, ROW_Y[0] - 0.65, 0])
                frame.add(label_in(slot, word or country, size=SIZE_SMALL, color=INK if word else SHADES[side]))
            top = at(side, 3, LAST) + UP * (H / 2)
            frame.add(Arrow(top + UP * 0.05, top + UP * 0.6, buff=0, color=MUTED, stroke_width=3, tip_length=0.16))
            outs[side] = T(answer(states), size=SIZE_BODY, color=SHADES[side]).move_to(top + UP * 0.95)
        for r, name in enumerate(ROWS):
            slot = Rectangle(width=1.3, height=H).move_to([GRID_X["clean"] - W / 2 - 0.8, ROW_Y[r], 0])
            frame.add(label_in(slot, name, size=SIZE_SMALL, color=MUTED).align_to(slot, RIGHT))
        toy = T("toy model: layer 2 copies the country to the last position", size=SIZE_SMALL, color=MUTED).move_to([0, 3.45, 0])
        boxes = VGroup(*grids["clean"].values(), *grids["corrupt"].values())
        self.add(boxes, frame, toy, outs["clean"], outs["corrupt"])
        self.mark_loop_start()
        self.wait(0.4)
        rome = outs["corrupt"]
        paris = T("Paris", size=SIZE_BODY, color=PRIMARY).move_to(rome)
        marked = []

        def recolour(states, rows):
            """Animations that bring the corrupted grid's cells in the given rows up to date."""
            return [paint(grids["corrupt"][(r, p)].animate, kind(states, r, p))
                    for r in rows for p in range(len(WORDS)) if (r, p) not in marked]

        def mark(c):
            marked.append(c)
            return grids["corrupt"][c].animate.set_stroke(GOOD, 5).set_fill(GOOD, 0.75)

        def patch_slowly(c, before, after, colour):
            row, pos = c
            self.say(before)
            source = grids["clean"][c]
            mover = source.copy().set_stroke(HOT, 4)
            self.play(source.animate.set_stroke(HOT, 4), FadeIn(mover), run_time=0.3)
            self.play(mover.animate.move_to(grids["corrupt"][c]), run_time=0.8)
            states = PATCHED[c]
            for r in range(row + 1, len(ROWS)):
                if any(kind(states, r, p) != kind(CORRUPT, r, p) for p in range(len(WORDS))):
                    self.play(*recolour(states, [r]), run_time=0.3)        # the patch's effect spreads up the layers
            flipped = c in FLIPS
            self.say(after, color=colour)
            if flipped:
                self.play(rome.animate.set_opacity(0), FadeIn(paris), run_time=0.3)
            else:
                self.play(Indicate(rome, color=VIOLET, scale_factor=1.25), run_time=0.5)
            self.wait(0.9)
            back = [FadeOut(mover), source.animate.set_stroke(PRIMARY if kind(CLEAN, *c) else MUTED, 2.5 if kind(CLEAN, *c) else 2)]
            if flipped:
                back += [mark(c), FadeOut(paris), rome.animate.set_opacity(1)]
            self.play(*back, *recolour(CORRUPT, range(len(ROWS))), run_time=0.4)

        # ---- 1. The two runs ----
        self.say("Two runs: only the country differs")
        self.wait(0.9)

        # ---- 2. A patch that does nothing ----
        patch_slowly(TOO_LATE, "Copy one clean activation across", "Too late here: still Rome", BAD)

        # ---- 3. A patch that flips the answer ----
        patch_slowly(EARLY, "Try the same token earlier, at layer 1", "Now the answer flips to Paris", GOOD)

        # ---- 4. Every cell in turn ----
        self.say("Repeat for every layer and position")
        for c in CELLS:
            if c in (TOO_LATE, EARLY):
                continue
            pair = [grids["clean"][c], grids["corrupt"][c]]
            old = [(b.get_stroke_color(), b.get_stroke_width()) for b in pair]
            self.play(*[b.animate.set_stroke(HOT, 4) for b in pair], run_time=0.1)
            if c in FLIPS:
                self.play(rome.animate.set_opacity(0), FadeIn(paris), run_time=0.15)
                self.wait(0.2)
                self.play(mark(c), pair[0].animate.set_stroke(*old[0]), FadeOut(paris), rome.animate.set_opacity(1), run_time=0.2)
            else:
                self.play(*[b.animate.set_stroke(*o) for b, o in zip(pair, old)], run_time=0.08)

        # ---- 5. The map ----
        self.say("The lit cells trace where the fact travels", color=GOOD)
        self.loop_back(hold=2.5)
