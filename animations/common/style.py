"""Shared look and helpers for every animation in the corpus.

Import with `from common.style import *` (render.py puts `animations/` on the path).
Every scene should subclass LoopScene so that its last frame equals its first frame
and the exported GIF loops without a visible jump.
"""

import numpy as np
from manim import *
import manimpango

# ---- Palette (classic 3Blue1Brown on a dark background) ----
BG = "#1C1C1C"
INK = "#ECECEC"        # main text
MUTED = "#8A8A8A"      # secondary text, idle outlines
PRIMARY = "#58C4DD"    # blue: the thing being explained
GOOD = "#83C167"       # green: kept, cached, fast path
BAD = "#FC6255"        # red: wasted work, conflicts, slow path
HOT = "#FFD84A"        # yellow: "happening right now"
VIOLET = "#B189F5"     # extra category colour when four are needed

# ---- Type ----
_INSTALLED = set(manimpango.list_fonts())
MONO = next(
    (f for f in ("Menlo", "DejaVu Sans Mono", "Consolas", "Courier New") if f in _INSTALLED),
    "Monospace",
)
SIZE_TITLE, SIZE_BODY, SIZE_LABEL, SIZE_SMALL = 34, 28, 24, 20
Text.set_default(font=MONO)   # so counters built on Text pick up the same font


def T(text, size=SIZE_LABEL, color=INK, **kw):
    """Monospace text. Proportional fonts kern badly in Pango at small sizes."""
    return Text(text, font=MONO, font_size=size, color=color, **kw)


def label_in(box, text, size=SIZE_LABEL, color=INK):
    """Text centred in a box with a shared baseline, so "on" and "cat" sit on the same line.

    Manim centres text by its bounding box, which makes short words without tall letters ride high.
    """
    label = T(text, size=size, color=color)
    cap_height = T("T", size=size).height
    descender = T("Tp", size=size).height - cap_height
    baseline = box.get_center()[1] - cap_height / 2
    bottom = baseline - (descender if any(ch in "gjpqy" for ch in text) else 0)
    label.move_to(box).align_to([0, bottom, 0], DOWN)
    return label


def counter(value=0, size=40, color=INK):
    """A whole number that can be animated with ChangeDecimalToValue, set in the corpus font."""
    return Integer(value, mob_class=Text, font_size=size, color=color)


def cell(width, height, color=MUTED, fill=None, fill_opacity=0.0, stroke_width=2.5, radius=0.08):
    """A rounded box, the basic building block for tokens, memory blocks and tiles."""
    box = RoundedRectangle(width=width, height=height, corner_radius=radius,
                           stroke_color=color, stroke_width=stroke_width)
    box.set_fill(fill if fill is not None else color, opacity=fill_opacity)
    return box


DARK_BLUE = "#22343A"   # the low end of the scale used to shade a cell by its value


def shade(value, low, high):
    """A colour between dark blue and PRIMARY for a value between low and high: brighter means larger."""
    t = min(max((float(value) - low) / (high - low), 0.0), 1.0)
    return interpolate_color(ManimColor(DARK_BLUE), ManimColor(PRIMARY), t)


def strip(values, low, high, cell_width=0.6, cell_height=0.5):
    """A vector as a row of shaded cells, one per number. Brighter blue means a larger number."""
    cells = VGroup(*[Rectangle(width=cell_width, height=cell_height, stroke_color=BG, stroke_width=1.5)
                     .set_fill(shade(v, low, high), 1.0) for v in values])
    return cells.arrange(RIGHT, buff=0)


class Bars(VGroup):
    """A set of labelled bars on a shared baseline that can be resized together.

    vertical=True: the bars stand in a row, with their labels underneath.
    vertical=False: the bars lie in a column, with their labels on the left.
    `start` is the foot of the first bar and `full` is the length of a bar whose value is 1.
    Parts: .bars, .labels, .baseline.
    """

    def __init__(self, labels, values, start, pitch, thickness, full, vertical=True,
                 color=PRIMARY, label_size=SIZE_SMALL, label_color=INK):
        super().__init__()
        self.start = np.array(start, dtype=float)
        self.pitch, self.thickness, self.full, self.vertical = pitch, thickness, full, vertical
        along = RIGHT if vertical else DOWN
        self.bars = VGroup(*[self.shape(i, v).set_fill(color, 1.0) for i, v in enumerate(values)])
        self.labels = VGroup()
        for i, text in enumerate(labels):
            foot = self.start + along * pitch * i
            if vertical:
                slot = Rectangle(width=pitch, height=0.4).move_to(foot + DOWN * 0.35)
                self.labels.add(label_in(slot, text, size=label_size, color=label_color))
            else:
                slot = Rectangle(width=0.4, height=thickness).move_to(foot)
                label = label_in(slot, text, size=label_size, color=label_color)
                self.labels.add(label.align_to(foot + LEFT * 0.15, RIGHT))
        ends = (self.start - along * pitch * 0.55, self.start + along * pitch * (len(labels) - 0.45))
        self.baseline = Line(*ends, color=MUTED, stroke_width=2)
        self.add(self.baseline, self.bars, self.labels)

    def shape(self, i, value):
        """The rectangle for bar i at a given value. A zero bar is drawn as a thin sliver."""
        length = max(float(value) * self.full, 0.02)
        if self.vertical:
            bar = Rectangle(width=self.thickness, height=length, stroke_width=0)
            return bar.move_to(self.start + RIGHT * self.pitch * i + UP * length / 2)
        bar = Rectangle(width=length, height=self.thickness, stroke_width=0)
        return bar.move_to(self.start + DOWN * self.pitch * i + RIGHT * length / 2)

    def resize(self, values):
        """Animations that take every bar to a new value. Each bar keeps its colour."""
        return [bar.animate.become(self.shape(i, v).match_style(bar))
                for i, (bar, v) in enumerate(zip(self.bars, values))]

    def set_values(self, values):
        """Set every bar at once, for use inside an updater."""
        for i, (bar, v) in enumerate(zip(self.bars, values)):
            bar.become(self.shape(i, v).match_style(bar))
        return self


class LoopScene(Scene):
    """A scene whose final frame matches its first, so the GIF loops cleanly.

    Usage inside construct():
        self.add(static things)        # what the loop starts and ends on
        self.mark_loop_start()
        ... animations, using self.say("caption") for on-screen narration ...
        self.loop_back()
    """

    CAPTION_Y = -3.35

    def setup(self):
        self.camera.background_color = BG
        self._caption = None
        self._loop_base = []

    def say(self, text, color=INK, run_time=0.5, size=SIZE_BODY):
        """Replace the caption at the bottom of the frame. GIFs have no sound, so this is the narration."""
        new = T(text, size=size, color=color).move_to([0, self.CAPTION_Y, 0])
        if new.width > config.frame_width - 1.0:
            new.scale_to_fit_width(config.frame_width - 1.0)
        if self._caption is None:
            self.play(FadeIn(new, shift=0.15 * UP), run_time=run_time)
        else:
            self.play(FadeOut(self._caption, shift=0.15 * UP), FadeIn(new, shift=0.15 * UP), run_time=run_time)
        self._caption = new
        return new

    def mark_loop_start(self):
        """Remember everything on screen now; loop_back() returns to exactly this picture."""
        self._loop_base = list(self.mobjects)
        for mob in self._loop_base:
            mob.save_state()

    def loop_back(self, hold=2.5, run_time=1.0):
        """Hold the final picture, then restore the opening picture."""
        self.wait(hold)
        # By now Manim has regrouped the scene's contents many times (every AnimationGroup adds
        # its own container), so rebuild the scene from two clean lists: the opening picture,
        # which is restored, and every other visible piece, which fades out.
        base_family = {id(sub) for mob in self._loop_base for sub in mob.get_family()}
        extras = Group(*[m for m in self.get_mobject_family_members()
                         if id(m) not in base_family and m.has_points()])
        self.clear()
        self.add(*self._loop_base, extras)
        self.play(*[Restore(m) for m in self._loop_base], FadeOut(extras), run_time=run_time)
        for mob in self._loop_base:
            mob.restore()      # snap to the saved shapes exactly; an animated restore can leave
                               # curves subdivided differently, which shifts a few pixels
        self.clear()
        self.add(*self._loop_base)
        self._caption = None
        self.wait(0.5)
