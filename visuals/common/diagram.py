"""Shared look, drawing helpers and layout checks for every diagram in the corpus.

Import with `from common.diagram import *` (draw.py puts `visuals/` on the path).

A diagram is a function that makes a Page, draws on it and returns it:

    def my_diagram():
        page = Page(height=300)
        first = page.box(24, 60, 160, 40, "first step")
        second = page.box(264, 60, 160, 40, "second step", color=PRIMARY)
        page.arrow([first.right, second.left])
        return page

- One unit is one pixel. x runs right from the left edge and y runs down from the top edge.
- Whatever is drawn later covers whatever was drawn earlier.
- The page checks itself when it is saved. Text that leaves the page, touches other text or a line, is
  covered by a shape or is too faint to read is reported as an error. A label that does not fit its box
  is reported at once.
"""

import io
import math
import re
from pathlib import Path as FilePath
from typing import NamedTuple

import matplotlib
from matplotlib.colors import to_hex, to_rgb, to_rgba
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch
from matplotlib.path import Path

from common.palette import *

WIDTH = 800                      # pixels, the same as the GIFs
MARGIN = 24                      # clear space at the left and right edges
SMALL, BODY, HEAD = 14, 16, 18   # text sizes in pixels; nothing may be smaller than SMALL
FAINT = 4                        # the least contrast allowed between text and what is behind it

# The font file that comes with Matplotlib, so every machine draws the same letters.
FONT = FontProperties(fname=str(FilePath(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSansMono.ttf"))
CHAR, CAP = 0.602, 0.729         # width of any character and height of a capital, as shares of the text size


# ---- Colour ----
def tint(color, amount):
    """A colour mixed into the background: 0 is the background, 1 is the full colour."""
    return to_hex([b + (c - b) * amount for b, c in zip(to_rgb(BG), to_rgb(color))])


def glass(color, amount=0.3):
    """A see-through fill, for shapes that overlap. Where two of them cross, both can be seen."""
    return to_hex((*to_rgb(color), amount), keep_alpha=True)


def shade(value, low=0, high=1, color=PRIMARY):
    """A colour for a number between low and high, from dark blue to the full colour: brighter means larger."""
    share = min(max((value - low) / (high - low), 0), 1)
    return to_hex([a + (b - a) * share for a, b in zip(to_rgb(DARK_BLUE), to_rgb(color))])


def contrast(a, b):
    """The WCAG contrast ratio of two colours, from 1 (the same) to 21 (black on white)."""
    def light(color):
        return sum(share * (v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4)
                   for share, v in zip((0.2126, 0.7152, 0.0722), to_rgb(color)))
    high, low = sorted((light(a), light(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def ink_on(fill):
    """The text colour that reads better on a filled shape: dark on bright fills, light on dark ones."""
    return max((INK, BG), key=lambda ink: contrast(ink, _over(fill, BG)))


def _over(color, behind):
    """How a colour looks on top of another one, if it is see-through."""
    *rgb, alpha = to_rgba(color)
    return to_hex([b + (c - b) * alpha for b, c in zip(to_rgb(behind), rgb)])


# ---- Geometry ----
class Box(NamedTuple):
    """A rectangle on the page. top, bottom, left and right are the middles of its sides, for arrows."""
    x: float
    y: float
    w: float
    h: float

    x2 = property(lambda b: b.x + b.w)
    y2 = property(lambda b: b.y + b.h)
    cx = property(lambda b: b.x + b.w / 2)
    cy = property(lambda b: b.y + b.h / 2)
    top = property(lambda b: (b.cx, b.y))
    bottom = property(lambda b: (b.cx, b.y2))
    left = property(lambda b: (b.x, b.cy))
    right = property(lambda b: (b.x2, b.cy))
    middle = property(lambda b: (b.cx, b.cy))


class Round(Box):
    """The box around a circle. An arrow made with `join` stops at the circle, not at the corner of the box."""


class Grid(Box):
    """The box around a table of cells. cell(row, column) is the box of one of them, counting from 0."""
    rows = columns = 1

    def cell(self, row, column):
        w, h = self.w / self.columns, self.h / self.rows
        return Box(self.x + column * w, self.y + row * h, w, h)


def span(first, last):
    """The box that runs from the top left of one box to the bottom right of another."""
    return Box(first.x, first.y, last.x2 - first.x, last.y2 - first.y)


def join(a, b, gap=0):
    """The two ends of a straight line between boxes or circles: where it leaves a and where it meets b.

    page.arrow(join(a, b)) draws an arrow at any angle. gap keeps both ends that far from the edges.
    """
    def edge(box, towards):
        dx, dy = towards.cx - box.cx, towards.cy - box.cy
        away = math.hypot(dx, dy)
        reach = box.w / 2 if isinstance(box, Round) else min(
            box.w / 2 * away / abs(dx) if dx else math.inf, box.h / 2 * away / abs(dy) if dy else math.inf)
        return _toward(box.middle, towards.middle, reach + gap)
    return [edge(a, b), edge(b, a)]


def arc(start, end, bend=30):
    """The points of a curve that bows sideways by `bend` pixels. For a line that runs to the right, a positive
    bend goes up and a negative one goes down. Give the points to line or arrow."""
    (x1, y1), (x2, y2), away = start, end, math.dist(start, end)
    turn = ((x1 + x2) / 2 + 2 * bend * (y2 - y1) / away, (y1 + y2) / 2 - 2 * bend * (x2 - x1) / away)
    return [tuple((1 - t) ** 2 * a + 2 * t * (1 - t) * m + t ** 2 * b for a, m, b in zip(start, turn, end))
            for t in (i / 24 for i in range(25))]


def smooth(points, closed=False):
    """The points of a smooth curve through the given ones. Give them to line, arrow or shape."""
    points = [tuple(p) for p in points]
    around = [points[-1], *points, *points[:2]] if closed else [points[0], *points, points[-1]]

    def between(p, q, r, s, t):                    # the Catmull-Rom curve, which passes through every point
        return 0.5 * (2 * q + (r - p) * t + (2 * p - 5 * q + 4 * r - s) * t ** 2 + (3 * q - p - 3 * r + s) * t ** 3)

    path = [tuple(between(*values, i / 12) for values in zip(*four))
            for four in zip(around, around[1:], around[2:], around[3:]) for i in range(12)]
    return path if closed else [*path, points[-1]]


def _toward(start, end, distance):
    """The point that lies the given distance from start, in the direction of end."""
    share = distance / math.dist(start, end)
    return start[0] + (end[0] - start[0]) * share, start[1] + (end[1] - start[1]) * share


def _head(points, size):
    """An arrowhead for the end of a path. Returns the path, cut short to make room for it, and its outline."""
    *path, tip = points
    while len(path) > 1 and math.dist(path[-1], tip) <= size:
        path.pop()
    base = _toward(tip, path[-1], size)
    across = ((base[1] - tip[1]) * 0.42, (tip[0] - base[0]) * 0.42)
    return [*path, _toward(tip, path[-1], size - 1)], Path(
        [tip, (base[0] + across[0], base[1] + across[1]), (base[0] - across[0], base[1] - across[1]), tip], closed=True)


def _scale(limits, start, end, log):
    """A function from values to pixels."""
    f = math.log10 if log else float
    low, high = f(limits[0]), f(limits[1])
    return lambda v: start + (f(v) - low) / (high - low) * (end - start)


# ---- Text ----
def text_width(text, size=SMALL):
    """How wide a piece of text will be, in pixels. For several lines, the widest."""
    return max(len(line) for line in text.split("\n")) * CHAR * size


def text_height(text, size=SMALL):
    """How tall it will be, from the top of the first line's capitals to the last baseline."""
    return size * (CAP + 1.35 * text.count("\n"))


def wrap(text, width, size=SMALL):
    """The text with line breaks put in, so that no line is wider than the given number of pixels."""
    lines = [""]
    for word in text.split():
        longer = f"{lines[-1]} {word}".strip()
        lines = [*lines[:-1], longer] if text_width(longer, size) <= width or not lines[-1] else [*lines, word]
    return "\n".join(lines)


class LayoutError(Exception):
    """Something on the page overlaps, does not fit or cannot be read."""


class Page:
    """A page 800 pixels wide. Its methods draw the pieces that the six kinds of diagram are made of.

    flow: box, circle, arrow, plus          strip: strip, lane, bracket, axis     grid: grid
    plot: plot (see Plot)                   bars: bar, column                     map: box, circle, shape, line, dot
    """

    def __init__(self, height, width=WIDTH):
        self.width, self.height = width, height
        self.figure = Figure(figsize=(width / 72, height / 72), dpi=72, facecolor=BG)
        self.axes = self.figure.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
        self.axes.axis("off")
        self._drawn = 0
        # What the checks compare. Each entry ends with the order in which it was drawn.
        self._words = []       # (text, its outline, its colour, whether the space behind was cleared, order)
        self._edges = []       # (what it is, path, order)
        self._fills = []       # (path, colour, order)

    def columns(self, count, gap=32):
        """The page between its margins, cut into equal columns. Returns their boxes, as tall as the page."""
        w = (self.width - 2 * MARGIN - gap * (count - 1)) / count
        return [Box(MARGIN + i * (w + gap), 0, w, self.height) for i in range(count)]

    # ---- The basic marks ----
    def _add(self, path, facecolor="none", **style):
        self._drawn += 1
        self.axes.add_patch(PathPatch(path, zorder=self._drawn, clip_on=False, facecolor=facecolor,
                                      capstyle="butt", joinstyle="round", **style))
        if facecolor != "none":
            self._fills.append((path, facecolor, self._drawn))

    def text(self, x, y, text, size=SMALL, color=INK, align="left", angle=0, backed=False):
        """Monospace text. y is the middle of the capital letters, or of the whole block of lines.

        align: which part of the text x refers to, "left", "center" or "right".
        angle: degrees anticlockwise. backed: clear the space behind, for a label that sits on a line.
        """
        if size < SMALL:
            raise LayoutError(f"'{text}' is set at {size}. The smallest size is {SMALL}.")
        lines = re.sub(r"^-(?=\d)", "−", text).split("\n")                    # a proper minus sign on a number
        turn = math.radians(angle)
        for i, line in enumerate(lines):
            down = (i - (len(lines) - 1) / 2) * size * 1.35 + size * CAP / 2     # to this line's baseline
            foot = (x + down * math.sin(turn), y + down * math.cos(turn))
            wide = text_width(line, size)
            start = {"left": 0, "center": -wide / 2, "right": -wide}[align]
            below = 0.24 * size if re.search(r"[gjpqy()\[\]{}|,;_]", line) else 0
            corners = [(start, below), (start + wide, below), (start + wide, -0.76 * size), (start, -0.76 * size)]
            outline = Path([(foot[0] + a * math.cos(turn) + b * math.sin(turn),
                             foot[1] - a * math.sin(turn) + b * math.cos(turn)) for a, b in corners + corners[:1]],
                           closed=True)
            if backed:
                self._add(outline, facecolor=BG, edgecolor=BG, linewidth=6)
            self._drawn += 1
            self.axes.text(*foot, line, fontproperties=FONT, fontsize=size, color=color, ha=align, va="baseline",
                           rotation=angle, rotation_mode="anchor", zorder=self._drawn, parse_math=False)
            if line:
                self._words.append((line, outline, color, backed, self._drawn))

    def box(self, x, y, w, h, label=None, color=MUTED, fill=None, size=BODY, text_color=None,
            radius=6, width=1.5, dashed=False):
        """A box, with an optional label in its middle. Returns a Box, so that arrows can start from it.

        color is the outline, or None for no outline. fill is the inside, or None to leave it empty.
        """
        box = Box(x, y, w, h)
        self._drawn += 1
        self.axes.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}" if radius else "square,pad=0",
            facecolor=fill or "none", edgecolor=color or "none", linewidth=width if color else 0,
            linestyle=(0, (4, 3)) if dashed else "solid", zorder=self._drawn, clip_on=False))
        edge = Path([(x, y), (box.x2, y), (box.x2, box.y2), (x, box.y2), (x, y)])
        self._edges.append(("the edge of a box", edge, self._drawn))
        if fill:
            self._fills.append((edge, fill, self._drawn))
        self._label(box, label, size, text_color, fill, box.w - 8, box.h - 6)
        return box

    def circle(self, x, y, radius, label=None, color=MUTED, fill=None, size=SMALL, text_color=None,
               width=1.5, dashed=False):
        """A circle, with an optional label in its middle. x and y are its centre. Returns the box around it."""
        self._drawn += 1
        self.axes.add_patch(Circle((x, y), radius, facecolor=fill or "none", edgecolor=color or "none",
                                   linewidth=width if color else 0, linestyle=(0, (4, 3)) if dashed else "solid",
                                   zorder=self._drawn, clip_on=False))
        self._edges.append(("the edge of a circle", Path.circle((x, y), radius), self._drawn))
        if fill:
            self._fills.append((Path.circle((x, y), radius), fill, self._drawn))
        ring = Round(x - radius, y - radius, 2 * radius, 2 * radius)
        self._label(ring, label, size, text_color, fill, 2 * radius - 6, 1.5 * radius)
        return ring

    def _label(self, box, label, size, color, fill, wide, tall):
        """The words in the middle of a shape, if they fit."""
        if label:
            if text_width(label, size) > wide or text_height(label, size) > tall:
                raise LayoutError(f"'{label}' is {text_width(label, size):.0f} x {text_height(label, size):.0f} "
                                  f"but its shape has room for {wide:.0f} x {tall:.0f}.")
            self.text(box.cx, box.cy, label, size, color or (ink_on(fill) if fill else INK), "center")

    def shape(self, points, color=MUTED, fill=None, width=1.5, dashed=False):
        """A closed shape with the points as its corners. For a rounded one, give it smooth(points, closed=True)."""
        path = Path([*points, points[0]], closed=True)
        self._add(path, facecolor=fill or "none", edgecolor=color or "none", linewidth=width if color else 0,
                  linestyle=(0, (4, 3)) if dashed else "solid")
        self._edges.append(("the edge of a shape", Path([*points, points[0]]), self._drawn))

    def wash(self, outline, fill):
        """A filled area with no edge, for a highlight or a blur that text may sit on.

        outline: a list of points, or a Path when the area is a circle or many separate pieces.
        """
        if not isinstance(outline, Path):
            outline = Path([*outline, outline[0]], closed=True)
        self._add(outline, facecolor=fill, linewidth=0)

    def ribbon(self, x1, top1, x2, top2, tall, fill):
        """A band of constant height that carries a share from one column to the next."""
        steps = [(1 - math.cos(math.pi * i / 24)) / 2 for i in range(25)]
        upper = [(x1 + (x2 - x1) * i / 24, top1 + (top2 - top1) * s) for i, s in enumerate(steps)]
        self.shape(upper + [(x, y + tall) for x, y in upper[::-1]], None, fill)

    def line(self, points, color=MUTED, width=1.5, dashed=False, corner=0):
        """A line through the points. corner rounds each bend by that many pixels."""
        path, codes = [points[0]], [Path.MOVETO]
        for before, bend, after in zip(points, points[1:], points[2:]):
            r = min(corner, math.dist(before, bend) / 2, math.dist(bend, after) / 2)
            if r and math.dist(_toward(bend, before, r), _toward(bend, after, r)) < 1.95 * r:
                path += [_toward(bend, before, r), bend, _toward(bend, after, r)]
                codes += [Path.LINETO, Path.CURVE3, Path.CURVE3]
            else:
                path, codes = path + [bend], codes + [Path.LINETO]
        self._add(Path(path + [points[-1]], codes + [Path.LINETO]), edgecolor=color,
                  linewidth=width, linestyle=(0, (5, 4)) if dashed else "solid")
        self._edges.append(("a line", Path(points), self._drawn))

    def arrow(self, points, color=MUTED, width=1.5, dashed=False, corner=8, head=9, both=False):
        """A line through the points that ends in an arrowhead, whose tip is the last point.

        both puts an arrowhead at the start as well.
        """
        points, end = _head(points, head)
        heads = [end]
        if both:
            points, start = _head(points[::-1], head)
            heads.append(start)
        self.line(points, color, width, dashed, corner)
        for outline in heads:
            self._add(outline, facecolor=color, linewidth=0)
            self._edges.append(("an arrowhead", outline, self._drawn))

    def dot(self, x, y, color=PRIMARY, radius=4, hollow=False):
        """A round marker."""
        self._drawn += 1
        self.axes.add_patch(Circle((x, y), radius, facecolor=BG if hollow else color, edgecolor=color,
                                   linewidth=2 if hollow else 0, zorder=self._drawn, clip_on=False))
        self._edges.append(("a dot", Path.circle((x, y), radius), self._drawn))

    def plus(self, x, y, color=INK, radius=11):
        """A plus sign in a circle: two things are added here. Returns its Box."""
        self.dot(x, y, color, radius, hollow=True)
        arm = radius * 0.5
        self._add(Path([(x - arm, y), (x + arm, y), (x, y - arm), (x, y + arm)],
                       [Path.MOVETO, Path.LINETO] * 2), edgecolor=color, linewidth=2)
        return Round(x - radius, y - radius, 2 * radius, 2 * radius)

    def tick(self, x, y, color=GOOD, size=14):
        """A tick mark, centred on the point."""
        s = size / 2
        self._mark("a tick", [[(x - s, y), (x - 0.3 * s, y + 0.7 * s), (x + s, y - 0.7 * s)]], color)

    def cross(self, x, y, color=BAD, size=12):
        """A cross, centred on the point."""
        s = size / 2
        self._mark("a cross", [[(x - s, y - s), (x + s, y + s)], [(x - s, y + s), (x + s, y - s)]], color)

    def _mark(self, name, strokes, color):
        path = Path([p for stroke in strokes for p in stroke],
                    [code for stroke in strokes for code in [Path.MOVETO] + [Path.LINETO] * (len(stroke) - 1)])
        self._add(path, edgecolor=color, linewidth=2.5)
        self._edges.append((name, path, self._drawn))

    def key(self, x, y, entries, size=SMALL):
        """A row of coloured squares with their meanings. Use it only when a label cannot sit on the thing itself."""
        for color, meaning in entries:
            self.box(x, y - 6, 12, 12, color=color, fill=tint(color, 0.3), radius=2)
            self.text(x + 20, y, meaning, size, MUTED)
            x += 20 + text_width(meaning, size) + 24

    # ---- Rows, timelines and scales ----
    def strip(self, x, y, height, cells, gap=3, size=SMALL):
        """A row of cells, read from left to right. Returns their boxes.

        Each cell is (text, colour), or (text, colour, width) to fix its width. A cell with no width is
        as wide as its text. The cell is outlined in the colour and lightly filled with it. With None for
        the colour the cell is empty and dashed: something that has been dropped or is not there.
        """
        boxes = []
        for text, color, *fixed in cells:
            w = fixed[0] if fixed else text_width(text, size) + 10
            fill = tint(color, 0.14) if color else None
            boxes.append(self.box(x, y, w, height, text, color or tint(MUTED, 0.6), fill, size,
                                  INK if color else MUTED, radius=4, width=1.2, dashed=not color))
            x += w + gap
        return boxes

    def lane(self, x, y, height, blocks, scale=1, size=SMALL):
        """One row of a timeline. Returns the boxes of its blocks.

        Each block is (start, end, label, colour). x is where time zero is, and scale is the number of pixels
        per unit of time. A label has to fit inside its block, so use "" and a separate text for a short one.
        """
        return [self.box(x + start * scale, y, (end - start) * scale - 1, height, label, None, color, size, radius=0)
                for start, end, label, color in blocks]

    def bracket(self, start, end, at, label=None, side="below", color=MUTED, size=SMALL):
        """A bracket that marks a stretch and names it. side says where it is: below, above, left or right of it.

        For below and above, start and end are x values and `at` is the y of the bracket. For left and right
        they are the other way round.
        """
        away = 1 if side in ("below", "right") else -1
        flat = side in ("below", "above")
        points = [(start, at - 6 * away), (start, at), (end, at), (end, at - 6 * away)]
        self.line(points if flat else [(b, a) for a, b in points], color)
        if label and flat:
            self.text((start + end) / 2, at + away * (9 + text_height(label, size) / 2), label, size, color, "center")
        elif label:
            self.text(at + away * 9, (start + end) / 2, label, size, color, "left" if away > 0 else "right")

    def axis(self, x, y, w, limits, ticks=(), label="", log=False):
        """A single number line, such as a time axis. Returns a function that turns a value into its x.

        ticks: the values to mark, as a list, or as a dictionary that gives each one its label.
        """
        at = _scale(limits, x, x + w, log)
        self.line([(x, y), (x + w, y)])
        self._ticks(at, y, ticks)
        if label:
            self.text(x + w / 2, y + 42, label, SMALL, MUTED, "center")
        return at

    def _ticks(self, at, y, ticks):
        for v in ticks:
            self.line([(at(v), y), (at(v), y + 5)])
            self.text(at(v), y + 17, ticks[v] if isinstance(ticks, dict) else f"{v:,g}", SMALL, MUTED, "center")

    # ---- Bars and tables ----
    def bar(self, x, y, height, parts, scale, size=SMALL):
        """A horizontal bar in parts, drawn to scale. Returns the boxes of its parts.

        Each part is (value, label, colour), and scale is the number of pixels per unit of value. A label
        sits inside its part if it fits. The last one may go to the right of the bar instead.
        """
        boxes = []
        for i, (value, label, color) in enumerate(parts):
            box = self.box(x, y, value * scale, height, color=None, fill=color, radius=0)
            if text_width(label, size) + 12 <= box.w:
                self.text(box.x + 8, box.cy, label, size, ink_on(color))
            elif i == len(parts) - 1:
                self.text(box.x2 + 8, box.cy, label, size, color)
            elif label:
                raise LayoutError(f"'{label}' does not fit its part of the bar, which is {box.w:.0f} wide.")
            boxes.append(box)
            x = box.x2
        return boxes

    def column(self, x, base, width, parts, scale, size=SMALL):
        """An upright bar in parts, stacked from the bottom, with its foot at y = base. Returns their boxes.

        The parts are as for bar. A label that does not fit inside its part goes to the right of it.
        """
        boxes = []
        for value, label, color in parts:
            box = self.box(x, base - value * scale, width, value * scale, color=None, fill=color, radius=0)
            if label and text_width(label, size) + 8 <= width and text_height(label, size) + 6 <= box.h:
                self.text(box.cx, box.cy, label, size, ink_on(color), "center")
            elif label:
                self.text(box.x2 + 8, box.cy, label, size, color)
            boxes.append(box)
            base = box.y
        return boxes

    def grid(self, x, y, rows, cell_w, cell_h, empty=None, group=0):
        """A table of coloured cells. rows holds one colour per cell, or None for an empty one.

        group draws a stronger line after every so many columns. Returns the Grid. To write in a cell, use
        page.text(*grid.cell(row, column).middle, "0.5", align="center").
        """
        frame = Grid(x, y, cell_w * len(rows[0]), cell_h * len(rows))
        frame.rows, frame.columns = len(rows), len(rows[0])
        self.box(*frame, color=None, fill=empty or tint(INK, 0.06), radius=0)
        cells = {}
        for r, row in enumerate(rows):
            for c, color in enumerate(row):
                if color:
                    cells.setdefault(color, []).append((x + c * cell_w, y + r * cell_h))
        for color, places in cells.items():        # one shape per colour keeps the file small
            self._add(Path([p for a, b in places for p in ((a, b), (a + cell_w, b), (a + cell_w, b + cell_h),
                                                           (a, b + cell_h), (a, b))],
                           [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY] * len(places)),
                      facecolor=color, linewidth=0)
        inner = [((x + c * cell_w, y), (x + c * cell_w, frame.y2)) for c in range(1, len(rows[0]))]
        inner += [((x, y + r * cell_h), (frame.x2, y + r * cell_h)) for r in range(1, len(rows))]
        self.rules(inner, BG, 1)
        if group:
            self.rules([((x + c * cell_w, y), (x + c * cell_w, frame.y2))
                         for c in range(group, len(rows[0]), group)], tint(MUTED, 0.6), 1)
        self.box(*frame, color=tint(MUTED, 0.6), radius=0, width=1)
        return frame

    def rules(self, pairs, color, width):
        """Many separate straight lines as one shape."""
        if pairs:
            self._add(Path([p for pair in pairs for p in pair], [Path.MOVETO, Path.LINETO] * len(pairs)),
                      edgecolor=color, linewidth=width)

    def plot(self, x, y, w, h, xlim, ylim, **options):
        """A pair of axes in the given box. See Plot for the options and for what can be drawn on it."""
        return Plot(self, Box(x, y, w, h), xlim, ylim, **options)

    # ---- Checking and saving ----
    def problems(self):
        """Everything wrong with the layout, as a list of sentences."""
        found = []
        for i, (words, outline, color, backed, order) in enumerate(self._words):
            (left, top), (right, bottom) = outline.get_extents().get_points()
            if left < 8 or top < 8 or right > self.width - 8 or bottom > self.height - 8:
                found.append(f"'{words}' is too close to the edge of the page.")
            for other, other_outline, *_ in self._words[i + 1:]:
                if outline.intersects_path(other_outline):
                    found.append(f"'{words}' overlaps '{other}'.")
            for edge, path, edge_order in self._edges:
                if path.intersects_path(outline, filled=False) and not (backed and edge_order < order):
                    found.append(f"'{words}' is crossed by {edge} near {path.vertices[0].round().tolist()}.")
            behind, middle = BG, ((left + right) / 2, (top + bottom) / 2)
            for path, fill, fill_order in self._fills:
                if path.contains_point(middle):
                    if fill_order > order:
                        found.append(f"'{words}' is covered by a shape that was drawn after it.")
                    else:
                        behind = _over(fill, behind)
            if contrast(color, behind) < FAINT:
                found.append(f"'{words}' is hard to read. Its contrast with what is behind it is "
                             f"{contrast(color, behind):.1f}, and the least allowed is {FAINT}.")
        for edge, path, _ in self._edges:
            (left, top), (right, bottom) = path.get_extents().get_points()
            if left < 0 or top < 0 or right > self.width or bottom > self.height:
                found.append(f"{edge} leaves the page near {path.vertices[0].round().tolist()}.")
        return found

    def svg(self, name):
        """The finished picture as SVG text. The same drawing always gives exactly the same text."""
        out = io.StringIO()
        with matplotlib.rc_context({"svg.hashsalt": name, "svg.fonttype": "path"}):
            self.figure.savefig(out, format="svg", metadata={"Date": None})
        # Matplotlib gives the page size in points, which a browser would show a third too large.
        return re.sub(r'width="([\d.]+)pt" height="([\d.]+)pt"', r'width="\1" height="\2"', out.getvalue(), count=1)


class Plot:
    """A pair of axes on a page. `at` turns a pair of values into a point on the page.

    xticks, yticks: the values to mark, as a list, or as a dictionary that gives each one its label.
    xlabel goes under the axis. ylabel goes above it, so that it can be read without turning the head.
    xlog, ylog: use a scale on which equal steps multiply.

    For an inset, clear a space with page.box(..., fill=BG) and make a smaller plot inside it.
    """

    def __init__(self, page, box, xlim, ylim, xticks=(), yticks=(), xlabel="", ylabel="", xlog=False, ylog=False):
        self.page, self.box, self.xlim, self.ylim, self.xlog = page, box, xlim, ylim, xlog
        self._x = _scale(xlim, box.x, box.x2, xlog)
        self._y = _scale(ylim, box.y2, box.y, ylog)
        page.line([(box.x, box.y), (box.x, box.y2), (box.x2, box.y2)])
        page._ticks(self._x, box.y2, xticks)
        for v in yticks:
            page.line([(box.x - 5, self._y(v)), (box.x, self._y(v))])
            name = yticks[v] if isinstance(yticks, dict) else f"{v:,g}"
            page.text(box.x - 10, self._y(v), name, SMALL, MUTED, "right")
        if xlabel:
            page.text(box.cx, box.y2 + 42, xlabel, SMALL, MUTED, "center")
        if ylabel:
            page.text(box.x - 10, box.y - 20, ylabel, SMALL, MUTED)

    def at(self, x, y):
        """The point on the page that stands for the values x and y."""
        return self._x(x), self._y(y)

    def line(self, xs, ys, color=PRIMARY, width=2.5, dashed=False):
        """A line through the values."""
        self.page.line([self.at(x, y) for x, y in zip(xs, ys)], color, width, dashed)

    def curve(self, function, start, end, color=PRIMARY, width=2.5, dashed=False):
        """A function of x, drawn from one x to another."""
        steps = [i / 160 for i in range(161)]
        xs = [start * (end / start) ** s if self.xlog else start + (end - start) * s for s in steps]
        self.line(xs, [function(x) for x in xs], color, width, dashed)

    def hline(self, y, color=MUTED, width=1.5, dashed=True):
        """A guide line across the whole plot at one y."""
        self.line(self.xlim, (y, y), color, width, dashed)

    def vline(self, x, color=MUTED, width=1.5, dashed=True):
        """A guide line up the whole plot at one x."""
        self.line((x, x), self.ylim, color, width, dashed)

    def points(self, xs, ys, color=PRIMARY, radius=4.5, hollow=False):
        """One round marker per pair of values."""
        for x, y in zip(xs, ys):
            self.page.dot(*self.at(x, y), color, radius, hollow)

    def bars(self, xs, ys, color=PRIMARY, width=24):
        """One upright bar per pair of values, standing on the x axis. width is in pixels. Returns their boxes."""
        return [self.page.box(self._x(x) - width / 2, self._y(y), width, self.box.y2 - self._y(y), None, None, color,
                              radius=0) for x, y in zip(xs, ys)]

    def interval(self, start, end, color=PRIMARY, width=2.5, cap=5):
        """A range, such as a 95% interval: a line between two pairs of values with a short bar across each end."""
        a, b = self.at(*start), self.at(*end)
        self.page.line([a, b], color, width)
        for p, q in ((a, b), (b, a)):
            across = _toward(p, q, cap)
            across = (across[1] - p[1], p[0] - across[0])
            self.page.line([(p[0] - across[0], p[1] - across[1]), (p[0] + across[0], p[1] + across[1])], color, width)

    def area(self, xs, lower, upper, color=PRIMARY, amount=0.25):
        """The space between two curves, tinted."""
        there = [self.at(x, y) for x, y in zip(xs, upper)]
        back = [self.at(x, y) for x, y in zip(xs, lower)][::-1]
        self.page._add(Path(there + back + there[:1], closed=True), facecolor=tint(color, amount), linewidth=0)
