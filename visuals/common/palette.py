"""The colours shared by every picture in the corpus, moving or still.

They live in a file of their own so that the diagrams can use them without loading Manim.
`style.py` passes them on to the animations, `diagram.py` passes them on to the diagrams, and
`render.py` reads BG for the background of the GIFs. Each colour keeps one meaning throughout;
README.md lists them.
"""

# ---- The main palette (classic 3Blue1Brown on a dark background) ----
BG = "#1C1C1C"
INK = "#ECECEC"        # main text
MUTED = "#8A8A8A"      # secondary text, idle outlines
PRIMARY = "#58C4DD"    # blue: the thing being explained
GOOD = "#83C167"       # green: kept, cached, fast path
BAD = "#FC6255"        # red: wasted work, conflicts, slow path
HOT = "#FFD84A"        # yellow: "happening right now"; in a diagram, the one thing the caption is about
VIOLET = "#B189F5"     # extra category colour when four are needed

# ---- Shades that sit behind the others ----
DARK_BLUE = "#22343A"  # the low end of the scale used to shade a cell by its value
