"""Swizzling, meaning 1: the XOR layout that removes bank conflicts in shared memory.

SwizzleXorRows: the note's tile of 8 rows, each 128 bytes and cut into eight 16-byte sectors.
One sector covers 4 of the 32 banks. Reading logical sector 3 from all eight rows hits banks
12 to 15 eight times. After storing each sector at "sector XOR row", the same read touches
eight different groups of banks. The binary sums are the rows of the note's table.

Embedded in hardware-engineering/03-gpu-kernels/swizzling.md
Render with:  python animations/render.py swizzle-xor-rows
"""

from common.style import *

ROWS = SECTORS = 8
COL = 3                                     # the logical sector that is read from every row
CELL_W, CELL_H = 0.84, 0.46
PITCH_X, PITCH_Y = 0.92, 0.56
X0, Y0 = -5.4, 2.3                          # centre of row 0, sector 0
LEFT_X, PANEL_X = -6.85, 2.05
HEAD_Y, TALLY_Y = 2.92, Y0 - ROWS * PITCH_Y - 0.1


def place(row, sector):
    return [X0 + sector * PITCH_X, Y0 - row * PITCH_Y, 0]


class SwizzleXorRows(LoopScene):
    def construct(self):
        heading = T("a tile in shared memory: 8 rows, each cut into 8 sectors", size=SIZE_SMALL, color=MUTED)
        heading.move_to([LEFT_X, 3.5, 0], aligned_edge=LEFT)
        bank_label = T("banks", size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, HEAD_Y, 0], aligned_edge=LEFT)
        bank_heads = VGroup(*[T(f"{4 * s}–{4 * s + 3}", size=SIZE_SMALL, color=MUTED).move_to([X0 + s * PITCH_X, HEAD_Y, 0])
                              for s in range(SECTORS)])
        row_labels = VGroup(*[T(f"row {r}", size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, place(r, 0)[1], 0], aligned_edge=LEFT)
                              for r in range(ROWS)])

        # cells[r][s] is logical sector s of row r. It starts at physical position s.
        cells = []
        for r in range(ROWS):
            row = []
            for s in range(SECTORS):
                box = cell(CELL_W, CELL_H, color=MUTED, stroke_width=1.5, radius=0.06).set_fill(BG, 1).move_to(place(r, s))
                row.append(VGroup(box, label_in(box, str(s), size=SIZE_LABEL, color=MUTED)))
            row[COL].set_z_index(1)          # the tracked sector slides over its neighbours
            cells.append(row)
        tile = VGroup(*[c for row in cells for c in row])
        tracked = [cells[r][COL] for r in range(ROWS)]

        self.add(heading, bank_label, bank_heads, row_labels, tile)
        self.mark_loop_start()
        self.wait(0.4)

        def paint(colour, fill):
            return [AnimationGroup(c[0].animate.set_stroke(colour, 2.5).set_fill(colour, fill),
                                   c[1].animate.set_color(INK)) for c in tracked]

        def tally(counts, colour):
            label = T("reads", size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, TALLY_Y, 0], aligned_edge=LEFT)
            numbers = VGroup(*[T(str(n), size=SIZE_BODY, color=colour if n else MUTED)
                               .move_to([X0 + s * PITCH_X, TALLY_Y, 0]) for s, n in enumerate(counts)])
            return VGroup(label, numbers)

        cycles_label = T(f"cycles to read sector {COL}", size=SIZE_SMALL, color=MUTED)
        cycles_label.move_to([PANEL_X, -1.15, 0], aligned_edge=LEFT)
        cycles = T("8", size=56, color=BAD).move_to([PANEL_X, -1.9, 0], aligned_edge=LEFT)
        arrow = Arrow([PANEL_X + 0.75, -1.9, 0], [PANEL_X + 1.75, -1.9, 0], buff=0, color=MUTED, stroke_width=4,
                      max_tip_length_to_length_ratio=0.25)
        cycles_after = T("1", size=56, color=GOOD).move_to([PANEL_X + 2.1, -1.9, 0], aligned_edge=LEFT)

        # ---- 1. The plain layout: the same sector of every row sits in the same banks ----
        self.say("Each row spans all 32 banks: 4 banks per sector")
        self.wait(0.9)
        self.say(f"Read sector {COL} from all eight rows at once")
        self.play(LaggedStart(*paint(HOT, 0.3), lag_ratio=0.12), run_time=0.9)
        before = tally([8 if s == COL else 0 for s in range(SECTORS)], BAD)
        self.say("All eight sit in banks 12–15: an 8-way conflict", BAD)
        self.play(*paint(BAD, 0.4), bank_heads[COL].animate.set_color(BAD), FadeIn(before),
                  FadeIn(cycles_label), FadeIn(cycles), run_time=0.5)
        self.wait(1.3)

        # ---- 2. The swizzle: row by row, each sector moves to "sector XOR row" ----
        rule = VGroup(T("physical sector =", size=SIZE_LABEL, color=MUTED),
                      T("logical sector XOR row", size=SIZE_LABEL, color=PRIMARY))
        rule.arrange(DOWN, buff=0.16, aligned_edge=LEFT).move_to([PANEL_X, 2.1, 0], aligned_edge=LEFT)
        self.say("Swizzle: store each sector at sector XOR row")
        self.play(*paint(PRIMARY, 0.4), bank_heads[COL].animate.set_color(MUTED), FadeOut(before),
                  FadeIn(rule), run_time=0.5)

        working = None
        for r in range(ROWS):
            new_working = VGroup(
                T(f"row {r}", size=SIZE_LABEL, color=HOT),
                T(f"{COL:03b} XOR {r:03b} = {COL ^ r:03b}", size=SIZE_LABEL),
                T(f"  {COL} XOR   {r} =   {COL ^ r}", size=SIZE_LABEL, color=PRIMARY),
            ).arrange(DOWN, buff=0.16, aligned_edge=LEFT).move_to([PANEL_X, 0.35, 0], aligned_edge=LEFT)
            if working is not None:
                self.remove(working)
            self.add(new_working)
            working = new_working
            row_labels[r].set_color(HOT)
            if r == 0:
                self.wait(0.6)                # XOR with 0 changes nothing
            else:
                self.play(*[cells[r][s].animate.move_to(place(r, s ^ r)) for s in range(SECTORS)], run_time=0.5)
                self.wait(0.12)
            row_labels[r].set_color(MUTED)
        self.wait(0.3)

        # ---- 3. The same read again ----
        self.say(f"Read sector {COL} again")
        self.play(FadeOut(working), LaggedStart(*paint(HOT, 0.3), lag_ratio=0.12), run_time=0.9)
        after = tally([1] * SECTORS, GOOD)
        self.say("Eight different bank groups: 1 cycle", GOOD)
        self.play(*paint(GOOD, 0.4), bank_heads.animate.set_color(GOOD), FadeIn(after),
                  cycles.animate.set_opacity(0.6), GrowArrow(arrow), FadeIn(cycles_after), run_time=0.5)
        self.wait(1.3)
        self.say("Same data, same space: only the order changed", HOT)
        self.loop_back(hold=2.0)


# ---- Meaning 2: threadblock swizzle ----

TB_TILES, TB_CELL, TB_TOP, TB_GAP = 9, 0.27, 2.6, 0.2
TB_PANELS = [(-3.6, "row by row"), (3.6, "grouped 3 × 3")]
TB_GROUP = 3


def tb_orders():
    """The first nine output tiles (tile row, tile column) in the two launch orders of the note."""
    row_major = [(i // TB_TILES, i % TB_TILES) for i in range(TB_TILES)]
    grouped = [(i % TB_GROUP, i // TB_GROUP) for i in range(TB_TILES)]
    return [row_major, grouped]


class ThreadblockSwizzleOrder(LoopScene):
    """Swizzling, meaning 2: launch order decides how many strips of A and B must be loaded.

    A 9 x 9 grid of output tiles. The tile in tile row m and tile column n needs strip m of A
    and strip n of B, each 9 blocks long. The first nine tiles are computed in two orders.
    Row by row they share one strip of A but need nine strips of B: 90 blocks loaded. Grouped
    into a 3 x 3 patch they need three strips of each: 54 blocks. The counts are the note's.

    Embedded in hardware-engineering/03-gpu-kernels/swizzling.md
    Render with:  python animations/render.py threadblock-swizzle-order
    """

    def construct(self):
        heading = T("9 × 9 output tiles: each needs one strip of A and one strip of B from memory",
                    size=SIZE_SMALL, color=MUTED).move_to([-6.95, 3.55, 0], aligned_edge=LEFT)
        self.add(heading)
        size = TB_TILES * TB_CELL
        panels = []
        for cx, title in TB_PANELS:
            left = cx - size - TB_GAP / 2
            right_block = cx + TB_GAP / 2                      # left edge of B (above) and C (below)
            low_top = TB_TOP - size - TB_GAP                   # top edge of A and C

            def block(x0, y0, row, col):
                return [x0 + (col + 0.5) * TB_CELL, y0 - (row + 0.5) * TB_CELL, 0]

            for x0, y0 in ((left, low_top), (right_block, TB_TOP), (right_block, low_top)):
                self.add(*[Square(TB_CELL - 0.03, stroke_color=MUTED, stroke_width=1).set_stroke(opacity=0.6)
                           .move_to(block(x0, y0, r, c)) for r in range(TB_TILES) for c in range(TB_TILES)])
            self.add(T(title, size=SIZE_LABEL).move_to([left, TB_TOP + 0.38, 0], aligned_edge=LEFT),
                     T("blocks loaded", size=SIZE_SMALL, color=MUTED).move_to([left, TB_TOP - 0.75, 0], aligned_edge=LEFT),
                     T("A", size=SIZE_SMALL, color=MUTED).move_to([left + size / 2, low_top - size - 0.28, 0]),
                     T("output tiles", size=SIZE_SMALL, color=MUTED).move_to([right_block + size / 2, low_top - size - 0.28, 0]),
                     T("B", size=SIZE_SMALL, color=MUTED).move_to([right_block + size + 0.25, TB_TOP - size / 2, 0]))
            panels.append({"left": left, "right": right_block, "low": low_top, "block": block})
        self.mark_loop_start()
        self.wait(0.4)

        def count_text(panel, value, colour=HOT):
            return T(str(value), size=SIZE_TITLE, color=colour).move_to([panel["left"], TB_TOP - 1.3, 0], aligned_edge=LEFT)

        def strip_shape(panel, kind, index, **style):
            if kind == "a":                                    # a row strip of A
                centre = [panel["left"] + size / 2, panel["low"] - (index + 0.5) * TB_CELL, 0]
                return Rectangle(width=size - 0.03, height=TB_CELL - 0.03, **style).move_to(centre)
            centre = [panel["right"] + (index + 0.5) * TB_CELL, TB_TOP - size / 2, 0]
            return Rectangle(width=TB_CELL - 0.03, height=size - 0.03, **style).move_to(centre)

        self.say("The first 9 output tiles, in two launch orders")
        for panel in panels:
            panel.update(count=0, text=count_text(panel, 0), loaded=set(), last=None)
        self.play(*[FadeIn(panel["text"]) for panel in panels], run_time=0.3)

        for step in range(TB_TILES):
            enter, flash = [], []
            for panel, order in zip(panels, tb_orders()):
                m, n = order[step]
                tile = Square(TB_CELL - 0.03, stroke_width=0, fill_color=HOT, fill_opacity=1)
                tile.move_to(panel["block"](panel["right"], panel["low"], m, n))
                if panel["last"] is not None:
                    panel["last"].set_fill(PRIMARY)
                panel["last"] = tile
                enter.append(FadeIn(tile))
                for kind, index in (("a", m), ("b", n)):
                    if (kind, index) in panel["loaded"]:           # already in the cache: nothing to load
                        ring = strip_shape(panel, kind, index, stroke_color=GOOD, stroke_width=4)
                        flash.append(ring)
                        enter.append(FadeIn(ring, rate_func=there_and_back))
                    else:
                        panel["loaded"].add((kind, index))
                        panel["count"] += TB_TILES
                        enter.append(FadeIn(strip_shape(panel, kind, index, stroke_width=0, fill_color=PRIMARY, fill_opacity=0.9)))
            self.play(*enter, run_time=0.55)
            self.remove(*flash)
            for panel in panels:
                self.remove(panel["text"])
                panel["text"] = count_text(panel, panel["count"])
                self.add(panel["text"])
            self.wait(0.15 if step else 0.6)
        for panel in panels:
            panel["last"].set_fill(PRIMARY)

        self.say("Row by row: 1 strip of A, 9 strips of B, 90 blocks", BAD)
        self.play(panels[0]["text"].animate.set_color(BAD), run_time=0.4)
        self.wait(0.8)
        self.say("Grouped: 3 strips of each, only 54 blocks", GOOD)
        self.play(panels[1]["text"].animate.set_color(GOOD), run_time=0.4)
        self.wait(0.8)
        self.say("A compact patch reuses what the cache already holds")
        self.loop_back(hold=2.4)
