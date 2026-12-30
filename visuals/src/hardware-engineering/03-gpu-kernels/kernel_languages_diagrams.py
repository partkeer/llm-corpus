"""Diagrams for hardware-engineering/03-gpu-kernels/kernel-languages.md."""

from common.diagram import *


def who_decides_what():
    """DH48: five decisions in six kernel languages, and whether you or the compiler takes each one.

    The table in the note gives most of the cells. NVIDIA's CUDA Programming Guide (programming model, arrays
    and tiles) gives the storage of CUDA Tile's tiles, and the TVM paper (sections 3 to 5) gives TVM's column.
    """
    languages = ["CUDA C++", "CuTe", "CuTe DSL", "Triton", "CUDA Tile", "TVM"]
    decisions = {
        "threads": ["you", "you", "you", "compiler", "compiler", "either"],
        "shared memory": ["you", "you", "you", "compiler", "compiler", "either"],
        "layouts": ["you", "shared", "shared", "compiler", "compiler", "compiler"],
        "instructions": ["you", "you", "you", "compiler", "compiler", "either"],
        "tile sizes": ["you", "you", "you", "you", "you", "either"],
    }
    # Brighter means that more of the decision is yours.
    fills = {"you": PRIMARY, "shared": tint(PRIMARY, 0.45), "either": tint(PRIMARY, 0.45), "compiler": tint(INK, 0.1)}

    page = Page(height=350)
    left, row = 152, 42
    column = (WIDTH - MARGIN - left) / len(languages)
    # What the program describes, above the languages that work that way.
    page.text(MARGIN, 36, "you describe", SMALL, MUTED)
    for first, last, unit in ((0, 2, "one thread"), (3, 4, "one block"), (5, 5, "a schedule")):
        page.bracket(left + first * column + 6, left + (last + 1) * column - 6, 50, unit, "above")
    for c, language in enumerate(languages):
        page.text(left + (c + 0.5) * column, 76, language, BODY, align="center")

    grid = page.grid(left, 96, [[fills[who] for who in cells] for cells in decisions.values()], column, row)
    for r, (decision, cells) in enumerate(decisions.items()):
        page.text(MARGIN, grid.cell(r, 0).cy, decision)
        for c, who in enumerate(cells):
            page.text(*grid.cell(r, c).middle, who, SMALL, ink_on(fills[who]), "center")
    # The step from threads to blocks, where most of the decisions change hands.
    border = grid.cell(0, 3).x
    page.line([(border, grid.y), (border, grid.y2 + 14)], HOT, 3)
    page.text(border, grid.y2 + 26, "the compiler takes over", SMALL, HOT, "center")
    return page


def one_tile_four_layouts():
    """DH49: the same eight elements of a tile in memory under the four layouts of the note."""
    rows, columns, slots = 2, 4, 16
    # For each layout, the stride of each part of the coordinate. The nested layout splits a column number into
    # (column % 2, column // 2), because the leftmost part varies fastest.
    flat, nested = (lambda m, n: (m, n)), (lambda m, n: (m, n % 2, n // 2))
    layouts = [
        ("column-major", "(2,4):(1,2)", flat, (1, 2), [[0, 2, 4, 6], [1, 3, 5, 7]]),
        ("row-major", "(2,4):(4,1)", flat, (4, 1), [[0, 1, 2, 3], [4, 5, 6, 7]]),
        ("padded", "(2,4):(12,1)", flat, (12, 1), [[0, 1, 2, 3], [12, 13, 14, 15]]),
        ("nested", "(2,(2,2)):(4,(2,1))", nested, (4, 2, 1), [[0, 2, 1, 3], [4, 6, 5, 7]]),
    ]
    followed = (1, 1)
    names = {(m, n): "abcdefgh"[m * columns + n] for m in range(rows) for n in range(columns)}
    colors = {(m, n): HOT if (m, n) == followed else (PRIMARY, VIOLET)[m] for m, n in names}

    page = Page(height=500)
    left, cell, tall = 200, 36, 32

    def write(grid, places):
        """The letter of each element in its cell. places maps an element to its row and column in the grid."""
        for element, place in places.items():
            page.text(*grid.cell(*place).middle, names[element], BODY, BG, "center")

    # The tile as the program sees it.
    page.text(MARGIN, 44 + tall, "the tile", BODY)
    for n in range(columns):
        page.text(left + (n + 0.5) * cell, 32, str(n), SMALL, MUTED, "center")
    page.text(left - 12, 32, "column", SMALL, MUTED, "right")
    tile = page.grid(left, 44, [[colors[m, n] for n in range(columns)] for m in range(rows)], cell, tall)
    for m in range(rows):
        page.text(left - 12, tile.cell(m, 0).cy, f"row {m}", SMALL, MUTED, "right")
    write(tile, {element: element for element in names})

    page.text(tile.x2 + 40, tile.cy, "slot = row × first stride\n     + column × second stride")

    # Memory under each layout.
    page.text(MARGIN, 148, "slot in memory", SMALL, MUTED)
    for s in range(slots):
        page.text(left + (s + 0.5) * cell, 148, str(s), SMALL, MUTED, "center")
    for i, (name, notation, split, strides, printed) in enumerate(layouts):
        y = 166 + i * 86
        slot = {e: sum(part * stride for part, stride in zip(split(*e), strides)) for e in names}
        assert [[slot[m, n] for n in range(columns)] for m in range(rows)] == printed
        holds = {s: element for element, s in slot.items()}
        strip = page.grid(left, y, [[colors[holds[s]] if s in holds else None for s in range(slots)]], cell, tall)
        write(strip, {element: (0, s) for element, s in slot.items()})
        page.text(MARGIN, y + 8, name, BODY)
        page.text(MARGIN, y + 29, notation, SMALL, MUTED)
        # The sum that puts the followed element in its slot.
        terms = " + ".join(f"{part}×{stride}" for part, stride in zip(split(*followed), strides))
        page.text(strip.cell(0, slot[followed]).cx, y + tall + 15, f"{terms} = {slot[followed]}", SMALL, HOT, "center")
    return page
