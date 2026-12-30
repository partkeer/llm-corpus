"""Diagrams for hardware-engineering/05-serving-systems/model-file-formats-and-loading.md."""

import json

from common.diagram import *

# The toy model of the note's "A worked example": the size in bytes of each 16-bit tensor, in file order.
TOY = {"embed.weight": (1000, 64), "layer0.attn.weight": (64, 64), "layer0.mlp.weight": (256, 64)}


def _toy_file():
    """Where the toy's tensors start and end in the data region, where that region starts, and the file size."""
    header, offset = {}, 0
    for name, (rows, columns) in TOY.items():
        size = 2 * rows * columns
        header[name] = {"dtype": "F16", "shape": [rows, columns], "data_offsets": [offset, offset + size]}
        offset += size
    length = len(json.dumps(header, separators=(",", ":")))
    length += -length % 8
    assert (length, 8 + length + offset) == (248, 169_216)                  # as printed in the note
    return {name: entry["data_offsets"] for name, entry in header.items()}, 8 + length, 8 + length + offset


def file_layouts():
    """DH77: what comes first in three model files that hold the same weights."""
    ranges, data_start, file_size = _toy_file()
    start, end = ranges["layer0.attn.weight"]
    assert (start, end) == (128_000, 136_192)

    page = Page(height=412)
    weights_x, tall = 520, 44                                 # the weights start here in all three files
    front = weights_x - MARGIN
    page.text(MARGIN, 24, "first byte →", SMALL, MUTED)
    page.text(weights_x, 24, "the same weights", SMALL, PRIMARY)
    page.text(WIDTH - MARGIN, 24, "not to scale", SMALL, MUTED, "right")

    def file(y, name, sections, safe):
        """One file: its name, whether opening it can run code, and the sections before the weights."""
        page.text(MARGIN, y, name, BODY)
        verdict, color = ("cannot run code", GOOD) if safe else ("can run code", BAD)
        page.text(WIDTH - MARGIN, y, verdict, SMALL, color, "right")
        mark = WIDTH - MARGIN - text_width(verdict) - 16
        (page.tick if safe else page.cross)(mark, y)
        cells = page.strip(MARGIN, y + 18, tall, sections)
        weights = page.box(weights_x, y + 18, WIDTH - MARGIN - weights_x, tall, "tensor data" if name != "safetensors"
                           else None, PRIMARY, tint(PRIMARY, 0.14), SMALL, INK, radius=4, width=1.2)
        return cells, weights

    file(62, "pickle", [("a small program that rebuilds the objects", BAD, front - 3)], False)

    # safetensors, with one entry of its header joined to the bytes it describes. The bytes are to scale.
    (_, header), weights = file(168, "safetensors", [("header\nlength", MUTED, 84), ("header: a JSON index", MUTED,
                                                                                  front - 90)], True)
    scale = weights.w / (file_size - data_start)
    piece = page.box(weights.x + start * scale, weights.y, (end - start) * scale, tall, None, None, HOT, radius=0)
    page.text((weights.x + piece.x) / 2, weights.cy, "tensor data", SMALL, INK, "center")
    entry = page.box(header.x, header.y2 + 22, header.w, 34, f"layer0.attn.weight: {start:,} to {end:,}", HOT,
                     tint(HOT, 0.14), SMALL)
    page.line([(entry.cx, header.y2), entry.top], HOT)
    page.arrow([entry.right, (piece.cx, entry.cy), piece.bottom], HOT, 2)

    # GGUF, whose metadata also holds what the other two leave to separate files.
    names = [("magic", 52), ("version", 69), ("counts", 61), ("metadata: config,\ntokeniser", 0), ("tensor\nindex", 62),
             ("padding", 69)]
    rest = front - sum(w for _, w in names) - 3 * len(names)
    file(330, "GGUF", [(name, MUTED, w or rest) for name, w in names], True)
    return page


def memory_mapping():
    """DH78: two processes that map one file. Only the pages that are touched are read, and only once."""
    # The note's toy file, cut into the usual 4 KB pages.
    ranges, data_start, file_size = _toy_file()
    start, end = (data_start + offset for offset in ranges["layer0.attn.weight"])
    pages = -(-file_size // 4096)
    touched = range(start // 4096, (end - 1) // 4096 + 1)
    assert (pages, list(touched), f"{(end - start) / file_size:.1%}") == (42, [31, 32, 33], "4.8%")

    page = Page(height=410)
    left, right = page.columns(2, gap=40)

    def file(x, y, width, tall, there):
        """All the pages of the file. The touched ones are yellow, and the rest are filled only if they are there."""
        cells = page.grid(x, y, [[HOT if i in touched else tint(MUTED, 0.5) if there else BG for i in range(pages)]],
                          width / pages, tall)
        if not there:
            for i in range(1, pages):
                if i not in touched and i - 1 not in touched:
                    page.line([(cells.cell(0, i).x, y), (cells.cell(0, i).x, y + tall)], tint(MUTED, 0.5), 1)
        return cells, cells.cell(0, touched[1])

    # The memory that each process sees.
    seen = []
    for column, name in ((left, "process A"), (right, "process B")):
        page.text(column.x, 26, name, BODY)
        page.text(column.x2, 26, "sees the whole file", SMALL, MUTED, "right")
        seen.append(file(column.x, 46, column.w, 32, False)[1])

    # The one copy in main memory, halfway between the two.
    cache = page.box(seen[0].cx + 44, 138, seen[1].cx - seen[0].cx - 88, 122)
    page.text(cache.x + 16, cache.y + 24, "page cache", BODY)
    page.text(cache.x2 - 16, cache.y + 24, "main memory", SMALL, MUTED, "right")
    side = (cache.w - 32 - 2 * 6) / 3
    for i, number in enumerate(touched):
        page.box(cache.x + 16 + i * (side + 6), cache.y + 48, side, 58, f"page {number}", None, HOT, SMALL, radius=2)
    for one, edge in zip(seen, (cache.left, cache.right)):
        page.arrow([one.bottom, (one.cx, cache.cy), edge], HOT, 2)
    page.text(seen[0].cx - 12, 118, "points to", SMALL, HOT, "right")
    page.text(seen[1].cx - 12, 118, "same copy", SMALL, HOT, "right")

    # The file itself.
    disk, source = file(MARGIN, 340, WIDTH - 2 * MARGIN, 32, True)
    page.text(MARGIN, 320, "file on disk", BODY)
    page.text(disk.cell(0, touched[0] / 2).x, disk.y2 + 18, "not read", SMALL, MUTED, "center")
    page.text(source.cx, disk.y2 + 18, "pages 31 to 33", SMALL, HOT, "center")
    page.arrow([source.top, (source.cx, cache.y2)], HOT, 2)
    page.text(source.cx + 12, 300, "read once", SMALL, HOT)
    return page


def cold_start_stages():
    """DH79: the six start-up steps of vLLM for Llama 3.2 3B, one after the other on one time axis.

    The times are those printed in Figure 2 of "Breaking the Ice" (arXiv:2606.07362). The tokeniser's is not
    printed there and comes from its section 2.2.
    """
    total, weights, tokeniser = 20.32, 0.92, 0.29
    bootstrap, compiling, profiling, capture = 1.37 + 4.86 + 1.66, 4.57 + 3.96, 1.52, 1.00
    structure = total - (bootstrap + tokeniser + weights + compiling + profiling + capture)
    assert 0.05 < structure < 0.2                       # the paper gives 0.1 s, give or take 0.05, for this part

    page = Page(height=408)
    zero, top, pitch, tall = 372, 56, 40, 26
    scale = (WIDTH - MARGIN - zero) / total
    done = zero + total * scale
    page.text(256, 26, "start", BODY, INK)
    page.text(done, 26, f"ready at {total} s", BODY, INK, "right")
    page.line([(done, 40), (done, top + 7 * pitch)], INK, dashed=True)

    # Getting the file. How long it takes was not part of the measurement.
    page.text(MARGIN, top + tall / 2, "fetch the file", BODY)
    page.box(256, top, zero - 256 - 8, tall, "not timed", dashed=True, size=SMALL, text_color=MUTED, radius=0)

    now = 0
    for i, (name, parts) in enumerate([
            ("framework bootstrap", [(bootstrap, PRIMARY)]), ("tokeniser", [(tokeniser, PRIMARY)]),
            ("model loading", [(structure, PRIMARY), (weights, HOT)]), ("torch.compile", [(compiling, PRIMARY)]),
            ("KV cache profiling", [(profiling, PRIMARY)]), ("CUDA graph capture", [(capture, PRIMARY)])]):
        y = top + (i + 1) * pitch
        page.text(MARGIN, y + tall / 2, name, BODY)
        first = now
        for length, color in parts:
            page.box(zero + now * scale, y, length * scale, tall, None, None, color, radius=0)
            now += length
        value = f"{parts[-1][0]:.2f} s"
        if parts[-1][1] == HOT:
            page.text(zero + now * scale + 10, y + tall / 2, f"weights {value}", BODY, HOT)
        elif now < 0.8 * total:
            page.text(zero + now * scale + 10, y + tall / 2, value, SMALL)
        else:
            page.text(zero + first * scale - 10, y + tall / 2, value, SMALL, INK, "right")
    page.axis(zero, top + 7 * pitch + 6, total * scale, (0, total), ticks=[0, 5, 10, 15, 20],
              label="seconds since vLLM started")
    return page
