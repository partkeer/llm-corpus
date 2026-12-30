"""Diagrams for hardware-engineering/03-gpu-kernels/attention-kernels-in-practice.md."""

from common.diagram import *

PAGES, SIZE = 16, 4          # pages in the pool and slots per page, as in the note's code


def _slots(pages, last):
    """The cache slots a request reads: all of each page, but only `last` slots of the final one."""
    return [SIZE * p + s for p in pages for s in range(last if p == pages[-1] else SIZE)]


def page_table_as_matrix():
    """DH52: which cache slots each query reads, for four cache designs."""
    # The first grid is the page table of the note: kv_page_indices, kv_indptr and kv_last_page_len.
    indices, start, last = [5, 2, 9, 0, 7, 3, 12, 1], [0, 3, 4, 8], [3, 2, 4]
    paged = [_slots(indices[a:b], n) for a, b, n in zip(start, start[1:], last)]
    # The other three were made up for this picture.
    prefix = [_slots([4, 11] + own, n) for own, n in (([2], 3), ([8], 4), ([13, 6], 2))]
    prompt, (a, b, c, d, e) = _slots([1, 6], 4), range(40, 45)
    tree = [prompt + branch for branch in ([a], [a, b], [a, c], [a, b, d], [a, c, e])]
    removed = {5, 7, 8, 10, 12, 13, 21, 22, 28, 30, 36, 49, 51}
    dropped = [[s for s in row if s not in removed] for row in paged]

    requests = ["request 0", "request 1", "request 2"]
    grids = [
        ("paged cache", "each request reads its own pages, wherever they are", requests, paged),
        ("shared prefix", "all three requests start with the same two pages", requests, prefix),
        ("draft tree", "each token reads the prompt and its own branch, a-b-d or a-c-e",
         [f"token {name}" for name in "abcde"], tree),
        ("dropped tokens", "the first grid, with the least useful slots removed", requests, dropped),
    ]
    page = Page(height=522)
    left, row_height = 112, 17
    cell = (WIDTH - MARGIN - left) / (PAGES * SIZE)
    page.text(MARGIN, 24, "one row per query, one column per cache slot, four slots to a page", SMALL, MUTED)
    page.text(MARGIN, 84, "page", SMALL, MUTED)
    for p in range(PAGES):
        page.text(left + cell * SIZE * (p + 0.5), 84, str(p), SMALL, MUTED, "center")

    y = 96                                       # the top of the next grid
    for name, meaning, labels, rows in grids:
        title = 60 if rows is paged else y - 18
        page.text(MARGIN, title, name, BODY)
        page.text(MARGIN + text_width(name, BODY) + 14, title, meaning, SMALL, MUTED)
        for i, label in enumerate(labels):
            page.text(MARGIN, y + row_height * (i + 0.5), label, SMALL, MUTED)
        grid = page.grid(left, y, [[PRIMARY if s in row else None for s in range(PAGES * SIZE)] for row in rows],
                         cell, row_height, group=SIZE)
        y = grid.y2 + 52
    return page


def overlapped_softmax():
    """DH50: matrix products and softmax in turn, and with two groups of warps that swap roles.

    The second timeline is the "pingpong" schedule of FlashAttention-3 (Figure 1 of the paper). Every block is
    drawn one step long, so that the two groups fit together exactly.
    """
    left, steps, tiles, tall = 152, 8, 4, 44
    step = (WIDTH - MARGIN - left) / steps
    page = Page(height=406)

    def timeline(y, top, name, meaning, multiplies, softmaxes, end):
        """Two lanes from `top` down. multiplies and softmaxes hold the step in which each tile is worked on."""
        page.text(MARGIN, y, name, BODY)
        page.text(MARGIN + text_width(name, BODY) + 14, y, meaning, SMALL, MUTED)
        for lane, unit, work, starts, color in ((0, "tensor cores", "multiply", multiplies, PRIMARY),
                                                (1, "ordinary units", "softmax", softmaxes, HOT)):
            lane_y = top + lane * (tall + 4)
            page.text(MARGIN, lane_y + tall / 2, unit)
            idle = [s for s in range(end) if s not in starts]
            for box in page.lane(left, lane_y, tall, [(s, s + 1, "", tint(BAD, 0.16)) for s in idle], step):
                page.text(*box.middle, "idle", SMALL, BAD, "center")
            page.lane(left, lane_y, tall, [(s, s + 1, f"{work}\ntile {n}", color) for n, s in enumerate(starts)], step)

    timeline(24, 46, "in turn", "each kind of unit waits for the other",
             range(0, 2 * tiles, 2), range(1, 2 * tiles, 2), 2 * tiles)
    top = 226
    timeline(182, top, "overlapped", "two groups of warps swap roles", range(tiles), range(1, tiles + 1), tiles + 1)
    for n in range(tiles):                       # which group does the work, above and below the lanes
        page.text(left + (n + 0.5) * step, top - 12, f"group {'AB'[n % 2]}", SMALL, MUTED, "center")
        page.text(left + (n + 1.5) * step, top + 2 * tall + 18, f"group {'AB'[n % 2]}", SMALL, MUTED, "center")
    page.text(left + (tiles + 1) * step + 20, top + tall + 2, "the same four tiles,\nfinished sooner")

    page.text(MARGIN, 382, "time", SMALL, MUTED)
    page.arrow([(left, 382), (WIDTH - MARGIN - text_width("not to scale") - 12, 382)])
    page.text(WIDTH - MARGIN, 382, "not to scale", SMALL, MUTED, "right")
    return page


def paged_cache_arrays():
    """DH51: the three arrays that lead from a request to its pages, for the example in the note."""
    indices, start, last = [5, 2, 9, 0, 7, 3, 12, 1], [0, 3, 4, 8], [3, 2, 4]
    colors = [HOT, PRIMARY, VIOLET]              # one per request; request 0 is the one to follow
    owner = {i: r for r in range(3) for i in range(start[r], start[r + 1])}      # list entry -> request

    page = Page(height=392)
    left, cell, tall = 176, 46, 34
    for r, color in enumerate(colors):           # each name stands above its part of the page list
        page.text(left + cell * (start[r] + start[r + 1]) / 2, 34, f"request {r}", SMALL, color, "center")

    # Where each request starts: every mark stands above the cut that it makes in the page list.
    page.text(MARGIN, 76, "kv_indptr")
    marks = [page.box(left + cell * at - 17, 60, 34, 32, str(at), INK) for at in start]
    pages = page.grid(left, 128, [[colors[owner[i]] for i in range(len(indices))]], cell, tall)
    for mark in marks:
        page.arrow([mark.bottom, (mark.cx, pages.y)], INK)
    page.text(MARGIN, pages.cy, "kv_page_indices")
    for i, number in enumerate(indices):
        page.text(*pages.cell(0, i).middle, str(number), BODY, BG, "center")

    # How many slots of each request's last page are in use.
    lengths = page.grid(WIDTH - MARGIN - 3 * cell, 128, [colors], cell, tall)
    page.text(lengths.x2, 110, "kv_last_page_len", align="right")
    for r, used in enumerate(last):
        page.text(*lengths.cell(0, r).middle, str(used), BODY, BG, "center")

    # The pool of pages, four slots each. A slot that is reserved but not in use is only tinted.
    slots = [None] * PAGES * SIZE
    for r, color in enumerate(colors):
        own = indices[start[r]:start[r + 1]]
        for p in own:
            slots[SIZE * p:SIZE * (p + 1)] = [tint(color, 0.25)] * SIZE
        for s in _slots(own, last[r]):
            slots[s] = color
    width = (WIDTH - 2 * MARGIN) / PAGES
    pool = page.grid(MARGIN, 276, [slots], width / SIZE, 40, group=SIZE)
    for p in range(PAGES):
        page.text(MARGIN + width * (p + 0.5), pool.y2 + 16, str(p), SMALL, MUTED, "center")
    page.text(pool.cx, pool.y2 + 46, "pool of pages, four slots to a page", SMALL, MUTED, "center")

    # Follow request 0 from its list entries to its pages, and from its last length to its last page.
    for i in range(start[0], start[1]):
        page.arrow([pages.cell(0, i).bottom, (MARGIN + width * (indices[i] + 0.5), pool.y)], HOT, 2)
    page.arrow([lengths.cell(0, 0).bottom, (MARGIN + width * (indices[start[1] - 1] + 0.8), pool.y)], HOT, 2)
    return page
