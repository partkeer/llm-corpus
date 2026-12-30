"""Diagrams for hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md."""

from common.diagram import *

FIRST, SECOND, UNCUT = PRIMARY, VIOLET, tint(MUTED, 0.35)      # what GPU 1 holds, what GPU 2 holds, and the rest


def four_ways_to_split():
    """DH62: one small model and one batch, cut between two GPUs in four different ways."""
    page = Page(height=540)
    names, left, width, gap = 24, 148, 139, 24        # x of the row names and of the first panel, panel width, gap
    batch_y, model_y = 82, 192
    row, layer, bar, expert = 20, 58, 18, 24          # heights: an example, a layer and its gap, attention, an expert
    side = (width - 16 - 3 * 5) / 4                   # width of an expert

    def piece(x, y, w, h, gpu):
        """One part of the batch or the model, with the number of the GPU that holds it."""
        color = {1: FIRST, 2: SECOND, None: UNCUT}[gpu]
        page.box(x, y, w, h, str(gpu) if gpu and w > 20 else None, None, color, SMALL, radius=0)

    def halves(x, y, w, h):
        """A matrix that is cut down the middle."""
        piece(x, y, w / 2, h, 1)
        piece(x + w / 2, y, w / 2, h, 2)
        page.line([(x + w / 2, y - 1), (x + w / 2, y + h + 1)], HOT, 3)

    page.text(names, 28, "parallelism", SMALL, MUTED)
    page.text(names, 52, "where it cuts", SMALL, MUTED)
    page.text(names, batch_y + 2 * row, "batch of\n4 examples", SMALL, MUTED)
    page.text(names, model_y + 8 + bar / 2, "attention", SMALL, MUTED)
    page.text(names, model_y + 30 + expert / 2, "4 experts", SMALL, MUTED)
    for i in (1, 2, 3):
        page.text(names, model_y + i * (layer + 6) + layer / 2, f"layer {i + 1}", SMALL, MUTED)
    page.text(names, 476, "GPUs talk", SMALL, MUTED)

    panels = [("data", "by examples", "once per step"), ("tensor", "in each matrix", "twice per layer"),
              ("pipeline", "between layers", "once per boundary"), ("expert", "by experts", "twice per layer")]
    for i, (name, cut, talk) in enumerate(panels):
        x = left + i * (width + gap)
        page.text(x, 28, name, BODY)
        page.text(x, 52, cut, SMALL, MUTED)
        page.text(x, 476, talk, SMALL)
        for r in range(4):
            piece(x, batch_y + r * row, width, row - 2, (1, 1, 2, 2)[r] if name == "data" else None)
        page.arrow([(x + width / 2, batch_y + 4 * row + 4), (x + width / 2, model_y - 4)])
        for n in range(4):
            y = model_y + n * (layer + 6)
            stage = (1, 1, 2, 2)[n] if name == "pipeline" else None
            page.box(x, y, width, layer, color=tint(MUTED, 0.6), radius=4, width=1)
            (halves if name == "tensor" else lambda *b: piece(*b, stage))(x + 8, y + 8, width - 16, bar)
            for e in range(4):
                spot = (x + 8 + e * (side + 5), y + 32 - 2, side, expert - 2)
                if name == "tensor":
                    halves(*spot)
                else:
                    piece(*spot, (1, 1, 2, 2)[e] if name == "expert" else stage)

        # The cut, in yellow. For tensor parallelism it is drawn with the matrices, because each one is cut.
        middle = x + width / 2
        cuts = {"data": [[(x - 8, batch_y + 2 * row - 1), (x + width + 8, batch_y + 2 * row - 1)]],
                "pipeline": [[(x - 8, model_y + 2 * (layer + 6) - 3), (x + width + 8, model_y + 2 * (layer + 6) - 3)]],
                "expert": [[(middle, model_y + n * (layer + 6) + 29), (middle, model_y + n * (layer + 6) + 53)]
                           for n in range(4)]}
        for cut_line in cuts.get(name, []):
            page.line(cut_line, HOT, 3)

    # What the colours mean.
    x = left
    for gpu, meaning in ((1, "on GPU 1"), (2, "on GPU 2"), (None, "not cut by this method")):
        piece(x, 502, 24, 18, gpu)
        page.text(x + 34, 511, meaning, SMALL, MUTED)
        x += 34 + text_width(meaning) + 32
    return page


def _pipeline(p, m, alternate):
    """When each GPU of a pipeline of p stages runs each of m micro-batches, with one pass per time slot.

    Returns two dictionaries, forward and backward, from (stage, micro-batch) to the slot.
    """
    forward, backward, busy = {}, {}, set()
    for slot in range(4 * (p + m)):
        done = {**{("f", *k): t for k, t in forward.items()}, **{("b", *k): t for k, t in backward.items()}}
        for s in range(p):
            f, b = (sum(1 for stage, _ in passes if stage == s) for passes in (forward, backward))
            can_forward = f < m and (s == 0 or done.get(("f", s - 1, f), slot) < slot)
            can_backward = b < f and (s == p - 1 or done.get(("b", s + 1, b), slot) < slot)
            if alternate:                              # go back as soon as possible, and never hold more than p - s
                can_forward = can_forward and f - b < p - s
            else:                                      # every forward pass comes first
                can_backward = can_backward and f == m
            if can_backward or can_forward:
                (backward if can_backward else forward)[s, b if can_backward else f] = slot
                busy.add((s, slot))
    assert len(forward) == len(backward) == p * m and len(busy) == 2 * p * m
    return forward, backward


def pipeline_schedules():
    """DH63: the same work in two orders, and how many micro-batches the first GPU has to remember."""
    page = Page(height=538)
    p, m, slots = 4, 8, 22
    dark = tint(VIOLET, 0.5)                           # backward passes, dark enough to tell apart without colour
    left, row, unit = 98, 25, 8                        # x of slot 0, height of a lane, height of one micro-batch held
    wide = (WIDTH - MARGIN - left) / slots
    for y, name, alternate in ((24, "all forward, then all backward", False), (260, "alternating (1F1B)", True)):
        forward, backward = _pipeline(p, m, alternate)
        idle = slots - 2 * m
        assert max(backward.values()) == slots - 1 and idle / (2 * m) == (p - 1) / m      # the note's bubble
        page.text(MARGIN, y, name, BODY)
        page.text(WIDTH - MARGIN, y, f"every GPU waits in {idle} of {slots} slots", SMALL, MUTED, "right")

        # The work of each GPU, one cell per time slot, with the number of the micro-batch.
        cells = [[None] * slots for _ in range(p)]
        for passes, color in ((forward, PRIMARY), (backward, dark)):
            for (s, _), t in passes.items():
                cells[s][t] = color
        grid = page.grid(left, y + 20, cells, wide, row)
        for s in range(p):
            page.text(MARGIN, y + 20 + row * (s + 0.5), f"GPU {s + 1}", SMALL, MUTED)
        for passes, color in ((forward, BG), (backward, INK)):
            for (s, j), t in passes.items():
                page.text(*grid.cell(s, t).middle, str(j + 1), SMALL, color, "center")

        # Micro-batches whose activations GPU 1 keeps: from their forward pass to the end of their backward pass.
        held = [sum(forward[0, j] <= t <= backward[0, j] for j in range(m)) for t in range(slots)]
        assert max(held) == (p if alternate else m)
        base = grid.y2 + 14 + m * unit
        stairs = [(left + (t + side) * wide, base - n * unit) for t, n in enumerate(held) for side in (0, 1)]
        page.shape([(left, base), *stairs, (left + slots * wide, base)], None, HOT)
        page.text(MARGIN, base - 26, "held by\nGPU 1", SMALL, HOT)
        page.text(left + 11 * wide, base - 16, f"{'at most' if alternate else 'all'} {max(held)} micro-batches",
                  BODY, BG, "center")

    # What the cells mean, and which way time runs.
    x = left
    for color, number, meaning in ((PRIMARY, "1", "forward"), (dark, "1", "backward"),
                                   (tint(INK, 0.06), "", "waiting")):
        page.box(x, 498, 24, 20, number, tint(MUTED, 0.6), color, SMALL, radius=0, width=1)
        page.text(x + 34, 508, meaning, SMALL, MUTED)
        x += 34 + text_width(meaning) + 32
    page.text(WIDTH - MARGIN - 80, 508, "time", SMALL, MUTED, "right")
    page.arrow([(WIDTH - MARGIN - 70, 508), (WIDTH - MARGIN, 508)])
    return page


def expert_exchange():
    """DH64: nine tokens on three GPUs travel to the experts they need, and the results travel back."""
    page = Page(height=488)
    count, left, gap = 3, 168, 28                      # GPUs, which is also the tokens on each; x of the first; the gap
    wide = (WIDTH - MARGIN - left - gap * (count - 1)) / count
    size, pitch = 34, 48                               # a token, and the distance from one to the next
    top, middle, bottom = 58, 218, 416                 # y of the tokens at home, at their experts and back at home
    homes, followed = (PRIMARY, VIOLET, MUTED), (0, 2)

    def slot(gpu, place, y):
        """The box of one token on a GPU."""
        return Box(left + gpu * (wide + gap) + wide / 2 + (place - 1) * pitch - size / 2, y, size, size)

    for gpu in range(count):
        x = left + gpu * (wide + gap)
        page.box(x, 14, wide, 454, fill=tint(INK, 0.04), color=tint(MUTED, 0.6), width=1)
        page.text(x + wide / 2, 34, f"GPU {gpu + 1}", BODY, INK, "center")
        page.box(x + 10, middle - 12, wide - 20, 98, color=MUTED, fill=tint(INK, 0.08))
        page.text(x + wide / 2, middle + 62, f"experts {2 * gpu + 1} and {2 * gpu + 2}", SMALL, INK, "center")

    # The token in place t on GPU g needs an expert on GPU t. The one that is followed is drawn last, on top.
    trips = sorted(((g, t) for g in range(count) for t in range(count)), key=lambda trip: trip == followed)
    for g, t in trips:
        color, width = (HOT, 3) if (g, t) == followed else (tint(homes[g], 0.7), 1.5)
        start, there, back = slot(g, t, top), slot(t, g, middle), slot(g, t, bottom)
        page.arrow([(start.cx, start.y2 + 3), (there.cx, middle - 15)], color, width)
        page.arrow([(there.cx, middle + 89), (back.cx, bottom - 4)], color, width)
        for box, processed in ((start, False), (there, False), (back, True)):
            page.box(*box, str(g * count + t + 1), HOT if (g, t) == followed else homes[g],
                     homes[g] if processed else tint(homes[g], 0.3), SMALL, width=width, radius=4)

    for y, name, what in ((top + 17, "route", "pick an expert"), (155, "dispatch", "all-to-all"),
                          (middle + 37, "compute", "run the experts"), (360, "combine", "all-to-all")):
        page.text(MARGIN, y - 10, name, BODY)
        page.text(MARGIN, y + 12, what, SMALL, HOT if what == "all-to-all" else MUTED)
    page.text(MARGIN, bottom + 17, "back at home", SMALL, MUTED)
    return page


def gpu_grid():
    """DH65: Llama 3 405B's 16,384 GPUs as a block of 8 × 16 × 128, with one row of 8 enlarged."""
    tensor, stages, copies = 8, 16, 128
    assert tensor * stages * copies == 16384
    page = Page(height=402)
    unit, left, front = 4.6, 126, 90                  # pixels per GPU, and the top left corner of the front face
    slant = unit / math.sqrt(2)                        # one GPU backwards is one unit up and to the right
    w, h, d = copies * unit, stages * unit, tensor * slant

    def back(x, y, steps):
        """The point that lies some GPUs behind a point on the front face."""
        return x + steps * slant, y - steps * slant

    # The three faces of the block that can be seen, with a line between every two GPUs.
    right, foot = left + w, front + h
    faces = [([(left, front), (right, front), (right, foot), (left, foot)], 0.42),
             ([(left, front), (right, front), back(right, front, tensor), back(left, front, tensor)], 0.6),
             ([(right, front), (right, foot), back(right, foot, tensor), back(right, front, tensor)], 0.28)]
    for corners, amount in faces:
        page.shape(corners, None, tint(PRIMARY, amount))
    lines = [((left + i * unit, foot), (left + i * unit, front), back(left + i * unit, front, tensor))
             for i in range(copies + 1)]
    lines += [((left, front + i * unit), (right, front + i * unit), back(right, front + i * unit, tensor))
              for i in range(stages + 1)]
    lines += [(back(left, front, i), back(right, front, i), back(right, foot, i)) for i in range(tensor + 1)]
    for points in lines:
        page.line(points, BG, 0.6)

    # One row of eight, from the front to the back of the top face, at its right end.
    page.shape([(right - unit, front), (right, front), back(right, front, tensor), back(right - unit, front, tensor)],
               None, HOT)

    page.text(MARGIN, 28, "tensor 8 × pipeline 16 × data 128 = 16,384 GPUs", BODY)
    page.bracket(left, right, foot + 12, "data: 128 copies of the model, across the network")
    page.bracket(front, foot, left - 12, "pipeline:\n16 stages,\nacross the\nnetwork", "left")

    # The same row enlarged: the eight GPUs of one server.
    server = page.box(left, 244, WIDTH - MARGIN - left, 136, color=HOT, fill=tint(HOT, 0.06))
    row_end = back(right, front, tensor)
    page.arrow([(row_end[0] + 4, row_end[1] + 3), (server.x2 - 14, row_end[1] + 3), (server.x2 - 14, server.y)], HOT)
    size, links = 48, 332                              # width of a GPU, and y of the links that join them all
    step = (server.w - 40 - size) / (tensor - 1)
    for i in range(tensor):
        gpu = page.box(server.x + 20 + i * step, 262, size, 44, "GPU", PRIMARY, tint(PRIMARY, 0.14), SMALL)
        page.line([gpu.bottom, (gpu.cx, links)], HOT, 4)
    page.line([(server.x + 20, links), (server.x2 - 20, links)], HOT, 8)
    page.text(server.cx, 358, "tensor: 8 slices of every matrix, on the fastest links", SMALL, HOT, "center")
    page.text(left - 12, server.cy, "one row:\none server", SMALL, HOT, "right")
    return page
