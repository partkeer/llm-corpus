"""Diagrams for hardware-engineering/06-hardware-landscape/cluster-networking.md."""

from common.diagram import *


def _fat_tree(k):
    """The note's count of a three-layer network built from switches with k ports."""
    half = k // 2
    return {"servers": k * half * half, "switches": 2 * k * half + half * half, "paths": half * half}


def _small_rack(page, x, cy, w=62, h=46):
    """A closed rack: eight accelerators around a switch, too small to label. Returns its box."""
    rack = page.box(x, cy - h / 2, w, h, radius=4)
    for row in range(4):
        for side in (rack.x + 7, rack.x2 - 7 - 14):
            page.box(side, rack.y + 7 + 8.5 * row, 14, 6.5, None, None, tint(PRIMARY, 0.6), radius=1)
    page.box(rack.cx - 5, rack.y + 7, 10, h - 14, None, None, tint(MUTED, 0.7), radius=1)
    return rack


def three_network_scales():
    """DH93: a rack, the data centre around it and a second data centre, with the network that joins each."""
    page = Page(height=446)
    top, floor = 56, 336
    here = page.box(24, top, 540, floor - top, radius=8)
    there = page.box(676, top, 100, floor - top, radius=8)
    page.text(here.x, 34, "a data centre", BODY)
    page.text(there.x2, 34, "another", BODY, align="right")

    # The open rack: eight accelerators, each one link away from the switch in the middle.
    rack = page.box(44, top + 34, 228, floor - top - 54, color=MUTED, fill=tint(INK, 0.04))
    page.text(rack.cx, top + 18, "a rack", BODY, align="center")
    switch = page.box(rack.cx - 30, rack.y + 14, 60, rack.h - 28, "switch", fill=tint(INK, 0.12), size=SMALL)
    for i in range(4):
        y = switch.y + 26 + i * (switch.h - 52) / 3
        for x, edge in ((rack.x + 12, switch.x), (rack.x2 - 12 - 44, switch.x2)):
            chip = page.box(x, y - 13, 44, 26, color=PRIMARY, fill=tint(PRIMARY, 0.14), radius=3)
            page.line([chip.right if edge == switch.x else chip.left, (edge, y)], HOT, 6)

    # The data centre's own network: a bank of switches between this rack and all the others.
    bank = page.box(332, top + 34, 60, rack.h, fill=tint(INK, 0.12))
    for i in range(1, 4):
        y = bank.y + i * bank.h / 4
        page.line([(bank.x, y), (bank.x2, y)], tint(MUTED, 0.6), 1)
    page.text(bank.cx, top + 18, "switches", SMALL, MUTED, "center")
    page.line([rack.right, bank.left], HOT, 3)
    for i in range(4):
        y = bank.y + 23 + i * (bank.h - 46) / 3
        other = _small_rack(page, 482, y)
        page.line([(bank.x2, y), other.left], HOT, 3)

    # The second data centre, closed.
    far = page.box(there.x + 12, bank.y, 14, bank.h, fill=tint(INK, 0.12), radius=2)
    for i in range(4):
        y = bank.y + 23 + i * (bank.h - 46) / 3
        _small_rack(page, there.x + 32, y, 56)
    page.line([(bank.x2, bank.cy), (far.x, bank.cy)], HOT, 1.5)
    # The distance between the two is cut short.
    page.box(615, bank.cy - 5, 10, 10, color=None, fill=BG, radius=0)
    for x in (615, 625):
        page.line([(x - 4, bank.cy + 9), (x + 4, bank.cy - 9)], HOT)

    # What each network is called and what it joins.
    for x, name, words in ((44, "scale-up", "tens to hundreds of\naccelerators, one\nswitch apart"),
                           (332, "scale-out", "up to hundreds of\nthousands, several\nswitches apart"),
                           (584, "scale-across", "data centres\nhundreds of\nkilometres apart")):
        page.text(x, 366, name, BODY, HOT)
        page.text(x, 406, words, SMALL, MUTED)
    return page


def fat_tree():
    """DH94: a three-layer network of 4-port switches, and the shortest paths between two of its servers."""
    k, half = 4, 2
    small, large = _fat_tree(4), _fat_tree(48)
    assert small == {"servers": 16, "switches": 20, "paths": 4}
    assert large == {"servers": 27_648, "switches": 2_880, "paths": 576}

    page = Page(height=500)
    core_y, spine_y, leaf_y, server_y = 36, 158, 246, 324
    pod_w, gap = 150, 20
    left = WIDTH - MARGIN - k * pod_w - (k - 1) * gap

    # Where everything stands. Each pod has two spines, two leaves and four servers.
    pods = [Box(left + p * (pod_w + gap), spine_y - 28, pod_w, 238) for p in range(k)]
    core = [Box(left + (i + 0.5) * (WIDTH - MARGIN - left) / 4 - 27, core_y - 13, 54, 26) for i in range(4)]
    spine, leaf = [[[Box(pod.x + 12 + 72 * i, y - 13, 54, 26) for i in range(half)] for pod in pods]
                   for y in (spine_y, leaf_y)]
    server = [[Box(pod.x + 16.5 + 27 * i + 18 * (i // half), server_y - 9, 18, 18) for i in range(k)]
              for pod in pods]

    # Every cable, each in a port of its own. The ones on a shortest path between the two marked servers are
    # yellow and drawn last.
    def port(box, side, i, count):
        return box.x + box.w * (i + 0.5) / count, box.y if side == "up" else box.y2

    ends = {0: 1, 3: 2}                               # pod: the marked server in it
    cables = []
    for p in range(k):
        for s in range(half):
            on = p in ends
            cables += [(port(core[half * s + c], "down", p, k), port(spine[p][s], "up", c, half), on)
                       for c in range(half)]
            cables += [(port(spine[p][s], "down", i, half), port(leaf[p][i], "up", s, half),
                        on and i == ends[p] // half) for i in range(half)]
        cables += [(port(leaf[p][i // half], "down", i % half, half), server[p][i].top, ends.get(p) == i)
                   for i in range(k)]
    for start, end, on in sorted(cables, key=lambda cable: cable[2]):
        page.line([start, end], HOT if on else tint(MUTED, 0.55), 2.5 if on else 1.2)

    for pod in pods:
        page.box(*pod, color=tint(MUTED, 0.6), dashed=True)
    for box in [*core, *(b for layer in (spine, leaf) for pod in layer for b in pod)]:
        page.box(*box, color=PRIMARY, fill=tint(PRIMARY, 0.14), radius=4)
    for p in range(k):
        for i, box in enumerate(server[p]):
            marked = ends.get(p) == i
            page.box(*box, color=HOT if marked else MUTED, fill=HOT if marked else tint(MUTED, 0.3), radius=2)
        page.text(pods[p].cx, pods[p].y2 - 16, f"pod {p + 1}", SMALL, MUTED, "center")
    for y, name in ((core_y, "core"), (spine_y, "spine"), (leaf_y, "leaf"), (server_y, "servers")):
        page.text(MARGIN, y, name, SMALL, INK)

    # The same count for this picture and for the switches the paper worked with.
    columns = [440, 580, WIDTH - MARGIN]
    for x, name in zip(columns, ("servers", "switches", "shortest paths")):
        page.text(x, 400, name, SMALL, HOT if "paths" in name else MUTED, "right")
    for y, name, count in ((432, "4 ports a switch, as drawn", small), (464, "48 ports a switch", large)):
        page.text(MARGIN, y, name, SMALL, MUTED)
        for x, what in zip(columns, count):
            page.text(x, y, f"{count[what]:,}", BODY, HOT if what == "paths" else INK, "right")
    return page


def rail_wiring():
    """DH95: two servers wired to the same switches in two ways, with the route from GPU 3 to GPU 3 in each."""
    cards, spines, traced = 8, 4, 2                    # cards count from 0, so the third one is number 2
    card_w, card_gap = 26, 6
    server_w = cards * card_w + (cards - 1) * card_gap
    pitch = (WIDTH - 2 * MARGIN) / cards
    faint = tint(MUTED, 0.6)
    page = Page(height=604)

    def panel(top, name, answer, leaf_of, numbered):
        """One way of wiring. leaf_of(server, card) is the leaf that a card is joined to."""
        page.text(MARGIN, top, name, BODY)
        page.text(WIDTH - MARGIN, top, answer, BODY, HOT, "right")
        spine = [Box(MARGIN + (2 * i + 1) * pitch - 50, top + 28, 100, 28) for i in range(spines)]
        leaf = [Box(MARGIN + i * pitch + 12, top + 108, pitch - 24, 28) for i in range(cards)]
        card = [[Box(middle - server_w / 2 + i * (card_w + card_gap), top + 208, card_w, 26) for i in range(cards)]
                for middle in (MARGIN + 1.5 * pitch, WIDTH - MARGIN - 1.5 * pitch)]
        served = {i: [(s, c) for s in range(2) for c in range(cards) if leaf_of(s, c) == i] for i in range(cards)}
        ends = [leaf_of(s, traced) for s in range(2)]
        via = 1 if ends[0] != ends[1] else None        # the route climbs to a spine only between two leaves

        # The cables, each with a port of its own at both ends. The traced ones are drawn last.
        cables = []
        for i, low in enumerate(leaf):
            for s, up in enumerate(spine):
                cables.append(((up.x + (i + 0.5) * up.w / cards, up.y2),
                               (low.x + (s + 0.5) * low.w / spines, low.y), s == via and i in ends))
            for n, (s, c) in enumerate(served[i]):
                cables.append(((low.x + (n + 0.5) * low.w / len(served[i]), low.y2), card[s][c].top, c == traced))
        for start, end, on in sorted(cables, key=lambda cable: cable[2]):
            page.line([start, end], HOT if on else faint, 3 if on else 1.2)

        for i, box in enumerate(spine):
            page.box(*box, "spine", HOT if i == via else MUTED, tint(HOT, 0.2) if i == via else BG, SMALL, INK, 4)
        for i, box in enumerate(leaf):
            color = HOT if i in ends else PRIMARY if served[i] else MUTED
            page.box(*box, f"leaf {i + 1}" if numbered else "leaf", color, tint(color, 0.18) if served[i] else BG,
                     SMALL, INK if served[i] else MUTED, 4, dashed=not served[i])
        for s in range(2):
            whole = span(card[s][0], card[s][-1])
            page.box(whole.x - 8, whole.y - 8, whole.w + 16, 64)
            page.text(whole.cx, whole.y2 + 16, f"server {s + 1}", SMALL, MUTED, "center")
            for c, box in enumerate(card[s]):
                color = HOT if c == traced else MUTED
                page.box(*box, str(c + 1), color, HOT if c == traced else tint(MUTED, 0.2), SMALL, radius=3)
        page.text(WIDTH / 2, card[0][0].cy, "8 cards,\none per GPU", SMALL, MUTED, "center")

    panel(30, "one leaf per server", "GPU 3 to GPU 3: 3 switches", lambda server, card: (1, 6)[server], False)
    panel(330, "one leaf per rail", "GPU 3 to GPU 3: 1 switch", lambda server, card: card, True)
    return page


def rack_scale_unit():
    """DH96: the front of a GB200 NVL72 rack, with one compute tray opened and its GPUs joined to every switch tray."""
    unit, gap, left, wide = 13, 7, 140, 180
    groups = [("2 network\nswitches", 2, "other"), ("4 power\nshelves", 4, "other"),
              ("10 compute\ntrays,\n40 GPUs", 10, "compute"), ("9 NVLink\nswitch\ntrays", 9, "switch"),
              ("8 compute\ntrays,\n32 GPUs", 8, "compute"), ("4 power\nshelves", 4, "other")]
    gpus = 4 * sum(count for _, count, kind in groups if kind == "compute")
    assert gpus == 72 and sum(count for _, count, kind in groups if kind == "compute") == 18
    page = Page(height=572)

    # The rack: one row for each unit of height, with the GPUs and switch chips shown as cells.
    trays = {"other": [], "compute": [], "switch": []}
    y = 32
    page.box(left - 8, 24, wide + 16, 16 + unit * 37 + gap * 5, radius=6)
    for name, count, kind in groups:
        color = {"other": MUTED, "compute": PRIMARY, "switch": VIOLET}[kind]
        page.text(MARGIN, y + count * unit / 2, name, SMALL, MUTED if kind == "other" else INK)
        for _ in range(count):
            tray = page.box(left, y + 1, wide, unit - 2, color=tint(color, 0.6), fill=tint(color, 0.12), radius=2,
                            width=1)
            cells = {"other": 0, "compute": 4, "switch": 2}[kind]
            for i in range(cells):
                w = 26
                middle = left + (i + 0.5) * wide / cells
                page.box(middle - w / 2, y + 3.5, w, unit - 7, color=color, fill=color, radius=1, width=0)
            trays[kind].append(tray)
            y += unit
        y += gap

    # One compute tray, opened. Its GPUs stand level with the switch trays they are joined to.
    level = (trays["switch"][0].y + trays["switch"][-1].y2) / 2
    opened = trays["compute"][4]
    tray = page.box(440, opened.cy - 24, 258, 2 * (level - opened.cy) + 40, color=PRIMARY, fill=tint(PRIMARY, 0.05))
    page.box(*opened, color=INK, radius=2, width=2)
    page.line([opened.right, (tray.x, opened.cy)], INK, 1.5, dashed=True)
    page.text(tray.cx, opened.cy, "one compute tray", BODY, INK, "center")
    rows = [level + (i - 1.5) * 50 for i in range(4)]
    gpu = [Box(456, y - 18, 56, 36) for y in rows]
    cpu = [Box(548, (rows[i] + rows[i + 1]) / 2 - 24, 50, 48) for i in (0, 2)]
    card = [Box(634, y - 13, 44, 26) for y in rows]
    for i in range(4):
        for switch in trays["switch"]:
            page.line([switch.right, gpu[i].left], HOT, 1)
        port = cpu[i // 2].cy + (-12, 12)[i % 2]
        for start, end in ((gpu[i].x2, cpu[i // 2].x), (cpu[i // 2].x2, card[i].x)):
            level_start, level_end = (rows[i], port) if end == cpu[i // 2].x else (port, rows[i])
            middle = (start + end) / 2
            page.line([(start, level_start), (middle, level_start), (middle, level_end), (end, level_end)], MUTED)
        page.arrow([card[i].right, (WIDTH - MARGIN, rows[i])], INK)
    for box in gpu:
        page.box(*box, "GPU", PRIMARY, tint(PRIMARY, 0.35), SMALL, INK)
    for box in cpu:
        page.box(*box, "CPU", MUTED, tint(MUTED, 0.2), SMALL)
    for box in card:
        page.box(*box, color=MUTED, fill=tint(MUTED, 0.35), radius=3)
    page.text(card[0].cx, rows[3] + 40, "network\ncards", SMALL, MUTED, "center")
    page.text(WIDTH - MARGIN, rows[0] - 40, "to other\nracks", SMALL, INK, "right")
    page.text(384, rows[3] + 46, "every GPU\nto every\nswitch tray", SMALL, HOT, "center")
    return page
