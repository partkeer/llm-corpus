"""Diagrams for hardware-engineering/01-compute-fundamentals/interconnects.md."""

from common.diagram import *


def transfer_time_by_size():
    """DH13: how long a message takes on five links, from 1 kB to 100 MB."""
    links = {                     # GB/s one way and delay in µs, from the note's code; then colour and dashes
        "25 Gb Ethernet + TCP": (25 / 8, 50, MUTED, False), "InfiniBand, 1 port": (400 / 8, 2, PRIMARY, True),
        "PCIe 5.0 x16": (63, 1, VIOLET, False), "InfiniBand, 8 ports": (8 * 400 / 8, 2, PRIMARY, False),
        "NVLink 4": (450, 1, INK, False)}
    equal = {name: delay * speed * 1000 for name, (speed, delay, *_) in links.items()}      # bytes
    assert [f"{size / 1000:.1f}" for size in equal.values()] == ["156.2", "100.0", "63.0", "800.0", "450.0"]

    page = Page(height=500)
    smallest, largest = 1e3, 1e8
    plot = page.plot(84, 54, 510, 386, (smallest, largest), (3e-7, 1e-1), xlog=True, ylog=True,
                     xticks={1e3: "1 kB", 1e4: "10 kB", 1e5: "100 kB", 1e6: "1 MB", 1e7: "10 MB", 1e8: "100 MB"},
                     yticks={1e-6: "1 µs", 1e-5: "10 µs", 1e-4: "100 µs", 1e-3: "1 ms", 1e-2: "10 ms", 1e-1: "100 ms"},
                     xlabel="message size, log scale", ylabel="time to arrive, log scale")

    # The smallest and the largest size at which the two limits are equal, marked down to the axis.
    for name in ("PCIe 5.0 x16", "InfiniBand, 8 ports"):
        size = equal[name]
        x, y = plot.at(size, 2 * links[name][1] * 1e-6)
        page.line([(x, y), (x, plot.box.y2)], HOT, dashed=True)
        page.text(x + 9, plot.box.y2 - 14, f"{size / 1000:.0f} kB", SMALL, HOT)

    for i, (name, (speed, delay, color, dashed)) in enumerate(links.items()):
        def seconds(size):
            return delay * 1e-6 + size / (speed * 1e9)
        plot.curve(seconds, smallest, largest, color, 2.2, dashed)
        # Two pairs of lines end close together, so their names are moved apart.
        x, y = plot.at(largest, seconds(largest))
        page.text(x + 10, y + (0, -8, 6, -8, 8)[i], name, SMALL, color)
    for name, size in equal.items():
        plot.points([size], [2 * links[name][1] * 1e-6], HOT)

    page.text(*plot.at(1.3e3, 1.15e-4), "set by the delay", SMALL, INK)
    page.text(*plot.at(7e6, 4e-3), "set by the bandwidth", SMALL, INK, "right")
    return page


def server_link_map():
    """DH14: the links in and between two servers, as thick as their bandwidth, and the GPUDirect route."""
    per_pixel = 450 / 26                                   # GB/s one way for each pixel of thickness
    nvlink, pcie, port = (speed / per_pixel for speed in (450, 63, 400 / 8))

    page = Page(height=430)
    network = page.box(MARGIN, 344, WIDTH - 2 * MARGIN, 62)
    page.text(MARGIN + 16, network.cy, "InfiniBand", BODY, INK)
    card_y, tree_y, gpu_y = 232, 198, 120
    columns = [[x + 150, x + 276] for x in (24, 432)]      # the middles of the two GPUs drawn in each server

    for x, middles, name in zip((24, 432), columns, ("server 1", "server 2")):
        page.box(x, 24, 344, 276, radius=8)
        page.text(x + 16, 62, name, BODY, INK)
        # The PCIe tree: from the CPU along to a branch for each GPU and its network card.
        cpu = page.box(x + 16, tree_y - 22, 56, 44, "CPU")
        page.line([cpu.right, (middles[1], tree_y)], MUTED, pcie)
        for cx in middles:
            page.box(cx - nvlink / 2, 80, nvlink, gpu_y - 80, color=None, fill=PRIMARY, radius=0)
            page.line([(cx, gpu_y + 44), (cx, card_y)], MUTED, pcie)
            page.line([(cx, card_y + 48), (cx, network.y)], VIOLET, port)
        page.box(middles[0] - 44, 44, middles[1] - middles[0] + 88, 36, "NVLink switch")
        page.text(sum(middles) / 2, 100, "450 GB/s", SMALL, PRIMARY, "center")
        page.text(sum(middles) / 2, tree_y - 16, "PCIe", SMALL, MUTED, "center")
        page.text(sum(middles) / 2, tree_y + 16, "63 GB/s", SMALL, MUTED, "center")

    page.text(columns[0][0] - 10, 322, "50 GB/s a port", SMALL, VIOLET, "right")

    # The route from a GPU of the first server to a GPU of the second, through the two network cards.
    start, end = columns[0][1], columns[1][0]
    page.line([(start, gpu_y + 44), (start, card_y)], HOT, pcie)
    page.arrow([(start, card_y + 48), (start, network.cy + 12), (end, network.cy + 12), (end, card_y + 48)], HOT, port,
               head=12)
    page.arrow([(end, card_y), (end, gpu_y + 44)], HOT, pcie, head=12)
    page.text((start + end) / 2, network.cy - 12, "GPUDirect route", BODY, HOT, "center")

    for middles in columns:
        for cx in middles:
            page.box(cx - 40, gpu_y, 80, 44, "GPU", PRIMARY, tint(PRIMARY, 0.14))
            page.box(cx - 40, card_y, 80, 48, "network\ncard", fill=BG, size=SMALL)
            page.dot(cx, tree_y, HOT if cx in (start, end) else MUTED, 5)
    return page


def avoiding_lost_packets():
    """DH15: three ways to keep a switch's queue from overflowing, and what each one sends back."""
    page = Page(height=512)
    slots = 6

    def packets(start, end, y, count, color):
        """An arrow along a link with evenly spaced packets on it."""
        page.arrow([(start, y), (end, y)], MUTED)
        for i in range(count):
            x = start + (end - start - 10) * (i + 0.5) / count
            page.box(x - 8, y - 6, 16, 12, color=None, fill=color, radius=2)

    def row(y, name, where, waiting):
        """The parts that are the same in all three rows. waiting is how many slots of the queue are full."""
        page.text(MARGIN, y, name, BODY, INK)
        page.text(MARGIN + text_width(name, BODY) + 14, y, where, SMALL, MUTED)
        sender, switch, receiver = [page.box(x, y + 24, w, 88) for x, w in ((24, 116), (342, 156), (660, 116))]
        for box, label in ((sender, "sender"), (receiver, "receiver")):
            page.text(*box.middle, label, BODY, INK, "center")
        page.text(switch.cx, switch.y + 24, "switch", BODY, INK, "center")
        for i in range(slots):
            full = i >= slots - waiting
            page.box(switch.cx - 65 + 22 * i, switch.y + 48, 20, 20, color=PRIMARY if full else MUTED,
                     fill=PRIMARY if full else None, radius=2, width=1.2, dashed=not full)
        return sender, switch, receiver

    def send_back(source, sender, label):
        """The message that travels against the traffic."""
        below = source.y2 + 20
        page.arrow([source.bottom, (source.cx, below), (sender.cx, below), sender.bottom], HOT, 2.5)
        page.text((sender.x2 + 342) / 2, below - 13, label, SMALL, HOT, "center")

    # InfiniBand: the sender sends as many packets as there are free slots.
    sender, switch, receiver = row(24, "credits", "InfiniBand", waiting=4)
    page.text((sender.x2 + switch.x) / 2, switch.cy - 20, "2 packets, no more", SMALL, INK, "center")
    packets(sender.x2, switch.x, switch.cy, 2, PRIMARY)
    packets(switch.x2, receiver.x, switch.cy, 2, PRIMARY)
    send_back(switch, sender, "room for 2")

    # ECN: a marked packet reaches the receiver, whose notice slows one flow.
    sender, switch, receiver = row(191, "ECN", "Ethernet, acts first", waiting=3)
    heavy, other = switch.y + 27, switch.y + 72
    page.text((sender.x2 + switch.x) / 2, heavy - 18, "heavy flow slows", SMALL, PRIMARY, "center")
    packets(sender.x2, switch.x, heavy, 2, PRIMARY)
    page.text((sender.x2 + switch.x) / 2, other - 18, "other flow carries on", SMALL, MUTED, "center")
    packets(sender.x2, switch.x, other, 6, MUTED)
    page.text((switch.x2 + receiver.x) / 2, switch.cy - 20, "marked packet", SMALL, HOT, "center")
    packets(switch.x2, receiver.x, switch.cy, 1, HOT)
    send_back(receiver, sender, "notice")

    # PFC: the switch pauses everything on the link.
    sender, switch, receiver = row(358, "PFC", "Ethernet, last resort", waiting=5)
    heavy, other = switch.y + 27, switch.y + 72
    for y, label, color in ((heavy, "heavy flow stops", PRIMARY), (other, "other flow stops too", MUTED)):
        middle = (sender.x2 + switch.x) / 2
        page.text(middle, y - 18, label, SMALL, color, "center")
        page.line([(sender.x2, y), (switch.x, y)], color, dashed=True)
        page.cross(middle, y)
    packets(switch.x2, receiver.x, switch.cy, 2, PRIMARY)
    send_back(switch, sender, "pause")
    return page


def optics_beside_the_chip():
    """DH16: the electrical path to the light converter, at the edge of the switch and beside the chip."""
    page = Page(height=386)
    edge = 640  # where the circuit board ends

    def switch(y, name, loss, power):
        """What both switches share: the figures, the circuit board, the package and the chip."""
        page.text(MARGIN, y, name, BODY, INK)
        page.text(500, y, loss, SMALL, HOT, "right")
        page.text(page.width - MARGIN, y, power, SMALL, INK, "right")
        board = page.box(MARGIN, y + 94, edge - MARGIN, 24, color=MUTED, radius=2)
        page.text(MARGIN, board.y2 + 18, "circuit board", SMALL, MUTED)
        page.text(edge, board.y2 + 18, "edge of switch", SMALL, MUTED, "right")
        package = page.box(44, y + 70, 326, 24, color=MUTED, radius=2)
        page.text(54, package.cy, "package", SMALL, MUTED)
        chip = page.box(118, y + 26, 130, 44, "switch chip", PRIMARY, tint(PRIMARY, 0.14))
        return board, package, chip

    def fibre(converter):
        """The light leaves the converter and the switch."""
        page.arrow([converter.right, (page.width - MARGIN, converter.cy)], VIOLET, 2.5, both=True)
        page.text(page.width - MARGIN, converter.cy - 16, "fibre", SMALL, VIOLET, "right")

    board, package, chip = switch(36, "pluggable", "up to 22 dB lost", "often 30 W")
    module = page.box(524, chip.y, 124, 68, "converter", VIOLET, tint(VIOLET, 0.14))
    page.line([chip.bottom, (chip.cx, board.cy), (module.cx, board.cy), module.bottom], HOT, 4)
    page.text(447, package.cy, "electrical path", SMALL, HOT, "center")
    fibre(module)

    board, package, chip = switch(222, "co-packaged", "about 4 dB lost", "as low as 9 W")
    engine = page.box(258, chip.y, 104, 44, "converter", VIOLET, tint(VIOLET, 0.14))
    page.line([chip.bottom, (chip.cx, package.cy), (engine.cx, package.cy), engine.bottom], HOT, 4)
    page.text(447, package.cy, "electrical path", SMALL, HOT, "center")
    fibre(engine)
    return page
