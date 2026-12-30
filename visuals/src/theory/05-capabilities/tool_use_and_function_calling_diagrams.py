"""Diagrams for theory/05-capabilities/tool-use-and-function-calling.md."""

from common.diagram import *


def mcp_participants():
    """DT64: the host holds one client per server, and the model only ever talks to the host's program."""
    page = Page(height=420)
    row_height, gap, first = 84, 20, 96
    rows = [first + i * (row_height + gap) for i in range(3)]
    middle = rows[1] + row_height / 2

    # The host and what is inside it.
    host = page.box(24, 60, 412, 340)
    model = page.box(44, middle - 32, 88, 64, "model")
    program = page.box(208, rows[0], 88, rows[2] + row_height - rows[0], "program")
    page.arrow([model.right, program.left], both=True)
    page.text(host.x + 20, host.y + 18, "host: the AI application", BODY)

    # One row per server: its client, the connection between them, and one thing the server offers.
    servers = [
        ("files", "local process", "resource", "a file's contents", "standard input\nand output"),
        ("database", "remote", "tool", "query a database", "HTTP"),
        ("code review", "remote", "prompt", "a review template", "HTTP"),
    ]
    for y, (name, place, kind, offer, transport) in zip(rows, servers):
        client = page.box(328, y + row_height / 2 - 20, 88, 40, "client", HOT, tint(HOT, 0.2))
        server = page.box(576, y, 200, row_height, None, PRIMARY, tint(PRIMARY, 0.08))
        page.arrow([(program.x2, client.cy), client.left], both=True)
        page.arrow([client.right, server.left], HOT, 2.5, both=True)
        page.text(506, client.cy - 11 - text_height(transport) / 2, transport, SMALL, INK, "center")
        page.text(server.x + 14, y + 20, name, BODY)
        page.text(server.x2 - 14, y + 20, place, SMALL, MUTED, "right")
        page.text(server.x + 14, y + 44, kind, SMALL, PRIMARY)
        page.text(server.x + 14, y + 64, offer, SMALL)

    page.text(server.x, host.y + 18, "servers", BODY)

    # Which convention covers which part of the path.
    page.bracket(model.x, program.x2, 44, "function calling", "above")
    page.bracket(client.x, server.x2, 44, "MCP", "above")
    return page
