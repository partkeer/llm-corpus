"""Diagrams for hardware-engineering/05-serving-systems/serving-engines-compared.md."""

import numpy as np

from common.diagram import *


def request_path():
    """DH72: the seven steps of a request, with the parts that schedule and manage memory set apart."""
    page = Page(height=346)
    columns, top, tall = page.columns(6, gap=28), 92, 48

    def step(number, column, y, name, color=MUTED):
        """One of the seven steps, with its number above its left corner."""
        box = page.box(columns[column].x, y, columns[column].w, tall, name, color,
                       None if color == MUTED else tint(color, 0.14))
        page.text(box.x + 2, y - 13, str(number), SMALL, MUTED)
        return box

    # The path of one request, left to right.
    receive = step(1, 0, top, "receive")
    prepare = step(2, 1, top, "prepare")
    schedule = step(3, 2, top, "schedule", HOT)
    prefill = step(4, 3, top, "prefill", VIOLET)
    decode = step(5, 4, top, "decode", PRIMARY)
    stream = step(6, 5, top, "stream")
    path = [receive, prepare, schedule, prefill, decode, stream]
    for before, after in zip(path, path[1:]):
        page.arrow([before.right, after.left])

    # The loop: after every step the scheduler decides again who is in the batch.
    page.arrow([decode.top, (decode.cx, 50), (schedule.cx, 50), schedule.top], PRIMARY, 2.5)
    page.text(prefill.cx, 34, "once per token, for every running request", SMALL, PRIMARY, "center")

    # The memory that the steps share.
    memory = page.box(MARGIN, 218, decode.x2 - MARGIN, 108, None, HOT, tint(HOT, 0.14))
    page.text(memory.x + 16, memory.y + 22, "KV cache memory", BODY)
    used, blocks = 16, 24
    bar = page.grid(memory.x + 16, memory.y + 40, [[HOT] * used + [tint(INK, 0.14)] * (blocks - used)],
                    (memory.w - 32) / blocks, 26)
    page.text(bar.x, memory.y + 86, "blocks in use", SMALL, INK)
    page.text(bar.cell(0, used).x, memory.y + 86, "free blocks", SMALL, INK)
    for box, word in ((schedule, "any free?"), (prefill, "fill"), (decode, "add to")):
        page.arrow([box.bottom, (box.cx, memory.y)], HOT)
        page.text(box.cx + 10, 179, word, SMALL, HOT)

    # What happens when a request ends.
    clean = step(7, 5, memory.cy - tall / 2, "clean up", HOT)
    page.arrow([stream.bottom, clean.top])
    page.text(stream.cx + 10, 179, "done", SMALL, MUTED)
    page.arrow([clean.left, (memory.x2, clean.cy)], HOT)
    return page


def software_layers():
    """DH73: an orchestration layer over many data-centre engines, beside one local engine on one machine."""
    page = Page(height=412)
    fleet = Box(MARGIN, 0, 508, 412)                           # the left part, three engines wide
    alone = Box(586, 0, WIDTH - MARGIN - 586, 412)             # the right part, as wide as it needs to be
    gap, users_y, layer_y, engine_y, chips_y, tall = 20, 28, 72, 206, 306, 64
    w = (fleet.w - 2 * gap) / 3

    def chips(x, y, width, label, count):
        """A machine with its processors inside it."""
        machine = page.box(x, y, width, tall)
        page.text(machine.cx, y + 18, label, SMALL, INK, "center")
        size, space = 18, 8
        left = machine.cx - (count * size + (count - 1) * space) / 2
        for i in range(count):
            page.box(left + i * (size + space), y + 34, size, size, None, MUTED, tint(MUTED, 0.3), radius=2)
        return machine

    # Left: many users, one orchestration layer, several engines, each with its own GPUs.
    layer = page.box(fleet.x, layer_y, fleet.w, tall, None, HOT, tint(HOT, 0.14))
    page.text(layer.cx, layer.cy - 11, "orchestration layer", BODY, INK, "center")
    page.text(layer.cx, layer.cy + 12, "NVIDIA Dynamo, llm-d, Triton Inference Server", SMALL, HOT, "center")
    page.text(layer.cx, users_y, "many users", BODY, INK, "center")
    page.arrow([(layer.cx, users_y + 12), layer.top])
    for i in range(3):
        x = fleet.x + i * (w + gap)
        engine = page.box(x, engine_y, w, 48, "engine", PRIMARY, tint(PRIMARY, 0.14))
        page.arrow([(engine.cx, layer.y2), engine.top])
        machine = chips(x, chips_y, w, "GPUs", 4)
        page.arrow([engine.bottom, machine.top])
    page.text(fleet.cx, 388, "data-centre engines: vLLM, SGLang, TensorRT-LLM, TGI", SMALL, PRIMARY, "center")

    # Right: one user and one engine on the same machine. The place of the upper layer stays empty.
    page.text(alone.cx, users_y, "one user", BODY, INK, "center")
    engine = page.box(alone.x, engine_y, alone.w, 48, "local engine", PRIMARY, tint(PRIMARY, 0.14))
    page.arrow([(alone.cx, users_y + 12), engine.top])
    page.text(alone.cx, layer.cy, "no layer needed", SMALL, MUTED, "center", backed=True)
    machine = chips(alone.x, chips_y, alone.w, "one computer", 1)
    page.arrow([engine.bottom, machine.top])
    page.text(alone.cx, 388, "llama.cpp, MLX, Ollama", SMALL, PRIMARY, "center")
    page.line([(559, 24), (559, 392)], tint(MUTED, 0.6), dashed=True)
    return page


def _simulate(rate, seconds=300, max_batch=64, seed=0):
    """The toy engine of the note's "A metrics harness", with the same seed. Returns the finished requests."""
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1.0 / rate, size=int(rate * seconds)))
    waiting = [{"arrive": t, "prompt": int(rng.integers(200, 1800)), "out": int(rng.integers(50, 350)), "tokens": []}
               for t in arrivals]
    now, running, done = 0.0, [], []
    while waiting or running:
        if not running and waiting[0]["arrive"] > now:
            now = waiting[0]["arrive"]
        admitted = []
        while waiting and waiting[0]["arrive"] <= now and len(running) + len(admitted) < max_batch:
            admitted.append(waiting.pop(0))
        now += 0.020 + 0.00025 * len(running) + sum(0.00005 * r["prompt"] for r in admitted)
        running = running + admitted
        for r in running:
            r["tokens"].append(now)
        done += [r for r in running if len(r["tokens"]) == r["out"]]
        running = [r for r in running if len(r["tokens"]) < r["out"]]
    return done


def _metrics(requests, ttft_target=0.5, tpot_target=0.040):
    """Tokens per second, and the share of requests that met both targets, as the note computes them."""
    first = np.array([r["tokens"][0] - r["arrive"] for r in requests])
    later = np.array([(r["tokens"][-1] - r["tokens"][0]) / (len(r["tokens"]) - 1) for r in requests])
    span = max(r["tokens"][-1] for r in requests) - min(r["arrive"] for r in requests)
    return (sum(len(r["tokens"]) for r in requests) / span,
            np.mean((first <= ttft_target) & (later <= tpot_target)))


def throughput_and_goodput():
    """DH74: tokens per second, and the share of requests served in time, as the request rate rises."""
    rates = [1, 2, 3, 4, 5, 6, 7, 8, 10]
    speed, share = zip(*(_metrics(_simulate(rate)) for rate in rates))
    # The numbers printed in the note.
    assert [round(v) for v in speed] == [171, 369, 563, 740, 936, 1125, 1202, 1212, 1215]
    assert [f"{v:.1%}" for v in share] == ["100.0%", "100.0%", "100.0%", "98.2%", "58.7%", "11.4%", "0.5%",
                                           "0.2%", "0.0%"]
    goodput = max(rate for rate, met in zip(rates, share) if met >= 0.9)
    assert goodput == 4

    page = Page(height=520)
    x, w, h = 84, WIDTH - MARGIN - 84, 160
    upper = page.plot(x, 58, w, h, (0, 10.4), (0, 1300), yticks=[0, 400, 800, 1200],
                      ylabel="tokens per second, all users")
    lower = page.plot(x, 294, w, h, (0, 10.4), (0, 1.05), xticks=[0, 2, 4, 6, 8, 10],
                      yticks={0: "0%", 0.5: "50%", 1: "100%"}, xlabel="requests arriving per second",
                      ylabel="share of requests served in time")

    # Goodput, through both panels.
    page.line([(upper.at(goodput, 0)[0], 30), upper.at(goodput, 0)], HOT, 2, dashed=True)
    page.line([lower.at(goodput, 1.05), lower.at(goodput, 0)], HOT, 2, dashed=True)
    page.text(upper.at(goodput, 0)[0] + 12, 38, "goodput: 4 requests per second", SMALL, HOT)

    upper.line(rates, speed)
    upper.points(rates, speed)
    for i, dx, dy, align in ((0, 12, 4, "left"), (3, 12, 6, "left"), (5, 10, 14, "left"), (8, 0, 20, "center")):
        a, b = upper.at(rates[i], speed[i])
        page.text(a + dx, b + dy, f"{speed[i]:,.0f}", SMALL, PRIMARY, align)

    lower.line(rates, share, MUTED)
    lower.hline(0.9)
    page.text(WIDTH - MARGIN, lower.at(0, 0.9)[1] + 14, "goal: at least 90%", SMALL, MUTED, "right")
    for i, (rate, met) in enumerate(zip(rates, share)):
        color = GOOD if met >= 0.9 else BAD
        lower.points([rate], [met], color)
        if i in (3, 4, 5):
            a, b = lower.at(rate, met)
            page.text(a + 12, b - 8, f"{met:.1%}", SMALL, color)
    return page
