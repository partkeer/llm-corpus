"""Diagrams for hardware-engineering/05-serving-systems/on-device-inference.md."""

from common.diagram import *

GIB = 2 ** 30

# The models and devices of the note's worked example.
BITS_PER_WEIGHT, CONTEXT, APP_SHARE = 4.89, 4096, 0.5
MODELS = {"Llama 3.2 1B": (1.24e9, 16, 8, 64),          # parameters, layers, KV heads, head dimension
          "Llama 3.2 3B": (3.21e9, 28, 8, 128),
          "Llama 3.1 8B": (8.03e9, 32, 8, 128)}
DEVICES = [("phone", 8, 58), ("phone", 16, 58), ("laptop", 16, 90),      # memory in GiB, bandwidth in GB/s
           ("unified laptop", 128, 614)]


def fit_and_speed():
    """DH90: how much of each device's usable memory a model fills, and how fast it could run there."""
    page = Page(height=440)
    left, gap = 108, 20
    wide = (WIDTH - MARGIN - left - 3 * gap) / 4
    printed = []
    for column, (device, memory, bandwidth) in enumerate(DEVICES):
        x = left + column * (wide + gap)
        page.text(x, 24, device, BODY)
        page.text(x, 47, f"{memory} GB of memory", SMALL, MUTED)
        page.text(x, 67, f"read at {bandwidth} GB/s", SMALL, MUTED)
        for row, (model, (params, layers, heads, size)) in enumerate(MODELS.items()):
            y = 102 + row * 112
            weights = params * BITS_PER_WEIGHT / 8
            share = (weights + CONTEXT * 4 * layers * heads * size) / GIB / (memory * APP_SHARE)
            speed = bandwidth * 1e9 / weights
            fits = share <= 1
            printed.append(f"{speed:.0f}" if fits else "does not fit")
            if column == 0:
                page.text(MARGIN, y + 27, model.replace(" ", "\n", 1), BODY)
                if row:
                    page.line([(MARGIN, y - 20), (WIDTH - MARGIN, y - 20)], tint(MUTED, 0.35), 1)
            # The memory one app may use, and the part of it that the model fills.
            page.box(x, y, wide, 18, None, None, tint(INK, 0.1), radius=0)
            page.box(x, y, wide * min(share, 1), 18, None, None, PRIMARY if fits else BAD, radius=0)
            if not fits:
                page.cross(x + 7, y + 34)
                page.text(x + 22, y + 34, "does not fit", SMALL, BAD)
                page.text(x, y + 62, f"needs {share:.0%}", SMALL, BAD)
                continue
            page.text(x, y + 34, f"{share:.0%} of usable", SMALL, PRIMARY)
            fastest = DEVICES[-1][2] * 1e9 / (MODELS["Llama 3.2 1B"][0] * BITS_PER_WEIGHT / 8)
            page.box(x, y + 50, wide * speed / fastest, 10, None, None, HOT, radius=0)
            page.text(x, y + 74, f"{speed:.0f} tokens/s", SMALL, HOT)
    # The note's second table, column by column.
    assert printed == ["77", "30", "does not fit", "77", "30", "12", "119", "46", "18", "810", "313", "125"]
    return page


def sustained_speed():
    """DH91: the speed of 20 runs in a row on an iPhone 16 Pro, beside an NPU that never slows down."""
    # Read off figure 4 of Tummalapalli et al. (2026) to within about 0.1 token per second.
    runs = [40.33, 34.80, 33.12, 23.09, 23.74, 23.09, 23.41, 23.58, 23.74, 22.60,
            21.63, 21.73, 21.14, 22.28, 22.28, 23.36, 24.44, 23.74, 20.70, 21.95]
    # The peak and the averages of the warm and the hot runs that the note and the paper print.
    peak, warm, hot = 40.35, 25.31, 22.56
    assert abs(max(runs) - peak) < 0.05
    assert abs(sum(runs[2:7]) / 5 - warm) < 0.05 and abs(sum(runs[7:]) / 13 - hot) < 0.05

    page = Page(height=440)
    plot = page.plot(60, 70, 716, 300, (0.4, 20.5), (0, 45), xticks=[1, 5, 10, 15, 20], yticks=[0, 10, 20, 30, 40],
                     xlabel="run, one straight after another", ylabel="")
    page.text(MARGIN, 24, "tokens per second", SMALL, MUTED)
    top, foot = plot.box.y, plot.box.y2
    for start, end, state, strength in ((0.5, 2.5, "normal", 0.03), (2.5, 7.5, "warm", 0.07), (7.5, 20.5, "hot", 0.12)):
        a, b = plot.at(start, 0)[0] + 1, plot.at(end, 0)[0] - 1
        page.box(a, top, b - a, foot - top - 1, None, None, tint(INK, strength), radius=0)
        page.text((a + b) / 2, top - 14, state, SMALL, MUTED, "center")
    for name, y in (("peak", peak), ("average when hot", hot)):
        plot.line((1 if name == "peak" else 7.5, 20.5), (y, y), HOT, 1.5, dashed=True)
        x = plot.at(20.3, 0)[0]
        page.text(x, plot.at(0, y)[1] - 14 if name == "peak" else plot.at(0, y)[1] + 32, f"{name} {y}", SMALL, HOT,
                  "right")
    x = plot.at(14, 0)[0]
    page.arrow([(x, plot.at(0, peak)[1] + 4), (x, plot.at(0, hot)[1] - 10)], HOT, 2.5)
    page.text(x + 12, plot.at(0, (peak + hot) / 2)[1], f"{1 - hot / peak:.0%} slower", BODY, HOT)
    plot.line(range(1, 21), runs)
    plot.points(range(1, 21), runs)
    page.text(*plot.at(3.5, 33.1), "iPhone 16 Pro", SMALL, PRIMARY)
    plot.line((2, 20), (6.9, 6.9), VIOLET)
    page.text(*plot.at(8, 3.4), "Raspberry Pi with an NPU, 6.9", SMALL, VIOLET)
    return page


def phase_split():
    """DH92: one phone's CPU, GPU and NPU at reading a prompt and at writing the answer."""
    # Cai et al. (2026), table 4: Llama 3.2 1B on a Xiaomi 15, the fastest app for each processor with 4-bit
    # weights and activations left alone. The limits below the bars are from figure 4 and its text.
    phases = [("reading the prompt", "prefill", (386.3, 862.1, 1747.9), 2000, [0, 500, 1000, 1500, 2000],
               "arithmetic", "trillion operations/s", ("under 0.4", "2.53", "16.15")),
              ("writing the answer", "decode", (70.1, 60.7, 23.6), 80, [0, 20, 40, 60, 80],
               "memory bandwidth", "GB/s", ("57 to 60", "57 to 60", "39.7"))]
    page = Page(height=484)
    for x, (phase, name, speeds, most, ticks, limit, unit, reach) in zip((76, 474), phases):
        page.text(x - 10, 24, phase, BODY)
        page.text(x - 10 + text_width(phase, BODY) + 12, 24, name, SMALL, MUTED)
        plot = page.plot(x, 88, 302, 252, (0.4, 3.6), (0, most), yticks=ticks, ylabel="tokens per second")
        for i, (chip, speed, value) in enumerate(zip(("CPU", "GPU", "NPU"), speeds, reach), 1):
            color = HOT if chip == "NPU" else PRIMARY
            bar, = plot.bars([i], [speed], color, 62)
            page.text(bar.cx, bar.y - 14, f"{speed:,.0f}", SMALL, color, "center")
            page.text(bar.cx, plot.box.y2 + 20, chip, BODY, color, "center")
            page.text(bar.cx, plot.box.y2 + 92, value, SMALL, color, "center")
        page.text(plot.box.x, plot.box.y2 + 62, f"limited by {limit}", SMALL, INK)
        page.text(plot.box.x, plot.box.y2 + 116, unit, SMALL, MUTED)
    return page
