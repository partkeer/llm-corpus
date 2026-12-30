"""Diagrams for theory/02-architecture/model-anatomy-case-studies.md."""

from common.diagram import *


def layer_stripes():
    """DT32: one cell per layer for six models, coloured by what kind of layer it is."""
    full, window, recurrent = HOT, tint(PRIMARY, 0.75), tint(VIOLET, 0.75)

    def every(step, layers, cheap, first=None):
        """The kinds of all layers when one in every `step` is full attention, the first of them at `first`."""
        return [full if n >= (first or step) and (n - (first or step)) % step == 0 else cheap
                for n in range(1, layers + 1)]

    # Layer counts and orders from each model's published config.json, read in December 2026.
    kimi = every(4, 93, recurrent)
    kimi[-1] = full                                        # its list of full-attention layers ends "88, 92, 93"
    models = [("Llama 3.1 8B", [full] * 32, "in every layer"),
              ("Gemma 3 27B", every(6, 62, window), "in every 6th layer"),
              ("Gemma 4 31B", every(6, 60, window), "in every 6th layer"),
              ("Qwen3.5 9B", every(4, 32, recurrent), "in every 4th layer"),
              ("Kimi K3", kimi, "in every 4th, and the last"),
              ("Jamba", every(8, 32, recurrent, first=5), "in every 8th layer")]
    assert (kimi.count(recurrent), kimi.count(full)) == (69, 24)               # as in table 1 of the Kimi K3 report

    page = Page(height=424)
    wide = 8                                               # pixels per layer
    y = 24
    for name, layers, often in models:
        page.text(MARGIN, y, name, BODY)
        page.text(MARGIN + 132, y, f"{len(layers)} layers", SMALL, MUTED)
        if window in layers or recurrent in layers:
            kind, color = ("sliding window", PRIMARY) if window in layers else ("recurrent", VIOLET)
            page.text(MARGIN + 232, y, kind, SMALL, color)
        page.text(MARGIN + 93 * wide, y, f"full attention {often}", SMALL, full, "right")
        page.grid(MARGIN, y + 14, [layers], wide, 22)
        y += 62
    at = page.axis(MARGIN, y - 18, 93 * wide, (0, 93))
    for n in (1, 20, 40, 60, 80):                          # each number under the middle of its layer
        page.line([(at(n - 0.5), y - 18), (at(n - 0.5), y - 13)])
        page.text(at(n - 0.5), y - 1, f"{n}", SMALL, MUTED, "center")
    page.text(MARGIN + 93 * wide, y - 1, "layer", SMALL, MUTED, "right")
    return page


def _gpt2_split(vocab, d, layers, positions):
    """The note's gpt2 formula, as (feed-forward, attention, embedding tables, normalisation)."""
    return (layers * ((d * 4 * d + 4 * d) + (4 * d * d + d)), layers * ((d * 3 * d + 3 * d) + (d * d + d)),
            vocab * d + positions * d, layers * 2 * 2 * d + 2 * d)


def _llama_split(vocab, d, layers, heads, kv_heads, head_dim, ffn, tied):
    """The note's llama_style formula, split in the same way."""
    attention = 2 * d * heads * head_dim + 2 * d * kv_heads * head_dim
    return layers * 3 * d * ffn, layers * attention, vocab * d * (1 if tied else 2), layers * 2 * d + d


def where_parameters_sit():
    """DT33: the parameters of every model in the note's code, split by the part of the model they are in."""
    dense = [("GPT-2 small", 124_439_808, _gpt2_split(50257, 768, 12, 1024)),
             ("GPT-2 XL", 1_557_611_200, _gpt2_split(50257, 1600, 48, 1024)),
             ("Mistral 7B", 7_241_732_096, _llama_split(32000, 4096, 32, 32, 8, 128, 14336, False)),
             ("Llama 3.1 8B", 8_030_261_248, _llama_split(128256, 4096, 32, 32, 8, 128, 14336, False)),
             ("Qwen3-8B", 8_190_726_144, _llama_split(151936, 4096, 36, 32, 8, 128, 12288, False)),
             ("Gemma 3 1B", 999_812_736, _llama_split(262144, 1152, 26, 4, 1, 256, 6912, True))]
    for name, printed, parts in dense:
        assert sum(parts) == printed
    d, layers = 7168, 61                                   # DeepSeek-V3, again with the note's own formula
    latent = d * 1536 + 1536 * 128 * (128 + 64) + d * (512 + 64) + 512 * 128 * (128 + 128) + 128 * 128 * d
    experts, ordinary = (layers - 3) * 257 * 3 * d * 2048, 3 * 3 * d * 18432
    deepseek = (experts + ordinary, layers * latent, 2 * 129280 * d)
    assert f"{sum(deepseek) / 1e9:.1f} {experts / sum(deepseek):.1%}" == "670.9 97.8%"

    page = Page(height=470)
    full = WIDTH - 2 * MARGIN
    kinds = (("feed-forward", HOT), ("attention", PRIMARY), ("embedding tables", tint(MUTED, 0.5)))
    y = 58
    for name, total, parts in [*((n, t, p[:3]) for n, t, p in dense), ("DeepSeek-V3", 670.9e9, deepseek)]:
        shares = [part / sum(parts) for part in parts]
        page.text(MARGIN, y, name, BODY)
        size = f"{total / 1e6:.0f} million" if total < 9e8 else f"{total / 1e9:.1f} billion"
        page.text(WIDTH - MARGIN, y, size, SMALL, MUTED, "right")
        x = MARGIN
        for share, (kind, color) in zip(shares, kinds):
            part = page.box(x, y + 13, share * full, 24, None, None, color, radius=0)
            if name == "GPT-2 small":                      # name the parts once, over the first bar
                page.text(x, 24, kind, SMALL, HOT if color == HOT else PRIMARY if color == PRIMARY else MUTED)
            words = f"experts {experts / sum(parts):.1%}" if share > 0.9 else f"{share:.0%}"
            if share > 0.03:
                page.text(part.cx if share < 0.9 else x + 0.5 * full, part.cy, words, SMALL, ink_on(color), "center")
            x = part.x2
        y += 60
    return page


def block_line_up():
    """DT34: one layer of four designs in the same slots, with the parts that changed since the last one marked."""
    page = Page(height=600)

    def part(box, label, new):
        """One named part. Yellow means that the design before it had something else here."""
        page.box(*box, label, HOT if new else MUTED, tint(HOT, 0.18) if new else None, SMALL, radius=4)
        return box

    def half_layer(y, x, w, norm, before, name, parts):
        """Read from the stream at height y, compute, and add the result back. Returns where the stream ends."""
        stream, branch = x + 9, Box(x + 42, y - 13, w - 42, 26)
        block = Box(branch.x, y + 34, branch.w, 92)
        page.dot(stream, y, PRIMARY, 4)
        if before:
            part(branch, *norm)
            page.arrow([(stream, y), branch.left])
            page.arrow([branch.bottom, block.top])
        else:
            page.arrow([(stream, y), (block.cx, y), block.top])
        page.box(*block)
        page.text(block.cx, block.y + 16, name, SMALL, INK, "center")
        for i, one in enumerate(parts):
            part(Box(block.x + 5, block.y + 32 + 28 * i, block.w - 10, 24), *one)
        page.arrow([block.bottom, (block.cx, y + 146), (stream + 10, y + 146)])
        page.plus(stream, y + 146, INK, 9)
        if not before:                                     # here the whole stream passes through it
            part(Box(x, y + 165, w, 26), *norm)

    designs = [
        ("transformer", "2017", ("sinusoids", False), ("LayerNorm", False), False,
         [("multi-head", False)], [("ReLU", False)]),
        ("GPT-2", "2019", ("learned table", True), ("LayerNorm", True), True,
         [("multi-head", False)], [("GELU", True)]),
        ("Llama style", "2023 to 2025", None, ("RMSNorm", True), True,
         [("grouped-query", True), ("RoPE", True)], [("SwiGLU", True)]),
        ("DeepSeek-V3", "2024", None, ("RMSNorm", False), True,
         [("latent", True), ("RoPE", False)], [("SwiGLU", False), ("257 experts", True)])]
    for column, (name, year, position, norm, before, attention, forward) in zip(page.columns(4, 20), designs):
        x, w = column.x, column.w
        stream, starts = x + 9, (122, 336)
        page.text(x, 24, name, BODY)
        page.text(x, 45, year, SMALL, MUTED)
        # The stream, cut where a normalisation sits on it.
        cuts = [64] + ([y + d for y in starts for d in (165, 191)] if not before else [])
        for top, end in zip(cuts[::2], cuts[1::2] or [548]):
            page.line([(stream, top), (stream, end)], PRIMARY, 4)
        page.arrow([(stream, starts[1] + 191 if not before else 540), (stream, 554)], PRIMARY, 4, head=11)
        if position:
            box = part(Box(x + 42, 66, w - 42, 26), *position)
            page.arrow([box.left, (stream + 10, box.cy)])
            page.plus(stream, box.cy, INK, 9)
        half_layer(starts[0], x, w, norm, before, "attention", attention)
        half_layer(starts[1], x, w, norm, before, "feed-forward", forward)
    page.key(MARGIN, 578, [(HOT, "changed since the design to its left")])
    return page
