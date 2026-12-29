"""Attribution graphs: a graph of features explains one answer, and interventions test the explanation.

AttributionGraphIntervention: the note's hand-wired toy for the prompt "the capital of the state
containing Dallas is". The graph for the Austin logit has two routes. Dallas -> Texas ->
say Austin -> Austin carries 4, with capital -> say a capital joining at the middle, and a
shortcut Texas -> Austin carries 1, which makes the logit of 5.

The explanation is then tested on the model itself. With "Texas" switched off, "say Austin" loses
one of the two inputs it needs and the Austin logit falls to 0. With "California" switched on as
well, "say Sacramento" switches on and the Sacramento logit rises to 5. California was inactive on
this prompt, so it is not part of the graph; it is drawn only when the intervention uses it.

The toy model below is the note's, and the edge weights and every logit shown are computed from
it and checked against the note's printed output. The third output of the toy, the "Texas"
logit, and the note's fourth intervention are left out of the drawing.

Embedded in theory/06-interpretability/attribution-graphs.md
Render with:  python animations/render.py attribution-graph-intervention
"""

import numpy as np

from common.style import *

NODES = ["tok:capital", "tok:Dallas", "tok:Oakland", "Texas", "California", "say a capital",
         "say Austin", "say Sacramento", "logit:Austin", "logit:Sacramento", "logit:Texas"]
IX = {n: i for i, n in enumerate(NODES)}
N_IN, N_OUT = 3, 3
W, BIAS = np.zeros((len(NODES), len(NODES))), np.zeros(len(NODES))
for target, source, w in [
        ("Texas", "tok:Dallas", 1.0), ("California", "tok:Oakland", 1.0), ("say a capital", "tok:capital", 1.0),
        ("say Austin", "Texas", 1.0), ("say Austin", "say a capital", 1.0),
        ("say Sacramento", "California", 1.0), ("say Sacramento", "say a capital", 1.0),
        ("logit:Austin", "say Austin", 4.0), ("logit:Austin", "Texas", 1.0),
        ("logit:Sacramento", "say Sacramento", 4.0), ("logit:Sacramento", "California", 1.0),
        ("logit:Texas", "Texas", 3.0), ("logit:Texas", "say a capital", -2.0)]:
    W[IX[target], IX[source]] = w
BIAS[IX["say Austin"]] = BIAS[IX["say Sacramento"]] = -1.0


def run(prompt, clamp=None):
    """The note's forward pass: ReLU on features, none on logits, and an optional overwrite."""
    a = np.zeros(len(NODES))
    for i, n in enumerate(NODES):
        if i < N_IN:
            a[i] = float(n[4:] in prompt)
        else:
            pre = W[i] @ a + BIAS[i]
            a[i] = pre if i >= len(NODES) - N_OUT else max(pre, 0.0)
        if clamp and n in clamp:
            a[i] = clamp[n]
    return a


PROMPT = ["capital", "Dallas"]
BASE = run(PROMPT)
OFF = run(PROMPT, {"Texas": 0.0})
SWAP = run(PROMPT, {"Texas": 0.0, "California": 1.0})
EDGE = W * BASE[None, :]                                      # edge s -> t carries activation of s x weight
SWAP_EDGE = W * SWAP[None, :]
assert list(BASE[-3:]) == [5, 0, 1] and list(OFF[-3:]) == [0, 0, -2] and list(SWAP[-3:]) == [0, 5, -2]   # the note's output
assert EDGE[IX["logit:Austin"], IX["say Austin"]] == 4 and EDGE[IX["logit:Austin"], IX["Texas"]] == 1
assert OFF[IX["say Austin"]] == 0 and SWAP[IX["say Sacramento"]] == 1

SPOT = {"tok:Dallas": (-5.95, 1.35), "tok:capital": (-5.95, -0.35),
        "Texas": (-3.0, 1.35), "say a capital": (-3.0, -0.35), "California": (-3.0, -2.05),
        "say Austin": (0.5, 0.5), "say Sacramento": (0.5, -1.2),
        "logit:Austin": (4.2, 1.35), "logit:Sacramento": (4.2, -1.2)}
BOX_W = {"tok:Dallas": 1.55, "tok:capital": 1.55, "Texas": 2.5, "say a capital": 2.5, "California": 2.5,
         "say Austin": 2.7, "say Sacramento": 2.7, "logit:Austin": 2.1, "logit:Sacramento": 2.1}
BOX_H = 0.66


def tip_on(line, colour, size=0.2):
    """An arrowhead at the end of a line or arc, kept as its own shape so that it can be dimmed."""
    end, before = line.get_end(), line.point_from_proportion(0.96)
    along = (end - before) / np.linalg.norm(end - before)
    across = np.array([-along[1], along[0], 0.0])
    back = end - along * size
    return Polygon(end, back + across * size / 2, back - across * size / 2, color=colour, stroke_width=0).set_fill(colour, 1.0)


def dim(edge, opacity):
    """Animations that fade an edge without filling in the space under an arc."""
    return [edge[0].animate.set_stroke(opacity=opacity), edge[1].animate.set_opacity(opacity), edge[2].animate.set_opacity(opacity)]


def shown(name):
    return name.split(":")[1] if ":" in name else name


class AttributionGraphIntervention(LoopScene):
    def construct(self):
        boxes, texts = {}, {}
        for name, (x, y) in SPOT.items():
            colour = MUTED if name.startswith("tok") else (GOOD if name.startswith("logit") else PRIMARY)
            boxes[name] = cell(BOX_W[name], BOX_H, colour, fill_opacity=0.12, stroke_width=2.5).move_to([x, y, 0])
            texts[name] = label_in(boxes[name], shown(name), SIZE_SMALL)
            assert texts[name].width < BOX_W[name] - 0.2

        def edge(source, target, value, colour=PRIMARY, arc=False):
            width = 2.5 + 1.6 * abs(value)
            if arc:
                start, end = boxes[source].get_top() + RIGHT * 0.6, boxes[target].get_top() + LEFT * 0.3
                line = ArcBetweenPoints(start, end, angle=-0.9, color=colour, stroke_width=width)
                tag_at = line.point_from_proportion(0.5) + UP * 0.25
            else:
                start, end = boxes[source].get_right(), boxes[target].get_left()
                line = Line(start, end, color=colour, stroke_width=width)
                tag_at = line.point_from_proportion(0.5) + UP * 0.24
            return VGroup(line, tip_on(line, colour), T(f"{value:g}", size=SIZE_SMALL, color=colour).move_to(tag_at))

        def carried(source, target, table=EDGE):
            return table[IX[target], IX[source]]

        graph_edges = {(s, t): edge(s, t, carried(s, t), arc=(s == "Texas" and t == "logit:Austin"))
                       for s, t in [("tok:Dallas", "Texas"), ("tok:capital", "say a capital"), ("Texas", "say Austin"),
                                    ("say a capital", "say Austin"), ("say Austin", "logit:Austin"), ("Texas", "logit:Austin")]}

        def logit_value(name, value, colour=INK):
            return T(f"{value:g}", size=SIZE_TITLE, color=colour).move_to([boxes[name].get_right()[0] + 0.55, SPOT[name][1], 0])

        heads = VGroup(T("prompt", size=SIZE_SMALL, color=MUTED).move_to([SPOT["tok:Dallas"][0], 3.25, 0]),
                       T("features", size=SIZE_SMALL, color=MUTED).move_to([(SPOT["Texas"][0] + SPOT["say Austin"][0]) / 2, 3.25, 0]),
                       T("output logits", size=SIZE_SMALL, color=MUTED).move_to([SPOT["logit:Austin"][0] + 0.3, 3.25, 0]))
        in_graph = ["tok:Dallas", "tok:capital", "Texas", "say a capital", "say Austin", "logit:Austin", "logit:Sacramento"]
        austin, sacramento = logit_value("logit:Austin", BASE[IX["logit:Austin"]]), logit_value("logit:Sacramento", BASE[IX["logit:Sacramento"]], MUTED)
        boxes["logit:Sacramento"].set_stroke(MUTED).set_fill(MUTED, 0.08)
        texts["logit:Sacramento"].set_color(MUTED)
        self.add(heads, *[boxes[n] for n in in_graph], *[texts[n] for n in in_graph], *graph_edges.values(), austin, sacramento)
        self.mark_loop_start()
        self.wait(0.6)

        # ---- 1. Read the graph ----
        self.say("The graph: two routes lead to \"Austin\"")
        route = [graph_edges[("tok:Dallas", "Texas")], graph_edges[("Texas", "say Austin")], graph_edges[("say Austin", "logit:Austin")]]
        for e in route:
            self.play(e.animate.set_color(HOT), run_time=0.35)
        self.wait(0.3)
        shortcut = graph_edges[("Texas", "logit:Austin")]
        self.play(shortcut.animate.set_color(HOT), run_time=0.4)
        self.say("One carries 4, the shortcut 1: a logit of 5")
        self.play(Indicate(austin, color=HOT, scale_factor=1.3), run_time=0.8)
        self.wait(0.7)
        self.play(*[e.animate.set_color(PRIMARY) for e in route + [shortcut]], run_time=0.4)

        # ---- 2. Switch Texas off ----
        self.say("Test it on the model: switch \"Texas\" off", BAD)
        off_tag = T("off", size=SIZE_SMALL, color=BAD).next_to(boxes["Texas"], UP, buff=0.1).align_to(boxes["Texas"], LEFT)
        self.play(boxes["Texas"].animate.set_stroke(BAD).set_fill(BAD, 0.08), texts["Texas"].animate.set_color(MUTED), FadeIn(off_tag), run_time=0.6)
        dead = [graph_edges[("Texas", "say Austin")], graph_edges[("Texas", "logit:Austin")]]
        self.play(*[a for e in dead for a in dim(e, 0.15)], run_time=0.5)
        self.say("\"say Austin\" needs both inputs, so it goes dark")
        austin_zero = logit_value("logit:Austin", OFF[IX["logit:Austin"]], BAD)
        self.play(boxes["say Austin"].animate.set_stroke(MUTED, opacity=0.5).set_fill(MUTED, 0.05), texts["say Austin"].animate.set_color(MUTED),
                  *dim(graph_edges[("say a capital", "say Austin")], 0.3),
                  *dim(graph_edges[("say Austin", "logit:Austin")], 0.15), run_time=0.7)
        self.play(FadeOut(austin, shift=DOWN * 0.2), FadeIn(austin_zero, shift=DOWN * 0.2),
                  boxes["logit:Austin"].animate.set_stroke(MUTED).set_fill(MUTED, 0.08), texts["logit:Austin"].animate.set_color(MUTED), run_time=0.6)
        self.wait(0.9)

        # ---- 3. Switch California on ----
        self.say("Now switch \"California\" on in its place", HOT)
        boxes["California"].set_stroke(HOT).set_fill(HOT, 0.14)
        on_tag = T("on", size=SIZE_SMALL, color=HOT).next_to(boxes["California"], DOWN, buff=0.1).align_to(boxes["California"], LEFT)
        self.play(FadeIn(boxes["California"]), FadeIn(texts["California"]), FadeIn(on_tag), run_time=0.6)
        new_edges = [edge("California", "say Sacramento", carried("California", "say Sacramento", SWAP_EDGE), HOT),
                     edge("say a capital", "say Sacramento", carried("say a capital", "say Sacramento", SWAP_EDGE), HOT)]
        boxes["say Sacramento"].set_stroke(HOT).set_fill(HOT, 0.14)
        self.play(*[Create(e[0]) for e in new_edges], *[FadeIn(e[1:]) for e in new_edges], run_time=0.6)
        self.play(FadeIn(boxes["say Sacramento"]), FadeIn(texts["say Sacramento"]), run_time=0.4)
        out_edge = edge("say Sacramento", "logit:Sacramento", carried("say Sacramento", "logit:Sacramento", SWAP_EDGE), HOT)
        start, end = boxes["California"].get_right() + DOWN * 0.15, boxes["logit:Sacramento"].get_bottom() + LEFT * 0.3
        low = ArcBetweenPoints(start, end, angle=0.75, color=HOT, stroke_width=2.5 + 1.6)
        low_tip = tip_on(low, HOT)
        low_tag = T(f"{carried('California', 'logit:Sacramento', SWAP_EDGE):g}", size=SIZE_SMALL, color=HOT).move_to(low.point_from_proportion(0.5) + DOWN * 0.25)
        self.play(Create(out_edge[0]), FadeIn(out_edge[1:]), Create(low), FadeIn(low_tip), FadeIn(low_tag), run_time=0.7)
        sacramento_five = logit_value("logit:Sacramento", SWAP[IX["logit:Sacramento"]], GOOD)
        self.play(FadeOut(sacramento, shift=UP * 0.2), FadeIn(sacramento_five, shift=UP * 0.2),
                  boxes["logit:Sacramento"].animate.set_stroke(GOOD).set_fill(GOOD, 0.12), texts["logit:Sacramento"].animate.set_color(INK), run_time=0.6)
        self.say("The answer follows the features: Sacramento", GOOD)
        self.loop_back(hold=2.4)
