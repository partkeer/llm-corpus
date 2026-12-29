"""ECMP: hashing balances many small flows, and fails on a few huge ones.

EcmpCollisions: one switch with four equal uplinks of 400 Gb/s. The switch hashes each flow's
header to pick a link. First, 32 small flows of 25 Gb/s scatter across the links and the load
comes out nearly even. Then four huge flows of 400 Gb/s, the kind AI training produces: two
hash to the same link, which is asked for twice what it can carry, while another link carries
nothing. The four flows would fit exactly, one per link, but the hash does not look at size.

Embedded in hardware-engineering/06-hardware-landscape/cluster-networking.md
Render with:  python animations/render.py ecmp-collisions
"""

import random

from common.style import *

LEFT_X, SRC_X = -6.95, -6.35
SWITCH_L, SWITCH_R = -4.0, -2.0
LANE_L, LANE_R, LANE_H = -0.5, 5.25, 0.8
LANE_Y = [1.95, 0.7, -0.55, -1.8]
SMALL, SMALL_H = 32, LANE_H / 16                    # a 25 Gb/s flow is a sixteenth of a 400 Gb/s link
SMALL_COUNTS = [9, 7, 8, 8]                         # how the hash happens to share out the small flows
HUGE_LINKS = [1, 0, 1, 2]                           # the links the four huge flows hash to


def route(start, end):
    """Straight into the switch, across it to the chosen link's height, then out to the link."""
    return VMobject().set_points_as_corners([start, [SWITCH_L, start[1], 0], [SWITCH_R, end[1], 0], end])


class EcmpCollisions(LoopScene):
    def construct(self):
        heading = T("one switch with four equal uplinks, each able to carry 400 Gb/s",
                    size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, 3.55, 0], aligned_edge=LEFT)

        switch = cell(SWITCH_R - SWITCH_L, 4.75, color=INK, stroke_width=2).move_to([(SWITCH_L + SWITCH_R) / 2, 0.075, 0])
        switch_text = VGroup(T("switch", size=SIZE_LABEL), T("hash of", size=SIZE_SMALL, color=MUTED),
                             T("the header", size=SIZE_SMALL, color=MUTED)).arrange(DOWN, buff=0.16).move_to(switch)
        flows_name = T("flows", size=SIZE_SMALL, color=MUTED).move_to([SRC_X, 2.75, 0])
        lanes, names = VGroup(), VGroup()
        for i, y in enumerate(LANE_Y):
            lanes.add(Rectangle(width=LANE_R - LANE_L, height=LANE_H, stroke_color=MUTED, stroke_width=1.5)
                      .move_to([(LANE_L + LANE_R) / 2, y, 0]))
            names.add(T(f"link {i + 1}", size=SIZE_SMALL, color=MUTED).move_to([LANE_R + 0.2, y + 0.2, 0], aligned_edge=LEFT))

        self.add(heading, switch, switch_text, flows_name, lanes, names)
        self.mark_loop_start()
        self.wait(0.4)

        def load_text(i, share, colour):
            return T(f"{share}%", size=SIZE_LABEL, color=colour).move_to([LANE_R + 0.2, LANE_Y[i] - 0.17, 0], aligned_edge=LEFT)

        # ---- Many small flows ----
        self.say("ECMP: a hash of each flow's header picks its link")
        picks = [link for link, count in enumerate(SMALL_COUNTS) for _ in range(count)]
        random.Random(11).shuffle(picks)
        chips, stripes, paths, level = [], [], [], [0] * 4
        for n, link in enumerate(picks):
            start = [SRC_X, 2.2 - n * (4.4 / (SMALL - 1)), 0]
            y = LANE_Y[link] - LANE_H / 2 + (level[link] + 0.5) * SMALL_H
            level[link] += 1
            chips.append(Rectangle(width=0.2, height=SMALL_H, stroke_width=0, fill_color=PRIMARY, fill_opacity=1)
                         .move_to(start).set_z_index(-1))
            paths.append(route(start, [LANE_L + 0.1, y, 0]))
            stripes.append(Rectangle(width=LANE_R - LANE_L - 0.04, height=SMALL_H, stroke_width=0, fill_color=PRIMARY,
                                     fill_opacity=0.95).move_to([(LANE_L + LANE_R) / 2, y, 0]))
        self.play(LaggedStart(*[FadeIn(c) for c in chips], lag_ratio=0.02), run_time=0.5)
        self.play(LaggedStart(*[MoveAlongPath(c, p) for c, p in zip(chips, paths)], lag_ratio=0.04), run_time=2.0)
        self.say("32 small flows of 25 Gb/s: the links fill evenly", GOOD)
        small_loads = [load_text(i, round(100 * count / 16), GOOD) for i, count in enumerate(SMALL_COUNTS)]
        self.play(*[GrowFromEdge(s, LEFT) for s in stripes], *[FadeOut(c) for c in chips],
                  *[FadeIn(t) for t in small_loads], run_time=0.7)
        self.wait(1.0)
        self.play(*[FadeOut(s) for s in stripes], *[FadeOut(t) for t in small_loads], run_time=0.5)

        # ---- A few huge flows ----
        self.say("AI training: 4 huge flows of 400 Gb/s each")
        sources = [Square(0.5, stroke_width=0, fill_color=PRIMARY, fill_opacity=1).move_to([SRC_X, 1.65 - 1.1 * n, 0])
                   .set_z_index(-1) for n in range(4)]
        self.play(LaggedStart(*[FadeIn(s, scale=0.5) for s in sources], lag_ratio=0.15), run_time=0.6)
        full_w, full_h = LANE_R - LANE_L - 0.06, LANE_H - 0.06
        fills, huge_loads = {}, {}
        for n, link in enumerate(HUGE_LINKS):
            y = LANE_Y[link]
            self.play(MoveAlongPath(sources[n], route(sources[n].get_center(), [LANE_L + 0.3, y, 0])), run_time=0.55)
            if link not in fills:
                fills[link] = Rectangle(width=full_w, height=full_h, stroke_width=0, fill_color=PRIMARY, fill_opacity=0.95)
                fills[link].move_to([(LANE_L + LANE_R) / 2, y, 0])
                huge_loads[link] = load_text(link, 100, INK)
                self.play(GrowFromEdge(fills[link], LEFT), FadeOut(sources[n]), FadeIn(huge_loads[link]), run_time=0.4)
            else:
                # Two flows on one link: each gets half, and the link is asked for twice its capacity.
                self.say("Two land on one link, while another sits idle", BAD)
                half = full_h / 2 - 0.02
                second = Rectangle(width=full_w, height=half, stroke_width=0, fill_color=BAD, fill_opacity=0.95)
                second.move_to([(LANE_L + LANE_R) / 2, y - full_h / 4 - 0.01, 0])
                squeezed = Rectangle(width=full_w, height=half, stroke_width=0, fill_color=BAD, fill_opacity=0.95)
                squeezed.move_to([(LANE_L + LANE_R) / 2, y + full_h / 4 + 0.01, 0])
                over = load_text(link, 200, BAD)
                self.play(Transform(fills[link], squeezed), GrowFromEdge(second, LEFT), FadeOut(sources[n]),
                          FadeOut(huge_loads[link]), FadeIn(over), lanes[link].animate.set_stroke(BAD, width=3),
                          run_time=0.5)
                self.wait(0.3)
        idle = [i for i in range(4) if i not in fills]
        idle_loads = [load_text(i, 0, MUTED) for i in idle]
        idle_notes = [T("idle", size=SIZE_LABEL, color=MUTED).move_to([(LANE_L + LANE_R) / 2, LANE_Y[i], 0]) for i in idle]
        self.play(*[FadeIn(t) for t in idle_loads + idle_notes], run_time=0.4)
        self.wait(0.8)
        self.say("One per link would fit, but the hash ignores size")
        self.loop_back(hold=2.5)
