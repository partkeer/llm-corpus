"""RDMA: the network card moves data between two programs' memories, skipping both operating systems.

RdmaKernelBypass: two servers, each drawn as application memory, operating system and
network card. First the usual route (TCP): the data is copied from the application into the
operating system, sent, received by the other operating system and copied again into the
application. Then RDMA: the application's memory is registered with the card once, and the
card reads it directly, sends it, and the receiving card writes it straight into the other
application's memory. Nothing is copied and neither operating system is involved.

Embedded in hardware-engineering/01-compute-fundamentals/interconnects.md
Render with:  python animations/render.py rdma-kernel-bypass
"""

from common.style import *

APP_Y, OS_Y, CARD_Y, DATA_Y = 2.0, 0.55, -1.0, 1.75
SERVER_X, SERVER_W, OS_W = 4.3, 4.8, 3.5
TCP_X, BYPASS_X = 3.55, 2.55                     # distance from the centre line of the frame


class RdmaKernelBypass(LoopScene):
    def construct(self):
        heading = T("sending data from one server's program to another's: two routes",
                    size=SIZE_SMALL, color=MUTED).move_to([-6.95, 3.55, 0], aligned_edge=LEFT)
        self.add(heading)

        def data_block(x, y, colour):
            return VGroup(*[Square(0.2, stroke_width=0, fill_color=colour, fill_opacity=1) for _ in range(3)]).arrange(RIGHT, buff=0.05).move_to([x, y, 0])

        servers = []
        for side, name in ((-1, "sender"), (1, "receiver")):
            cx = side * SERVER_X
            os_x = side * (SERVER_X + (SERVER_W - OS_W) / 2)   # the operating system sits on the outer side
            app = cell(SERVER_W, 1.1).move_to([cx, APP_Y, 0])
            system = cell(OS_W, 1.3).move_to([os_x, OS_Y, 0])
            card = cell(SERVER_W, 0.8).move_to([cx, CARD_Y, 0])
            self.add(app, system, card,
                     T(name, size=SIZE_SMALL, color=MUTED).move_to([cx, APP_Y + 0.8, 0]),
                     T("application memory", size=SIZE_SMALL).move_to([cx, APP_Y + 0.28, 0]),
                     T("operating system", size=SIZE_SMALL).move_to([side * (SERVER_X + SERVER_W / 2 - 0.15), OS_Y + 0.38, 0], aligned_edge=side * RIGHT),
                     T("network card", size=SIZE_SMALL).move_to([cx, CARD_Y - 0.65, 0]))
            servers.append({"side": side, "app": app, "system": system, "card": card, "edge": side * (SERVER_X + SERVER_W / 2 - 0.15)})
        left, right = servers
        wire = Line(left["card"].get_right(), right["card"].get_left(), stroke_color=MUTED, stroke_width=4)
        source = data_block(-SERVER_X, DATA_Y, PRIMARY)
        self.add(wire, T("network", size=SIZE_SMALL, color=MUTED).move_to([0, CARD_Y - 0.4, 0]), source)
        self.mark_loop_start()
        self.wait(0.4)

        def route(points, colour):
            return VMobject(stroke_color=colour, stroke_width=4).set_points_as_corners([[x, y, 0] for x, y in points]).set_z_index(2)

        def travel(mover, points, colour, run_time):
            path = route(points, colour)
            self.play(MoveAlongPath(mover, path), Create(path), run_time=run_time, rate_func=linear)
            return path

        def status(server, text, colour):
            return T(text, size=SIZE_SMALL, color=colour).move_to([server["edge"], OS_Y - 0.4, 0], aligned_edge=server["side"] * RIGHT)

        def verdict(line, text, colour):
            return T(text, size=SIZE_LABEL, color=colour).move_to([0, APP_Y + 0.25 - 0.5 * line, 0])

        # ---- The usual route: through both operating systems ----
        low = CARD_Y - 0.12
        self.say("The usual route (TCP): copy the data into the operating system")
        mover = data_block(-SERVER_X, DATA_Y, HOT).set_z_index(4)
        self.add(mover)
        trail = [travel(mover, [(-SERVER_X, DATA_Y), (-TCP_X, DATA_Y), (-TCP_X, OS_Y)], BAD, 0.9)]
        notes = [status(left, "copy 1", BAD)]
        self.play(left["system"].animate.set_stroke(BAD).set_fill(BAD, opacity=0.2), FadeIn(notes[0]), run_time=0.4)
        self.wait(0.3)
        self.say("It crosses the network, then the other system copies it again", BAD)
        trail.append(travel(mover, [(-TCP_X, OS_Y), (-TCP_X, low), (TCP_X, low), (TCP_X, OS_Y)], BAD, 2.0))
        notes.append(status(right, "copy 2", BAD))
        self.play(right["system"].animate.set_stroke(BAD).set_fill(BAD, opacity=0.2), FadeIn(notes[1]), run_time=0.4)
        trail.append(travel(mover, [(TCP_X, OS_Y), (TCP_X, DATA_Y), (SERVER_X, DATA_Y)], BAD, 0.8))
        arrived = data_block(SERVER_X, DATA_Y, PRIMARY)
        first = verdict(0, "TCP: 2 copies", BAD)
        self.add(arrived)
        self.remove(mover)
        self.play(FadeIn(first), run_time=0.4)
        self.wait(0.8)

        # ---- RDMA: straight from memory to memory ----
        self.play(FadeOut(arrived), *[FadeOut(n) for n in notes], *[t.animate.set_stroke(opacity=0.5) for t in trail],
                  *[s["system"].animate.set_stroke(MUTED).set_fill(MUTED, opacity=0) for s in servers], run_time=0.5)
        self.say("RDMA: the card reads the program's memory directly", GOOD)
        high = CARD_Y + 0.12
        mover = data_block(-SERVER_X, DATA_Y, HOT).set_z_index(4)
        self.add(mover)
        self.play(*[s["app"].animate.set_stroke(GOOD) for s in servers], run_time=0.4)
        travel(mover, [(-SERVER_X, DATA_Y), (-BYPASS_X, DATA_Y), (-BYPASS_X, high)], GOOD, 1.0)
        idle = [status(s, "not involved", MUTED) for s in servers]
        self.play(*[FadeIn(n) for n in idle], run_time=0.3)
        self.say("The other card writes it straight into the receiver's memory", GOOD)
        travel(mover, [(-BYPASS_X, high), (BYPASS_X, high), (BYPASS_X, DATA_Y), (SERVER_X, DATA_Y)], GOOD, 2.0)
        self.add(data_block(SERVER_X, DATA_Y, PRIMARY))
        self.remove(mover)
        self.play(FadeIn(verdict(1, "RDMA: 0 copies", GOOD)), run_time=0.4)
        self.wait(0.6)
        self.say("Nothing copied, no operating system in the way")
        self.loop_back(hold=2.4)
