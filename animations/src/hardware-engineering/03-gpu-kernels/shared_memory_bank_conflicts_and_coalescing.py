"""The two access-pattern rules for one warp: bank conflicts and coalescing.

BankConflictsStride (shared memory): one warp makes the same request three times, with
strides 1, 2 and 32. Thread t asks for word t * stride, which lives in bank
(t * stride) mod 32. Each bank serves one word per cycle, so the cycles needed equal the
longest queue: 1, 2 and 32, as in the note's stride table.

CoalescingTransactions (global memory): the same warp reads 32 four-byte values with strides
1, 2 and 8. Global memory is fetched in whole 32-byte sectors, so the cost is the number of
sectors touched: 4, 8 and 32, with 100%, 50% and 12.5% of the fetched bytes used, as in the
note's table of cases.

Embedded in hardware-engineering/03-gpu-kernels/shared-memory-bank-conflicts-and-coalescing.md
Render with:  python animations/render.py bank-conflicts-stride
              python animations/render.py coalescing-transactions
"""

from common.style import *

WARP = BANKS = 32
PITCH = 0.39                               # horizontal distance between neighbouring banks
BANK0_X = -5.55
CHIP_W, CHIP_H = 0.31, 0.105               # one request, drawn as a thin slab so 32 can stack
STACK_PITCH = 0.14
WARP_Y, TILL_Y, STACK_Y = 2.95, -2.3, -1.93
LEFT_X = -6.85
STRIDE_X, CYCLES_X, TABLE_Y, ROW_GAP = 3.75, 6.0, 1.9, 0.52


def bank_x(bank):
    return BANK0_X + bank * PITCH


def queue_places(stride):
    """For each thread: its bank, and how many earlier threads already queue at that bank."""
    seen, places = {}, []
    for t in range(WARP):
        bank = (t * stride) % BANKS
        places.append((bank, seen.get(bank, 0)))
        seen[bank] = seen.get(bank, 0) + 1
    return places


class BankConflictsStride(LoopScene):
    def construct(self):
        heading = T("one warp: 32 threads, each asks shared memory for one word", size=SIZE_SMALL, color=MUTED)
        heading.move_to([LEFT_X, 3.5, 0], aligned_edge=LEFT)

        slots = VGroup(*[Rectangle(width=CHIP_W, height=CHIP_H, stroke_color=MUTED, stroke_width=1)
                         .set_stroke(opacity=0.4).move_to([bank_x(t), WARP_Y, 0]) for t in range(WARP)])
        warp = VGroup(*[Rectangle(width=CHIP_W, height=CHIP_H, stroke_width=0, fill_color=PRIMARY, fill_opacity=1)
                        .move_to([bank_x(t), WARP_Y, 0]) for t in range(WARP)])

        tills = VGroup(*[Square(0.33, stroke_color=MUTED, stroke_width=1.5).set_fill(HOT, 0)
                         .move_to([bank_x(b), TILL_Y, 0]) for b in range(BANKS)])
        till_label = T("bank", size=SIZE_SMALL, color=MUTED).move_to([LEFT_X, TILL_Y, 0], aligned_edge=LEFT)
        numbers = VGroup(*[T(str(b), size=SIZE_SMALL, color=MUTED).move_to([bank_x(b), TILL_Y - 0.44, 0])
                           for b in list(range(0, 32, 4)) + [31]])

        head_stride = T("stride", size=SIZE_SMALL, color=MUTED).move_to([STRIDE_X, TABLE_Y, 0], aligned_edge=RIGHT)
        head_cycles = T("cycles", size=SIZE_SMALL, color=MUTED).move_to([CYCLES_X, TABLE_Y, 0], aligned_edge=RIGHT)
        rule = Line([STRIDE_X - 1.1, TABLE_Y - 0.26, 0], [CYCLES_X + 0.05, TABLE_Y - 0.26, 0],
                    color=MUTED, stroke_width=1).set_opacity(0.5)

        self.add(heading, slots, warp, tills, till_label, numbers, head_stride, head_cycles, rule)
        self.mark_loop_start()
        self.wait(0.4)
        self.say("Shared memory has 32 banks: one word each per cycle")
        self.play(LaggedStart(*[Indicate(t, color=HOT, scale_factor=1.25) for t in tills], lag_ratio=0.03),
                  run_time=1.0)

        formula = None
        results = []

        def run(index, stride, landing, serving, slow_cycles):
            nonlocal formula
            places = queue_places(stride)
            cycles = max(level for _, level in places) + 1
            colour = GOOD if cycles == 1 else BAD
            row_y = TABLE_Y - 0.26 - (index + 0.5) * ROW_GAP - 0.05

            new_formula = VGroup(
                T(f"thread t reads word t × {stride}", size=SIZE_LABEL),
                T(f"bank = (t × {stride}) mod 32", size=SIZE_LABEL, color=MUTED),
            ).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([-4.6, 1.15, 0], aligned_edge=LEFT)
            stride_text = T(str(stride), size=SIZE_BODY).move_to([STRIDE_X, row_y, 0], aligned_edge=RIGHT)
            count = counter(0, size=SIZE_BODY, color=colour)
            anchor = [CYCLES_X, row_y, 0]
            count.move_to(anchor, aligned_edge=RIGHT)
            results.append(count)

            self.say(*landing)
            swap = [FadeIn(new_formula), FadeIn(stride_text), FadeIn(count)]
            if formula is not None:
                swap.append(FadeOut(formula))
            self.play(*swap, run_time=0.4)
            formula = new_formula

            # The requests leave the warp and queue at their banks.
            movers = [c.copy().set_z_index(-1) for c in warp]      # fly behind the text, not over it
            warp.set_opacity(0)
            self.add(*movers)
            self.play(LaggedStart(*[
                m.animate.move_to([bank_x(bank), STACK_Y + level * STACK_PITCH, 0])
                for m, (bank, level) in zip(movers, places)], lag_ratio=0.04), run_time=1.2)
            waiting = [m for m, (_, level) in zip(movers, places) if level > 0]
            if waiting:
                self.play(*[m.animate.set_fill(BAD) for m in waiting], run_time=0.3)
            self.say(*serving)

            # Every cycle, each bank serves the request at the front of its queue.
            busy = [tills[b] for b in sorted({bank for bank, _ in places})]
            queue = list(zip(movers, places))
            for cycle in range(cycles):
                front = [m for m, (_, level) in queue if level == cycle]
                rest = [m for m, (_, level) in queue if level > cycle]
                count.set_value(cycle + 1).move_to(anchor, aligned_edge=RIGHT)
                if cycle < slow_cycles:
                    self.play(*[m.animate.set_fill(GOOD) for m in front],
                              *[t.animate.set_fill(HOT, 0.7) for t in busy], run_time=0.25)
                    self.play(*[m.animate.shift(0.37 * DOWN).set_opacity(0) for m in front],
                              *[m.animate.shift(STACK_PITCH * DOWN) for m in rest],
                              *([t.animate.set_fill(HOT, 0) for t in busy] if cycle + 1 == cycles
                                or cycle + 1 < slow_cycles else []), run_time=0.3)
                else:
                    if cycle == slow_cycles:
                        for t in busy:
                            t.set_fill(HOT, 0.7)
                    self.play(*[m.animate.set_fill(GOOD).shift(0.37 * DOWN).set_opacity(0) for m in front],
                              *[m.animate.shift(STACK_PITCH * DOWN) for m in rest], run_time=0.1)
            for t in busy:
                t.set_fill(HOT, 0)
            self.remove(*movers)
            self.play(Restore(warp), run_time=0.4)

        run(0, 1, ("Stride 1: every thread lands in its own bank",),
            ("All 32 are served at once: 1 cycle", GOOD), slow_cycles=1)
        self.wait(0.5)
        run(1, 2, ("Stride 2: two threads share each bank",),
            ("Half of them wait a turn: 2 cycles", BAD), slow_cycles=2)
        self.wait(0.5)
        run(2, 32, ("Stride 32: every thread wants bank 0", BAD),
            ("31 banks sit idle while one queue drains", BAD), slow_cycles=3)

        self.say("Same 32 requests: 1 cycle or 32", HOT)
        self.play(*[Indicate(c, color=c.get_color(), scale_factor=1.3) for c in results], run_time=0.9)
        self.loop_back(hold=2.0)


# ---- Coalescing in global memory ----
SECTORS, PER_SECTOR, SECTORS_PER_ROW = 32, 8, 4     # a sector is 32 bytes: eight 4-byte values
VALUE_PITCH, SECTOR_PITCH, MEM_ROW_PITCH = 0.27, 2.3, 0.46
MEM_X0, MEM_Y0 = -6.75, 1.5                          # centre of the first value of sector 0
G_WARP_PITCH = 9.06 / 31                             # the warp spans the same width as the memory
COL_STRIDE, COL_SECTORS, COL_USED, G_TABLE_Y = 3.95, 5.45, 6.9, 2.0


def value_place(word):
    """Screen position of one 4-byte value in global memory."""
    sector, inside = divmod(word, PER_SECTOR)
    row, col = divmod(sector, SECTORS_PER_ROW)
    return [MEM_X0 + col * SECTOR_PITCH + inside * VALUE_PITCH, MEM_Y0 - row * MEM_ROW_PITCH, 0]


class CoalescingTransactions(LoopScene):
    def construct(self):
        heading = T("one warp: 32 threads, each reads one 4-byte value from global memory", size=SIZE_SMALL, color=MUTED)
        heading.move_to([LEFT_X - 0.1, 3.55, 0], aligned_edge=LEFT)

        def warp_place(t):
            return [MEM_X0 + t * G_WARP_PITCH, 2.95, 0]

        slots = VGroup(*[Rectangle(width=0.23, height=CHIP_H, stroke_color=MUTED, stroke_width=1)
                         .set_stroke(opacity=0.4).move_to(warp_place(t)) for t in range(WARP)])
        warp = VGroup(*[Rectangle(width=0.23, height=CHIP_H, stroke_width=0, fill_color=PRIMARY, fill_opacity=1)
                        .move_to(warp_place(t)) for t in range(WARP)])

        values = VGroup(*[Rectangle(width=0.23, height=0.32, stroke_width=0, fill_color=MUTED, fill_opacity=0.16)
                          .move_to(value_place(w)) for w in range(SECTORS * PER_SECTOR)])
        outlines = VGroup(*[Rectangle(width=PER_SECTOR * VALUE_PITCH + 0.06, height=0.4, stroke_color=MUTED, stroke_width=1.5)
                            .move_to((np.array(value_place(s * PER_SECTOR)) + np.array(value_place(s * PER_SECTOR + 7))) / 2)
                            for s in range(SECTORS)])

        legend_y = -2.42
        key_used = Rectangle(width=0.23, height=0.28, stroke_width=0, fill_color=GOOD, fill_opacity=1).move_to([MEM_X0, legend_y, 0])
        text_used = T("used", size=SIZE_SMALL, color=MUTED).next_to(key_used, RIGHT, buff=0.15)
        key_waste = Rectangle(width=0.23, height=0.28, stroke_width=0, fill_color=BAD, fill_opacity=0.75).next_to(text_used, RIGHT, buff=0.5)
        text_waste = T("fetched, not used", size=SIZE_SMALL, color=MUTED).next_to(key_waste, RIGHT, buff=0.15)
        key_sector = Rectangle(width=0.8, height=0.36, stroke_color=MUTED, stroke_width=1.5).next_to(text_waste, RIGHT, buff=0.5)
        text_sector = T("one sector: 32 bytes", size=SIZE_SMALL, color=MUTED).next_to(key_sector, RIGHT, buff=0.15)
        legend = VGroup(key_used, text_used, key_waste, text_waste, key_sector, text_sector)

        heads = VGroup(*[T(name, size=SIZE_SMALL, color=MUTED).move_to([x, G_TABLE_Y, 0], aligned_edge=RIGHT)
                         for name, x in (("stride", COL_STRIDE), ("sectors", COL_SECTORS), ("used", COL_USED))])
        rule = Line([COL_STRIDE - 1.05, G_TABLE_Y - 0.26, 0], [COL_USED + 0.05, G_TABLE_Y - 0.26, 0],
                    color=MUTED, stroke_width=1).set_opacity(0.5)

        self.add(heading, slots, warp, values, outlines, legend, heads, rule)
        self.mark_loop_start()
        self.wait(0.4)
        self.say("Global memory is fetched in whole 32-byte sectors")
        self.play(LaggedStart(*[Indicate(o, color=HOT, scale_factor=1.06) for o in outlines], lag_ratio=0.03),
                  run_time=1.0)

        formula = None

        def run(index, stride, landing, verdict, used_text):
            nonlocal formula
            words = [t * stride for t in range(WARP)]
            touched = sorted({w // PER_SECTOR for w in words})
            wasted = [values[s * PER_SECTOR + i] for s in touched for i in range(PER_SECTOR)
                      if s * PER_SECTOR + i not in words]
            colour = GOOD if not wasted else BAD
            row_y = G_TABLE_Y - 0.26 - (index + 0.5) * ROW_GAP - 0.05

            new_formula = T(f"thread t reads value t × {stride}", size=SIZE_LABEL).move_to([MEM_X0 - 0.12, 2.28, 0], aligned_edge=LEFT)
            stride_text = T(str(stride), size=SIZE_BODY).move_to([COL_STRIDE, row_y, 0], aligned_edge=RIGHT)
            self.say(landing)
            swap = [FadeIn(new_formula), FadeIn(stride_text)]
            if formula is not None:
                swap.append(FadeOut(formula))
            self.play(*swap, run_time=0.4)
            formula = new_formula

            # Each thread's request lands on the value it wants.
            movers = [c.copy().set_z_index(-1) for c in warp]
            warp.set_opacity(0)
            self.add(*movers)
            self.play(LaggedStart(*[m.animate.move_to(value_place(w)) for m, w in zip(movers, words)], lag_ratio=0.03),
                      run_time=1.1)
            wanted = [values[w] for w in words]
            self.play(*[v.animate.set_fill(GOOD, 1) for v in wanted], *[m.animate.set_opacity(0) for m in movers],
                      run_time=0.3)
            self.remove(*movers)

            # Every sector that holds a wanted value is fetched whole.
            self.say(verdict, colour)
            count = counter(0, size=SIZE_BODY, color=colour)
            anchor = [COL_SECTORS, row_y, 0]
            count.move_to(anchor, aligned_edge=RIGHT)
            used = T(used_text, size=SIZE_BODY, color=colour).move_to([COL_USED, row_y, 0], aligned_edge=RIGHT)
            fetched = [outlines[s] for s in touched]
            self.add(count)
            self.play(LaggedStart(*[o.animate.set_stroke(INK, width=2.5) for o in fetched], lag_ratio=0.5 / len(fetched)),
                      *[v.animate.set_fill(BAD, 0.75) for v in wasted],
                      UpdateFromAlphaFunc(count, lambda m, a: m.set_value(round(a * len(touched)))
                                          .move_to(anchor, aligned_edge=RIGHT)),
                      run_time=0.8)
            self.play(FadeIn(used), run_time=0.3)
            self.wait(0.8)
            self.play(*[v.animate.set_fill(MUTED, 0.16) for v in wanted + wasted],
                      *[o.animate.set_stroke(MUTED, width=1.5) for o in fetched], Restore(warp), run_time=0.4)

        run(0, 1, "Stride 1: the 32 values sit side by side", "4 sectors, and every byte is used", "100%")
        run(1, 2, "Stride 2: every second value", "8 sectors: half of each one is wasted", "50%")
        run(2, 8, "Stride 8: each value is 32 bytes from the last", "32 sectors: one value used in each", "12.5%")
        self.say("Same 128 bytes wanted: 128 fetched, or 1,024", BAD)
        self.loop_back(hold=2.4)
