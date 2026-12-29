"""Retrieval-augmented generation: one lane builds the index, the other answers a question from it.

RagPipelineFlow: the two halves of the note's "pipeline at a glance". On top, done once per
document: the document is split into chunks, and each chunk is embedded and stored as a point in a
vector index. Below, done once per question: the question is embedded the same way and lands in
the same index, the nearest chunks are pulled out as candidates, a reranker reorders them and
keeps the best two, the prompt is assembled from instructions, chunks and question, and the model
writes an answer that cites a chunk.

Everything here is illustrative. The six chunks, the positions of their points and the reranker's
order are made up to show the flow; the note prints no numbers for this picture. The four
candidates are, however, the four points that really are nearest the question's point.

Embedded in theory/05-capabilities/retrieval-augmented-generation.md
Render with:  python animations/render.py rag-pipeline-flow
"""

import numpy as np

from common.style import *

DOC_AT = np.array([-6.0, 1.9, 0.0])
CHUNK_AT = [np.array([-4.3 + 0.95 * (i % 2), 2.45 - 0.55 * (i // 2), 0.0]) for i in range(6)]
PANEL_AT, PANEL_W, PANEL_H = np.array([-0.6, 1.8, 0.0]), 3.3, 2.4
POINTS = np.array([[-1.75, 2.55], [-0.25, 1.4], [0.5, 2.05], [-1.5, 1.1], [0.0, 2.2], [0.65, 1.35]])   # chunk vectors
QUERY = np.array([0.1, 1.8])                                                                          # question vector
NEAREST = [int(i) for i in np.argsort(np.linalg.norm(POINTS - QUERY, axis=1))[:4]]                    # retrieved, best first
RERANKED = [1, 4, 5, 2]            # the reranker's order for those four (illustrative); it keeps the first two
assert sorted(RERANKED) == sorted(NEAREST) and RERANKED != NEAREST

ASK_AT = np.array([-5.6, -1.4, 0.0])
ROWS_Y = [-0.75, -1.2, -1.65, -2.1]
CAND_X, KEPT_X, PROMPT_X = -0.6, 1.55, 4.4
MODEL_AT, ANSWER_AT = np.array([PROMPT_X, 1.2, 0.0]), np.array([PROMPT_X, 2.75, 0.0])


def chip(i, at, color=PRIMARY, fill=0.2):
    box = cell(0.86, 0.42, color=color, fill_opacity=fill, stroke_width=2).move_to(at)
    return VGroup(box, label_in(box, f"c{i + 1}", size=SIZE_SMALL))


def link(start, end, color=MUTED):
    return Arrow(start, end, buff=0.0, color=color, stroke_width=3, max_tip_length_to_length_ratio=0.25, tip_length=0.16)


class RagPipelineFlow(LoopScene):
    def construct(self):
        # ---- Opening picture: the fixed parts of both lanes ----
        page = cell(1.2, 1.6, color=INK, radius=0.05).move_to(DOC_AT)
        lines = VGroup(*[Line(DOC_AT + [-0.4, 0.55 - 0.22 * i, 0], DOC_AT + [0.4 if i % 3 else 0.15, 0.55 - 0.22 * i, 0],
                              color=MUTED, stroke_width=2) for i in range(6)])
        page_name = T("document", size=SIZE_SMALL, color=MUTED).next_to(page, DOWN, buff=0.15)
        panel = cell(PANEL_W, PANEL_H, color=MUTED, stroke_width=2).move_to(PANEL_AT)
        panel_name = T("vector index", size=SIZE_SMALL, color=MUTED).next_to(panel, UP, buff=0.12)
        lane_top = T("indexing: once per document", size=SIZE_SMALL, color=MUTED).move_to([-6.75, 3.6, 0], aligned_edge=LEFT)
        lane_bottom = T("answering: once per question", size=SIZE_SMALL, color=MUTED).move_to([-6.75, -0.2, 0], aligned_edge=LEFT)
        divider = DashedLine([-6.75, 0.2, 0], [-2.6, 0.2, 0], color=MUTED, stroke_width=1.5, dash_length=0.08)
        ask_box = cell(2.0, 0.6, color=HOT, fill_opacity=0.12).move_to(ASK_AT)
        ask = VGroup(ask_box, label_in(ask_box, "question", size=SIZE_LABEL))
        prompt_box = cell(2.5, 2.1, color=MUTED, stroke_width=2).move_to([PROMPT_X, (ROWS_Y[0] + ROWS_Y[-1]) / 2, 0])
        prompt_name = T("prompt", size=SIZE_SMALL, color=MUTED).next_to(prompt_box, UP, buff=0.1, aligned_edge=LEFT)
        model_box = cell(2.0, 0.75, color=VIOLET, fill_opacity=0.15).move_to(MODEL_AT)
        model = VGroup(model_box, label_in(model_box, "model", size=SIZE_LABEL))
        to_model = link(prompt_box.get_top() + UP * 0.08, model_box.get_bottom() + DOWN * 0.08)
        self.add(page, lines, page_name, panel, panel_name, lane_top, lane_bottom, divider, ask, prompt_box, prompt_name,
                 model, to_model)
        self.mark_loop_start()
        self.wait(0.5)

        # ---- 1. Chunk ----
        self.say("Split the document into chunks")
        chunks = VGroup(*[chip(i, at) for i, at in enumerate(CHUNK_AT)])
        self.play(LaggedStart(*[FadeIn(c, shift=(c.get_center() - DOC_AT) * 0.5) for c in chunks], lag_ratio=0.12),
                  run_time=1.0)
        self.wait(0.4)

        # ---- 2. Embed and store ----
        self.say("Embed each chunk and store its vector")
        dots = VGroup(*[Dot([x, y, 0], radius=0.09, color=PRIMARY) for x, y in POINTS])
        self.play(LaggedStart(*[TransformFromCopy(c[0], d) for c, d in zip(chunks, dots)], lag_ratio=0.12), run_time=1.3)
        self.play(chunks.animate.set_opacity(0.35), run_time=0.3)
        self.wait(0.3)

        # ---- 3. Embed the question ----
        self.say("Embed the question the same way")
        query = Dot([*QUERY, 0], radius=0.11, color=HOT)
        self.play(TransformFromCopy(ask_box, query), run_time=1.0)
        self.wait(0.3)

        # ---- 4. Retrieve ----
        self.say("Retrieve the chunks nearest to it")
        reach = float(np.linalg.norm(POINTS[NEAREST[-1]] - QUERY)) + 0.14
        ring = Circle(radius=reach, color=HOT, stroke_width=2).move_to(query)
        self.play(GrowFromCenter(ring), run_time=0.6)
        found = VGroup(*[chip(i, [CAND_X, y, 0]) for i, y in zip(NEAREST, ROWS_Y)])
        self.play(LaggedStart(*[TransformFromCopy(dots[i], c) for i, c in zip(NEAREST, found)], lag_ratio=0.15), run_time=1.1)
        self.play(FadeOut(ring), run_time=0.3)

        # ---- 5. Rerank ----
        self.say("Rerank them and keep the best two")
        by_chunk = dict(zip(NEAREST, found))
        self.play(*[by_chunk[i].animate.move_to([CAND_X, y, 0]) for i, y in zip(RERANKED, ROWS_Y)], run_time=0.8)
        best = [by_chunk[i] for i in RERANKED[:2]]
        rest = [by_chunk[i] for i in RERANKED[2:]]
        self.play(*[c[0].animate.set_stroke(GOOD).set_fill(GOOD, 0.25) for c in best],
                  *[c.animate.set_opacity(0.25) for c in rest], run_time=0.4)
        self.play(*[c.animate.move_to([KEPT_X, y, 0]) for c, y in zip(best, ROWS_Y[1:3])], run_time=0.6)
        self.wait(0.2)

        # ---- 6. Assemble the prompt ----
        self.say("Build the prompt: instructions, chunks, question")

        def row(text, y, color):
            box = cell(2.2, 0.38, color=color, fill_opacity=0.15, stroke_width=2).move_to([PROMPT_X, y, 0])
            return VGroup(box, label_in(box, text, size=SIZE_SMALL))

        rules = row("instructions", ROWS_Y[0], MUTED)
        asked = row("question", ROWS_Y[3], HOT)
        self.play(FadeIn(rules), *[c.animate.move_to([PROMPT_X, y, 0]) for c, y in zip(best, ROWS_Y[1:3])],
                  TransformFromCopy(ask, asked), run_time=1.0)
        self.wait(0.3)

        # ---- 7. Generate ----
        self.say("The model answers and cites its source", color=GOOD)
        self.play(to_model.animate.set_color(HOT), model_box.animate.set_fill(VIOLET, 0.45), run_time=0.4)
        answer_box = cell(2.9, 0.75, color=GOOD, fill_opacity=0.15).move_to(ANSWER_AT)
        answer = VGroup(answer_box, label_in(answer_box, f"answer [c{RERANKED[0] + 1}]", size=SIZE_LABEL))
        up = link(model_box.get_top() + UP * 0.08, answer_box.get_bottom() + DOWN * 0.08, color=GOOD)
        self.play(GrowArrow(up), FadeIn(answer, shift=0.2 * UP), run_time=0.6)
        self.loop_back(hold=2.4)
