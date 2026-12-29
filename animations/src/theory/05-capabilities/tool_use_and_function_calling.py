"""Tool use: the model only ever writes text, and the application does the calling.

ToolCallRoundTrip: a sequence diagram with three lifelines. The application sits in the middle,
so no arrow ever joins the model to the tool code. The note's example question, "How warm is it in
Bristol, in Fahrenheit?", takes two trips round the loop:

1. the application sends the question and the tool list to the model;
2. the model replies with a tool call, get_weather for Bristol;
3. the application runs that function itself;
4. the function returns temp_c 7;
5. the application sends the result back to the model as a new message, tagged with the call's id.

The model then asks for c_to_f(7), gets 44.6 back the same way, and only then writes its answer.

The two results, 7 and 44.6, are computed here with the note's two tool functions and checked
against its printed output. The note's script also makes one deliberate mistake first (a wrong
argument name); that step is left out. The call ids, call_1 and call_2, are illustrative: the
note's script does not use ids, though real APIs do, to match each result to its call.

Embedded in theory/05-capabilities/tool-use-and-function-calling.md
Render with:  python animations/render.py tool-call-round-trip
"""

from common.style import *

IMPL = {                                                                    # the note's two tools
    "get_weather": lambda city: {"city": city, "temp_c": {"Bristol": 7, "Lagos": 31}[city]},
    "c_to_f": lambda celsius: {"fahrenheit": celsius * 9 / 5 + 32},
}
TEMP_C = IMPL["get_weather"]("Bristol")["temp_c"]
TEMP_F = IMPL["c_to_f"](TEMP_C)["fahrenheit"]
assert (TEMP_C, TEMP_F) == (7, 44.6)                                        # the note's output

MODEL_X, APP_X, TOOL_X = -5.5, 0.0, 5.5
HEAD_Y, ROW_Y = 3.3, [2.2, 1.4, 0.6, -0.2, -1.0, -2.0]
ROUNDS = [
    [(MODEL_X, APP_X, 'call_1: get_weather("Bristol")', PRIMARY),
     (APP_X, TOOL_X, 'run get_weather("Bristol")', HOT),
     (TOOL_X, APP_X, f"{{temp_c: {TEMP_C}}}", HOT),
     (APP_X, MODEL_X, f"call_1: {{temp_c: {TEMP_C}}}", PRIMARY)],
    [(MODEL_X, APP_X, f"call_2: c_to_f({TEMP_C})", PRIMARY),
     (APP_X, TOOL_X, f"run c_to_f({TEMP_C})", HOT),
     (TOOL_X, APP_X, f"{{fahrenheit: {TEMP_F}}}", HOT),
     (APP_X, MODEL_X, f"call_2: {{fahrenheit: {TEMP_F}}}", PRIMARY)],
]


def message(start_x, end_x, y, text, color):
    """An arrow between two lifelines with its label sitting on top."""
    arrow = Arrow([start_x, y, 0], [end_x, y, 0], buff=0.12, color=color, stroke_width=3.5,
                  max_tip_length_to_length_ratio=0.05, tip_length=0.2)
    label = T(text, size=SIZE_SMALL, color=INK).move_to([(start_x + end_x) / 2, y + 0.27, 0])
    assert label.width < abs(end_x - start_x) - 0.3, text
    return VGroup(arrow, label)


class ToolCallRoundTrip(LoopScene):
    def construct(self):
        # ---- Opening picture: three lifelines ----
        heads = VGroup()
        for x, name, color in ((MODEL_X, "model", VIOLET), (APP_X, "application", INK), (TOOL_X, "tool code", HOT)):
            box = cell(2.6, 0.7, color=color, fill_opacity=0.12).move_to([x, HEAD_Y, 0])
            life = DashedLine([x, HEAD_Y - 0.35, 0], [x, -2.55, 0], color=MUTED, stroke_width=2, dash_length=0.1)
            heads.add(VGroup(life, box, label_in(box, name, size=SIZE_LABEL)))
        self.add(heads)
        self.mark_loop_start()
        self.wait(0.5)

        def send(spec, y, run_time=0.7):
            start_x, end_x, text, color = spec
            msg = message(start_x, end_x, y, text, color)
            self.play(GrowArrow(msg[0]), FadeIn(msg[1]), run_time=run_time)
            return msg

        # ---- 1. The request ----
        self.say("The application sends the question and tool list")
        first = send((APP_X, MODEL_X, "question + tool list", PRIMARY), ROW_Y[0])
        self.wait(0.5)

        # ---- 2 to 5. The first trip round the loop ----
        captions = ["The model replies with a tool call, as text",
                    "The application runs the code, not the model",
                    None,
                    "The result goes back as a new message"]
        shown = VGroup()
        for spec, y, caption in zip(ROUNDS[0], ROW_Y[1:5], captions):
            if caption:
                self.say(caption)
            shown.add(send(spec, y))
            self.wait(0.75 if caption else 0.4)

        # ---- The second trip, quicker ----
        self.say("The model asks again: same loop")
        self.play(FadeOut(shown), run_time=0.4)
        shown = VGroup()
        for spec, y in zip(ROUNDS[1], ROW_Y[1:5]):
            shown.add(send(spec, y, run_time=0.5))
            self.wait(0.3)
        self.wait(0.3)

        # ---- The answer ----
        self.say("No more calls: the model writes the answer", color=GOOD)
        send((MODEL_X, APP_X, f"{TEMP_C} °C, which is {TEMP_F} °F", GOOD), ROW_Y[5])
        self.loop_back(hold=2.4)
