# Visuals

Pictures for the concept notes, moving and still.

- **Animations**: short, silent, endlessly looping GIFs in the style of 3Blue1Brown, made with [Manim Community Edition](https://www.manim.community/). All 72 are built and embedded in the notes.
- **Diagrams**: still, labelled pictures, drawn as SVG files with [Matplotlib](https://matplotlib.org/). All 208 are drawn and embedded in the notes.

Three plans say where each one goes:

- [PLAN-hardware.md](PLAN-hardware.md) lists every animation for the hardware-engineering track (H1 to H34), the note it belongs to and its status.
- [PLAN-theory.md](PLAN-theory.md) does the same for the theory track (T1 to T38).
- [PLAN-diagrams.md](PLAN-diagrams.md) lists every diagram for both tracks (DT1 to DT106 and DH1 to DH102). It also sets out [how they should look](PLAN-diagrams.md#format-and-conventions).

Everything needed to rebuild a picture lives in this folder. The two kinds are made separately:

- Animations: [rendering](#rendering), [adding one](#adding-an-animation) and [things that break the loop](#things-that-break-the-loop).
- Diagrams: [drawing](#drawing-diagrams), [adding one](#adding-a-diagram) and [things that spoil a diagram](#things-that-spoil-a-diagram).

## Layout

```
visuals/
  README.md        This file
  PLAN-hardware.md Hardware-engineering track: which animations exist, and where they go
  PLAN-theory.md   Theory track: which animations exist, and where they go
  PLAN-diagrams.md Both tracks: which diagrams exist, where they go, and how to draw one
  manifest.json    Machine-readable list of every animation and diagram: number, id, source, output, note
  render.py        Renders one or all animations to looping GIFs
  draw.py          Draws one or all diagrams as SVG files, and checks their layout
  requirements.txt Python dependencies: Manim for the animations, Matplotlib for the diagrams
  common/
    palette.py     The colours, shared by the animations and the diagrams
    style.py       Animations: font, helpers and the LoopScene base class
    diagram.py     Diagrams: the page, the drawing helpers and the layout checks
  src/             Source, mirroring the corpus folders. Files ending in _diagrams.py draw diagrams
    hardware-engineering/01-compute-fundamentals/interconnects.py
    hardware-engineering/01-compute-fundamentals/number_formats.py
    hardware-engineering/02-inference-optimisation/kv_caching.py
    hardware-engineering/02-inference-optimisation/batching_and_paged_attention.py
    hardware-engineering/03-gpu-kernels/swizzling.py
    hardware-engineering/04-training-systems/collective_communication.py
    hardware-engineering/04-training-systems/data_parallelism_and_fsdp.py
    hardware-engineering/05-serving-systems/multi_tenant_serving.py
    hardware-engineering/05-serving-systems/scheduling_and_service_levels.py
    hardware-engineering/06-hardware-landscape/cluster_networking.py
    theory/02-architecture/self_attention.py
    theory/02-architecture/transformer_overview_diagrams.py
    ...
  gifs/            Rendered GIFs, mirroring the corpus folders
    hardware-engineering/02-inference-optimisation/kv-caching-with-vs-without.gif
    hardware-engineering/02-inference-optimisation/batching-static-vs-continuous.gif
    hardware-engineering/03-gpu-kernels/swizzle-xor-rows.gif
    theory/02-architecture/self-attention-score-mask-blend.gif
    ...
  diagrams/        Drawn diagrams, mirroring the corpus folders
    overview-theory.png                  Every theory diagram on one sheet, to find one quickly
    overview-hardware-engineering.png    The same for hardware engineering
    hardware-engineering/04-training-systems/seven-billion-budget.svg
    theory/02-architecture/decoder-only-transformer.svg
    ...
```

## Naming

Both tracks follow the same rules, so any one name leads to the others. The table is for animations. Diagrams have [matching rules of their own](PLAN-diagrams.md#naming).

| Thing | Rule | Hardware example | Theory example |
|---|---|---|---|
| Plan file | `PLAN-<track>.md` | `PLAN-hardware.md` | `PLAN-theory.md` |
| Number | Track letter, then the position in that plan | `H10` | `T4` |
| Id | A short description in lower case with hyphens | `swizzle-xor-rows` | `self-attention-score-mask-blend` |
| Source file | `src/<note's folder>/<note name with underscores>.py` | `src/hardware-engineering/03-gpu-kernels/swizzling.py` | `src/theory/02-architecture/self_attention.py` |
| Scene class | The id in capitalised words, no hyphens | `SwizzleXorRows` | `SelfAttentionScoreMaskBlend` |
| GIF | `gifs/<note's folder>/<id>.gif` | `gifs/hardware-engineering/03-gpu-kernels/swizzle-xor-rows.gif` | `gifs/theory/02-architecture/self-attention-score-mask-blend.gif` |

- One source file per note, named after the note. A note with two animations has two scene classes in the same file.
- The number and the id are both recorded in `manifest.json`, and `render.py` accepts either.
- A number is fixed once given. If an animation is dropped, its number is not reused.

## Rendering

This section is about the animations.

Requirements:

- Python 3.11 or newer, then `pip install -r visuals/requirements.txt`.
- [ffmpeg](https://ffmpeg.org/download.html) on the path.
- A LaTeX distribution, needed only by scenes that show equations: [MiKTeX](https://miktex.org/download) on Windows, MacTeX on macOS, `texlive-latex-extra` on Linux.
- Optional: [gifsicle](https://www.lcdf.org/gifsicle/), which makes the GIFs a little smaller.

Manim's own [installation guide](https://docs.manim.community/en/stable/installation.html) covers each operating system.

Commands, run from the corpus root:

```
python visuals/render.py --list                          # what exists
python visuals/render.py kv-caching-with-vs-without      # one animation, by id
python visuals/render.py H1 T4                           # or by plan number
python visuals/render.py --all                           # everything that has been built
python visuals/render.py kv-caching-with-vs-without --draft --keep-mp4
```

What `render.py` does:

1. Manim renders the scene at 1600 x 900 and 20 frames per second into a temporary folder, as a lossless video.
2. ffmpeg scales it to 800 x 450 and converts it to a GIF with a palette chosen for that animation, set to repeat forever.
3. gifsicle, if installed, compresses the GIF.
4. Only the GIF is kept.

The video in step 1 is lossless on purpose. An ordinary MP4 adds faint noise to every frame, which stops the GIF from reusing unchanged pixels. For the first animation that made the file 2.8 MB instead of 1.1 MB.

## Drawing diagrams

The diagrams need much less: Python 3.11 or newer, then `pip install matplotlib==3.11.2`. Manim, ffmpeg and LaTeX are not used.

Commands, run from the corpus root:

```
python visuals/draw.py --list                        # what exists
python visuals/draw.py template-and-loss-mask        # one diagram, by id
python visuals/draw.py DT9 DH56                      # or by plan number
python visuals/draw.py --all                         # everything that has been drawn
python visuals/draw.py DT9 --png ../check            # also save a PNG to look at, in a folder of your choice
python visuals/draw.py DT9 --png ../check --grey     # and a grey copy, to check that colour is not the only signal
python visuals/draw.py --overview                    # redraw the two overview sheets
```

What `draw.py` does:

1. It runs the diagram's function, which works out the numbers and returns a finished page.
2. It checks the page. Labels that overlap, run off the edge, are crossed by a line or do not fit their box are listed, and nothing is saved.
3. It saves the SVG. With the same version of Matplotlib, the same code gives exactly the same file, so a change in the file is a change in the picture.

The checks find labels in the wrong place. They cannot tell whether the picture makes sense, so look at it as well.

## Conventions

The colours below are shared. Everything else in this section is about the animations; the rules for diagrams are in [PLAN-diagrams.md](PLAN-diagrams.md#look).

Content:

- One idea per animation. If a note needs two ideas shown, it gets two animations.
- Use the same numbers and names as the note's worked example, so the picture and the text agree. If a scene needs a number the note does not print, compute it by running the note's own code inside the scene, as `self_attention.py` does.
- GIFs have no sound, so a short caption at the bottom of the frame does the narrating. Keep captions under about eight words.
- Motion must carry the explanation. If a labelled still picture would do, make it a diagram and add it to [PLAN-diagrams.md](PLAN-diagrams.md).

Form:

- 12 to 25 seconds per loop, 800 x 450 pixels, 20 frames per second.
- Aim for under 2 MB per GIF.
- The last frame equals the first frame, so the loop has no visible jump. `LoopScene` in [common/style.py](common/style.py) handles this.
- Dark background with one shared palette. Each colour keeps one meaning across the whole corpus:

| Colour | Name in `palette.py` | Meaning |
|---|---|---|
| Blue | `PRIMARY` | The thing being explained |
| Green | `GOOD` | Kept, cached, reused, the fast path |
| Red | `BAD` | Wasted work, conflicts, the slow path |
| Yellow | `HOT` | Happening right now. In a diagram, the one thing the caption is about |
| Violet | `VIOLET` | An extra category, when four are needed |
| Grey | `MUTED` | Idle or background detail |

- Monospace text only, at size 20 or larger, because proportional fonts space badly in Manim at small sizes.

Embedding in a note:

- Place the GIF directly after the section it illustrates.
- Use a relative link, descriptive alt text, and a one-paragraph caption that starts with "Animation:" and links to the source file.

```
![Animation: generating four tokens with and without a KV cache](../../visuals/gifs/hardware-engineering/02-inference-optimisation/kv-caching-with-vs-without.gif)

Animation: what the picture shows, in one or two sentences. Source: [kv_caching.py](../../visuals/src/hardware-engineering/02-inference-optimisation/kv_caching.py).
```

## Adding an animation

1. Pick an entry from [PLAN-hardware.md](PLAN-hardware.md) or [PLAN-theory.md](PLAN-theory.md) and re-read the section of the note it illustrates.
2. Write the caption sequence first. Each caption is one beat of the animation.
3. Create or extend the source file under `src/`, with a scene class that subclasses `LoopScene`:

```python
from common.style import *

class MyScene(LoopScene):
    def construct(self):
        self.add(...)             # the opening picture
        self.mark_loop_start()
        self.say("First caption")
        self.play(...)
        self.loop_back()          # hold, then return to the opening picture
```

4. Add an entry to `manifest.json` with its plan number, or find the one already there. Theory animations are listed in advance with the status `planned`; `--all` skips those.
5. Render with `--draft`, look at the frames, fix layout and timing, then render without `--draft`.
6. Check the result: text is readable, nothing is clipped at the edges, the loop is seamless, and the file is under 2 MB.
7. Embed it in the note and mark it done in the plan and in `manifest.json`.

## Adding a diagram

1. Choose a place that passes [the test](PLAN-diagrams.md#how-places-were-chosen). Add the diagram to the plan and to `manifest.json` with the next free number and the status `planned`. Then re-read the section of the note it illustrates.
2. Write the caption first. It says what the picture has to show, and which one thing is yellow.
3. Create or extend `src/<note's folder>/<note name with underscores>_diagrams.py`, with a function named after the id:

```python
from common.diagram import *

def my_diagram():
    page = Page(height=90)                                  # always 800 pixels wide
    first = page.box(24, 27, 160, 36, "first step")
    second = page.box(264, 27, 160, 36, "second step", color=PRIMARY)
    page.arrow([first.right, second.left])
    return page
```

4. Work out the numbers in the code, with the note's own formula, and use `assert` to check them against the ones the note prints. See `training_memory_accounting_diagrams.py`.
5. Draw it with `--png` and `--grey`, fix what is reported, and look at both pictures. Then go through the [quality checks](PLAN-diagrams.md#quality-checks-before-a-diagram-is-marked-done).
6. [Place it in the note](PLAN-diagrams.md#placing-a-diagram-in-a-note), and in every other note listed under [shared diagrams](PLAN-diagrams.md#shared-diagrams).
7. Set its status to `done` in `manifest.json`, update the counts in the plan, and redraw the overview sheets with `draw.py --overview`.

## Things that spoil a diagram

Lessons from drawing them:

- **A line through a label.** Pass `backed=True` to `text`, which clears the space behind the words. `seven_billion_budget` does this where the 80 GB line meets the names of the bars.
- **A pale line over a bright bar.** It disappears. Draw that stretch again in the background colour, as `seven_billion_budget` does.
- **Wires that cross.** Send the outermost wire deepest and furthest, and the innermost one the shortest way. They then nest inside each other, as in `hbm_cross_section`.
- **A name that is too wide for its cell.** Break it over two lines with `\n`, as `template_and_loss_mask` does with the special tokens. Smaller text is not an option: 14 pixels is the least allowed.
- **A highlight with an edge.** Words may not cross the edge of a box, so the check reports them. `wash` fills an area that has no edge, and words may sit on it. See `one_edit_three_scores`.
- **A share that jumps from one column to the next.** Join the two ends with `ribbon`, which keeps the same height all the way. The reader can then follow it, as in `mask_distortion`.
- **Hundreds of separate lines.** They make the file large. `rules` draws them as one shape, as `occupancy_limits` does.
- **A colour that carries the meaning alone.** Look at the grey copy. Every coloured part needs a word, a position or a shape that says the same thing.
- **A curve drawn from rounded numbers.** Run the note's code again and plot the exact values. `reliability_diagram` uses the note's random seed, so its points are the ones behind the note's table.
- **A lucky draw.** One run of a simulation can show something rare. Try many seeds, and write in the source file how typical the chosen run is. See `_generations` in `distillation_and_synthetic_data_diagrams.py`.
- **The words after the picture.** A sentence that starts with "that page" or "this" may now follow a picture and not the thing it meant. Read on past the picture, and name the thing again where needed.

## Things that break the loop

Lessons from the scenes built so far:

- **Add updaters after `mark_loop_start()` and clear them before `loop_back()`.** The opening picture is saved without them, so it can be restored cleanly. See `quantisation.py`, where three value trackers drive the dots and the grid.
- **Do not fade an `always_redraw` object in or out.** It is rebuilt every frame, which the fade cannot follow. Add and remove it between animations instead, as `flash_attention.py` does with the dashed line.
- **Bring trackers back to their starting values before the loop ends.** Otherwise the restored picture and the tracker-driven picture disagree.
- **Numbers that change width should be re-anchored every frame.** Pair `ChangeDecimalToValue` with an `UpdateFromFunc` that keeps the left edge fixed, as the counters do.
- **Freeze redrawn objects before `loop_back()`.** Text and bars that are rebuilt every frame should have their updaters cleared once the motion ends, so the closing fade sees ordinary objects. See the percentage and the bar in `gpu_architecture_and_roofline.py`.
- **Keep a number that changes out of the opening picture's moving parts.** Restoring a counter after `set_value` can leave it a pixel away from where it started. Hide the opening number and show a fresh one for each new value, as `graph_compilation_and_operator_fusion.py` does, or create the counter after `mark_loop_start()`.
- **Rebuild changing text with `become`, anchored on one edge.** For a readout driven by a tracker, give the text an updater that builds a fresh one at the same right or left edge each frame. See the four readouts in `inference_arithmetic.py`.
- **Do not nest `Succession` inside `LaggedStart` for objects that enter and then move.** The later steps can start from the wrong place. Use two flat phases, fade in and then move, as `cluster_networking.py` does.
- **A group rebuilt from a tracker needs a member that is always there.** When bars grow from nothing, the group is empty on the first frame, so keep one invisible shape in it. Clear the updater once the motion ends. See the three timelines in `checkpointing_and_fault_tolerance.py`.
- **Keep a label out of the way of anything drawn later.** A cut line or a route drawn through the middle of a box will strike through a label centred there. Put the label above the box or to one side, as `interconnects.py` and the second scene of `tensor_pipeline_and_expert_parallelism.py` do.
- **Never `FadeOut` an object from the opening picture.** A removed object pops back when the loop restores. Take its opacity to zero with `.animate.set_opacity(0)` instead, as `fine_tuning_and_peft.py` does with the lock.
- **Put lone punctuation on a shared baseline.** Manim centres text by its outline, so a quote mark alone in a box sinks to the middle and an underscore rises to it. Build the text with a letter in front and drop the letter. See `on_line` in `structured_output_and_constrained_decoding.py`.
- **A grid that changes colour all at once is costly.** Every in-between frame redraws every cell. Keep those transitions to four or five frames, hold the result with a `wait`, and go straight from one state to the next where the step in between adds nothing. This took the constrained-decoding GIF from 3.1 MB to 1.7 MB.
- **Resizable bars are in `Bars`.** The class in `common/style.py` draws a row or a column of labelled bars and resizes them together. See `decoding_and_sampling.py`.
- **Shaded cells are in `shade` and `strip`.** `shade` in `common/style.py` turns a value into a colour between dark blue and the main blue, and `strip` draws a vector as a row of such cells. See `embeddings_and_unembedding.py`.
- **Do not name a constant `LEFT`, `RIGHT`, `UP` or `DOWN`.** Scenes import everything from `common/style.py`, which includes Manim's direction vectors. A module constant with one of those names replaces the vector and breaks every `aligned_edge=LEFT` after it. Use a name such as `BAR_LEFT`.
- **A frame number is not a time.** The finished GIF merges identical frames into one longer frame, so frame 100 is not at 5 seconds. When pulling stills out to check a scene, pick them by time.
- **Check that a label fits before drawing it.** A label on an arrow between two columns can be wider than the arrow. Compare its width with the space and fail early, as `message` does in `tool_use_and_function_calling.py`. At the smallest text size a character is about 0.17 units wide.
- **Check an illustrative ending against the numbers.** A sketch can promise an effect that the note's example does not show. Compute the result first and assert it, as the kept sets are in `decoding_and_sampling.py`.
- **Give an opening object its starting look before `mark_loop_start()`.** A label dimmed after that call is restored at full strength, so the last frame no longer matches the first. Set the opacity first, as `catastrophic_forgetting.py` does with its second phase label.
- **Dim a region with a veil, not by changing opacity.** Setting the opacity of a group also sets the fill of every box in it, so bringing the group back fills the boxes in solid. A rectangle in the background colour laid over the region dims it and lifts off cleanly. See `jailbreaks_and_prompt_injection.py`.
- **Draw an arrowhead as its own shape when the arrow will be dimmed.** Changing the opacity of a curved arrow fills the space under the curve. Fade the stroke and the head separately, as `dim` does in `attribution_graphs.py`.
- **Stretch the time axis when a curve settles early.** A loss that reaches zero in 50 of 2,000 steps is a vertical line on an even axis. Use a square-root axis and label its ticks, as `catastrophic_forgetting.py` does.
- **Keep live numbers in a fixed column.** A readout that follows the end of a growing bar crosses guide lines and other labels. Park it at one edge of the frame, as `context_engineering_and_memory.py` does.
- **Draw ticks and crosses as shapes, not as text.** Symbols such as a tick mark are missing from some monospace fonts, so they would differ between machines.
