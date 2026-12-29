# Animations

Short, silent, endlessly looping animations in the style of 3Blue1Brown, made with [Manim Community Edition](https://www.manim.community/) and embedded in the concept notes as GIFs.

- [PLAN.md](PLAN.md) lists every planned animation, the note it belongs to and its status.
- Everything needed to rebuild a GIF lives in this folder.

## Layout

```
animations/
  README.md        This file
  PLAN.md          Which animations exist or are planned, and where they go
  manifest.json    Machine-readable list: id, source file, scene class, GIF path, note
  render.py        Renders one or all animations to looping GIFs
  requirements.txt Python dependency (Manim)
  common/
    style.py       Shared colours, font, helpers and the LoopScene base class
  src/             Manim source, mirroring the corpus folders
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
    ...
  gifs/            Rendered GIFs, mirroring the corpus folders
    hardware-engineering/02-inference-optimisation/kv-caching-with-vs-without.gif
    hardware-engineering/02-inference-optimisation/batching-static-vs-continuous.gif
    hardware-engineering/03-gpu-kernels/swizzle-xor-rows.gif
    ...
```

One source file per note. A note with two animations has two scene classes in the same file.

## Rendering

Requirements:

- Python 3.10 or newer, then `pip install -r animations/requirements.txt`.
- [ffmpeg](https://ffmpeg.org/download.html) on the path.
- A LaTeX distribution, needed only by scenes that show equations: [MiKTeX](https://miktex.org/download) on Windows, MacTeX on macOS, `texlive-latex-extra` on Linux.
- Optional: [gifsicle](https://www.lcdf.org/gifsicle/), which makes the GIFs a little smaller.

Manim's own [installation guide](https://docs.manim.community/en/stable/installation.html) covers each operating system.

Commands, run from the corpus root:

```
python animations/render.py --list                          # what exists
python animations/render.py kv-caching-with-vs-without      # one animation
python animations/render.py --all                           # everything
python animations/render.py kv-caching-with-vs-without --draft --keep-mp4
```

What `render.py` does:

1. Manim renders the scene at 1600 x 900 and 20 frames per second into a temporary folder, as a lossless video.
2. ffmpeg scales it to 800 x 450 and converts it to a GIF with a palette chosen for that animation, set to repeat forever.
3. gifsicle, if installed, compresses the GIF.
4. Only the GIF is kept.

The video in step 1 is lossless on purpose. An ordinary MP4 adds faint noise to every frame, which stops the GIF from reusing unchanged pixels. For the first animation that made the file 2.8 MB instead of 1.1 MB.

## Conventions

Content:

- One idea per animation. If a note needs two ideas shown, it gets two animations.
- Use the same numbers and names as the note's worked example, so the picture and the text agree.
- GIFs have no sound, so a short caption at the bottom of the frame does the narrating. Keep captions under about eight words.
- Motion must carry the explanation. If a labelled still picture would do, it does not belong here.

Form:

- 12 to 25 seconds per loop, 800 x 450 pixels, 20 frames per second.
- Aim for under 2 MB per GIF.
- The last frame equals the first frame, so the loop has no visible jump. `LoopScene` in [common/style.py](common/style.py) handles this.
- Dark background with one shared palette. Each colour keeps one meaning across the whole corpus:

| Colour | Name in `style.py` | Meaning |
|---|---|---|
| Blue | `PRIMARY` | The thing being explained |
| Green | `GOOD` | Kept, cached, reused, the fast path |
| Red | `BAD` | Wasted work, conflicts, the slow path |
| Yellow | `HOT` | Happening right now |
| Grey | `MUTED` | Idle or background detail |

- Monospace text only, at size 20 or larger, because proportional fonts space badly in Manim at small sizes.

Embedding in a note:

- Place the GIF directly after the section it illustrates.
- Use a relative link, descriptive alt text, and a one-paragraph caption that starts with "Animation:" and links to the source file.

```
![Animation: generating four tokens with and without a KV cache](../../animations/gifs/hardware-engineering/02-inference-optimisation/kv-caching-with-vs-without.gif)

Animation: what the picture shows, in one or two sentences. Source: [kv_caching.py](../../animations/src/hardware-engineering/02-inference-optimisation/kv_caching.py).
```

## Adding an animation

1. Pick an entry from [PLAN.md](PLAN.md) and re-read the section of the note it illustrates.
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

4. Add an entry to `manifest.json`.
5. Render with `--draft`, look at the frames, fix layout and timing, then render without `--draft`.
6. Check the result: text is readable, nothing is clipped at the edges, the loop is seamless, and the file is under 2 MB.
7. Embed it in the note and mark it done in [PLAN.md](PLAN.md) and `manifest.json`.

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
- **Draw ticks and crosses as shapes, not as text.** Symbols such as a tick mark are missing from some monospace fonts, so they would differ between machines.
