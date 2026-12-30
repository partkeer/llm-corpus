# Animation plan: theory track

Last updated: 29 December 2026

This file lists the animations planned for the theory track, the note each one belongs to, and its status. The hardware-engineering track has its own plan in [PLAN-hardware.md](PLAN-hardware.md), and all 34 of its animations are built.

See [README.md](README.md) for how animations are built, rendered and embedded. Still pictures for both tracks are listed in [PLAN-diagrams.md](PLAN-diagrams.md).

## How animations were chosen

The test is the same one used for the hardware track. An animation earns its place only when motion is the explanation.

- **Animate** when something unfolds in steps, when two methods run side by side, or when data moves between places. Examples: scores turning into attention weights, a distribution changing shape as temperature moves, a token being appended and fed back in.
- **Leave static** when the idea is a table, a ranking, a statistic, or a single labelled picture. Motion would add nothing and would distract.

By that test, 36 of the 53 theory notes get at least one animation. The other 17 are listed at the end with the reason.

Two things differ from the hardware track:

- **More of the theory is arithmetic on small arrays.** Many animations show a grid of numbers or a row of bars changing, not boxes moving between devices. Two shared building blocks cover most of them (see [Shared building blocks](#shared-building-blocks)).
- **The evaluation folder gets none.** Its four notes are about statistics and study design. Their content is tables and intervals, which are better read than watched.

Numbering: theory animations are numbered T1 to T38 and hardware animations H1 to H34, so a number always says which track it belongs to.

## Status key

- **Done**: rendered, checked and embedded in the note.
- **Planned**: not yet made.

## Summary

| Tier | What it holds | Animations | Notes covered |
|---|---|---|---|
| 1 | Core mechanisms that are hard to follow without motion | 12 | 12 |
| 2 | Strong second-wave candidates | 14 | 14 |
| 3 | Useful but optional | 12 | 12 |
| Total | | 38 | 36 (two notes appear in two tiers) |

Progress: 38 of 38 done. Batches A to D finished tier 1 (T1 to T12), batches E and F finished tier 2 (T13 to T26), and batch G finished tier 3 (T27 to T38). Every animation planned for the theory track is built and embedded. T4, the pilot, set the look for grids of numbers in this track.

Coverage by folder:

| Folder | Notes | Notes with an animation | Animations |
|---|---|---|---|
| 01 Foundations | 5 | 4 | T1, T2, T13, T14 |
| 02 Architecture | 12 | 11 | T3, T4, T5, T15, T16, T17, T18, T27, T28, T29, T30, T31 |
| 03 Training | 12 | 8 | T6, T7, T19, T20, T21, T32, T33, T34 |
| 04 Generation | 5 | 4 | T8, T9, T10, T22, T35 |
| 05 Capabilities | 6 | 3 | T23, T24, T36 |
| 06 Interpretability | 5 | 4 | T11, T12, T25, T37 |
| 07 Evaluation | 4 | 0 | none |
| 08 Safety | 4 | 2 | T26, T38 |

Build order followed: tier 1 in batches A to D, then tier 2 in batches E and F, then tier 3 in batch G.

| Batch | Theme | Animations |
|---|---|---|
| A | Inside the transformer | T4 (pilot), T3, T5: done |
| B | From text to a training signal | T1, T2, T6: done |
| C | Generation | T8, T9, T10: done |
| D | Adapting and looking inside | T7, T11, T12: done |
| E | Tier 2, foundations, architecture and training | T13 to T21: done |
| F | Tier 2, generation, capabilities, interpretability and safety | T22 to T26: done |
| G | Tier 3 | T27 to T38: done |

Batch A comes first because every later note leans on attention. Batch C is the best follow-up for a reader who cares most about inference, since it joins up with the hardware animations on KV caching and speculative decoding.

---

## Tier 1: core mechanisms

### T1. Byte-pair encoding: merging the most frequent pair

- **Status**: Done
- **Note**: [Tokenisation](../theory/01-foundations/tokenisation.md), after the worked table in "How byte-pair encoding (BPE) works"
- **Id**: `bpe-merges`
- **Point to land**: the tokeniser is built by repeatedly gluing together the most frequent neighbouring pair; useful pieces such as `est` appear without anyone defining them.
- **Storyboard**:
  1. The four training words as rows of single-letter boxes, each with its count: `low` ×6, `lowest` ×2, `widest` ×3, `oldest` ×4.
  2. Every `e s` pair lights up yellow and a tally reads 9. The pairs snap together into one `es` box, and `es` joins a growing vocabulary list on the right.
  3. The same beat three more times, faster: `es` + `t` (9) gives `est`, `l` + `o` (8) gives `lo`, `lo` + `w` (8) gives `low`.
  4. The `lowest` row is left as two boxes, `low` and `est`, in green.
- **Note on numbers**: the pair counts 9, 9, 8, 8 and the merge order are the note's table.
- **As built**: as storyboarded. Each tally is written as a sum of word counts (2 + 3 + 4 = 9), which shows that a pair's count is weighted by how often its words occur. The scene works the counts out from the words and checks them against the note's table.

### T2. One pass, five predictions: the shifted targets

- **Status**: Done
- **Note**: [Language modelling objective](../theory/01-foundations/language-modelling-objective.md), after "One sequence gives many training examples"
- **Id**: `next-token-shifted-targets`
- **Point to land**: the targets are the inputs moved along by one, so a single pass through the model yields a prediction, and a loss, at every position.
- **Storyboard**:
  1. One row of six tokens: "The cat sat on the mat".
  2. The row splits into two: inputs (the first five) and targets (the last five). The targets slide one place left, so each target sits above the input that must predict it.
  3. A causal wedge sweeps across: position 1 sees only "The", position 3 sees "The cat sat". All five wedges are shown at once, to make the point that this is one pass.
  4. Under each position a small bar shows the probability given to the correct token, and the loss −ln p drops out beneath it.
  5. The losses slide together into one average.
- **Note on numbers**: the note prints five predictions for this sentence but gives probabilities for a separate four-position example (0.50, 0.25, 0.10, 0.80, giving losses 0.693, 1.386, 2.303, 0.223 and a mean of 1.151). Beats 4 and 5 therefore show bars without numbers; see "As built".
- **Also linked from**: [Autoregressive generation loop](../theory/04-generation/autoregressive-generation-loop.md), "Training and generation are different procedures".
- **As built**: the open point is settled by showing no numbers. Each position has a blue bar for the probability given to its target and a red bar for the loss, and the five red bars merge into one average bar. The heights are illustrative (0.50, 0.25, 0.10, 0.80, 0.40) and the note's caption says so; the note's worked numbers stay in its next section. The causal wedge is drawn as lines from the visible inputs into the model, first for position 3 alone and then for all five.

### T3. A forward pass: from token ids to next-token probabilities

- **Status**: Done
- **Note**: [Transformer overview](../theory/02-architecture/transformer-overview.md), after "Step by step, with shapes"
- **Id**: `transformer-forward-pass`
- **Point to land**: the stack is one repeated block; attention is the only place where positions exchange information, the feed-forward layer works on each position alone, and the shape stays T × D until the very end.
- **Storyboard**:
  1. Four token ids along the bottom. Each picks a row out of an embedding table and becomes a vertical strip of D cells. A label reads "T × D".
  2. The strips rise into a block. In the attention half, arcs run from earlier strips to later ones. In the feed-forward half, each strip pulses on its own with no arcs.
  3. A "× L" counter ticks as the same block is replayed twice more, quickly. The label "T × D" never changes.
  4. The last strip passes through the unembedding and fans out into a row of vocabulary bars, labelled "T × V". The tallest bar is the next token.
- **Reuses**: the attention arcs set up T4 and the adding-back set up T15; this animation shows neither in detail.
- **As built**: the model is drawn on the left as a stack read from bottom to top (embed, three pairs of attention and feed-forward, unembed) and the current row lights up, which replaces the "× L" counter. The T × D table stays in one place (T = 4, D = 6) and only its shades change. Only the last token's vector is unembedded, into seven bars; the caption in the note says that every position is treated the same way. Shades and bar heights are illustrative.

### T4. Self-attention: score, mask, normalise, blend

- **Status**: Done (pilot)
- **Note**: [Self-attention](../theory/02-architecture/self-attention.md), after "A runnable example"
- **Id**: `self-attention-score-mask-blend`
- **Point to land**: attention is a table of scores, one row per token; the mask removes the future, softmax turns each row into weights that sum to 1, and each token's output is that weighted mix of value vectors.
- **Storyboard**:
  1. Four tokens down the left as queries and the same four along the top as keys, with an empty 4 × 4 grid between them.
  2. Score: the grid fills row by row with the scaled dot products from the note's example.
  3. Mask: the upper-right triangle turns red and each score there becomes `-inf`, as in the note's code.
  4. Normalise: each row turns into weights, shown as numbers and as the depth of blue in the cell, with "= 1" beside each row. The grid ends as the note's printed matrix: 1.00 / 0.39, 0.61 / 0.34, 0.33, 0.33 / 0.08, 0.40, 0.29, 0.22.
  5. Blend: the last row is picked out and the others dim. Four value vectors appear as strips of eight cells, each marked with its weight: 0.08, 0.40, 0.29, 0.22. Each strip is squashed to that fraction of its height, and because the weights sum to 1 the four slices stack into exactly one strip, the output for the last token.
- **Note on numbers**: the weights are the note's output. The scores before masking and the value vectors are not printed in the note; the scene runs the note's own code with the same seed to get them. The token names "The cat sat on" are labels for the four rows of random input, so the pattern of weights carries no meaning.
- **Related**: hardware animation H5, `flash-attention-tiles`, computes the same table in tiles.

### T5. RoPE: position as rotation

- **Status**: Done
- **Note**: [Positional encoding](../theory/02-architecture/positional-encoding.md), after the worked table in "Method 3: rotary position embedding (RoPE)"
- **Id**: `rope-rotation`
- **Point to land**: each token's vector is turned by an angle set by its position, so the angle between a query and a key depends only on how far apart they are, not on where they sit.
- **Storyboard**:
  1. A unit circle with two arrows on it: a query in blue and a key in green, both starting on the same line.
  2. The query is at position 5 and turns by 0.5 rad. The key is at position 2 and turns by 0.2 rad. The wedge between them is marked 0.3 rad.
  3. Both positions slide up by 100. The arrows spin round the circle together, to 10.5 rad and 10.2 rad. The wedge between them does not change: still 0.3 rad.
  4. A readout "distance 3 → 0.3 rad" stays fixed through the spin, while the two position counters run.
  5. A second, slower pair of arrows appears faintly beside the first, to show that other pairs of dimensions turn at other speeds.
- **Note on numbers**: θ = 0.1 and both rows of the note's table.
- **As built**: as storyboarded, with a readout of position and angle for the query and the key, and the 0.3 rad wedge drawn in yellow. The second pair of dimensions is a small dial that is present from the start and turns at half the speed (a value chosen for the drawing), so the difference in speed is seen during the spin. The arrows wind back to position 0 at the end to close the loop.

### T6. Backpropagation: the chain rule on a small graph

- **Status**: Done
- **Note**: [Backpropagation](../theory/03-training/backpropagation.md), after "The chain rule on a graph"
- **Id**: `backprop-chain-rule-graph`
- **Point to land**: values flow forwards and sensitivities flow backwards; each gate needs only its own local rule, multiplying the signal that arrives from above and passing it down.
- **Storyboard**:
  1. The graph for f = (x + y) · z: three inputs, an add gate, a multiply gate, one output.
  2. Forward pass in blue: x = −2 and y = 5 meet at the add gate to give q = 3; q and z = −4 meet at the multiply gate to give f = −12.
  3. Backward pass in yellow, starting from 1 at the output. The multiply gate sends each input the signal times the other input's value: −4 to q, 3 to z.
  4. The add gate copies its incoming signal unchanged to both inputs: −4 to x and −4 to y.
  5. The add gate is held in view with the caption "an add passes the gradient straight through", which is the reason residual connections train well.
- **Note on numbers**: all values and gradients are the note's.
- **Also linked from**: [Normalisation and residuals](../theory/02-architecture/normalisation-and-residuals.md), where the add gate's rule explains the skip path.
- **As built**: as storyboarded, with values above each wire in blue and gradients below it in yellow. The multiply gate's two products are written out (1 × (−4) and 1 × 3) before they become −4 and 3. The link from Normalisation and residuals is a new sentence in "The fix".

### T7. LoRA: a low-rank side path

- **Status**: Done
- **Note**: [Fine-tuning and PEFT](../theory/03-training/fine-tuning-and-peft.md), in "LoRA, step by step", after "The details that make it work"
- **Id**: `lora-low-rank-update`
- **Point to land**: the big matrix stays frozen; all the learning happens in two thin matrices beside it, which start as a no-op and can be folded back in when training ends.
- **Storyboard**:
  1. A large square W0, 512 × 512, drawn in grey with a lock. Its count reads 262,144.
  2. Beside it, a thin wide strip A (8 × 512) and a thin tall strip B (512 × 8) appear. Their count reads 8,192, which is 3.1% of the big one.
  3. An input arrow splits: one branch through W0, one through A then B. B is empty (zero), so the side branch adds nothing and the output equals the original.
  4. Training: A and B flicker yellow as they change. W0 does not change.
  5. Merge: B and A multiply out into a full-size square, which slides onto W0 and is absorbed. One matrix is left, the same size as at the start.
- **Note on numbers**: d = 512, r = 8, and the two parameter counts are the note's.
- **Related**: hardware animation H31, `lora-multiplexing`, shows many such adapters served on one base model.
- **As built**: drawn as a wiring diagram: x passes through W0 to h on the main line, and through A then B on a side path that joins at a plus sign. The lock is drawn from shapes with the word "frozen". A dot travels both paths at the start and arrives from the side path as a 0. The constant α / r is left out and the strips are thicker than true scale. The last beat relabels the square "W0 + B × A". 21.0 s.

### T8. The generation loop: predict, choose, append

- **Status**: Done
- **Note**: [Autoregressive generation loop](../theory/04-generation/autoregressive-generation-loop.md), after "The loop"
- **Id**: `generation-loop-append`
- **Point to land**: the model only ever produces scores for one next token; a separate step chooses a token, the token is appended, and the longer sequence goes back in. The text is the only thing carried from step to step.
- **Storyboard**:
  1. A row of prompt tokens on the left, a box labelled "model" in the middle, a column of vocabulary bars on the right.
  2. The row enters the model and the bars appear. A "choose" marker, drawn outside the model box, picks one bar: "sat". The token flies back and joins the end of the row.
  3. The same loop three more times, speeding up: "on", "the", "mat".
  4. The next choice is "." and then `<eos>`. The loop stops and the reason `end_turn` appears.
- **Note on numbers**: the output "sat on the mat ." and the stop reason are run 1 of the note's code.
- **Related**: hardware animation H1, `kv-caching-with-vs-without`, shows why each trip round this loop is cheap.
- **Also linked from**: [Decoding and sampling](../theory/04-generation/decoding-and-sampling.md), "The generation loop".
- **As built**: the prompt is "the dog" and the vocabulary column shows all ten tokens of the note's toy model as horizontal bars. Six trips: sat, on, the, mat, ".", then `<eos>`, which stays above the choose box in red while `stop reason: end_turn` appears. The choose box carries the label "outside the model". 18.8 s.

### T9. Temperature: reshaping the distribution

- **Status**: Done
- **Note**: [Decoding and sampling](../theory/04-generation/decoding-and-sampling.md), after "Temperature"
- **Id**: `temperature-reshapes-distribution`
- **Point to land**: temperature divides the scores before softmax; turning it down piles probability onto the favourite, turning it up spreads probability into the tail. The order of the tokens never changes.
- **Storyboard**:
  1. Five bars for tokens A to E at t = 1: 0.592, 0.359, 0.029, 0.018, 0.001. A dial beside them reads t = 1.0.
  2. The dial turns down to 0.5. Bar A grows and the rest shrink. Caption: "sharper".
  3. The dial turns down towards 0. Bar A fills the whole height. Caption: "greedy".
  4. The dial turns up to 2.0. The bars level out and C, D and E become visible. Caption: "flatter".
  5. A few random draws land on the bars at t = 2, including one on a tail token, in red.
- **Note on numbers**: the logits [4.0, 3.5, 1.0, 0.5, −2.0] and the t = 1 row are the note's. The bars at other temperatures are computed from the same logits by the same formula; the note describes them in words but does not print them.
- **Also linked from**: [Probability essentials](../theory/01-foundations/probability-essentials.md), "Step 1: softmax turns scores into probabilities"; [Distillation and synthetic data](../theory/03-training/distillation-and-synthetic-data.md), "Temperature: making the hints visible".
- **As built**: a slider replaces the dial, with a readout of t and the formula above it. The probabilities are printed above the bars and follow the slider. Stops at t = 0.5, 0.05 (shown as "near 0"), and 2, where eight draws fall as dots under the bars and the one on token C is red. The last caption states that the order never changes. 19.5 s.

### T10. Constrained decoding: masking the tokens that would break the format

- **Status**: Done
- **Note**: [Structured output and constrained decoding](../theory/04-generation/structured-output-and-constrained-decoding.md), after "The key idea: mask the logits"
- **Id**: `constrained-decoding-mask`
- **Point to land**: at every step a state machine says which tokens keep the output valid; every other token's score is set to minus infinity before sampling, so the model cannot leave the format.
- **Storyboard**:
  1. Along the top, the target format `{"age": N}` drawn as a chain of states with a marker on state 0. Below, a row of vocabulary bars with ordinary scores. Below that, an empty output line.
  2. State 0: all bars except `{` and `{"` turn red and drop to nothing. One of the two green bars is sampled and written to the output line. The marker moves on.
  3. The fixed text `"age": ` is written quickly, one allowed token per state.
  4. State 8: the digits 1 to 9 are green, 0 is red. A digit is sampled.
  5. State 9: digits, `}`, and the multi-character tokens `7}` and `42` are green. The marker jumps two states when a two-character token is chosen.
  6. The output line reads `{"age": 938}` and a tally shows 1000 of 1000 valid, against 0 of 1000 without the mask.
- **Note on numbers**: the allowed sets for states 0 and 9, the first output and both tallies are the note's.
- **Related**: this is the animation the hardware plan deferred from [Cost of constrained decoding](../hardware-engineering/02-inference-optimisation/cost-of-constrained-decoding.md); that note will link here.
- **As built**: the vocabulary is a grid of 33 chips rather than a row of bars, because 33 labelled bars do not fit; the shade of a chip stands for its score. The states, vocabulary and random scores are the note's code run with its seed, so the trace is real: `{"`, `age`, `": `, `9`, `3`, `8`, `}`, `<eos>`. Step 5 of the storyboard changed as a result: in this run state 9 samples a single digit, and the two-state jump is shown at state 0 instead (`{"`). State 8 allows `7}`, `42` and `100` as well as 1 to 9, which the storyboard had left out. 22.7 s.

### T11. An induction circuit: two heads working through the stream

- **Status**: Done
- **Note**: [Residual stream and circuits](../theory/06-interpretability/residual-stream-and-circuits.md), after "Worked example: an induction circuit built by hand"
- **Id**: `induction-circuit-two-heads`
- **Point to land**: one head leaves a note in the stream ("my previous token was…") and a later head reads it; neither does anything useful alone, and switching off the first breaks the second.
- **Storyboard**:
  1. Six tokens in a row: `<bos> the dog sat on the`. Under each, a strip with four labelled regions: TOK, POS, PREV, OUT. Only TOK and POS are filled.
  2. Head 1: every position draws an arc to the one before it, and PREV fills in. Under "dog", PREV now reads "the".
  3. Head 2: the last "the" asks "whose previous token was `the`?". Its arc lands on "dog" with weight 1.0, and "dog" is written into OUT at the last position.
  4. Two bars for the final logits: cat 2.00 from the direct path, dog 5.00 from head 2. The prediction is "dog".
  5. Head 1 is crossed out. PREV empties, head 2's arc falls back to `<bos>`, the dog bar drops to 0.00 and the prediction becomes "cat".
- **Note on numbers**: the prompt, the attention weight, both logit tables and the ablation result are the note's.
- **Also linked from**: [In-context learning and prompting](../theory/05-capabilities/in-context-learning-and-prompting.md), "Attention can copy patterns: induction heads"; [Attention head roles](../theory/06-interpretability/attention-head-roles.md), "Worked example: scoring six heads".
- **As built**: the two heads are named along the top by what they do to the stream ("head 1: writes PREV", "head 2: reads PREV, writes OUT"), and head 1 is struck through when it is switched off. Head 1's arcs fade before head 2's arc is drawn, to keep the top row clear. PREV stays empty under the first "the", because the model writes nothing for `<bos>`. The scene runs the note's code and checks every value it draws against it. 19.6 s.

### T12. Superposition: more features than dimensions

- **Status**: Done
- **Note**: [Superposition and sparse autoencoders](../theory/06-interpretability/superposition-and-sparse-autoencoders.md), after "What the toy models showed"
- **Id**: `superposition-five-features-two-dims`
- **Point to land**: when features are rarely active together, a model can pack more of them into a layer than it has dimensions, by giving them directions that are only almost perpendicular; the price is a little interference.
- **Storyboard**:
  1. A 2D plane and five features waiting in a list. A dial reads "dense: features often active together".
  2. Dense: two features take the two perpendicular axes. The other three stay at the origin, not represented.
  3. The dial turns to "sparse". The three missing features grow out of the origin and all five spread into a pentagon.
  4. One feature is switched on. Its arrow lights up, and faint shadows fall on its two neighbours: the interference.
  5. Two neighbouring features are switched on together and the shadows overlap in red. Caption: "rare when features are sparse".
- **Note on numbers**: the note describes this result of the toy-models paper in words (pentagons are named) but has no worked numbers for it; its own worked example is a sparse autoencoder on 40 features in 20 dimensions. The animation uses the paper's five-features-in-two-dimensions setting and shows no numbers. When it is built, the note gains one or two sentences describing that setting so that the picture and the text agree.
- **As built**: a two-position switch (dense, sparse) replaces the dial, and the five features are a numbered list beside the plane. The shadows are to scale: the active arrow projected onto its neighbour (cos 72°, about 0.31). With two neighbours on, the overlap is drawn as a red extension beyond each arrow's tip, meaning its readout is too large. The paper's middle step, four features as two opposite pairs, is skipped. The note gained three sentences describing the setting. 18.7 s.

---

## Tier 2: strong candidates

| # | Id | Note and section | Point to land | Sketch | Status |
|---|---|---|---|---|---|
| T13 | `embedding-lookup-and-unembed` | [Embeddings and unembedding](../theory/01-foundations/embeddings-and-unembedding.md), after "Weight tying" | Going in, a token id picks one row of a table; coming out, the final vector is compared with every row of a table; tying means it is the same table | A V × D table. A token id slides down the side and one row lifts out as the input vector. At the other end, a vector h is dotted against every row to give one logit per row, and the row pointing the same way as h scores highest. The two tables slide together into one | Done |
| T14 | `seq2seq-bottleneck-to-attention` | [Before transformers](../theory/01-foundations/before-transformers.md), after "Stage 5: attention, added to RNNs" | The early encoder-decoder squeezed a whole sentence through one vector; attention let the decoder look back at every source word instead | Top: source words feed an encoder one at a time and every state is discarded except the last, a single box that the decoder must write from; the box turns red as the sentence grows. Bottom: the states are kept, and for each output word a set of weights over them is drawn and blended into a context vector | Done |
| T15 | `residual-stream-read-write` | [Normalisation and residuals](../theory/02-architecture/normalisation-and-residuals.md), after "The residual stream view". Also linked from [Residual stream and circuits](../theory/06-interpretability/residual-stream-and-circuits.md) | Blocks do not replace the token's vector; each reads it, computes something and adds its result back, so later blocks see the sum of everything so far | One token's stream as a vertical track. An attention block taps the track, computes, and its output joins the track at a plus sign; then a feed-forward block does the same. The track's colour bands stack up, one per write. Then a gradient pulse runs back down the track, passing every plus sign unchanged | Done |
| T16 | `mask-full-vs-causal` | [Encoder, decoder and encoder-decoder models](../theory/02-architecture/encoder-decoder-models.md), after "Seeing the difference in code" | The one real difference between an encoder and a decoder is which positions may see which; change the last token and an encoder's outputs all change, a decoder's only the last | Two 5 × 5 masks side by side, full and lower-triangular, each above a row of five outputs. The last input token is swapped. On the left all five outputs flash (1 1 1 1 1); on the right only the last (0 0 0 0 1). The four unchanged outputs turn green: this is what a KV cache stores | Done |
| T17 | `moe-top-k-routing` | [Mixture of experts](../theory/02-architecture/mixture-of-experts.md), after "How one MoE layer works, step by step" | A router scores every expert for each token but only the best few are run, so most of the layer's weights sit idle on any one token | Eight expert boxes. A token arrives, eight router scores appear, the top two light up and the other six stay grey. A softmax over the two gives gate values; the two outputs are blended. More tokens follow quickly, each lighting a different pair, while a load count per expert fills in. A readout: 46.7B total, 12.9B active | Done |
| T18 | `softmax-budget-dilution` | [Context window behaviour](../theory/02-architecture/context-window-behaviour.md), after "The softmax has a fixed budget" | Attention weights must sum to 1, so filler dilutes the relevant token slowly, while a few near-rivals take large bites | One bar of total length 1, with the needle's share in blue. Filler grows from 1,000 to 1,000,000 tokens and the share shrinks: 0.931, 0.572, 0.118, 0.013. Reset to 10,000 filler; rivals scoring 9 are added one at a time and the share drops faster: 0.572, 0.472, 0.310, 0.131 for 0, 1, 4, 16 rivals | Done |
| T19 | `signal-through-50-layers` | [Initialisation and stability](../theory/03-training/initialisation-and-stability.md), after "Seeing it happen". Also linked from [Backpropagation](../theory/03-training/backpropagation.md), "Vanishing and exploding gradients", and [Before transformers](../theory/01-foundations/before-transformers.md), "Problem 1" | A signal passing through many layers is multiplied each time; slightly too small a starting scale and it dies, slightly too large and it explodes | Three lanes of 50 layers on a logarithmic scale. A pulse runs along each. With multiplier 1.0 it fades to 2.72e-08; with √2 it stays near 1 (0.913); with 2.0 it blows up to 3.07e+07 and leaves the frame | Done |
| T20 | `adam-per-weight-steps` | [Optimisers and schedules](../theory/03-training/optimisers-and-schedules.md), after "Adam, one line at a time" | Plain gradient descent moves each weight in proportion to its gradient; Adam divides the gradient's size out, so every weight moves by about the learning rate | Two weights, one with gradient 100 and one with 0.001. Left, SGD: the first weight leaps off the scale and the second does not visibly move. Right, Adam: each gradient is divided by its own running size and both weights step by exactly 0.01 | Done |
| T21 | `contrastive-in-batch-negatives` | [Embedding model training](../theory/03-training/embedding-model-training.md), after "In-batch negatives: free negatives" | One batch of query–passage pairs gives a whole grid of comparisons; the diagonal is pulled up and everything else is pushed down | Eight queries down the side and eight passages along the top. The 8 × 8 similarity grid fills in one sweep. The diagonal turns green and brightens while the off-diagonal cells dim. Beside the grid, the same points in a 2D space: each query moves towards its passage and away from the others. The loss falls from ln 8 = 2.079 towards 0 | Done |
| T22 | `top-p-truncate-renormalise` | [Decoding and sampling](../theory/04-generation/decoding-and-sampling.md), after "Min-p" | Top-k, top-p and min-p all cut the tail and rescale what is left; they differ only in how the cut is placed | The five bars from T9. Top-p 0.9: a running total sweeps across the sorted bars and stops after A and B at 0.951; C, D and E turn red and vanish; A and B stretch to sum to 1. Min-p 0.1: a horizontal line at 0.0592 cuts the same three. Then the distribution flattens and the two cuts move apart, top-p letting in more than min-p | Done |
| T23 | `rag-pipeline-flow` | [Retrieval-augmented generation](../theory/05-capabilities/retrieval-augmented-generation.md), after "The pipeline at a glance" | Retrieval is two pipelines: documents are chunked, embedded and stored once; each question then pulls a few chunks through retrieve, rerank and assemble into the prompt | Top lane, offline: a document splits into chunks, each chunk becomes a dot in a vector index. Bottom lane, online: a question becomes a dot, its nearest chunks are pulled out, a reranker reorders them and keeps the best few, and they drop into a prompt between the instructions and the question before the model answers | Done |
| T24 | `tool-call-round-trip` | [Tool use and function calling](../theory/05-capabilities/tool-use-and-function-calling.md), after "The round trip, step by step" | The model never runs anything; it writes a request, the application runs the code, and the result is sent back as more text | Three lanes: application, model, tool. A message travels application → model with the tool list attached; a tool call comes back; the application, not the model, runs the tool; the result returns to the model with the same call identifier; the final answer comes back. The loop arrow then repeats once to show an agent taking a second step | Done |
| T25 | `activation-patching-clean-to-corrupted` | [Probing, patching and steering](../theory/06-interpretability/probing-patching-and-steering.md), in "Patching", after "The method" | To find where a fact is carried, copy one activation from a run that gets the answer right into a run that gets it wrong, and see whether the answer follows | Two copies of the same network as grids of layers by positions. The clean run ends in "Paris", the corrupted run in "Rome". One cell at a time is copied from clean to corrupted. For most cells the output stays "Rome"; for one cell it flips to "Paris" and that cell stays lit. The lit cells build up into a map | Done |
| T26 | `watermark-green-list` | [Watermarking and provenance](../theory/08-safety/watermarking-and-provenance.md), after "Detection" in "How a green-list watermark works" | Each token secretly splits the vocabulary for the next one and the green part gets a small boost; a detector with the key counts greens and asks whether there are too many to be chance | Generation: the previous token is hashed, a quarter of the vocabulary bars turn green (γ = 0.25) and rise by δ = 2, a token is sampled, and the split reshuffles for the next step. Detection: a finished line of text is coloured token by token, and a z-score climbs with length past the threshold of 4: 3.6 at 25 tokens, 5.1 at 50, 7.1 at 100, 9.9 at 200 | Done |

### Tier 2 as built

Where a finished scene differs from its sketch, or adds something to it:

- **T13**: uses the note's own tables, six tokens by four numbers. A box marked "the layers" stands between the input vector and the final vector. The six logits come from the note's code, which does not print them; row 0 scores highest, with 2.60.
- **T14**: one picture that changes in place, not a top half and a bottom half. The sentence is "the black cat sleeps", written out as "le chat noir dort". The link carrying the single vector turns red; then every encoder state is kept and the weights are drawn for each output word. The weights are illustrative.
- **T15**: as sketched. A list on the left names what the stream holds after each write, and the gradient sends a copy into each block as it passes.
- **T16**: as sketched, with the outputs down the right of each grid and a "changed?" flag beside each. The scene runs the note's code and checks the two rows of flags.
- **T17**: the load is a bar per expert with a count beneath, against a dashed line for an even share. Twelve tokens are routed one at a time, then the bars jump to the note's counts for 1,000 tokens. The Mixtral figures are the last caption.
- **T18**: the bar has three slices, with the rivals' share in red. Two small tables record each result, and the last step marks 0.118 (100,000 filler tokens) beside 0.131 (16 rivals). Building it showed that the note overstated this comparison; the sentence has been corrected.
- **T19**: one logarithmic chart with three traces, not three lanes, so the three can be compared directly. Nothing leaves the frame.
- **T20**: one row per weight, with plain descent and then Adam shown on the same number lines, not side by side.
- **T21**: as sketched. The embeddings are points on a circle, a dot for a query and a ring for a passage. The loss starts at 2.04 and ends at 0.01 after gradient descent on the note's loss; the two-dimensional embeddings are illustrative.
- **T22**: the ending differs from the sketch. Top-k 2 is shown as well, and a line beside each rule records what it keeps. The sketch had top-p letting in more than min-p as the distribution flattens. That does not happen with these five tokens, because there is no long tail. Checked at every temperature from 0.5 to 6, top-p 0.9 never keeps more than min-p 0.1; where the two differ, from about 1.55 to 2 for example, it is min-p that keeps more. The scene flattens the distribution to a temperature of 1.4 and shows what is true here: top-p and min-p both widen to three tokens, and top-k stays at two. The kept sets are computed with the rules in the note's `sample_next`.
- **T23**: as sketched, with six chunks, four candidates and two kept. The index is one panel that the top lane writes to and the bottom lane reads from. The four candidates are the points nearest the question's point; the chunks, the positions and the reranker's order are illustrative.
- **T24**: a sequence diagram with the application in the middle, so that no arrow can join the model to the tool code. It uses the note's Bristol example without its deliberate first mistake: `get_weather` returns 7, `c_to_f` returns 44.6, both computed with the note's two functions. The second trip reuses the rows of the first. The call ids are illustrative; the note's script has none.
- **T25**: the grids come from a toy model defined in the source file, four rows by five positions, in which layer 2 copies the country to the last position. Two patches are shown slowly, one too late and one early enough, then the rest in a quick sweep. Four cells flip the answer: the country token at the embedding and layer 1, and the last position at layers 2 and 3. Every result is computed by patching the toy, but the toy itself is illustrative, and the scene says so on screen.
- **T26**: the green list is half the vocabulary, not a quarter, to match the note's worked example, which is where the four scores come from. The vocabulary is twelve words with illustrative probabilities. Detection shows the text as rows of squares, about 85% of them green (the share the four scores imply), above a bar for the score with the threshold of 4 marked.

---

## Tier 3: optional

| # | Id | Note and section | Point to land | Sketch | Status |
|---|---|---|---|---|---|
| T27 | `sinusoidal-clock-hands` | [Positional encoding](../theory/02-architecture/positional-encoding.md), after "Method 1: sinusoidal (absolute)" | Each pair of dimensions is a clock hand turning at its own speed, so every position has a unique set of hand angles | Four dials in a row, fastest on the left. A position counter runs and the hands turn at their different rates. The counter stops twice and the hand positions are stamped as that position's fingerprint. Second scene in the positional-encoding source file | Done |
| T28 | `feed-forward-expand-contract` | [Feed-forward and activations](../theory/02-architecture/feed-forward-and-activations.md), after "How the classic feed-forward layer works" | The feed-forward layer widens the vector, switches part of it off, and narrows it again; without the switching-off, the two matrices would collapse into one | A strip of D cells fans out to 4D, the activation greys out the negative cells, and the survivors fold back to D. Then the activation is removed and the two steps visibly merge into a single matrix | Done |
| T29 | `sliding-window-reach` | [Long-context attention variants](../theory/02-architecture/long-context-attention-variants.md), after "Move 1: local attention (sliding windows)" | Each layer sees only a short window, but stacking layers relays information further back, at a cost in reliability | A row of tokens and five stacked layers. With a window of 8, the region one token can draw on widens layer by layer: 7, 14, 21, 28, 35 tokens back. The relayed region fades with each hop, to show that the reach is a best case | Done |
| T30 | `image-patches-to-tokens` | [Multimodal architectures](../theory/02-architecture/multimodal-architectures.md), after "Building block 1: the Vision Transformer" | To a language model, an image is a few hundred extra tokens: cut it into patches, project each to the model's width, and place them beside the text | A 224 × 224 image is cut into a 16 × 16 grid of 14-pixel patches. The 256 patches peel off into a row, pass through a projector and line up in front of 12 text tokens. A counter reads 256 + 12 = 268 | Done |
| T31 | `masked-diffusion-unmasking` | [Alternative sequence models](../theory/02-architecture/alternative-sequence-models.md), in "Part B: diffusion language models", after "The core idea" | A diffusion language model fills in many positions per pass, keeping the ones it is sure of and hiding the rest again | Two rows of the same sentence, both starting hidden. The top row reveals one token per pass, left to right. The bottom row starts as all masks; each pass reveals several scattered tokens, re-masks the unsure ones, and finishes in a handful of passes. Counters: 256 passes against 12 for 256 tokens | Done |
| T32 | `chinchilla-budget-split` | [Scaling laws](../theory/03-training/scaling-laws.md), after "Worked example" | For a fixed compute budget, loss is lowest when the model-size term and the data term are about equal; too big a model on too little data wastes the budget | Two stacked bars for the two loss terms, with a slider that trades parameters for tokens. At Gopher's setting (280B parameters, 300B tokens) the terms are 0.050 and 0.132, loss 2.00. The slider moves to Chinchilla's (70B, 1.4T): 0.081 and 0.075, loss 1.97. A marker reads "20 tokens per parameter" | Done |
| T33 | `grpo-group-baseline` | [Reinforcement learning for reasoning](../theory/03-training/reinforcement-learning-for-reasoning.md), in "GRPO: the group is the baseline", after "In code" | The model answers one question several times and each answer is judged against the group's average, so a rare success earns a large push | One question fans out into eight sampled answers. Two are marked correct. The group mean is drawn as a line; the two correct answers rise to +1.73 in green and the six wrong ones sink to −0.58 in red. Then all eight are correct, every advantage is zero, and the caption reads "nothing to learn" | Done |
| T34 | `forgetting-and-replay` | [Catastrophic forgetting](../theory/03-training/catastrophic-forgetting.md), after "A minimal demonstration" | Training on a new task alone damages the old one even when the model has room for both; mixing in old examples avoids it | Two loss curves drawn over training time. Phase 1 fits task A to 0. Phase 2, B only: B falls to 0 while A climbs to 0.214. Rewind; phase 2 again with A's examples mixed in: both end at 0 | Done |
| T35 | `self-consistency-voting` | [Reasoning models and test-time compute](../theory/04-generation/reasoning-models-and-test-time-compute.md), after "Voting and verifying, simulated" | Sampling many answers and voting helps when wrong answers scatter, and hurts when one wrong answer is more popular than the right one | Two panels of tally columns, filling as samples arrive. Left, case A: the right answer has 40% and the wrong ones are spread thin, so the right column pulls ahead and accuracy climbs from 0.392 to 0.990 by 40 samples. Right, case B: one wrong answer has 45% against 30%, and the same process settles on it, accuracy falling from 0.299 to 0.140 | Done |
| T36 | `context-policies-keep-clear-compact` | [Context engineering and memory](../theory/05-capabilities/context-engineering-and-memory.md), after "Simulating the policies" | Left alone, an agent's context grows with every step; clearing old tool results or compacting to a summary turns the growth into a sawtooth | Three context-window bars filling over an 80-step run. "Keep everything" climbs to 253,850 tokens. "Clear old results" climbs to about 60,000, drops, and climbs again. "Compact" does the same with a summary block left at the bottom. Peak readouts: 253,850, 59,650, 58,550 | Done |
| T37 | `attribution-graph-intervention` | [Attribution graphs](../theory/06-interpretability/attribution-graphs.md), after "Worked example" | A graph of features explains one answer, and the explanation is tested by switching features off and on in the model itself | The graph for "the capital of the state containing Dallas": Dallas → Texas → say Austin → Austin carrying 4, and a shortcut Texas → Austin carrying 1, logit 5. "Texas" is switched off and the Austin logit falls to 0. "California" is switched on and Sacramento rises to 5 | Done |
| T38 | `prompt-injection-plan-then-execute` | [Jailbreaks and prompt injection](../theory/08-safety/jailbreaks-and-prompt-injection.md), after "A worked example" | An agent that reads untrusted text in the same context as its instructions can be steered by that text; fixing the plan before reading it removes the dangerous action by design | Top, naive agent: the user's request and an email with a planted line share one context, and a red `send_email` call leaves the agent. Bottom, plan-then-execute: the plan "read email, then summarise" is fixed first; the email is read in a quarantined call whose output is shown as plain text and never becomes a tool call | Done |

### Tier 3 as built

Where a finished scene differs from its sketch, or adds something to it:

- **T27**: as sketched. The speeds come from the note's formula with a width of 8, which is illustrative: 1, 0.1, 0.01 and 0.001 radians per position. Before the stamps, one dial shows what a pair stores, the hand's height and width. The stamps are at positions 20 and 100.
- **T28**: as sketched, with a width of 4 and a hidden width of 16 where the note quotes 512 and 2,048. The numbers in the vector and the two matrices are illustrative, from a fixed seed. The scene checks that the single merged matrix gives the same output as the two steps without the activation.
- **T29**: as sketched, following the last of 38 tokens. The reach is recomputed with the note's matrix product. The fading is five discrete bands labelled "1 hop" to "5 hops", and it is a picture of the warning, not a measurement.
- **T30**: the 256 patches become one strip of 256 slivers, not a row of squares, which would not fit. The numbers are from the note's code, which uses 14-pixel patches; the Vision Transformer section quotes 16-pixel patches and 196, and the caption says so. Each patch is 588 numbers and each token 4,096. The picture and the question are illustrative.
- **T31**: the two rows run one after the other, not side by side. A diffusion pass costs more than an autoregressive step, so running them together would have implied a comparison of seconds; the scene compares passes. The sentence has twelve words, written in twelve passes and then in four. The kept positions and the wrong guesses are illustrative. The closing line is the note's 256 passes against 12.
- **T32**: two bars side by side from a shared axis, not stacked, so that "about equal" can be seen directly. Readouts show parameters, tokens, tokens per parameter and the predicted loss. The slider follows a straight line between the two models on logarithmic axes. Compute is only roughly constant along it (5.0e23 against 5.9e23), which the caption states. The points in between are computed from the note's formula. Loss falls all the way to Chinchilla's setting, so no overshoot is shown.
- **T33**: as sketched. The rewards are drawn as bars first, and the dashed mean line at 0.25 becomes the zero line of the advantages. In the all-correct case the note's formula would divide zero by zero, so the scene shows only that every difference from the mean is zero.
- **T34**: the curves come from running the note's code with the loss recorded at every step. Only the first 500 of each phase's 2,000 steps are drawn, on a square-root time axis with ticks at 10, 50, 200 and 500, because the losses settle within about 50 steps. Task B's loss during the first phase is left out.
- **T35**: as sketched. The accuracy readouts are the note's printed values. The tallies are one run of 40 samples for each case from a fixed seed, so they show a single question; in case B the right answer leads after five samples and is then overtaken.
- **T36**: the three bars are horizontal, with a dashed line at the 60,000-token limit and the live sizes in a fixed column on the right. The sizes at each step come from re-running the note's simulation. The summary is a thin block beside the system prompt.
- **T37**: as sketched. "California" and "say Sacramento" are drawn only once the intervention uses them, since they are not in the graph. The edge weights and logits are computed from the note's toy model. The "Texas" logit and the intervention on "say a capital" are left out.
- **T38**: as sketched, in two lanes. The outcomes come from running the note's `toy_model`. The bottom lane shows that the quarantined call is fooled as well, and that its output is only text: a dashed barrier with a cross stands between it and the tools.

---

## Notes with no animation planned

These are better served by the tables, worked numbers and code they already have. Each of them also has [at least one diagram](PLAN-diagrams.md#what-the-notes-without-an-animation-get).

| Note | Reason |
|---|---|
| [Probability essentials](../theory/01-foundations/probability-essentials.md) | A set of definitions and formulas. The one moving idea, temperature reshaping a softmax, is T9; link to it |
| [Model anatomy case studies](../theory/02-architecture/model-anatomy-case-studies.md) | Configuration tables and parameter counting; nothing moves |
| [Distillation and synthetic data](../theory/03-training/distillation-and-synthetic-data.md) | Softening the teacher's distribution is the same motion as T9; link to it. The rest is recipes |
| [Preference and alignment tuning](../theory/03-training/preference-and-alignment-tuning.md) | A three-step recipe and one loss whose effect is two numbers moving apart; a small table shows it |
| [Pretraining data pipeline](../theory/03-training/pretraining-data-pipeline.md) | A straightforward funnel. Near-duplicate hashing has steps, but a still diagram of buckets is enough |
| [Instruction tuning and chat templates](../theory/03-training/instruction-tuning-and-chat-templates.md) | Templates are text to be read; the loss mask is one labelled picture |
| [Logprobs, calibration and uncertainty](../theory/04-generation/logprobs-calibration-and-uncertainty.md) | A reliability diagram is a single chart, before and after |
| [In-context learning and prompting](../theory/05-capabilities/in-context-learning-and-prompting.md) | The copying mechanism is T11; link to it. The rest is evidence and guidance |
| [Hallucination](../theory/05-capabilities/hallucination.md) | Causes and measurements, in prose and tables |
| [Code generation and coding agents](../theory/05-capabilities/code-generation-and-coding-agents.md) | The agent loop is the round trip of T24; link to it. The rest is a comparison of tools and benchmarks |
| [Attention head roles](../theory/06-interpretability/attention-head-roles.md) | A catalogue. The one mechanism worth watching, a previous-token head feeding an induction head, is T11 |
| [Benchmarks and their failure modes](../theory/07-evaluation/benchmarks-and-their-failure-modes.md) | Statistics on fixed tables: intervals, leaks, wrong keys |
| [Human and model-graded evaluation](../theory/07-evaluation/human-and-model-graded-evaluation.md) | Ratings and bias figures, best read as tables |
| [Evaluating RAG and agents](../theory/07-evaluation/evaluating-rag-and-agents.md) | Metric definitions and compounding arithmetic; a table is the right form |
| [Intrinsic metrics](../theory/07-evaluation/intrinsic-metrics.md) | Unit conversions between loss, bits and perplexity |
| [Memorisation and privacy](../theory/08-safety/memorisation-and-privacy.md) | Measurements of exposure and extraction; nothing unfolds in steps |
| [Alignment failure modes](../theory/08-safety/alignment-failure-modes.md) | A survey of behaviours with evidence; prose and tables |

If any of these turns out to need one after all, add it to tier 3.

## Shared building blocks

Several theory animations draw the same two things. Building each once keeps the look consistent and the later scenes short.

| Building block | What it draws | Used by |
|---|---|---|
| Number grid | A table of cells with row and column labels, where each cell can hold a number and a depth of colour | T4, T16, T21, T25 |
| Probability bars | A row or column of labelled bars that can be resized, coloured, cut and rescaled together | T8, T9, T22, T26 |

The pilot, T4, draws its grid inside its own source file. Each building block moves into [common/style.py](common/style.py), beside the existing helpers, when a second scene needs it. The bars have made that move: they are the `Bars` class, first used by T8 (a column) and T9 (a row). T22 and T26 use the class as planned. Three scenes that were expected to use the bars do not: T2 draws its own pairs of bars, T10 shows its 33-token vocabulary as a grid of shaded chips, and T17 draws eight plain load bars.

The grid has moved in part. Shading a cell by its value is now `shade` in `common/style.py`, and a vector drawn as a row of shaded cells is `strip`; T13 uses both and T21 uses `shade`. T16 and T21 still lay out their own grids, because one is a mask and the other a table of probabilities. T25 does too: its cells hold a state, not a number, and take one of three looks. The tier 3 scenes use neither building block. T28 colours its cells by sign, not by a shade of blue, and the bars in T32, T33, T35 and T36 each behave differently: a pair driven by a slider, a set that hangs below a zero line, a tally of blocks, and a bar made of segments.

Equations: the hardware scenes use monospace text only. The theory scenes do too. Where a formula has to appear, it is typeset with LaTeX through Manim's `MathTex`, kept to one short line, and never animated symbol by symbol. The README already lists LaTeX as a requirement for such scenes. None of the 38 scenes needed it: the softmax in T9 fits on one line of monospace text.

## Links between the two tracks

Where a theory animation and a hardware animation show two sides of one idea, each note's caption links to the other.

| Theory animation | Hardware animation | Connection |
|---|---|---|
| T4 `self-attention-score-mask-blend` | H5 `flash-attention-tiles` | The same score table, computed in tiles to save memory |
| T8 `generation-loop-append` | H1 `kv-caching-with-vs-without`, H7 `speculative-decoding-draft-verify` | Why each step of the loop is cheap, and how several steps can be checked at once |
| T16 `mask-full-vs-causal` | H1 `kv-caching-with-vs-without` | Earlier positions never change under a causal mask, which is what makes the cache valid |
| T7 `lora-low-rank-update` | H31 `lora-multiplexing` | One adapter in training; many adapters on one base model in serving |
| T10 `constrained-decoding-mask` | none; linked from [Cost of constrained decoding](../hardware-engineering/02-inference-optimisation/cost-of-constrained-decoding.md) | The mask itself, and what it costs to compute |
| T17 `moe-top-k-routing` | none; linked from [Tensor, pipeline and expert parallelism](../hardware-engineering/04-training-systems/tensor-pipeline-and-expert-parallelism.md) | Routing per token, and placing experts on different GPUs |

## File map

Every animation is also listed in [manifest.json](manifest.json) under the same number, with the status `planned` until it is built. Paths in the last two columns are relative to this folder. A note with two animations has both scenes in one source file.

| # | Note | Source file | GIF |
|---|---|---|---|
| T1 | [tokenisation.md](../theory/01-foundations/tokenisation.md) | `src/theory/01-foundations/tokenisation.py` | `gifs/theory/01-foundations/bpe-merges.gif` |
| T2 | [language-modelling-objective.md](../theory/01-foundations/language-modelling-objective.md) | `src/theory/01-foundations/language_modelling_objective.py` | `gifs/theory/01-foundations/next-token-shifted-targets.gif` |
| T3 | [transformer-overview.md](../theory/02-architecture/transformer-overview.md) | `src/theory/02-architecture/transformer_overview.py` | `gifs/theory/02-architecture/transformer-forward-pass.gif` |
| T4 | [self-attention.md](../theory/02-architecture/self-attention.md) | `src/theory/02-architecture/self_attention.py` | `gifs/theory/02-architecture/self-attention-score-mask-blend.gif` |
| T5 | [positional-encoding.md](../theory/02-architecture/positional-encoding.md) | `src/theory/02-architecture/positional_encoding.py` | `gifs/theory/02-architecture/rope-rotation.gif` |
| T6 | [backpropagation.md](../theory/03-training/backpropagation.md) | `src/theory/03-training/backpropagation.py` | `gifs/theory/03-training/backprop-chain-rule-graph.gif` |
| T7 | [fine-tuning-and-peft.md](../theory/03-training/fine-tuning-and-peft.md) | `src/theory/03-training/fine_tuning_and_peft.py` | `gifs/theory/03-training/lora-low-rank-update.gif` |
| T8 | [autoregressive-generation-loop.md](../theory/04-generation/autoregressive-generation-loop.md) | `src/theory/04-generation/autoregressive_generation_loop.py` | `gifs/theory/04-generation/generation-loop-append.gif` |
| T9 | [decoding-and-sampling.md](../theory/04-generation/decoding-and-sampling.md) | `src/theory/04-generation/decoding_and_sampling.py` | `gifs/theory/04-generation/temperature-reshapes-distribution.gif` |
| T10 | [structured-output-and-constrained-decoding.md](../theory/04-generation/structured-output-and-constrained-decoding.md) | `src/theory/04-generation/structured_output_and_constrained_decoding.py` | `gifs/theory/04-generation/constrained-decoding-mask.gif` |
| T11 | [residual-stream-and-circuits.md](../theory/06-interpretability/residual-stream-and-circuits.md) | `src/theory/06-interpretability/residual_stream_and_circuits.py` | `gifs/theory/06-interpretability/induction-circuit-two-heads.gif` |
| T12 | [superposition-and-sparse-autoencoders.md](../theory/06-interpretability/superposition-and-sparse-autoencoders.md) | `src/theory/06-interpretability/superposition_and_sparse_autoencoders.py` | `gifs/theory/06-interpretability/superposition-five-features-two-dims.gif` |
| T13 | [embeddings-and-unembedding.md](../theory/01-foundations/embeddings-and-unembedding.md) | `src/theory/01-foundations/embeddings_and_unembedding.py` | `gifs/theory/01-foundations/embedding-lookup-and-unembed.gif` |
| T14 | [before-transformers.md](../theory/01-foundations/before-transformers.md) | `src/theory/01-foundations/before_transformers.py` | `gifs/theory/01-foundations/seq2seq-bottleneck-to-attention.gif` |
| T15 | [normalisation-and-residuals.md](../theory/02-architecture/normalisation-and-residuals.md) | `src/theory/02-architecture/normalisation_and_residuals.py` | `gifs/theory/02-architecture/residual-stream-read-write.gif` |
| T16 | [encoder-decoder-models.md](../theory/02-architecture/encoder-decoder-models.md) | `src/theory/02-architecture/encoder_decoder_models.py` | `gifs/theory/02-architecture/mask-full-vs-causal.gif` |
| T17 | [mixture-of-experts.md](../theory/02-architecture/mixture-of-experts.md) | `src/theory/02-architecture/mixture_of_experts.py` | `gifs/theory/02-architecture/moe-top-k-routing.gif` |
| T18 | [context-window-behaviour.md](../theory/02-architecture/context-window-behaviour.md) | `src/theory/02-architecture/context_window_behaviour.py` | `gifs/theory/02-architecture/softmax-budget-dilution.gif` |
| T19 | [initialisation-and-stability.md](../theory/03-training/initialisation-and-stability.md) | `src/theory/03-training/initialisation_and_stability.py` | `gifs/theory/03-training/signal-through-50-layers.gif` |
| T20 | [optimisers-and-schedules.md](../theory/03-training/optimisers-and-schedules.md) | `src/theory/03-training/optimisers_and_schedules.py` | `gifs/theory/03-training/adam-per-weight-steps.gif` |
| T21 | [embedding-model-training.md](../theory/03-training/embedding-model-training.md) | `src/theory/03-training/embedding_model_training.py` | `gifs/theory/03-training/contrastive-in-batch-negatives.gif` |
| T22 | [decoding-and-sampling.md](../theory/04-generation/decoding-and-sampling.md) | `src/theory/04-generation/decoding_and_sampling.py` | `gifs/theory/04-generation/top-p-truncate-renormalise.gif` |
| T23 | [retrieval-augmented-generation.md](../theory/05-capabilities/retrieval-augmented-generation.md) | `src/theory/05-capabilities/retrieval_augmented_generation.py` | `gifs/theory/05-capabilities/rag-pipeline-flow.gif` |
| T24 | [tool-use-and-function-calling.md](../theory/05-capabilities/tool-use-and-function-calling.md) | `src/theory/05-capabilities/tool_use_and_function_calling.py` | `gifs/theory/05-capabilities/tool-call-round-trip.gif` |
| T25 | [probing-patching-and-steering.md](../theory/06-interpretability/probing-patching-and-steering.md) | `src/theory/06-interpretability/probing_patching_and_steering.py` | `gifs/theory/06-interpretability/activation-patching-clean-to-corrupted.gif` |
| T26 | [watermarking-and-provenance.md](../theory/08-safety/watermarking-and-provenance.md) | `src/theory/08-safety/watermarking_and_provenance.py` | `gifs/theory/08-safety/watermark-green-list.gif` |
| T27 | [positional-encoding.md](../theory/02-architecture/positional-encoding.md) | `src/theory/02-architecture/positional_encoding.py` | `gifs/theory/02-architecture/sinusoidal-clock-hands.gif` |
| T28 | [feed-forward-and-activations.md](../theory/02-architecture/feed-forward-and-activations.md) | `src/theory/02-architecture/feed_forward_and_activations.py` | `gifs/theory/02-architecture/feed-forward-expand-contract.gif` |
| T29 | [long-context-attention-variants.md](../theory/02-architecture/long-context-attention-variants.md) | `src/theory/02-architecture/long_context_attention_variants.py` | `gifs/theory/02-architecture/sliding-window-reach.gif` |
| T30 | [multimodal-architectures.md](../theory/02-architecture/multimodal-architectures.md) | `src/theory/02-architecture/multimodal_architectures.py` | `gifs/theory/02-architecture/image-patches-to-tokens.gif` |
| T31 | [alternative-sequence-models.md](../theory/02-architecture/alternative-sequence-models.md) | `src/theory/02-architecture/alternative_sequence_models.py` | `gifs/theory/02-architecture/masked-diffusion-unmasking.gif` |
| T32 | [scaling-laws.md](../theory/03-training/scaling-laws.md) | `src/theory/03-training/scaling_laws.py` | `gifs/theory/03-training/chinchilla-budget-split.gif` |
| T33 | [reinforcement-learning-for-reasoning.md](../theory/03-training/reinforcement-learning-for-reasoning.md) | `src/theory/03-training/reinforcement_learning_for_reasoning.py` | `gifs/theory/03-training/grpo-group-baseline.gif` |
| T34 | [catastrophic-forgetting.md](../theory/03-training/catastrophic-forgetting.md) | `src/theory/03-training/catastrophic_forgetting.py` | `gifs/theory/03-training/forgetting-and-replay.gif` |
| T35 | [reasoning-models-and-test-time-compute.md](../theory/04-generation/reasoning-models-and-test-time-compute.md) | `src/theory/04-generation/reasoning_models_and_test_time_compute.py` | `gifs/theory/04-generation/self-consistency-voting.gif` |
| T36 | [context-engineering-and-memory.md](../theory/05-capabilities/context-engineering-and-memory.md) | `src/theory/05-capabilities/context_engineering_and_memory.py` | `gifs/theory/05-capabilities/context-policies-keep-clear-compact.gif` |
| T37 | [attribution-graphs.md](../theory/06-interpretability/attribution-graphs.md) | `src/theory/06-interpretability/attribution_graphs.py` | `gifs/theory/06-interpretability/attribution-graph-intervention.gif` |
| T38 | [jailbreaks-and-prompt-injection.md](../theory/08-safety/jailbreaks-and-prompt-injection.md) | `src/theory/08-safety/jailbreaks_and_prompt_injection.py` | `gifs/theory/08-safety/prompt-injection-plan-then-execute.gif` |

## Quality checks before an animation is marked done

The five checks in [PLAN-hardware.md](PLAN-hardware.md#quality-checks-before-an-animation-is-marked-done) apply unchanged. One is added for this track:

6. Any number shown that is not printed in the note has been produced by running the note's own code, and the caption or this plan says so.
