# Positional encoding

## In one sentence

Positional encoding tells the model where each token sits in the sequence, because attention on its own cannot tell "dog bites man" from "man bites dog".

## Why it matters

- [Self-attention](self-attention.md) compares tokens by content only. It has no built-in notion of order.
- The method used affects how well a model handles sequences longer than those it was trained on.
- Many recent models have moved from "add a position vector at the input" to "inject relative position inside attention".

## Two families

| Family | What is encoded | Where it is applied |
|---|---|---|
| Absolute | "I am token number 7" | Added to the token vector at the input |
| Relative | "You are 3 tokens behind me" | Inside attention, when a query meets a key |

Relative schemes match how language works: the meaning of a phrase rarely depends on whether it starts at token 10 or token 1,000.

![Diagram: a token vector enters a stack of layers. Sinusoidal and learned position vectors are added before the first layer. Inside every layer, RoPE rotates the queries and keys, and ALiBi subtracts a penalty from the scores before the softmax.](../../visuals/diagrams/theory/02-architecture/where-position-enters.svg)

Diagram: the three places where position can enter (yellow), with the four methods described below. A model normally uses one of them, not all. The absolute methods act once, before the first layer. The relative ones act inside the attention step of every layer, and never touch the values. Normalisation, the shortcut connections and the feed-forward half of each layer are left out. Source: [positional_encoding_diagrams.py](../../visuals/src/theory/02-architecture/positional_encoding_diagrams.py).

## Method 1: sinusoidal (absolute)

The original transformer adds a fixed vector to each token embedding ([Vaswani et al., 2017](https://arxiv.org/pdf/1706.03762)):

$$PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/D}}\right), \qquad PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/D}}\right)$$

How to read this:

1. Each pair of dimensions is a clock hand that rotates as position increases.
2. The first pairs rotate quickly. The last pairs rotate very slowly.
3. Together they give every position a unique fingerprint, like the hands on a clock with many dials.

Nothing is learned. The same paper tried learned position vectors too and found nearly identical results.

![Animation: four dials whose hands turn at different speeds as a position counter runs, stamped at positions 20 and 100](../../visuals/gifs/theory/02-architecture/sinusoidal-clock-hands.gif)

Animation: the three points above with four pairs of dimensions. The formula with $D = 8$ gives speeds of 1, 0.1, 0.01 and 0.001 radians per position, so the first hand spins while the last barely moves. Each pair stores its hand's height (the sine) and width (the cosine). The hand positions are stamped at positions 20 and 100, and the two sets differ. The width of 8 is illustrative; real models have hundreds of pairs. The [RoPE animation](#method-3-rotary-position-embedding-rope) further down uses the same turning hand, applied to queries and keys. Source: [positional_encoding.py](../../visuals/src/theory/02-architecture/positional_encoding.py).

## Method 2: learned absolute

- Keep a table with one learned vector per position, and add it at the input.
- Simple, but the table has a fixed length. Position 2,049 does not exist if the table stops at 2,048.

## Method 3: rotary position embedding (RoPE)

RoPE is widely used in open models. The [LLaMA paper](https://arxiv.org/pdf/2302.13971), for example, applies it in every layer in place of absolute embeddings.

The idea from [Su et al. (2021)](https://arxiv.org/pdf/2104.09864):

1. Take a query or key vector and group its dimensions into pairs. Each pair is a point on a 2D plane.
2. Rotate each pair by an angle proportional to the token's position: angle $= m \cdot \theta_i$ for position $m$.
3. Use a different rotation speed per pair: $\theta_i = 10000^{-2(i-1)/d}$. This is the same frequency schedule as the sinusoidal method.
4. Compute attention scores as usual with the rotated queries and keys.

Why this gives relative position:

- A dot product between two 2D vectors depends on the angle between them.
- A query at position $m$ is rotated by $m\theta$. A key at position $n$ is rotated by $n\theta$.
- The angle between them changes by $(n - m)\theta$. Only the distance $n - m$ survives.

Worked micro-example with a single pair and $\theta = 0.1$:

| Query position | Key position | Query rotation | Key rotation | Difference |
|---|---|---|---|---|
| 5 | 2 | 0.5 rad | 0.2 rad | 0.3 rad |
| 105 | 102 | 10.5 rad | 10.2 rad | 0.3 rad |

Both rows give the same score contribution, because the tokens are 3 apart in each case.

![Animation: a query arrow and a key arrow turn round a circle by amounts set by their positions, and the angle between them stays at 0.3 radians](../../visuals/gifs/theory/02-architecture/rope-rotation.gif)

Animation: the table above on one pair of dimensions. Each position turns the vector by 0.1 rad, so the query at position 5 is turned by 0.5 rad and the key at position 2 by 0.2 rad, which leaves 0.3 rad between them. Moving both 100 positions along spins each arrow more than once round the circle, to 10.5 rad and 10.2 rad, and the angle between them is still 0.3 rad. The small dial is a second pair of dimensions that turns at half the speed, a value chosen for the drawing. Source: [positional_encoding.py](../../visuals/src/theory/02-architecture/positional_encoding.py).

Other properties:

- Rotation is applied to queries and keys only, not values.
- Rotation does not change a vector's length, so it does not disturb the scale of activations.
- No extra parameters are learned.

## Method 4: ALiBi (attention with linear biases)

[ALiBi (Press et al., 2022)](https://arxiv.org/pdf/2108.12409) is even simpler:

1. Use no position vectors at all.
2. After computing attention scores, subtract a penalty that grows linearly with distance: $0$ for the current token, $-m$ for the previous one, $-2m$ for the one before, and so on.
3. Give each head a different fixed slope $m$. For 8 heads the slopes are $\tfrac{1}{2}, \tfrac{1}{4}, \dots, \tfrac{1}{256}$.

Heads with steep slopes focus on nearby tokens. Heads with shallow slopes can see far.

![Diagram: two ten-by-ten grids of tokens looking at earlier tokens. With slope 1/2 the cells fade to almost nothing within a few tokens. With slope 1/256 every cell stays bright, even nine tokens back.](../../visuals/diagrams/theory/02-architecture/alibi-penalty.svg)

Diagram: the first and last of the 8 slopes. Token 10's row (yellow) lists the penalty at four distances, and below it what is left of the attention weight. A penalty $p$ multiplies the weight by $e^{-p}$, before softmax rescales the row to sum to 1. Brighter cells keep more. Both rows of figures are my arithmetic. The slopes in between are not shown. Source: [positional_encoding_diagrams.py](../../visuals/src/theory/02-architecture/positional_encoding_diagrams.py).

The paper's headline result is length extrapolation: a model trained on 1,024-token sequences matched a sinusoidal model trained on 2,048 tokens when both were tested at 2,048, while training 11% faster and using 11% less memory.

## Comparison

| Method | Type | Learned parameters | Applied | Notes |
|---|---|---|---|---|
| Sinusoidal | Absolute | None | Input, once | Original design |
| Learned | Absolute | One vector per position | Input, once | Hard limit on length |
| RoPE | Relative | None | Queries and keys, every layer | Used by LLaMA-style models |
| ALiBi | Relative | None | Attention scores, every layer | Built for extrapolation to longer inputs |

## Common confusions

- **RoPE is not added to anything.** It rotates vectors. The token embeddings themselves carry no position information.
- **Relative does not mean unlimited.** A model can still degrade at lengths far beyond its training range. ALiBi's own paper reports performance peaking at around twice the training length.
- **The constant 10,000 is a design choice.** It sets the slowest rotation speed, and therefore the longest distance the scheme can tell apart cleanly.

## Related concepts

- [Self-attention](self-attention.md)
- [Transformer overview](transformer-overview.md)
- [Context window behaviour](context-window-behaviour.md): what happens beyond the trained length, and position effects.

## Sources

- [Attention Is All You Need](https://arxiv.org/pdf/1706.03762) (Vaswani et al., 2017)
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/pdf/2104.09864) (Su et al., 2021)
- [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/pdf/2108.12409) (Press, Smith, Lewis, 2022)
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/pdf/2302.13971) (Touvron et al., 2023)
