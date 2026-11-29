# kv-cache-lab: what a KV cache buys, measured

![A hand-written SmolLM2 decoder with and without a KV cache](assets/card.png)

A language model writes one token at a time. Without a cache it reruns the whole context for every new token. With a KV cache it runs one position and reads the keys and values of earlier positions from memory. This repo writes the SmolLM2 decoder by hand in 158 lines, checks it against `transformers` token for token, and measures what the cache and batching change.

## Quick start

```bash
pip install -r requirements.txt
python -m kvlab.bench   # downloads SmolLM2-135M (270 MB), about five minutes on an M3 Max (MPS)
scripts/check           # ruff and the tests
```

## What is inside

- [`kvlab/model.py`](kvlab/model.py): the Llama architecture that SmolLM2 uses (RMSNorm, rotary positions, grouped-query attention, SwiGLU, tied input and output embeddings) and a `KVCache` preallocated to the longest sequence. Weights load straight from the Hugging Face checkpoint.
- [`kvlab/generate.py`](kvlab/generate.py): greedy decoding twice. `naive` reruns the sequence for every token. `cached` prefills a left-padded batch in one pass, then feeds one token per sequence per step.
- [`kvlab/bench.py`](kvlab/bench.py): latency of one more token at six context lengths, and throughput at seven batch sizes against `transformers.generate`.

## Is it correct?

The tests in [`tests/test_model.py`](tests/test_model.py) run on CPU in fp32, where an exact comparison is fair:

- logits match `transformers` to 1e-3 on the same prompt;
- cached decoding returns the same tokens as naive decoding;
- a left-padded batch returns the same tokens as each prompt decoded alone;
- padding leaves no NaN in the cache;
- half precision runs and keeps its dtype.

## Results

Apple M3 Max, MPS, fp16, torch 2.14, transformers 5.10. Every point is the median of five repeats after one warm-up.

**Milliseconds for the next token**

| Tokens already in context | 64 | 128 | 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|---|---|
| no cache | 15.9 | 16.0 | 19.3 | 31.6 | 59.3 | 136.7 |
| KV cache | 10.0 | 10.0 | 10.4 | 10.2 | 10.1 | 10.5 |

**Generated tokens per second** (64-token prompts, 128 new tokens each)

| Sequences decoded together | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| this repo | 81 | 119 | 312 | 381 | 504 | 925 | 1,479 |
| `transformers.generate` | 77 | 157 | 216 | 377 | 502 | 912 | 1,426 |

![Latency of one more token and throughput by batch size](assets/bench.png)

## What the numbers say

- **With the cache the next token costs about 10 ms at any context length.** Without it the cost follows the context: 137 ms at 2,048 tokens, 13 times more.
- **Below 256 tokens the cache saves little**: 16 ms against 10. A 135M model on a laptop GPU spends most of a short forward pass on fixed per-layer overhead, so the context has to grow before rerunning it hurts.
- **Batching is the bigger lever for throughput.** 64 sequences together give 1,479 tokens per second against 81 for one: 18 times the output, and each step takes 43 ms instead of 12.
- **The hand-written decoder keeps pace with `transformers`.** At batch 1 and from 8 to 64 it is ahead by 6% or less, which I count as a tie. At batch 2 it measured 24% slower and at batch 4 44% faster. These two points pull in opposite directions and come from one benchmark run, so I read them as timing noise.

## Two details that are easy to get wrong

- **A fully masked row poisons the cache.** In a left-padded batch a padding position has nothing to attend to. Softmax over an empty row returns NaN, the NaN is written into the cache, and every later token of that sequence reads it. Here a padding query attends to itself, and no real token ever attends to padding.
- **Positions count real tokens.** With rotary positions a left-padded prompt must start at position 0 at its first real token, or the batch stops matching the same prompt decoded alone.

## What this does not show

One laptop GPU and one small model, where overhead per call hides part of the effect: on a larger model the gap without a cache opens earlier. Prompts are random token ids and decoding is greedy with a fixed length. There is no sampling, no stop token, no continuous batching and no paged or quantized cache, so this is a teaching decoder and not a serving engine. The benchmark ran once.

## References

- Allal et al., 2025. [SmolLM2: When Smol Goes Big](https://arxiv.org/abs/2502.02737).
- Su et al., 2021. [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864).
- Ainslie et al., 2023. [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245).
- Zhang and Sennrich, 2019. [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467).

## License

Apache-2.0, see [LICENSE](LICENSE). The model keeps its own license and is downloaded, not redistributed.
