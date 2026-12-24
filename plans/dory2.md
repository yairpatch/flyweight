# Nemotron-Labs Dory 2.0 (`dory2`)

> **STATUS 2026-12-24**: runs on the CPU and on a CUDA GPU from a GGUF, with
> chat template, reasoning and tool calls. Target checkpoint
> `nvidia/Nemotron-Labs-Dory2.0-4B`, tried as
> `niruai/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF` Q4_K_M and Q8_0. **Not tried**:
> ROCm, Linux, a comparison with llama.cpp's own output. Not supported:
> self-speculative decoding, `last_loop` attention caches.

## What the checkpoint is

A looped hybrid. 52 stored layers are 14 input layers, 24 recurrent ones and 14
output layers, and the recurrent ones run 1 to 4 times for every token.

| Layer | what |
| --- | --- |
| `M` | gated DeltaNet with Householder products: 96 value heads of 32 under 8 key heads of 64, 3 updates a token, 4-tap convolutions |
| `*` | attention, 24 query heads over 8 K/V heads, no position embedding; 6 of them, 3 inside the loop |
| `-` | dense feed-forward, squared ReLU |

- The loops share weights but not state: a layer inside the loop has its own
  recurrent state and attention cache for each loop. At 4 loops that is 15
  attention caches, about 60 KB a token in f16.
- Which loop this is, and out of how many, conditions every looped layer
  (scale, shift, gate, a rank-256 adapter). It depends on nothing else, so the
  loader works all of it out once and the forward only sees vectors.
- The loop count is therefore fixed for a runtime: `--loops`, 0 for the file's.
  A saved state from another count is refused.

The exact math is in `native/include/flyweight_v2_dory2.hpp` and, written
independently, in `tests/dory2_gguf_fixture.py:reference_logits`.

## Where it runs

`native/src/v2_dory2.inc` is the host forward, a token at a time;
`v2_dory2_gpu.inc` the device one, with the whole model in video memory. If
that does not fit, `auto` runs on the CPU and says so. The attention cache for
the full context is allocated at the start.

- Matrices keep the GGUF's own type. One token on Q8_0 matrices and reads under
  8 tokens use exact float kernels; longer reads, and single tokens on
  K-quants, round their inputs to 8 bits like the other runtimes here.
- The float K-quant kernels were the first choice for single tokens and took
  about three times as long: they decode element by element.
- One-token steps replay as CUDA graphs, one per stretch between attentions
  (whose launch depends on the position).

| Variable | Meaning |
| --- | --- |
| `FLYWEIGHT_DORY2_ATTENTION_MMA=0` | attention without tensor cores |
| `FLYWEIGHT_DORY2_GRAPHS=0` | queue each kernel instead of replaying graphs |

## How it was checked

- `tests/test_v2_dory2.py` (host), `_device.py` (the GPU's kernels emulated)
  and `_gpu.py` (tensor cores, graphs), all against the float64 reference.
- The same reference on the published Q8_0 weights, over a 302-token tool
  prompt at 1, 2 and 4 loops (700 tokens at 1): single steps within 5e-6 of the largest logit,
  1e-3 with the default f16 cache, a whole read within 2e-2 (its inputs are
  rounded to 8 bits). The CPU, over 64 tokens, is within 2e-6.
- That long prompt mattered: a 13-token one had missed a buffer half the size
  it needed, which reads over half a chunk ran past and into the weights.
- Tool calls through the server at temperature 1: 36 of 40 turns made the
  right call. In the others the model kept second-guessing itself in its
  reasoning until the token limit, on Q4_K_M and Q8_0 alike.

## Speed

RTX 5070 Ti Laptop, Windows, Q4_K_M, short prompts through the server: about
100 tokens/s at 2 loops and 60 at 4. Not measured on long prompts.
