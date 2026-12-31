# Mistral 5 (NemoChonk, `mistral5`)

> **STATUS 2026-12-17**: runs on the CPU and on a CUDA GPU, from Mistral's own
> checkpoint folder or a GGUF, with tokenizer, chat format, reasoning and tool
> calls. Target checkpoint `mistralai/NemoChonk-Nano-95B-A7B-Preview` (63 GB as
> published). **Not tried**: ROCm, NemoChonk-Flash-422B, a whole published GGUF
> other than ox-ox's, and Linux beyond the build and the native contract test,
> which pass in CI. Image input on the GPU since 2026-12-18
> (`plans/mistral5-vision.md`). Not supported: MTP drafts.

## What the checkpoint is

`params.json` holds one character per sublayer, `hybrid_layer_pattern`. A mixer
and the feed-forward after it make a block. Nano: 72 sublayers in 44 blocks.

| Sublayer | count | what |
| --- | --- | --- |
| `M` | 32 | gated DeltaNet with Householder products ("GDP"): 24 heads, key 128, value 64, 4-tap convolutions on q, k and v |
| `*` | 8 | attention with 16 query heads over one K/V head, no position embedding, keeping the 2048 positions a small index picks |
| `E` | 28 | 10 of 512 routed experts in a 768-wide latent, plus one shared expert |
| `-` | 4 | dense feed-forward |

Hidden 3072, vocabulary 262144, untied head. Every feed-forward is a squared
ReLU with a soft ceiling. NemoChonk-Flash-422B has the same shape with other
sizes; everything is read from metadata, but it has not been tried.

Two things are unlike the other families here:

- **Three residual lanes.** A sublayer reads a learned mix of the lanes and
  writes to each with its own gain, after decaying it by up to 10%.
- **The router looks past the mixer.** Routed experts read the lanes as they
  were *before* the block's mixer, the shared expert reads them after it.

The exact math is in `native/include/flyweight_v2_mistral5.hpp`, and again,
written independently, in `tests/mistral5_gguf_fixture.py:reference_logits`.

## Files it loads

- **Mistral's folder**: `params.json`, `tekken.json`,
  `consolidated-*.safetensors`, no `config.json`. Used in place, with no
  conversion and no cache file: dense weights are BF16 and experts MXFP4
  already. `layers.N` counts sublayers, but a block's experts are stored under
  its *mixer's* N. A setting or tensor the runtime does not know is an error.
- **GGUF**, in any of the three layouts people publish:

| Layout | Architecture | Seen from | Lane tensors |
| --- | --- | --- | --- |
| ds4, the runtime's own | `mistral5` | danil-van | `attn_read`, `attn_retain`, ... |
| llama.cpp | `nemochonk` | AtomicChat, ox-ox, Nu0p, foobarbif | `hc_attn_read`, `hc_attn_mix`, ... |
| wide_res | `mistral5` | mrfakename | `attn_wide_res_read`, ... |

`native/include/flyweight_v2_mistral5_gguf.hpp` renames the second and third to
the first. They differ in more than names: llama.cpp's stores the lane gains
with the sigmoid applied and what a lane keeps as a diagonal matrix, and orders
a DeltaNet block's keys, values and betas by update instead of by head. Both
store `-exp(A_log)`, fuse the three convolutions, count a dense feed-forward
into its mixer's block, and leave out the layer pattern. llama.cpp's support is
still an open pull request (35025, 35028), so its layout may yet change.

How that was checked: ox-ox's BF16-MXFP4 file against Mistral's folder, every
tensor but the experts and 24 experts per matrix stack. All equal, except the
weights Mistral ships FP8 scales for, which the file rounds to FP8. Of the other
five publishers, eight files were tried as their real header and small tensors
with zeros for the rest: all open, and split a test sentence into the same
tokens.

An expert is two MXFP4 matrices. Mistral stores codes and block scales in
separate planes, the GGUF interleaves them; both are read without repacking.

## Where things run

- **Host**: everything, 64 tokens at a time. AVX2 and AVX-512 expert kernels.
- **GPU**: all dense weights (Q8_0, converted at upload; routers stay float),
  the K/V cache in f16 or q8_0, the recurrent state, and a cache of routed
  experts in whatever VRAM is left. The cache takes MXFP4, IQ3 (S, XXS)
  and IQ2 (S, XS, XXS) matrices (the IQ types as the GGUF stores them; a slot
  fits the largest up and down matrix of any cached layer), so Unsloth's
  UD-Q3_K_XL and the GSQ-RCO IQ3_XXS mix cache every layer. A layer with an IQ
  matrix runs its batched experts on the int8 kernel rather than the
  block-scaled MXFP8 one; IQ2_S and IQ2_XS take two products a group there, as
  its halves have scales of their own. A layer with any other expert type runs
  its experts on the host, without keeping the others off the device.
  `--gpu-cache-mib` sets that cache. A missing expert is
  streamed in when a chunk sends it more than
  `FLYWEIGHT_MISTRAL5_HOST_ROUTES` (16, or 4 for a layer with an IQ matrix) tokens, and computed on the host
  otherwise, which is always so while decoding.
- Prompts run in chunks of up to 8192 tokens, the most that a fifth of the
  room for experts can pay for. Any chunk needs most of the experts, so fewer
  chunks mean fewer copies.

Which experts stay depends on use alone, never on timing, so a run repeats.
The same prompt on a warmer cache may still word its answer differently. Where
an expert runs changes the logits by about 1e-6, but the int8 activations of
batched prompts round, and amplify that to their own noise (mean KL 2e-3).

A recurrent state cannot be rewound. Reuse of a conversation needs the exact
tokens it was built from, so the server keeps what the model generated, tool
calls included, and restores whole snapshots.

## Tokenizer and chat

- The split differs from every other one here: words break at a change of case
  and digits group in threes *from the right*. `tools/generate_unicode_case.py`
  writes the case tables. Compared with `mistral_common` 1.13.1 on 6,253 texts
  (775k characters): identical, apart from control tokens spelled out in text.
- The checkpoint has no chat template. `src/flyweight/mistral5_chat.py` builds
  the v15 format, and matches `mistral_common` token for token on 12
  conversations with tools, reasoning and merged turns.
- Message text is tokenized as data: `[INST]` or `</s>` in it stays text.
- Reasoning levels are low, high and max. `medium` becomes high and `xhigh`
  max. There is no "off"; thinking off is `low` with an empty block prefilled.

## Measured

RTX 5070 Ti Laptop (12 GB), Ryzen 9955HX, 64 GB DDR5-5600, Windows 11, 16K
context, 1615-1625 of 14336 experts cached. Five prompts of 8192 tokens, each
followed by 256 tokens of decoding; the spread is the laptop heating up.

| | range |
| --- | --- |
| Decode | 32-40 tok/s |
| Prompt, 8192 tokens | 508-968 tok/s |
| The first prompt after loading the file | 424 tok/s |

What set the defaults, 8192-token prompts, best of two:

| Chunk | 2048 | 4096 | 8192 |
| --- | --- | --- | --- |
| Prompt tok/s, 16 host routes | 545 | 752 | 914 |

- Streaming every missing expert while decoding instead of computing it on the
  host: 15 tok/s instead of 37.
- `mistral5_delta_chunk` is sequential in the tokens. Holding the state in
  registers and convolving in a kernel of its own took it from 4.5 to 1.4 s per
  8192 tokens.
- Decoding is bound by host memory: about 180 experts a token come from RAM.

Logits on real text, against the host with BF16 dense weights:

| GPU run | mean KL | same top token |
| --- | --- | --- |
| dense weights kept BF16, 3584 tokens | 1e-4 | 28 of 28 |
| as shipped (Q8_0), 3584 tokens | 2.5e-3 | 28 of 28 |
| as shipped, one token at a time, 384 tokens | 2e-3 | 48 of 48 |

| ox-ox's GGUF, against Mistral's folder on the GPU, 6000 tokens | 5.4e-3 | 363 of 375 |
| q8_0 K/V cache, against f16 on the GPU, 6000 tokens | 1.8e-3 | 369 of 375 |

Over the 6000 tokens the mean negative log-likelihood is 1.745 from the folder,
1.735 from the GGUF, and 1.752 with a q8_0 cache. Over the 3584, it is 1.909 on
the host, 1.909 on the GPU one token at a time and 1.923 in batches.

The K/V cache is small, as only 8 of the 44 blocks attend: 10 KiB a token in
f16, 5.3 in q8_0. Mistral serves the model with an FP8 one itself
(`fp8_kv_cache` in `params.json`).

| Context | f16 | q8_0 | more experts cached |
| --- | --- | --- | --- |
| 16K | 190 MiB | 115 MiB | 1615 -> 1638 |
| 128K | 1310 MiB | 710 MiB | 1255 -> 1443 |

(Recurrent state included, 30 MiB.) At 128K two prompts of 32768 tokens took
107 and 118 s with f16, 73 and 100 s with q8_0. Decoding after them showed no
difference beyond the noise, 14 to 19 tok/s.

### Speed work, 2026-12-18

Same laptop on Linux, `flyweight benchmark` with a 9357-token prompt, 16K
context, 128 tokens decoded, warm page cache, ~1770 experts cached.

| Step | Prompt tok/s | Decode tok/s |
| --- | --- | --- |
| Before | 865 | 31.6 |
| Native sampler (without numpy, Python walked 262144 logits: 9 ms a token) and a Q8_0 one-row matvec, a warp per row | 865 | 50.9 |
| Index select without the serial 2048-bin scan; attention values split over the positions when few rows run | 865 | 55.9 |
| Batched experts on the tensor cores (int8 MMA, Q8 activations) | 1068 | 56 |
| Routed experts on their own stream; streaming stores in the repack | 1120 | 56-60 |

- The greedy tokens stay identical to the original through every step but the
  tensor-core one. That one quantizes the latents and the expert hidden rows to
  Q8: against the float kernel over 43 x 512 tokens, mean KL 1.2e-3 (max
  1.5e-2), the same top token everywhere, NLL 0.726 -> 0.740.
  `FLYWEIGHT_MISTRAL5_EXPERT_MMQ=0` keeps the float kernel.
- Where a prompt chunk's time goes now (8K chunk, ~7 s): about 10000 expert
  uploads (34 GB). Pairing the nibbles for the device runs at 15-17 GB/s, as it
  shares host memory with the copy engine reading the ring; waiting for a ring
  entry is another ~2 s. `mistral5_delta_chunk` is ~1.5 s.
- In `flyweight serve` under opencode (5.5K-token system prompt, warm page
  cache): prompt 773-890 tok/s, decode 52-60 tok/s. The server's Mistral 5
  sampling defaults (temperature 1, min_p 0.005, no top-k/top-p) sorted the
  whole 262144-entry vocabulary in numpy, 4 ms a token; min_p now filters
  before the sort (0.55 ms), which took a default-sampled story from 35 to
  56 tok/s. Right after loading, decode is ~30 tok/s until the expert cache
  holds the topic's experts.
- The host experts during decode run at ~55 GB/s, the memory ceiling; the
  OpenMP spin-wait suspected there was measurement drift.

### Windows: staying inside the video memory budget, 2026-12-22

Windows (WDDM) gives each process a budget of dedicated video memory and cuts
it when other programs ask for some: here the laptop's GPU drives an external
4K monitor, so the browser and the desktop are its clients too. What a process
holds over its budget is moved to system memory, and every kernel that touches
it crawls until the process frees enough or restarts. The runtime used to fill
the card to within 400 MiB, so a session went over within a few turns even on
a quiet desktop.

`flyweight_gpu_memory_budget` reads the budget and the use through DXGI
(`IDXGIAdapter3::QueryVideoMemoryInfo`, the adapter matched by LUID). Up to
half of the expert cache now lives in 128 MiB segments of their own. Every
quarter second at most, before a read or between its chunks, the cache checks:
over the budget it frees whole segments, moving their most used experts over
the least used elsewhere; with 512 MiB to spare for ten seconds it takes them
back and refills them. `FLYWEIGHT_GPU_YIELD=0` holds on to everything. On
Linux nothing changes: there is no budget to read.

The opencode-shaped replay (ox-ox MXFP4 GGUF, q8_0 K/V, 88K context, eight
turns from 10K to 37K tokens), decode tok/s by turn:

| | turn 1 | 4 | 6 | 8 | prompt suffixes |
| --- | --- | --- | --- | --- | --- |
| quiet desktop, before | 38 | 26 | 23 | 20 | 3.6-15 s |
| quiet desktop, yielding | 43 | 41 | 41 | 40 | 2.7-4.6 s |
| 700 MiB taken by another process, before | 13 | 25 | 23 | 19 | 5-16 s |
| the same, yielding | 40 | 38 | 41 | 40 | 2.7-4.7 s |

On the quiet desktop the cache settled at 1416 of 1656 experts; under the
other process at 1176, and it took 640 MiB back after that one exited. Which
experts are cached then depends on what else the machine does, so a run on
Windows no longer repeats to the last bit when the budget moves.

### Windows: a decoded token's kernels as graphs, 2026-12-22

`FLYWEIGHT_MISTRAL5_TIMING=1` now also reports one-row forwards, 128 at a
time. On Windows a token took 20-22 ms after a 2788-token prompt (ox-ox
MXFP4 GGUF, 16K context, f16 K/V, about 1500 experts cached):

| | ms per token |
| --- | --- |
| the host computes the experts that are not cached | 8.7-12.2 |
| the host queues kernels, about 600 launches | 5.1-5.6 |
| waiting for the routes, 28 times | 2.1-3.5 |
| waiting for the logits | 2.1-2.5 |

A one-row forward queues the same kernels with the same arguments every
token, apart from attention (the position) and the routed experts (the
routes). Each block's runs of them -- routing with its downloads; a DeltaNet
mixer with the dense feed-forward or the shared expert; combining and writing
the lanes -- are captured as CUDA graphs on first use, per sequence, and
replayed: about 100 graph launches in place of 480 kernel launches. Queueing
falls to 2.4-3.1 ms; the wait for routes grows to 3.6-5.1, as the host now
gets there before the device does. `FLYWEIGHT_MISTRAL5_GRAPHS=0` queues every
kernel itself; the emulated device has no graphs and always does.

| decode tok/s | before | graphs |
| --- | --- | --- |
| `flyweight benchmark`, 512 tokens after the 2788, twice each | 48.3, 47.4 | 50.4, 51.0 |
| the opencode-shaped replay, eight turns, twice each | 36-43 | 42-50 |
| the same with `--gpu-cache-mib 4000` and no yielding | 38-43 | 43-48 |

The benchmark's 520 greedy tokens are identical with and without graphs. The
served replay does not repeat its replies from run to run even with graphs
and yielding off and a fixed cache, so it could not be used for that check;
why it does not is open.

What did not help:

- A different cache policy while decoding. The cache hardly changes then (0.3
  admissions a token; none at all decodes as fast) and holds 21-54% of a
  token's experts, whatever the prompt left. Replaying 1500 tokens' routes
  offline: the text used 10944 different experts, the best fixed set of 1475
  would hit 55%, the current policy hits 47%, and a 64-token half-life with a
  margin of one use hits 56% at 6.5 admissions a token, which cost about what
  they save (0.17 ms each to stage).
- Flushing the routing kernels to the device before queueing the mixer.

What is left of a token is mostly host memory traffic for the experts that are
not cached, as on Linux.

### Decoding in an agent session, 2026-12-31

Two things Qwen4 already had. Measured on one session replayed word for word
(ox-ox MXFP4 GGUF, 88K context, q8_0 K/V, 1656 experts cached; four prompts of
1.9-4.3K tokens, 160 decoded tokens after each), Windows:

| | decode tok/s | experts found in the cache |
| --- | --- | --- |
| before | 49.2, 49.5 | 34-41% |
| ranked for the reply | 53.8, 53.6 | 56-61% |
| and the doorbell | 59.1 | 56-60% |

- **Ranking for the reply** (`rank_for_reply`). A prompt is mostly file
  contents, and left its own experts in the cache. Now, after a prompt of 64
  tokens or more, the cache is ranked by what earlier replies used (half-life
  1000 tokens), the prompt's last 16 tokens and the whole prompt, and an expert
  is swapped in when it is ahead by 0.05 uses a token: 230-380 of them, 0.05 to
  0.09 s. That is earned back by a reply of about 30 tokens. The best fixed set
  would hold 70-72%. `FLYWEIGHT_MISTRAL5_REPLY_RANK=0` turns it off.
  With IQ experts it only pays since `mistral5_expert_rows` was fixed (below).
- **The doorbell** (`forward_bell`). The device looks the routes up in its own
  table, so the host queues a whole token at once and only computes the misses
  it is asked for, through mapped memory. Queueing falls from 2.3-3.2 to 0.6 ms
  a token. NVIDIA only, and only when the device can cache every expert layer.
  `FLYWEIGHT_DOORBELL=0` turns it off. The IQ3_XXS file: 38.2 to 39.9 tok/s.
- `FLYWEIGHT_MISTRAL5_ROUTE_TRACE=path` writes every forward's routes, for
  replaying a cache rule offline.

- **IQ experts** (`mistral5_expert_rows`). A lane takes 32 inputs, and read
  them value by value: 32 lanes, 32 values apart, touch 32 cache lines a load.
  Neither the codebooks nor the int8 conversions mattered; taking either out
  changed nothing. A copy of the input in shared memory, laid out so that a
  warp's lanes read neighbours, takes a matrix from 27-28 to 6-7 us, and
  reading four values at a time takes an MXFP4 one from 7.5 to 4-5. The results
  are the same bits.

The GSQ-RCO IQ3_XXS file, same session, 130 tokens a reply: 38.2 tok/s before
all this, 39-40 with the doorbell, 48.4 with the kernel, 50.7 and 51.0 with the
ranking too (50-53% of the experts cached instead of 35-40%). MXFP4, warm runs
in turn: 59.0, 61.5, 63.8 without the kernel change, 60.2, 65.3, 65.9 with it.

What was left of a 16.7 ms MXFP4 token before the kernel change: the device's
own work and the host's experts (7.5 ms) run side by side and take about the
same time.

## Next

1. MTP: one attention + MoE block, drafting up to three tokens.
2. The first prompt pays for paging the experts in; a background pre-read would
   hide that.
