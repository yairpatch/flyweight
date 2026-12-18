# Mistral 5 vision

> **STATUS 2026-12-18**: done, all three phases, on the GPU runtime (the CPU
> runtime has no tower and serves images as an "omitted" note). Served from
> Mistral's folder, or from a GGUF with `--mmproj <Mistral's folder>`; verified
> in `flyweight serve` with ox-ox's GGUF (reads text, shapes and colours; two
> same-size pictures never share a cached prefix).

## The tower

From `params.json` → `vision_encoder` and the tensors in Mistral's folder
(all BF16, 3.1 GiB, in `consolidated-00003-of-00004.safetensors`). It is
Pixtral's design, wider: Mistral Small 3.x's tower is 1024 wide and 24 deep.

| | |
| --- | --- |
| Patches | 14 px, `patch_conv` 3 -> 2048, no bias |
| Blocks | 30, width 2048, 16 heads of 128, RMSNorm, SiLU-gated FFN 6144 |
| Positions | 2D RoPE on q/k, theta 10000, no learned table |
| Attention | full over one image's patches |
| Out | `pre_mm_projector_norm` (RMS) -> `patch_merger` 2x2 (8192 -> 2048) -> `vision_language_adapter` 2048 -> 3072, GELU (tanh), 3072 -> 3072 |

Image tokens (mistral_common `ImageEncoder`): scale the picture down to fit
1540 px if larger, round each side up to a multiple of 28 px (one merged
token), resize with OpenCV's bicubic (not Pillow's: no antialiasing), CLIP
mean/std. A row of `[IMG]` (10) per merged row, each row closed by
`[IMG_BREAK]` (12), the last by `[IMG_END]` (13). Only the `[IMG]` positions
take tower output; break and end are ordinary embeddings.

A 1540 x 1540 picture is 110 x 110 = 12100 patches and 3025 tokens: ~40 TFLOP
through the tower, which is GPU work.

## Plan

1. **Ground truth and the text side.**
   - A torch reference of the tower from Mistral's tensors, checked against
     transformers' Pixtral and Mistral 3 projector, which are a separate
     reading of the same design.
   - `flyweight_v2_mistral5_eval_embedded`: `eval` with rows that replace
     the token embeddings at given positions, on both paths.
   - Proof: reference embeddings into the runtime answer questions about a
     picture.
2. **Native tower.**
   - CUDA, bf16 tensor-core GEMMs and the diffusion code's bf16 flash
     attention (head width 128 matches).
   - Weights streamed from the host a block at a time (109 MB each), so the
     GPU holds a workspace and two blocks, not 3.1 GiB that the expert cache
     would lose.
   - The workspace is reserved at load from the image token cap, as for
     Qwen.
   - Parity against the torch reference.
3. **Serving.**
   - Preprocessing (resize + normalize) native, matching OpenCV.
   - Image chunks in `mistral5_chat`.
   - Prefix-cache keys carry the image digest: every image's tokens are the
     same `[IMG]` id.
   - Vision weights from Mistral's folder, or from that folder by `--mmproj`
     when the text comes from a GGUF (ox-ox's has no tower).
   - Verify in serve with an image request.

## Results

- **Parity.** The native tower in f32 (the CPU backend's path, and
  `FLYWEIGHT_MISTRAL5_VISION_TC=0`) matches a float64 reference to 2.4e-5.
  On tensor cores (bf16 activations) it is 0.135 relative off float64, against
  0.171 for torch in bf16 as Mistral runs it: the tower amplifies a
  perturbation ~150x. What matters is downstream: teacher-forced over a
  122-token transcription, KL to exact rows is 7.8e-3 (torch bf16 8.8e-3),
  same top token 95.9% (95.1%).
- **A first torch reference was wrong**: cuDNN's TF32 convolution put it
  2.5e-2 off. `tools/mistral5_vision_reference.py` turns TF32 off and has
  `--double`.
- **Speed.** 1540 x 1540 (3025 tokens): 2.2 s, GEMMs at ~43.5 TFLOPS (near the
  half-rate bf16 peak), flash attention 1.24 s at ~29 TFLOPS. A small picture
  is ~226 ms, mostly streaming 3.1 GiB of weights through two slots.
- **Memory.** Reserved at load for `--image-max-tokens` (default 1024):
  563 MiB, expert slots ~1707 -> 1530 on the 12 GB card. 3025 tokens takes
  1093 MiB. `--image-max-tokens 0` leaves the tower out.
- **Preprocessing** (`vision.Mistral5ImagePreprocessor`): mistral_common's
  rule, then scaled further down to fit the cap; OpenCV's float bicubic in
  numpy (4e-4 of 255 from cv2, no OpenCV dependency); transparency over white.
- **Prefix cache.** `BailingEngine` keys a picture's `[IMG]` tokens by its
  content hash and place, so a cached prefix never crosses pictures.

## Later

- Flash attention at 29 TFLOPS is the tower's main cost on big pictures.
- Small pictures pay ~7 ms per step of weight staging; keeping the tower
  resident when VRAM allows would remove it.
