"""Mistral 5's vision tower in torch, from Mistral's own tensors: the ground
truth the native tower is checked against.

    python tools/mistral5_vision_reference.py FOLDER IMAGE [--out x.npz] [--check-transformers]

Preprocessing and the image tokens come from mistral_common's ImageEncoder,
the tower is written from Mistral's checkpoint layout (rope over consecutive
pairs, unfold-ordered patch merging). --check-transformers runs the same
weights through transformers' Pixtral and Mistral 3 projector, a separate
implementation that wants wq/wk permuted, and reports the difference.

Needs torch, safetensors, mistral_common and opencv; none of them are
flyweight dependencies.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

PREFIXES = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm", "vision_language_adapter.")


def load_config(folder: Path) -> dict:
    params = json.loads((folder / "params.json").read_text())
    config = dict(params["vision_encoder"])
    config["norm_eps"] = float(params.get("norm_eps", 1e-5))
    return config


def load_weights(folder: Path, device: str) -> dict[str, torch.Tensor]:
    index = json.loads((folder / "consolidated.safetensors.index.json").read_text())["weight_map"]
    names = [name for name in index if name.startswith(PREFIXES)]
    weights: dict[str, torch.Tensor] = {}
    for file in sorted({index[name] for name in names}):
        with safe_open(folder / file, framework="pt") as handle:
            for name in names:
                if index[name] == file:
                    weights[name] = handle.get_tensor(name).to(device)
    return weights


def encode_image(path: Path, config: dict) -> tuple[list[int], np.ndarray]:
    from mistral_common.tokens.tokenizers.image import ImageConfig, ImageEncoder, SpecialImageIDs
    from mistral_common.protocol.instruct.chunk import ImageChunk
    from PIL import Image

    encoder = ImageEncoder(
        ImageConfig(image_patch_size=config["patch_size"], max_image_size=config["max_image_size"],
                    spatial_merge_size=config["spatial_merge_size"]),
        SpecialImageIDs(img=config["image_token_id"], img_break=config["image_break_token_id"],
                        img_end=config["image_end_token_id"]),
    )
    encoding = encoder(ImageChunk(image=Image.open(path)))
    return list(encoding.tokens), np.asarray(encoding.image, dtype=np.float32)


DTYPE = torch.float32


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # In at least f32, as transformers' bf16 inference does it.
    wide = x.float() if DTYPE == torch.bfloat16 else x
    out = wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + eps)
    return (out * weight.to(out.dtype)).to(DTYPE)


def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x @ weight.to(DTYPE).t()


def rope_angles(rows: int, cols: int, head_dim: int, theta: float, device: str) -> torch.Tensor:
    """[rows * cols, head_dim / 2]: the row's frequencies, then the column's."""
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).double() / head_dim))
    h = torch.arange(rows, device=device).double()[:, None] * freqs[::2][None, :]
    w = torch.arange(cols, device=device).double()[:, None] * freqs[1::2][None, :]
    angles = torch.cat([h[:, None, :].expand(rows, cols, -1), w[None, :, :].expand(rows, cols, -1)], -1)
    return angles.reshape(rows * cols, head_dim // 2)


def rope_pairs(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Rotate consecutive pairs (2i, 2i + 1) of every head: [n, heads, head_dim]."""
    pairs = x.double().reshape(*x.shape[:-1], -1, 2)
    cos, sin = angles.cos()[:, None, :], angles.sin()[:, None, :]
    a, b = pairs[..., 0], pairs[..., 1]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).reshape(x.shape).to(DTYPE)


@torch.no_grad()
def tower(weights: dict[str, torch.Tensor], config: dict, pixels: np.ndarray,
          device: str) -> dict[str, torch.Tensor]:
    """Returns the patch states after the blocks and the language-model rows."""
    width, heads = config["hidden_size"], config["num_attention_heads"]
    head_dim, patch = width // heads, config["patch_size"]
    eps = 1e-5
    image = torch.from_numpy(pixels).to(device, DTYPE)[None]
    grid = F.conv2d(image, weights["vision_encoder.patch_conv.weight"].to(DTYPE), stride=patch)[0]
    rows, cols = grid.shape[1:]
    x = grid.reshape(width, -1).t().contiguous()                       # [rows * cols, width]
    x = rms_norm(x, weights["vision_encoder.ln_pre.weight"], eps)
    angles = rope_angles(rows, cols, head_dim, config["rope_theta"], device)
    for layer in range(config.get("layers_run", config["num_hidden_layers"])):
        p = f"vision_encoder.transformer.layers.{layer}."
        h = rms_norm(x, weights[p + "attention_norm.weight"], eps)
        q = rope_pairs(linear(h, weights[p + "attention.wq.weight"]).view(-1, heads, head_dim), angles)
        k = rope_pairs(linear(h, weights[p + "attention.wk.weight"]).view(-1, heads, head_dim), angles)
        v = linear(h, weights[p + "attention.wv.weight"]).view(-1, heads, head_dim)
        a = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
        x = x + linear(a.transpose(0, 1).reshape(-1, width), weights[p + "attention.wo.weight"])
        h = rms_norm(x, weights[p + "ffn_norm.weight"], eps)
        gate = F.silu(linear(h, weights[p + "feed_forward.w1.weight"]))
        x = x + linear(gate * linear(h, weights[p + "feed_forward.w3.weight"]),
                       weights[p + "feed_forward.w2.weight"])
    patches = x
    h = rms_norm(x, weights["pre_mm_projector_norm.weight"], config["norm_eps"])
    merge = config["spatial_merge_size"]
    unfolded = F.unfold(h.t().reshape(1, width, rows, cols), kernel_size=merge, stride=merge)
    merged = linear(unfolded[0].t(), weights["patch_merger.merging_layer.weight"])
    hidden = linear(merged, weights["vision_language_adapter.w_in.weight"])
    gelu = "tanh" if config.get("projector_gelu_tanh_approximate") else "none"
    out = linear(F.gelu(hidden, approximate=gelu), weights["vision_language_adapter.w_out.weight"])
    return {"patches": patches, "rows": out, "grid": torch.tensor([rows, cols])}


@torch.no_grad()
def transformers_tower(weights: dict[str, torch.Tensor], config: dict, pixels: np.ndarray,
                       device: str) -> dict[str, torch.Tensor]:
    """The same through transformers' Pixtral + Mistral 3 projector."""
    from transformers import MistralConfig, PixtralVisionConfig
    from transformers.models.mistral3.configuration_mistral3 import Mistral3Config
    from transformers.models.mistral3.modeling_mistral3 import Mistral3MultiModalProjector
    from transformers.models.pixtral.modeling_pixtral import PixtralVisionModel

    width, heads = config["hidden_size"], config["num_attention_heads"]
    vision = PixtralVisionConfig(
        hidden_size=width, intermediate_size=config["intermediate_size"],
        num_hidden_layers=config["num_hidden_layers"], num_attention_heads=heads,
        num_channels=config["num_channels"], image_size=config["image_size"],
        patch_size=config["patch_size"], rope_theta=config["rope_theta"], head_dim=width // heads,
        hidden_act="silu",
    )
    full = Mistral3Config(
        vision_config=vision,
        text_config=MistralConfig(hidden_size=weights["vision_language_adapter.w_out.weight"].shape[0],
                                  rms_norm_eps=config["norm_eps"]),
        spatial_merge_size=config["spatial_merge_size"], multimodal_projector_bias=False,
        projector_hidden_act="gelu_pytorch_tanh" if config.get("projector_gelu_tanh_approximate") else "gelu",
    )
    # Built on the host: in f32 it does not fit beside the bf16 weights.
    model = PixtralVisionModel(vision).float().eval()
    projector = Mistral3MultiModalProjector(full).float().eval()

    def permute(t: torch.Tensor) -> torch.Tensor:
        return t.view(heads, width // heads // 2, 2, width).transpose(1, 2).reshape(width, width)

    state = {"patch_conv.weight": weights["vision_encoder.patch_conv.weight"],
             "ln_pre.weight": weights["vision_encoder.ln_pre.weight"]}
    names = {"attention.wq": "attention.q_proj", "attention.wk": "attention.k_proj",
             "attention.wv": "attention.v_proj", "attention.wo": "attention.o_proj",
             "feed_forward.w1": "feed_forward.gate_proj", "feed_forward.w3": "feed_forward.up_proj",
             "feed_forward.w2": "feed_forward.down_proj", "attention_norm": "attention_norm",
             "ffn_norm": "ffn_norm"}
    for layer in range(config["num_hidden_layers"]):
        for old, new in names.items():
            tensor = weights[f"vision_encoder.transformer.layers.{layer}.{old}.weight"]
            if old in ("attention.wq", "attention.wk"):
                tensor = permute(tensor)
            state[f"transformer.layers.{layer}.{new}.weight"] = tensor
    model.load_state_dict({k: v.float().cpu() for k, v in state.items()})
    projector.load_state_dict({
        "norm.weight": weights["pre_mm_projector_norm.weight"].float().cpu(),
        "patch_merger.merging_layer.weight": weights["patch_merger.merging_layer.weight"].float().cpu(),
        "linear_1.weight": weights["vision_language_adapter.w_in.weight"].float().cpu(),
        "linear_2.weight": weights["vision_language_adapter.w_out.weight"].float().cpu(),
    })
    del state
    weights.clear()
    torch.cuda.empty_cache()
    model, projector = model.to(device), projector.to(device)
    image = torch.from_numpy(pixels).to(device)[None]
    sizes = torch.tensor([pixels.shape[1:]], device=device)
    patches = model(image, image_sizes=sizes).last_hidden_state[0]
    return {"patches": patches, "rows": projector(patches, sizes)}


def relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, help="write tokens, pixels and rows to this .npz")
    parser.add_argument("--check-transformers", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--layers", type=int, help="run only the first N blocks (for debugging)")
    parser.add_argument("--double", action="store_true",
                        help="compute in float64: the ground truth, free of TF32 convolutions")
    parser.add_argument("--bf16", action="store_true",
                        help="compute in bfloat16, as Mistral's own inference does")
    args = parser.parse_args()
    global DTYPE
    if args.double:
        DTYPE = torch.float64
    elif args.bf16:
        DTYPE = torch.bfloat16
    # cuDNN runs f32 convolutions in TF32 unless told not to.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    config = load_config(args.folder)
    if args.layers is not None:
        config["layers_run"] = args.layers
    tokens, pixels = encode_image(args.image, config)
    weights = load_weights(args.folder, args.device)
    ours = tower(weights, config, pixels, args.device)
    rows, cols = ours["grid"].tolist()
    print(f"pixels {pixels.shape[2]}x{pixels.shape[1]}, {rows}x{cols} patches, "
          f"{ours['rows'].shape[0]} image rows of {ours['rows'].shape[1]}, {len(tokens)} tokens")
    assert tokens.count(config["image_token_id"]) == ours["rows"].shape[0]
    if args.out:
        np.savez(args.out, tokens=np.asarray(tokens, dtype=np.uint32), pixels=pixels,
                 rows=ours["rows"].float().cpu().numpy(), patches=ours["patches"].float().cpu().numpy())
        print(f"wrote {args.out}")
    if args.check_transformers:
        # Frees the weights on the device: the last thing this does.
        theirs = transformers_tower(weights, config, pixels, args.device)
        print(f"against transformers: patches {relative(ours['patches'], theirs['patches']):.2e}, "
              f"rows {relative(ours['rows'], theirs['rows']):.2e} (relative L2)")


if __name__ == "__main__":
    main()
