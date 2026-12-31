"""Build a toy Mistral 5 ("NemoChonk") checkpoint and compute its logits.

The published model is 63 GB, so nothing real can run in a test. This writes a
model with every kind of block the family has -- gated delta products, sparse
attention, dense and expert feed-forwards, three residual lanes -- in both
containers the runtime reads: a ``mistral5`` GGUF, and the safetensors
directory Mistral publishes (params.json, tekken.json, MXFP4 expert planes).

``reference_logits`` is an independent float64 forward written from the
published modelling code, not from the runtime: it is what the runtime's
numbers are compared with.
"""
from __future__ import annotations

import base64
import json
import struct
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np

GGUF_UINT32, GGUF_FLOAT32, GGUF_BOOL, GGUF_STRING, GGUF_ARRAY = 4, 6, 7, 8, 9
F32, Q8_0, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S, MXFP4 = 0, 8, 16, 17, 18, 21, 22, 39
ALIGNMENT = 32
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


@dataclass
class Mistral5Spec:
    pattern: str = "M-M*EME*E-"
    hidden: int = 64
    dense: int = 96
    lanes: int = 3
    max_forget: float = 0.1
    heads: int = 4
    kv_heads: int = 1
    head_dim: int = 16
    index_heads: int = 2
    index_dim: int = 8
    index_top_k: int = 6
    delta_heads: int = 3
    key_dim: int = 16
    value_dim: int = 8
    updates: int = 3
    conv: int = 4
    experts: int = 12
    used: int = 3
    latent: int = 32
    expert_hidden: int = 64
    expert_scale: float = 3.16
    clamp: float = 16.0
    epsilon: float = 1e-5
    specials: int = 40
    words: tuple[bytes, ...] = (
        b"  ", b"er", b"en", b"th", b"the", b" the", b"He", b"Hel", b"Hello",
        b" world", b"lo", b"ll", b"12", b"345", b"ab", b"abc", b"\n\n",
    )
    tensors: dict[str, np.ndarray] = field(default_factory=dict)
    codes: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    # Expert stacks stored in another GGUF type (with_iq_experts): stack -> (type, bytes).
    packed: dict[str, tuple[int, bytes]] = field(default_factory=dict)

    @property
    def vocabulary(self) -> int:
        return self.specials + 256 + len(self.words)

    def blocks(self) -> list[tuple[str, str, int, int]]:
        out: list[list] = []
        for at, kind in enumerate(self.pattern):
            if kind in "M*":
                out.append([kind, "", at, -1])
            elif kind == "E":
                out[-1][1], out[-1][3] = "E", at
            else:
                out.append(["", "-", -1, at])
        return [tuple(block) for block in out]


SPECIAL_TOKENS = {
    0: "<unk>", 1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 5: "[AVAILABLE_TOOLS]",
    6: "[/AVAILABLE_TOOLS]", 7: "[TOOL_RESULTS]", 8: "[/TOOL_RESULTS]", 9: "[TOOL_CALLS]",
    10: "[IMG]", 11: "<pad>", 12: "[IMG_BREAK]", 13: "[IMG_END]", 17: "[SYSTEM_PROMPT]",
    18: "[/SYSTEM_PROMPT]", 32: "[ARGS]", 34: "[THINK]", 35: "[/THINK]",
    36: "[MODEL_SETTINGS]", 37: "[/MODEL_SETTINGS]",
}


def make_spec(seed: int = 7, **overrides) -> Mistral5Spec:
    """A spec with random weights, shaped as the GGUF stores them (rows first)."""
    spec = Mistral5Spec(**overrides)
    random = np.random.default_rng(seed)

    def dense(name: str, rows: int, columns: int, gain: float = 1.0) -> None:
        values = random.standard_normal((rows, columns)) * gain / np.sqrt(columns)
        spec.tensors[name] = values.astype(np.float32)

    def vector(name: str, size: int, low: float, high: float) -> None:
        spec.tensors[name] = random.uniform(low, high, size).astype(np.float32)

    n = spec.hidden
    dense("token_embd.weight", spec.vocabulary, n, np.sqrt(n))
    dense("output.weight", spec.vocabulary, n, 4.0)
    vector("output_norm.weight", n, 0.5, 1.5)
    vector("output_wide_read.weight", spec.lanes, -2, 2)

    def connection(stem: str) -> None:
        for part in ("read", "write", "retain"):
            vector(f"{stem}_{part}.weight", spec.lanes, -2, 2)

    def feed(stem: str, suffix: str, width: int) -> None:
        dense(f"{stem}ffn_up{suffix}.weight", width, n, 3.0)
        dense(f"{stem}ffn_down{suffix}.weight", n, width, 0.5)

    for index, (mixer, feed_kind, _, _) in enumerate(spec.blocks()):
        stem = f"blk.{index}."
        if mixer:
            connection(stem + "attn")
            vector(stem + "attn_norm.weight", n, 0.5, 1.5)
        if mixer == "*":
            width, kv = spec.heads * spec.head_dim, spec.kv_heads * spec.head_dim
            dense(stem + "attn_q.weight", width, n, 4.0)
            dense(stem + "attn_k.weight", kv, n, 4.0)
            dense(stem + "attn_v.weight", kv, n)
            dense(stem + "attn_output.weight", n, width)
            dense(stem + "idx_wq_b.weight", spec.index_heads * spec.index_dim, n, 2.0)
            dense(stem + "idx_wk.weight", spec.index_dim, n, 2.0)
            dense(stem + "idx_weights.weight", spec.index_heads, n, 2.0)
            for part, size in (("idx_q_norm", n), ("idx_k_norm", spec.index_dim)):
                vector(f"{stem}{part}.weight", size, 0.5, 1.5)
                vector(f"{stem}{part}.bias", size, -0.3, 0.3)
        elif mixer == "M":
            keys = spec.delta_heads * spec.key_dim
            out = spec.delta_heads * spec.value_dim
            dense(stem + "gdp_q.weight", keys, n)
            dense(stem + "gdp_k.weight", keys * spec.updates, n)
            dense(stem + "gdp_v.weight", out * spec.updates, n)
            dense(stem + "gdp_decay.weight", spec.delta_heads, n)
            dense(stem + "gdp_beta.weight", spec.delta_heads * spec.updates, n)
            dense(stem + "gdp_gate.weight", out, n)
            dense(stem + "gdp_out.weight", n, out)
            for part, size in (("q", keys), ("k", keys * spec.updates), ("v", out * spec.updates)):
                dense(f"{stem}gdp_{part}_conv.weight", size, spec.conv, 2.0)
            vector(stem + "gdp_a_log.weight", spec.delta_heads, -3, 0)
            vector(stem + "gdp_dt_bias.weight", spec.delta_heads, -4, 1)
            vector(stem + "gdp_o_norm.weight", out, 0.5, 1.5)
        if not feed_kind:
            continue
        connection(stem + "ffn")
        vector(stem + "ffn_norm.weight", n, 0.5, 1.5)
        if feed_kind == "-":
            feed(stem, "", spec.dense)
            continue
        feed(stem, "_shexp", spec.expert_hidden)
        vector(stem + "moe_sc_read.weight", spec.lanes, -2, 2)
        vector(stem + "moe_sc_norm.weight", n, 0.5, 1.5)
        dense(stem + "ffn_gate_inp.weight", spec.experts, n, 2.0)
        vector(stem + "ffn_exp_probs_b", spec.experts, -0.2, 0.2)
        dense(stem + "moe_down_proj.weight", spec.latent, n)
        vector(stem + "moe_up_norm.weight", spec.latent, 0.5, 1.5)
        dense(stem + "moe_up_proj.weight", n, spec.latent)
        for name, rows, columns in (
            ("ffn_up_exps", spec.expert_hidden, spec.latent),
            ("ffn_down_exps", spec.latent, spec.expert_hidden),
        ):
            # MXFP4 by construction, so both containers hold the same numbers
            # and the reference needs no quantizer.
            code = random.integers(0, 16, (spec.experts, rows, columns), dtype=np.uint8)
            exponent = random.integers(123, 126, (spec.experts, rows, columns // 32), dtype=np.uint8)
            spec.codes[stem + name] = (code, exponent)
            spec.tensors[stem + name + ".weight"] = (
                E2M1[code] * np.repeat(np.exp2(exponent.astype(np.float64) - 127), 32, axis=-1)
            )
    return spec


# --- GGUF -------------------------------------------------------------------

def _string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def byte_alphabet() -> dict[int, str]:
    """GPT-2's printable stand-in for every byte."""
    keep = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    table = {value: chr(value) for value in keep}
    for value in range(256):
        if value not in table:
            table[value] = chr(0x100 + len(table) - len(keep))
    return table


def token_strings(spec: Mistral5Spec) -> list[str]:
    alphabet = byte_alphabet()
    pieces = [bytes([value]) for value in range(256)] + list(spec.words)
    return [SPECIAL_TOKENS.get(i, f"<SPECIAL_{i}>") for i in range(spec.specials)] + [
        "".join(alphabet[value] for value in piece) for piece in pieces
    ]


def _mxfp4_blocks(code: np.ndarray, exponent: np.ndarray) -> bytes:
    """ggml type 39: a scale byte, then byte i holding lanes i and i + 16."""
    lanes = code.reshape(-1, 2, 16)
    packed = (lanes[:, 0] | (lanes[:, 1] << 4)).astype(np.uint8)
    return np.concatenate([exponent.reshape(-1, 1), packed], axis=1).tobytes()


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values.astype(np.float64)))


_IQ3_TABLES: dict[str, np.ndarray] = {}


def _iq3_tables() -> dict[str, np.ndarray]:
    """iq3s_grid (512 x 4), iq3xxs_grid (256 x 4) and ksigns_iq2xs (128 sign
    bytes), parsed from the runtime's header as the Nemotron fixture does;
    those tables are llama.cpp's, checked entry for entry."""
    if not _IQ3_TABLES:
        import re
        header = (Path(__file__).resolve().parents[1] / "native" / "src"
                  / "qwen_iq_tables.h").read_text()

        def table(name: str, size: int) -> np.ndarray:
            body = header.split(f"{name}[{size}] = {{", 1)[1].split("};", 1)[0]
            values = np.array([int(v) for v in re.findall(r"\d+", body)], np.uint64)
            assert values.size == size, name
            return values

        for key, name, size in (("iq3s", "kIq3sGrid", 512), ("iq3xxs", "kIq3xxsGrid", 256)):
            words = table(name, size)
            _IQ3_TABLES[key] = ((words[:, None] >> (8 * np.arange(4, dtype=np.uint64)))
                                & 0xFF).astype(np.float64)
        _IQ3_TABLES["signs"] = table("kIq2xxsSigns", 128).astype(np.uint8)
        for key, name, size in (("iq2s", "kIq2sGrid", 1024), ("iq2xs", "kIq2xsGrid", 512)):
            words = table(name, size)
            _IQ3_TABLES[key] = ((words[:, None] >> (8 * np.arange(8, dtype=np.uint64)))
                                & 0xFF).astype(np.float64)
        body = header.split("kIq2xxsGrid[256][8] = {", 1)[1].split("};", 1)[0]
        _IQ3_TABLES["iq2xxs"] = np.array(re.findall(r"\d+", body), np.float64).reshape(256, 8)
    return _IQ3_TABLES


def _iq3_d(blocks: np.ndarray, unit: np.ndarray) -> np.ndarray:
    """The f16 super-block scale keeping each block at the rms of the values
    it stands for."""
    target = np.sqrt(np.mean(blocks * blocks, axis=1))
    return (target / np.maximum(np.sqrt(np.mean(unit * unit, axis=1)), 1e-30)).astype(np.float16)


def pack_iq3_s(values: np.ndarray, rng) -> tuple[bytes, np.ndarray]:
    """ggml IQ3_S, 110 bytes per 256 values: f16 d, qs[64], qh[8], signs[32],
    scales[4]. Group g (32 values) is the grid entries qs[8g + k] | bit k of
    qh[g] << 8, under d * (1 + 2 * nibble g), each byte of signs[4g + k / 2]
    negating its entry's four values. Random codes -- any well-formed block
    serves -- and the values they decode to."""
    grid = _iq3_tables()["iq3s"]
    blocks = values.reshape(-1, 256).astype(np.float64)
    count = len(blocks)
    qs = rng.integers(0, 256, (count, 8, 8))
    qh = rng.integers(0, 256, (count, 8))
    signs = rng.integers(0, 256, (count, 8, 4))
    scales = rng.integers(0, 16, (count, 8))
    entries = qs | (((qh[:, :, None] >> np.arange(8)) & 1) << 8)
    negate = (signs[:, :, :, None] >> np.arange(8)) & 1          # [count, 8, 4, 8]
    magnitudes = grid[entries].reshape(count, 8, 4, 8)            # entries 2k, 2k + 1 by byte k
    unit = ((1 + 2 * scales)[:, :, None, None] * magnitudes
            * np.where(negate == 1, -1.0, 1.0)).reshape(count, 256)
    d = _iq3_d(blocks, unit)
    raw = np.concatenate([
        d.view(np.uint8).reshape(count, 2), qs.reshape(count, 64).astype(np.uint8),
        qh.astype(np.uint8), signs.reshape(count, 32).astype(np.uint8),
        (scales[:, 0::2] | (scales[:, 1::2] << 4)).astype(np.uint8)], axis=1)
    decoded = d.astype(np.float64)[:, None] * unit
    return raw.tobytes(), decoded.astype(np.float32).reshape(values.shape)


def pack_iq3_xxs(values: np.ndarray, rng) -> tuple[bytes, np.ndarray]:
    """ggml IQ3_XXS, 98 bytes per 256 values: f16 d, qs[64], then a word per
    group of 32: four 7-bit sign selectors (ksigns_iq2xs, one per eight values)
    under a 4-bit scale, d * (0.5 + scale) / 2."""
    tables = _iq3_tables()
    blocks = values.reshape(-1, 256).astype(np.float64)
    count = len(blocks)
    qs = rng.integers(0, 256, (count, 8, 8))
    selectors = rng.integers(0, 128, (count, 8, 4))
    scales = rng.integers(0, 16, (count, 8))
    negate = (tables["signs"][selectors][..., None] >> np.arange(8)) & 1   # [count, 8, 4, 8]
    magnitudes = tables["iq3xxs"][qs].reshape(count, 8, 4, 8)
    unit = ((0.5 + scales)[:, :, None, None] * 0.5 * magnitudes
            * np.where(negate == 1, -1.0, 1.0)).reshape(count, 256)
    d = _iq3_d(blocks, unit)
    words = (scales.astype(np.uint32) << 28) | sum(
        selectors[:, :, k].astype(np.uint32) << (7 * k) for k in range(4))
    raw = np.concatenate([d.view(np.uint8).reshape(count, 2), qs.reshape(count, 64).astype(np.uint8),
                          words.astype("<u4").view(np.uint8).reshape(count, 32)], axis=1)
    decoded = d.astype(np.float64)[:, None] * unit
    return raw.tobytes(), decoded.astype(np.float32).reshape(values.shape)


def _pack_iq2(values: np.ndarray, rng, kind: int) -> tuple[bytes, np.ndarray]:
    """ggml's IQ2 types: per 256 values an f16 d and 32 grid entries of eight
    magnitudes, each with eight signs, under d * (0.5 + scale) / 4.

    IQ2_XXS (66 bytes): per 32 values four entry bytes, then a word of four
    7-bit sign selectors under one 4-bit scale. IQ2_XS (74): 32 u16 of a 9-bit
    entry and a 7-bit selector, then scales[8], a nibble per 16 values, low
    first. IQ2_S (82): qs[32], signs[32], qh[8] with two more entry bits each,
    then the same scales."""
    tables = _iq3_tables()
    blocks = values.reshape(-1, 256).astype(np.float64)
    count = len(blocks)
    grid = tables[{IQ2_XXS: "iq2xxs", IQ2_XS: "iq2xs", IQ2_S: "iq2s"}[kind]]
    entries = rng.integers(0, len(grid), (count, 32))
    if kind == IQ2_S:
        signs = rng.integers(0, 256, (count, 32))
    else:
        selectors = rng.integers(0, 128, (count, 32))
        signs = tables["signs"][selectors]
    if kind == IQ2_XXS:
        scales = rng.integers(0, 16, (count, 8))
        per_entry = np.repeat(scales, 4, axis=1)
    else:
        scales = rng.integers(0, 16, (count, 16))
        per_entry = np.repeat(scales, 2, axis=1)
    negate = (signs[..., None] >> np.arange(8)) & 1
    unit = ((0.5 + per_entry)[..., None] * 0.25 * grid[entries]
            * np.where(negate == 1, -1.0, 1.0)).reshape(count, 256)
    d = _iq3_d(blocks, unit)
    parts = [d.view(np.uint8).reshape(count, 2)]
    if kind == IQ2_XXS:
        chosen = selectors.reshape(count, 8, 4).astype(np.uint32)
        words = (scales.astype(np.uint32) << 28) | sum(chosen[:, :, k] << (7 * k) for k in range(4))
        parts.append(np.concatenate([entries.reshape(count, 8, 4).astype(np.uint8),
                                     words.astype("<u4")[..., None].view(np.uint8)],
                                    axis=2).reshape(count, 64))
    else:
        if kind == IQ2_XS:
            parts.append((entries | (selectors << 9)).astype("<u2").view(np.uint8).reshape(count, 64))
        else:
            high = (entries >> 8).reshape(count, 8, 4)
            parts += [(entries & 255).astype(np.uint8), signs.astype(np.uint8),
                      sum(high[:, :, k] << (2 * k) for k in range(4)).astype(np.uint8)]
        parts.append((scales[:, 0::2] | (scales[:, 1::2] << 4)).astype(np.uint8))
    decoded = d.astype(np.float64)[:, None] * unit
    return np.concatenate(parts, axis=1).tobytes(), decoded.astype(np.float32).reshape(values.shape)


def with_iq_experts(spec: Mistral5Spec, types: dict[str, int], seed: int = 5) -> Mistral5Spec:
    """The spec with the expert stacks named in `types` (``blk.N.ffn_up_exps``
    or ``blk.N.ffn_down_exps``) stored as an IQ2 or IQ3 type, or F32, instead of MXFP4,
    as Unsloth's mixes store some of the published model's down projections:
    random codes at each stack's scale, and the reference made of what they
    decode to. Rows must be a multiple of 256 long."""
    rng = np.random.default_rng(seed)
    packers = {IQ3_S: pack_iq3_s, IQ3_XXS: pack_iq3_xxs,
               **{kind: partial(_pack_iq2, kind=kind) for kind in (IQ2_XXS, IQ2_XS, IQ2_S)},
               F32: lambda values, _: (values.astype("<f4").tobytes(), values)}
    tensors, packed = dict(spec.tensors), dict(spec.packed)
    for stack, kind in types.items():
        raw, decoded = packers[kind](spec.tensors[stack + ".weight"], rng)
        tensors[stack + ".weight"] = decoded
        packed[stack] = (kind, raw)
    return Mistral5Spec(**{**spec.__dict__, "tensors": tensors, "packed": packed})


# runtime name -> (llama.cpp's, the wide_res conversions'), per kind of block.
_SHARED_NAMES = {
    "attn_norm.weight": ("attn_norm.weight",) * 2,
    "attn_read.weight": ("hc_attn_read.weight", "attn_wide_res_read.weight"),
    "attn_write.weight": ("hc_attn_write.weight", "attn_wide_res_write.weight"),
    "attn_retain.weight": ("hc_attn_mix.weight", "attn_wide_res_retention.weight"),
    "ffn_norm.weight": ("ffn_norm.weight",) * 2,
    "ffn_read.weight": ("hc_ffn_read.weight", "ffn_wide_res_read.weight"),
    "ffn_write.weight": ("hc_ffn_write.weight", "ffn_wide_res_write.weight"),
    "ffn_retain.weight": ("hc_ffn_mix.weight", "ffn_wide_res_retention.weight"),
    **{name: (name,) * 2 for name in (
        "ffn_up.weight", "ffn_down.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
        "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ffn_gate_inp.weight")},
    "ffn_exp_probs_b": ("exp_probs_b.bias",) * 2,
    "moe_sc_read.weight": ("hc_moe_read.weight", "ffn_shortcut_wide_res_read.weight"),
    "moe_sc_norm.weight": ("ffn_pre_exp_norm.weight", "ffn_shortcut_norm.weight"),
    "moe_down_proj.weight": ("ffn_latent_down.weight", "ffn_routed_down.weight"),
    "moe_up_norm.weight": ("ffn_routed_norm.weight",) * 2,
    "moe_up_proj.weight": ("ffn_latent_up.weight", "ffn_routed_up.weight"),
    "gdp_q.weight": ("attn_q.weight",) * 2, "gdp_k.weight": ("attn_k.weight",) * 2,
    "gdp_v.weight": ("attn_v.weight",) * 2, "gdp_gate.weight": ("attn_gate.weight",) * 2,
    "gdp_out.weight": ("attn_output.weight", "ssm_out.weight"),
    "gdp_decay.weight": ("ssm_alpha.weight",) * 2, "gdp_beta.weight": ("ssm_beta.weight",) * 2,
    "gdp_a_log.weight": ("ssm_a.weight", "ssm_a"), "gdp_dt_bias.weight": ("ssm_dt.bias",) * 2,
    "gdp_o_norm.weight": ("ssm_norm.weight",) * 2,
    **{name: (name,) * 2 for name in (
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight")},
    "idx_wq_b.weight": ("indexer.attn_q_b.weight",) * 2,
    "idx_wk.weight": ("indexer.attn_k.weight",) * 2,
    "idx_weights.weight": ("indexer.proj.weight",) * 2,
    "idx_q_norm.weight": ("indexer.q_norm.weight",) * 2,
    "idx_q_norm.bias": ("indexer.q_norm.bias",) * 2,
    "idx_k_norm.weight": ("indexer.k_norm.weight",) * 2,
    "idx_k_norm.bias": ("indexer.k_norm.bias",) * 2,
    **{f"nextn.{name}.weight": (f"nextn.{name}.weight",) * 2 for name in (
        "eh_proj", "enorm", "hnorm", "shared_head_norm")},
}


def relayout(spec: Mistral5Spec, layout: str) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """The spec's tensors as another converter writes them, and the expert
    stacks' names back in the spec.

    ``llama`` is llama.cpp's `nemochonk`, ``wide`` the `wide_res_*` naming.
    """
    which = ("llama", "wide").index(layout)
    out: dict[str, np.ndarray] = {}
    stacks: dict[str, str] = {}
    number: dict[int, int] = {}   # the runtime's block -> the converters'
    for index, (mixer, _, _, _) in enumerate(spec.blocks()):
        number[index] = len(set(number.values())) if mixer else number[index - 1]

    def by_update(values: np.ndarray) -> np.ndarray:
        if layout != "llama":
            return values
        split = values.reshape(spec.delta_heads, spec.updates, -1, values.shape[-1])
        return split.transpose(1, 0, 2, 3).reshape(values.shape)

    for name, values in spec.tensors.items():
        if not name.startswith("blk."):
            if name == "output_wide_read.weight":
                name = ("hc_head_read.weight", "wide_res_readout.weight")[which]
                values = _sigmoid(values) if layout == "llama" else values
            out[name] = values
            continue
        _, index, tail = name.split(".", 2)
        stem = f"blk.{number[int(index)]}."
        if tail in ("gdp_q_conv.weight", "gdp_v_conv.weight"):
            continue
        if tail == "gdp_k_conv.weight":
            own = name.removesuffix("gdp_k_conv.weight")
            out[stem + "ssm_conv1d.weight"] = np.concatenate([
                spec.tensors[own + "gdp_q_conv.weight"], by_update(values),
                by_update(spec.tensors[own + "gdp_v_conv.weight"])])
            continue
        if tail in ("gdp_k.weight", "gdp_v.weight", "gdp_beta.weight"):
            values = by_update(values)
        elif tail == "gdp_a_log.weight":
            values = -np.exp(values)
        elif layout == "llama" and tail.endswith("_read.weight"):
            values = _sigmoid(values)
        elif layout == "llama" and tail.endswith("_write.weight"):
            values = 2 * _sigmoid(values)
        elif layout == "llama" and tail.endswith("_retain.weight"):
            values = np.diag(1 - spec.max_forget * _sigmoid(-values))
        renamed = stem + _SHARED_NAMES[tail][which]
        if name.removesuffix(".weight") in spec.codes:
            stacks[renamed] = name.removesuffix(".weight")
        out[renamed] = values
    return out, stacks


def _converter_metadata(spec: Mistral5Spec, layout: str) -> dict[str, object]:
    """What the two other converters write; they leave the layer pattern out."""
    merged: list[list[str]] = []
    for mixer, feed, _, _ in spec.blocks():
        if mixer:
            merged.append([mixer, feed])
        else:
            merged[-1][1] = feed
    shared = {
        "block_count": len(merged),
        "embedding_length": spec.hidden,
        "context_length": 4096,
        "feed_forward_length": [spec.dense if feed == "-" else 0 for _, feed in merged],
        "attention.head_count": spec.heads,
        "attention.head_count_kv": [spec.kv_heads if mixer == "*" else 0 for mixer, _ in merged],
        "attention.key_length": spec.head_dim,
        "attention.value_length": spec.head_dim,
        "attention.layer_norm_rms_epsilon": spec.epsilon,
        "attention.layer_norm_epsilon": 1e-6,
        "attention.indexer.head_count": spec.index_heads,
        "attention.indexer.key_length": spec.index_dim,
        "attention.indexer.top_k": spec.index_top_k,
        "ssm.conv_kernel": spec.conv,
        "ssm.group_count": spec.delta_heads,
        "ssm.state_size": spec.key_dim,
        "ssm.time_step_rank": spec.delta_heads,
        "ssm.inner_size": spec.delta_heads * spec.value_dim,
        "expert_count": spec.experts,
        "expert_used_count": spec.used,
        "expert_shared_count": 1,
        "expert_feed_forward_length": [
            spec.expert_hidden if feed == "E" else 0 for _, feed in merged],
        "expert_weights_scale": spec.expert_scale,
        "expert_weights_norm": True,
        "expert_gating_func": 2,
    }
    if layout == "llama":
        return {**shared, "moe_latent_size": spec.latent, "router_bias_space": "score",
                "hyper_connection.count": spec.lanes}
    return {**shared, "expert_latent_length": spec.latent, "expert_bias_in_logits": False,
            "gdp.householder_count": spec.updates, "wide_residual.stream_count": spec.lanes,
            "wide_residual.max_forget": spec.max_forget,
            "activation.relu_sqr_clamp": spec.clamp}


def write_gguf(path: Path | str, spec: Mistral5Spec, *, expert_type: int = MXFP4,
               layout: str = "ds4", tensor_overrides: dict[str, np.ndarray | None] | None = None,
               dense_q8: bool = False, **metadata_overrides) -> Path:
    """``layout`` is ``ds4`` (the runtime's own), ``llama`` or ``wide``.
    ``dense_q8`` stores every dense matrix whose rows split into 32-blocks as
    Q8_0 (the reference does not round them: compare runtimes, not answers)."""
    def u32(key, value): return _string(key) + struct.pack("<II", GGUF_UINT32, value)
    def f32(key, value): return _string(key) + struct.pack("<If", GGUF_FLOAT32, value)
    def text(key, value): return _string(key) + struct.pack("<I", GGUF_STRING) + _string(value)
    def strings(key, values):
        return (_string(key) + struct.pack("<IIQ", GGUF_ARRAY, GGUF_STRING, len(values))
                + b"".join(map(_string, values)))
    def flag(key, value): return _string(key) + struct.pack("<I?", GGUF_BOOL, value)
    def counts(key, values):
        return (_string(key) + struct.pack("<IIQ", GGUF_ARRAY, GGUF_UINT32, len(values))
                + np.asarray(values, "<u4").tobytes())

    p = "nemochonk." if layout == "llama" else "mistral5."
    entries = {
        "general.architecture": (text, "mistral5"),
        "general.name": (text, "NemoChonk fixture"),
        p + "hybrid_layer_pattern": (text, spec.pattern),
        p + "block_count": (u32, len(spec.blocks())),
        p + "embedding_length": (u32, spec.hidden),
        p + "feed_forward_length": (u32, spec.dense),
        p + "context_length": (u32, 4096),
        p + "attention.head_count": (u32, spec.heads),
        p + "attention.head_count_kv": (u32, spec.kv_heads),
        p + "attention.key_length": (u32, spec.head_dim),
        p + "attention.value_length": (u32, spec.head_dim),
        p + "attention.layer_norm_rms_epsilon": (f32, spec.epsilon),
        p + "wide_residual.count": (u32, spec.lanes),
        p + "wide_residual.max_forget": (f32, spec.max_forget),
        p + "gdp.qk_head_count": (u32, spec.delta_heads),
        p + "gdp.v_head_count": (u32, spec.delta_heads),
        p + "gdp.qk_head_dim": (u32, spec.key_dim),
        p + "gdp.v_head_dim": (u32, spec.value_dim),
        p + "gdp.conv_kernel": (u32, spec.conv),
        p + "gdp.num_householder": (u32, spec.updates),
        p + "gdp.decay_lower_bound": (f32, 0.0),
        p + "expert_count": (u32, spec.experts),
        p + "expert_used_count": (u32, spec.used),
        p + "expert_shared_count": (u32, 1),
        p + "expert_latent_dim": (u32, spec.latent),
        p + "expert_feed_forward_length": (u32, spec.expert_hidden),
        p + "expert_weight_scale": (f32, spec.expert_scale),
        p + "router_bias_space": (text, "score"),
        p + "squared_relu_tanh_clamp_scale": (f32, spec.clamp),
        p + "dsa.head_count": (u32, spec.index_heads),
        p + "dsa.head_dim": (u32, spec.index_dim),
        p + "dsa.top_k": (u32, spec.index_top_k),
        "tokenizer.ggml.model": (text, "gpt2"),
        "tokenizer.ggml.pre": (text, "tekken"),
        "tokenizer.ggml.tekken_special_count": (u32, spec.specials),
        "tokenizer.ggml.bos_token_id": (u32, 1),
        "tokenizer.ggml.eos_token_id": (u32, 2),
        "tokenizer.ggml.tokens": (strings, token_strings(spec)),
        "tokenizer.ggml.merges": (strings, []),
    }
    tensors, stacks = spec.tensors, {
        name: name.removesuffix(".weight") for name in spec.tensors
        if name.removesuffix(".weight") in spec.codes}
    if layout != "ds4":
        tensors, stacks = relayout(spec, layout)
        entries = {key: entry for key, entry in entries.items()
                   if not key.startswith(p) and "mistral5." not in key
                   and key != "tokenizer.ggml.tekken_special_count"}
        entries["general.architecture"] = (text, p[:-1])
        entries["tokenizer.ggml.pre"] = (text, "tekken-num3")
        entries["tokenizer.ggml.token_type"] = (
            counts, [3 if i < spec.specials else 1 for i in range(spec.vocabulary)])
        # Taken from the vocabulary's order instead; this one would be wrong.
        entries["tokenizer.ggml.merges"] = (strings, ["H e"])
        writers = {bool: flag, int: u32, float: f32, str: text, list: counts}
        for key, value in _converter_metadata(spec, layout).items():
            entries[p + key] = (writers[type(value)], value)
    for name, replacement in (tensor_overrides or {}).items():
        if replacement is None:
            del tensors[name]
        else:
            tensors[name] = replacement
    for key, value in metadata_overrides.items():
        name = p + key.replace("__", ".")
        if value is None:
            del entries[name]
        else:
            entries[name] = (entries[name][0], value)

    directory, data = b"", b""
    for name, values in tensors.items():
        kind = expert_type if name in stacks else F32
        if (kind == F32 and dense_q8 and values.ndim == 2 and values.shape[1] % 32 == 0
                and name != "token_embd.weight"):
            kind = Q8_0
        if name in stacks and stacks[name] in spec.packed:
            kind, payload = spec.packed[stacks[name]]
        else:
            payload = (_mxfp4_blocks(*spec.codes[stacks[name]]) if kind == MXFP4
                       else _q8_0_blocks(values) if kind == Q8_0
                       else values.astype(np.float32).tobytes())
        shape = values.shape[::-1]
        if layout == "wide":   # as published: every shape padded to four dimensions
            shape += (1,) * (4 - len(shape))
        directory += _string(name) + struct.pack("<I", len(shape))
        directory += b"".join(struct.pack("<Q", size) for size in shape)
        directory += struct.pack("<IQ", kind, len(data))
        data += payload + b"\0" * (-len(payload) % ALIGNMENT)
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(entries))
    header += b"".join(write(key, value) for key, (write, value) in entries.items()) + directory
    header += b"\0" * (-len(header) % ALIGNMENT)
    Path(path).write_bytes(header + data)
    return Path(path)


def make_draft(spec: Mistral5Spec, seed: int = 23) -> Mistral5Spec:
    """A draft block for `spec`: an attention block with experts, blk.0, on a
    plain residual, and the nextn.* tensors around it."""
    same = {name: getattr(spec, name) for name in (
        "hidden", "heads", "kv_heads", "head_dim", "index_heads", "index_dim", "index_top_k",
        "experts", "used", "latent", "expert_hidden", "expert_scale", "clamp", "epsilon")}
    draft = make_spec(seed, pattern="*E", **same)
    for name in list(draft.tensors):
        if name.startswith("output") or name.endswith(
                ("_read.weight", "_write.weight", "_retain.weight")):
            del draft.tensors[name]
    random, n = np.random.default_rng(seed + 1), spec.hidden
    draft.tensors["blk.0.nextn.eh_proj.weight"] = (
        random.standard_normal((n, 2 * n)) / np.sqrt(n)).astype(np.float32)
    for name in ("enorm", "hnorm", "shared_head_norm"):
        draft.tensors[f"blk.0.nextn.{name}.weight"] = random.uniform(0.5, 1.5, n).astype(np.float32)
    return draft


def write_draft_gguf(path: Path | str, draft: Mistral5Spec) -> Path:
    """The draft block in a file of its own, as llama.cpp's converter writes it."""
    return write_gguf(path, draft, layout="llama")


def _q8_0_blocks(values: np.ndarray) -> bytes:
    """ggml's Q8_0: per 32 values an fp16 scale max|x| / 127, then 32 int8 codes."""
    blocks = values.astype(np.float32).reshape(-1, 32)
    scale = (np.abs(blocks).max(-1, keepdims=True) / 127).astype(np.float16)
    wide = scale.astype(np.float32)
    codes = np.clip(np.round(np.divide(blocks, wide, out=np.zeros_like(blocks), where=wide > 0)),
                    -127, 127).astype(np.int8)
    return np.concatenate([scale.view(np.uint8), codes.view(np.uint8)], axis=1).tobytes()


# --- The published safetensors directory --------------------------------------

def _bf16(values: np.ndarray) -> np.ndarray:
    return (values.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def truncate_to_bf16(spec: Mistral5Spec) -> Mistral5Spec:
    """Round every dense weight to what a BF16 shard can hold, in place."""
    for name, values in spec.tensors.items():
        if name.removesuffix(".weight") not in spec.codes and not name.endswith("ffn_exp_probs_b"):
            spec.tensors[name] = (_bf16(values).astype(np.uint32) << 16).view(np.float32)
    return spec


OFFICIAL = {
    "attn_norm.weight": "attention_norm.weight", "ffn_norm.weight": "ffn_norm.weight",
    "attn_q.weight": "attention.wq.weight", "attn_k.weight": "attention.wk.weight",
    "attn_v.weight": "attention.wv.weight", "attn_output.weight": "attention.wo.weight",
    "idx_q_norm.weight": "attention.indexer.q_input_norm.weight",
    "idx_q_norm.bias": "attention.indexer.q_input_norm.bias",
    "idx_wq_b.weight": "attention.indexer.wq_b.weight",
    "idx_wk.weight": "attention.indexer.wk.weight",
    "idx_k_norm.weight": "attention.indexer.k_norm.weight",
    "idx_k_norm.bias": "attention.indexer.k_norm.bias",
    "idx_weights.weight": "attention.indexer.weights_proj.weight",
    "gdp_q.weight": "attention.wq.weight", "gdp_k.weight": "attention.wk.weight",
    "gdp_v.weight": "attention.wv.weight", "gdp_decay.weight": "attention.w_decay.weight",
    "gdp_beta.weight": "attention.w_beta.weight", "gdp_gate.weight": "attention.wo_gate.weight",
    "gdp_out.weight": "attention.wo.weight", "gdp_q_conv.weight": "attention.q_conv1d.weight",
    "gdp_k_conv.weight": "attention.k_conv1d.weight",
    "gdp_v_conv.weight": "attention.v_conv1d.weight",
    "gdp_a_log.weight": "attention.decay.A_log", "gdp_dt_bias.weight": "attention.decay.dt_bias",
    "gdp_o_norm.weight": "attention.o_norm.weight",
    "ffn_up.weight": "ffn.ffn.w1.weight", "ffn_down.weight": "ffn.ffn.w2.weight",
    "moe_sc_read.weight": "shortcut_moe_reader.read_logit",
    "moe_sc_norm.weight": "shortcut_moe_pre_norm.weight",
    "ffn_gate_inp.weight": "gate.weight", "ffn_exp_probs_b": "router_biases",
    "moe_down_proj.weight": "routed_expert_down_proj.weight",
    "moe_up_norm.weight": "routed_expert_norm.weight",
    "moe_up_proj.weight": "routed_expert_up_proj.weight",
    "ffn_up_shexp.weight": "shared_experts.w1.weight",
    "ffn_down_shexp.weight": "shared_experts.w2.weight",
}
for _side, _name in (("attn", "attention_connection"), ("ffn", "ffn_connection")):
    OFFICIAL[f"{_side}_read.weight"] = f"{_name}.reader.read_logit"
    OFFICIAL[f"{_side}_write.weight"] = f"{_name}.writer.write_logit"
    OFFICIAL[f"{_side}_retain.weight"] = f"{_name}.writer.discount.retention_logit"


@dataclass
class VisionSpec:
    """A small Pixtral tower in Mistral's names; values already BF16-exact."""
    config: dict
    tensors: dict[str, np.ndarray]


def make_vision(spec: Mistral5Spec, seed: int = 11, layers: int = 2, width: int = 128,
                intermediate: int = 96) -> VisionSpec:
    rng = np.random.default_rng(seed)

    def weight(*shape: int, scale: float | None = None) -> np.ndarray:
        values = rng.standard_normal(shape) * (scale or 1.0 / np.sqrt(shape[-1]))
        return _from_bf16(_bf16(values))

    def norm(n: int) -> np.ndarray:
        return _from_bf16(_bf16(1.0 + 0.1 * rng.standard_normal(n)))

    tensors = {
        "vision_encoder.patch_conv.weight": weight(width, 3, 14, 14, scale=0.05),
        "vision_encoder.ln_pre.weight": norm(width),
        "pre_mm_projector_norm.weight": norm(width),
        "patch_merger.merging_layer.weight": weight(width, 4 * width),
        "vision_language_adapter.w_in.weight": weight(spec.hidden, width),
        "vision_language_adapter.w_out.weight": weight(spec.hidden, spec.hidden),
    }
    for layer in range(layers):
        p = f"vision_encoder.transformer.layers.{layer}."
        for name in ("wq", "wk", "wv", "wo"):
            tensors[p + f"attention.{name}.weight"] = weight(width, width)
        tensors[p + "feed_forward.w1.weight"] = weight(intermediate, width)
        tensors[p + "feed_forward.w3.weight"] = weight(intermediate, width)
        tensors[p + "feed_forward.w2.weight"] = weight(width, intermediate)
        tensors[p + "attention_norm.weight"] = norm(width)
        tensors[p + "ffn_norm.weight"] = norm(width)
    config = {
        "image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13,
        "intermediate_size": intermediate, "num_hidden_layers": layers,
        "num_attention_heads": width // 128, "mm_projector_id": "patch_merge",
        "spatial_merge_size": 2, "hidden_size": width, "num_channels": 3, "image_size": 1540,
        "max_image_size": 1540, "patch_size": 14, "rope_theta": 10000.0,
        "add_pre_mm_projector_layer_norm": True, "adapter_bias": False,
        "projector_gelu_tanh_approximate": True,
    }
    return VisionSpec(config, tensors)


def _from_bf16(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def reference_vision_rows(vision: VisionSpec, pixels: np.ndarray, epsilon: float) -> np.ndarray:
    """float64 Pixtral tower: pixels [3][H][W] -> [(H/28) * (W/28)][hidden]."""
    w = {name: values.astype(np.float64) for name, values in vision.tensors.items()}
    c = vision.config
    width, heads, patch = c["hidden_size"], c["num_attention_heads"], c["patch_size"]
    _, height, wide = pixels.shape
    rows, cols = height // patch, wide // patch
    grid = pixels.astype(np.float64).reshape(3, rows, patch, cols, patch).transpose(1, 3, 0, 2, 4)
    x = grid.reshape(rows * cols, -1) @ w["vision_encoder.patch_conv.weight"].reshape(width, -1).T

    def rms(v, weight, eps=1e-5):
        return v / np.sqrt((v * v).mean(-1, keepdims=True) + eps) * weight

    freqs = 1.0 / c["rope_theta"] ** (np.arange(0, 128, 2) / 128)
    py, px = np.divmod(np.arange(rows * cols), cols)
    angles = np.concatenate([py[:, None] * freqs[::2][None], px[:, None] * freqs[1::2][None]], 1)

    def rope(t):   # [n, heads, 128], consecutive pairs
        a, b = t[..., 0::2], t[..., 1::2]
        cos, sin = np.cos(angles)[:, None], np.sin(angles)[:, None]
        out = np.empty_like(t)
        out[..., 0::2], out[..., 1::2] = a * cos - b * sin, a * sin + b * cos
        return out

    x = rms(x, w["vision_encoder.ln_pre.weight"])
    for layer in range(c["num_hidden_layers"]):
        p = f"vision_encoder.transformer.layers.{layer}."
        h = rms(x, w[p + "attention_norm.weight"])
        q = rope((h @ w[p + "attention.wq.weight"].T).reshape(-1, heads, 128))
        k = rope((h @ w[p + "attention.wk.weight"].T).reshape(-1, heads, 128))
        v = (h @ w[p + "attention.wv.weight"].T).reshape(-1, heads, 128)
        scores = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(128)
        scores = np.exp(scores - scores.max(-1, keepdims=True))
        scores /= scores.sum(-1, keepdims=True)
        x = x + np.einsum("hqk,khd->qhd", scores, v).reshape(-1, width) @ w[p + "attention.wo.weight"].T
        h = rms(x, w[p + "ffn_norm.weight"])
        gate = h @ w[p + "feed_forward.w1.weight"].T
        x = x + (gate / (1 + np.exp(-gate)) * (h @ w[p + "feed_forward.w3.weight"].T)) \
            @ w[p + "feed_forward.w2.weight"].T
    h = rms(x, w["pre_mm_projector_norm.weight"], epsilon).reshape(rows, cols, width)
    # torch's unfold: channel-major, then the window's (y, x).
    windows = h.reshape(rows // 2, 2, cols // 2, 2, width).transpose(0, 2, 4, 1, 3)
    merged = windows.reshape(-1, 4 * width) @ w["patch_merger.merging_layer.weight"].T
    hidden = merged @ w["vision_language_adapter.w_in.weight"].T
    hidden = 0.5 * hidden * (1 + np.tanh(0.7978845608028654 * (hidden + 0.044715 * hidden ** 3)))
    return hidden @ w["vision_language_adapter.w_out.weight"].T


def write_checkpoint(directory: Path | str, spec: Mistral5Spec, *, shards: int = 2,
                     params_overrides: dict | None = None,
                     vision: VisionSpec | None = None) -> Path:
    """The layout of mistralai/NemoChonk-*: no config.json, MXFP4 planes as U8."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    blocks = spec.blocks()
    entries: dict[str, tuple[str, tuple[int, ...], bytes]] = {}

    def add(name: str, values: np.ndarray) -> None:
        if name.endswith("router_biases"):
            entries[name] = ("F32", values.shape, values.astype(np.float32).tobytes())
        else:
            entries[name] = ("BF16", values.shape, _bf16(values).tobytes())

    for name, values in spec.tensors.items():
        if not name.startswith("blk."):
            add({"token_embd.weight": "tok_embeddings.weight", "output.weight": "output.weight",
                 "output_norm.weight": "norm.weight",
                 "output_wide_read.weight": "wide_residual_readout.read_logit"}[name], values)
            continue
        _, number, tail = name.split(".", 2)
        mixer, feed, mixer_at, feed_at = blocks[int(number)]
        # Experts are stored under their mixer's number; only a dense
        # feed-forward has one of its own.
        own = not mixer or (feed == "-" and tail.startswith("ffn"))
        stem = f"layers.{feed_at if own else mixer_at}."
        if tail in ("ffn_up_exps.weight", "ffn_down_exps.weight"):
            side = "w1" if "up" in tail else "w2"
            code, exponent = spec.codes[name.removesuffix(".weight")]
            for expert in range(spec.experts):
                pairs = code[expert].reshape(code.shape[1], -1, 2)
                packed = (pairs[..., 0] | (pairs[..., 1] << 4)).astype(np.uint8)
                key = f"{stem}experts.{expert}.{side}.weight"
                entries[key] = ("U8", packed.shape, packed.tobytes())
                entries[key + "_scale"] = ("U8", exponent[expert].shape, exponent[expert].tobytes())
            continue
        add(stem + OFFICIAL[tail], values)
        if values.ndim == 2 and tail.startswith(("attn_q", "gdp_q.", "ffn_up")):
            # Activation calibration for FP8 serving; a loader must ignore it.
            entries[stem + OFFICIAL[tail].replace(".weight", ".qscale_weight")] = (
                "U8", (values.shape[0], values.shape[1] // 32),
                bytes(values.shape[0] * (values.shape[1] // 32)))

    for name, values in (vision.tensors.items() if vision else ()):
        add(name, values)

    names = sorted(entries)
    index = {}
    for shard in range(shards):
        file = f"consolidated-{shard + 1:05d}-of-{shards:05d}.safetensors"
        header, data = {}, b""
        for name in names[shard::shards]:
            kind, shape, payload = entries[name]
            header[name] = {"dtype": kind, "shape": list(shape),
                            "data_offsets": [len(data), len(data) + len(payload)]}
            data += payload
            index[name] = file
        raw = json.dumps(header).encode()
        raw += b" " * (-len(raw) % 8)
        (directory / file).write_bytes(struct.pack("<Q", len(raw)) + raw + data)
    (directory / "consolidated.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": index}))
    params = {
        "dim": spec.hidden, "n_layers": len(spec.pattern), "head_dim": spec.head_dim,
        "hidden_dim": spec.dense, "n_heads": spec.heads, "n_kv_heads": spec.kv_heads,
        "norm_eps": spec.epsilon, "vocab_size": spec.vocabulary, "tied_embeddings": False,
        "max_position_embeddings": 4096, "nope": "nope",
        "dsa": {"topk": spec.index_top_k, "n_heads": spec.index_heads,
                "head_dim": spec.index_dim, "rope_head_dim": 0, "norm_eps": 1e-6},
        "moe": {"num_experts": spec.experts, "num_experts_per_tok": spec.used,
                "num_expert_groups": 1, "routed_scale": spec.expert_scale,
                "expert_hidden_dim": spec.expert_hidden, "num_shared_experts": 1,
                "expert_latent_dim": spec.latent, "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True, "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": "score"},
        "hybrid_layer_pattern": spec.pattern, "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": spec.clamp,
        "gdp": {"n_qk_heads": spec.delta_heads, "n_v_heads": spec.delta_heads,
                "qk_head_dim": spec.key_dim, "v_head_dim": spec.value_dim,
                "conv_kernel_size": spec.conv, "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": spec.updates},
        "residual": {"residual_discount": None, "wide_residual": {
            "num_residuals": spec.lanes, "wide_embedding": False,
            "retention": {"init": 0.999, "max_forget": spec.max_forget}}},
        "converted": {"PackMxfp4RoutedExperts": True},
    }
    if vision:
        params["vision_encoder"] = vision.config
    params.update(params_overrides or {})
    (directory / "params.json").write_text(json.dumps(params))
    pieces = [bytes([value]) for value in range(256)] + list(spec.words)
    (directory / "tekken.json").write_text(json.dumps({
        "config": {"pattern": TEKKEN_V15, "num_vocab_tokens": spec.vocabulary,
                   "default_vocab_size": spec.vocabulary,
                   "default_num_special_tokens": spec.specials, "version": "v15"},
        "vocab": [{"rank": rank, "token_bytes": base64.b64encode(piece).decode(),
                   "token_str": piece.decode("utf-8", errors="replace")}
                  for rank, piece in enumerate(pieces)],
        "special_tokens": [{"rank": rank, "token_str": SPECIAL_TOKENS.get(rank, f"<SPECIAL_{rank}>"),
                            "is_control": True} for rank in range(spec.specials)],
    }), encoding="utf-8")
    return directory


TEKKEN_V15 = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


# --- The reference forward ------------------------------------------------------

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _rms(x, gain, epsilon):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + epsilon) * gain


def _layer_norm(x, gain, bias):
    centered = x - x.mean(-1, keepdims=True)
    return centered / np.sqrt(np.mean(centered ** 2, -1, keepdims=True) + 1e-6) * gain + bias


_TURBO_CODEBOOKS = {
    "turbo3": np.array([-2.15194570, -1.34390928, -0.75600528, -0.24509418,
                        0.24509418, 0.75600528, 1.34390928, 2.15194570]),
    "turbo4": np.array([-2.73258956, -2.06901721, -1.61804637, -1.25623118,
                        -0.94234045, -0.65675911, -0.38804829, -0.12839503,
                        0.12839503, 0.38804829, 0.65675911, 0.94234045,
                        1.25623118, 1.61804637, 2.06901721, 2.73258956]),
}


def _turbo_rotation(dim: int, stream: int) -> np.ndarray:
    """native/src/turboquant.h's R = H S, as a matrix."""
    index = np.arange(dim, dtype=np.uint64)
    h = (index * 0x9E3779B9 + stream * 0x85EBCA6B + 0x165667B1) & 0xFFFFFFFF
    h ^= h >> 15
    h = (h * 0x2545F491) & 0xFFFFFFFF
    h ^= h >> 13
    signs = np.where(h & 1, -1.0, 1.0)
    hadamard = np.ones((1, 1))
    while len(hadamard) < dim:
        hadamard = np.block([[hadamard, hadamard], [hadamard, -hadamard]])
    return hadamard / np.sqrt(dim) * signs


def _turbo_cached(rows: np.ndarray, cache_type: str, head_dim: int, stream: int) -> np.ndarray:
    codebook = _TURBO_CODEBOOKS[cache_type]
    rotation = _turbo_rotation(head_dim, stream)
    heads = rows.reshape(len(rows), -1, head_dim)
    blocks = (heads @ rotation.T).reshape(len(rows), -1, 32)
    rms = np.sqrt((blocks * blocks).mean(-1, keepdims=True))
    chosen = codebook[np.abs(blocks / np.where(rms, rms, 1.0) - codebook[:, None, None, None]
                             ).argmin(0)]
    fit = (blocks * chosen).sum(-1, keepdims=True) / (chosen * chosen).sum(-1, keepdims=True)
    scale = np.where(rms, fit, 0.0).astype(np.float16).astype(np.float64)
    decoded = (scale * chosen).reshape(heads.shape)
    return (decoded @ rotation).reshape(rows.shape)


def cached(rows: np.ndarray, cache_type: str, head_dim: int = 0, stream: int = 0) -> np.ndarray:
    """What an attention cache of this type gives back for `rows`. A turbo cache
    rotates heads of `head_dim` under `stream`."""
    if cache_type == "f32":
        return rows
    if cache_type == "f16":
        return rows.astype(np.float16).astype(np.float64)
    if cache_type == "bf16":
        bits = rows.astype(np.float32).view(np.uint32).astype(np.uint64)
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
        return bits.astype(np.uint32).view(np.float32).astype(np.float64)
    if cache_type in _TURBO_CODEBOOKS:
        return _turbo_cached(rows, cache_type, head_dim, stream)
    assert cache_type == "q8_0"
    padded = np.pad(rows, ((0, 0), (0, -rows.shape[1] % 32))).reshape(len(rows), -1, 32)
    scale = (np.abs(padded).max(-1, keepdims=True) / 127).astype(np.float16).astype(np.float64)
    levels = np.clip(np.rint(padded / np.where(scale, scale, 1.0)), -127, 127)
    return (levels * scale).reshape(len(rows), -1)[:, : rows.shape[1]]


def mx8_round(x: np.ndarray) -> np.ndarray:
    """MXFP8 as the device's MX expert kernel rounds activations: blocks of 32
    along the last axis, scaled by the smallest power of two that keeps them
    within E4M3's 448, each value rounded to E4M3 (nearest, ties to even)."""
    blocks = x.reshape(*x.shape[:-1], -1, 32)
    largest = np.abs(blocks).max(-1, keepdims=True)
    exponent = np.where(largest > 0, np.ceil(np.log2(np.maximum(largest, 1e-300) / 448.0)), 0.0)
    scale = np.exp2(np.clip(exponent, -127, 127))
    v = blocks / scale
    magnitude = np.abs(v)
    step = np.exp2(np.maximum(np.floor(np.log2(np.maximum(magnitude, 2.0**-6))), -6.0) - 3.0)
    rounded = np.minimum(np.round(magnitude / step) * step, 448.0) * np.sign(v)
    return (rounded * scale).reshape(x.shape)


def reference_logits(
    spec: Mistral5Spec, tokens: list[int], cache_types: tuple[str, str] = ("f32", "f32"),
    embedded: tuple[list[int], np.ndarray] | None = None, mx_experts: bool = False,
    draft: Mistral5Spec | None = None,
) -> np.ndarray:
    """float64 logits for every position: [tokens, vocabulary]. `embedded`,
    (positions, rows), replaces those tokens' embeddings. `mx_experts` rounds
    the routed experts' inputs to MXFP8 (mx8_round), as the MX kernel does.
    With `draft`, its logits too: row t guesses token t + 2 (the last row has
    no next token and means nothing)."""
    quantize = mx8_round if mx_experts else (lambda x: x)
    w = {name: values.astype(np.float64) for name, values in spec.tensors.items()}
    if draft is not None:
        w |= {name.replace("blk.0.", "mtp."): values.astype(np.float64)
              for name, values in draft.tensors.items() if name.startswith("blk.0.")}
    count = len(tokens)
    inputs = w["token_embd.weight"][tokens]
    if embedded is not None:
        inputs[list(embedded[0])] = np.asarray(embedded[1], dtype=np.float32).astype(np.float64)
    lanes = np.repeat(inputs[None], spec.lanes, axis=0)

    def read(logits):
        return np.einsum("k,ktn->tn", _sigmoid(logits), lanes)

    def write(stem, update):
        retain, gain = w[stem + "_retain.weight"], w[stem + "_write.weight"]
        keep = 1.0 - spec.max_forget * _sigmoid(-retain)
        return keep[:, None, None] * lanes + (2 * _sigmoid(gain))[:, None, None] * update[None]

    def activate(x):
        return np.maximum(spec.clamp * np.tanh(x / spec.clamp), 0.0) ** 2

    def convolve(x, taps):
        padded = np.concatenate([np.zeros((spec.conv - 1, x.shape[1])), x])
        mixed = sum(padded[j:j + count] * taps[:, j] for j in range(spec.conv))
        return mixed * _sigmoid(mixed)

    def delta(stem, x):
        H, K, V, U = spec.delta_heads, spec.key_dim, spec.value_dim, spec.updates
        def project(name): return x @ w[stem + name + ".weight"].T
        q = convolve(project("gdp_q"), w[stem + "gdp_q_conv.weight"]).reshape(count, H, K)
        k = convolve(project("gdp_k"), w[stem + "gdp_k_conv.weight"]).reshape(count, H, U, K)
        v = convolve(project("gdp_v"), w[stem + "gdp_v_conv.weight"]).reshape(count, H, U, V)
        q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6) / np.sqrt(K)
        k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
        beta = _sigmoid(project("gdp_beta")).reshape(count, H, U)
        rate = np.exp(w[stem + "gdp_a_log.weight"]) * np.log1p(
            np.exp(project("gdp_decay") + w[stem + "gdp_dt_bias.weight"]))
        out = np.zeros((count, H, V))
        for h in range(H):
            state = np.zeros((K, V))
            for t in range(count):
                state = state * np.exp(-rate[t, h])
                for u in range(U):
                    key = k[t, h, u]
                    state = state + beta[t, h, u] * np.outer(key, v[t, h, u] - key @ state)
                out[t, h] = q[t, h] @ state
        gate = project("gdp_gate").reshape(count, H, V)
        out = _rms(out * gate * _sigmoid(gate), 1.0, spec.epsilon).reshape(count, H * V)
        return (out * w[stem + "gdp_o_norm.weight"]) @ w[stem + "gdp_out.weight"].T

    def attend(stem, x):
        H, D, G = spec.heads, spec.head_dim, spec.kv_heads
        q = (x @ w[stem + "attn_q.weight"].T).reshape(count, H, D)
        k = cached(x @ w[stem + "attn_k.weight"].T, cache_types[0], D, 0)
        v = cached(x @ w[stem + "attn_v.weight"].T, cache_types[1], D, 1)
        k, v = (np.repeat(rows.reshape(count, G, D), H // G, axis=1) for rows in (k, v))
        iq = _layer_norm(x, w[stem + "idx_q_norm.weight"], w[stem + "idx_q_norm.bias"])
        iq = (iq @ w[stem + "idx_wq_b.weight"].T).reshape(count, spec.index_heads, spec.index_dim)
        ik = _layer_norm(x @ w[stem + "idx_wk.weight"].T,
                         w[stem + "idx_k_norm.weight"], w[stem + "idx_k_norm.bias"])
        ik = cached(ik, "q8_0" if cache_types[0].startswith("turbo") else cache_types[0])
        mix = x @ w[stem + "idx_weights.weight"].T / np.sqrt(spec.index_heads * spec.index_dim)
        out = np.zeros((count, H, D))
        for t in range(count):
            chosen = np.arange(t + 1)
            if t + 1 > spec.index_top_k:
                score = mix[t] @ np.maximum(iq[t] @ ik[: t + 1].T, 0.0)
                chosen = np.sort(np.argsort(-score, kind="stable")[: spec.index_top_k])
            logits = np.einsum("hd,shd->hs", q[t], k[chosen]) / np.sqrt(D)
            share = np.exp(logits - logits.max(-1, keepdims=True))
            share /= share.sum(-1, keepdims=True)
            out[t] = np.einsum("hs,shd->hd", share, v[chosen])
        return out.reshape(count, H * D) @ w[stem + "attn_output.weight"].T

    def routed(stem, x):
        logits = x @ w[stem + "ffn_gate_inp.weight"].T
        latent = x @ w[stem + "moe_down_proj.weight"].T
        total = np.zeros_like(latent)
        for t in range(count):
            rank = _sigmoid(logits[t]) + w[stem + "ffn_exp_probs_b"]
            chosen = np.argsort(-rank, kind="stable")[: spec.used]
            share = _sigmoid(logits[t, chosen])
            for expert, weight in zip(chosen, share / share.sum() * spec.expert_scale):
                hidden = activate(w[stem + "ffn_up_exps.weight"][expert] @ quantize(latent[t]))
                total[t] += weight * (w[stem + "ffn_down_exps.weight"][expert] @ quantize(hidden))
        return _rms(total, w[stem + "moe_up_norm.weight"], spec.epsilon) @ w[stem + "moe_up_proj.weight"].T

    for index, (mixer, feed_kind, _, _) in enumerate(spec.blocks()):
        stem = f"blk.{index}."
        if feed_kind == "E":
            before = _rms(read(w[stem + "moe_sc_read.weight"]), w[stem + "moe_sc_norm.weight"], spec.epsilon)
        if mixer:
            x = _rms(read(w[stem + "attn_read.weight"]), w[stem + "attn_norm.weight"], spec.epsilon)
            lanes = write(stem + "attn", (delta if mixer == "M" else attend)(stem, x))
        if not feed_kind:
            continue
        x = _rms(read(w[stem + "ffn_read.weight"]), w[stem + "ffn_norm.weight"], spec.epsilon)
        suffix = "" if feed_kind == "-" else "_shexp"
        update = (activate(x @ w[f"{stem}ffn_up{suffix}.weight"].T)
                  @ w[f"{stem}ffn_down{suffix}.weight"].T)
        if feed_kind == "E":
            update = update + routed(stem, before)
        lanes = write(stem + "ffn", update)
    hidden = _rms(read(w["output_wide_read.weight"]), w["output_norm.weight"], spec.epsilon)
    logits = hidden @ w["output.weight"].T
    if draft is None:
        return logits

    def norm(name, x):
        return _rms(x, w[f"mtp.{name}.weight"], spec.epsilon)

    following = np.concatenate([inputs[1:], np.zeros((1, spec.hidden))])
    x = np.concatenate([norm("nextn.enorm", following), norm("nextn.hnorm", hidden)], -1)
    x = x @ w["mtp.nextn.eh_proj.weight"].T
    experts = routed("mtp.", norm("moe_sc_norm", x))
    x = x + attend("mtp.", norm("attn_norm", x))
    shared = activate(norm("ffn_norm", x) @ w["mtp.ffn_up_shexp.weight"].T)
    x = x + shared @ w["mtp.ffn_down_shexp.weight"].T + experts
    return logits, norm("nextn.shared_head_norm", x) @ w["output.weight"].T
