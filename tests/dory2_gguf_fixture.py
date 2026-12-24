"""A small random Dory 2.0 checkpoint, and its forward in float64.

The reference shares no code with the runtime: it is written from the model's
definition with whole sequences at a time, where the runtime keeps states and
caches. It takes any mapping of tensors shaped rows first, so it can also run
a published checkpoint's own weights.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import numpy as np

from tests.mistral5_gguf_fixture import (
    ALIGNMENT, F32, GGUF_ARRAY, GGUF_BOOL, GGUF_FLOAT32, GGUF_STRING, GGUF_UINT32, Q8_0,
    _q8_0_blocks, _string, byte_alphabet, cached,
)

Q4_K, Q6_K = 12, 14
SPECIALS = ("<unk>", "<s>", "<|im_start|>", "<|im_end|>")
USER_DEFINED = ("<think>", "</think>")


@dataclass
class Dory2Spec:
    # A delta product, an attention and a feed-forward in every group.
    pattern: str = "M-*-" "M*-" "*M-"
    input_layers: int = 4
    recurrent_layers: int = 3
    output_layers: int = 3
    loops: int = 3
    max_loops: int = 4
    hidden: int = 64
    feed: int = 96
    heads: int = 6
    kv_heads: int = 2
    head_dim: int = 32
    key_heads: int = 2
    value_heads: int = 6
    key_dim: int = 16
    value_dim: int = 8
    updates: int = 3
    conv: int = 4
    condition: int = 16
    adapter: int = 8
    input_mixing: bool = True
    epsilon: float = 1e-5
    tensors: dict[str, np.ndarray] = field(default_factory=dict)
    # What the file stores for a tensor that is not plain float32.
    packed: dict[str, tuple[int, bytes]] = field(default_factory=dict)

    @property
    def vocabulary(self) -> int:
        return len(SPECIALS) + len(USER_DEFINED) + 256


def make_spec(seed: int = 5, **overrides) -> Dory2Spec:
    spec = Dory2Spec(**overrides)
    random = np.random.default_rng(seed)
    n, c = spec.hidden, spec.condition

    def dense(name: str, rows: int, columns: int, gain: float = 1.0) -> None:
        values = random.standard_normal((rows, columns)) * gain / np.sqrt(columns)
        spec.tensors[name + ".weight"] = values.astype(np.float32)

    def vector(name: str, size: int, low: float, high: float) -> None:
        spec.tensors[name] = random.uniform(low, high, size).astype(np.float32)

    def linear(name: str, rows: int, columns: int, gain: float = 1.0) -> None:
        dense(name, rows, columns, gain)
        vector(name + ".bias", rows, -0.3, 0.3)

    # Gains that keep the loops' state, which nothing norms, from growing until
    # it amplifies every rounding.
    dense("token_embd", spec.vocabulary, n, np.sqrt(n))
    dense("output", spec.vocabulary, n, 4.0)
    vector("output_norm.weight", n, 0.5, 1.5)
    linear("loop_cond_up", c, 2 * c)
    linear("loop_cond_down", c, c)
    for name in ("loop_entry_gamma", "loop_entry_beta", "loop_exit_gate") + (
            ("loop_input_mix",) if spec.input_mixing else ()):
        linear(name, n, c)
    vector("loop_entry_norm.weight", n, 0.5, 1.5)
    linear("state_update", n, n, 0.5)
    vector("state_alpha.weight", n, -1, 1)

    keys, inner = spec.key_heads * spec.key_dim, spec.value_heads * spec.value_dim
    for index, kind in enumerate(spec.pattern):
        stem = f"blk.{index}."
        vector(stem + "attn_norm.weight", n, 0.5, 1.5)
        if index >= spec.input_layers:
            for name in ("loop_gamma", "loop_beta", "loop_gate"):
                linear(stem + name, n, c)
            if spec.adapter:
                linear(stem + "loop_adapter_gate", spec.adapter, c)
                dense(stem + "loop_adapter_down", spec.adapter, n)
                dense(stem + "loop_adapter_up", n, spec.adapter)
        if kind == "-":
            dense(stem + "ffn_up", spec.feed, n)
            dense(stem + "ffn_down", n, spec.feed)
        elif kind == "*":
            width, kv = spec.heads * spec.head_dim, spec.kv_heads * spec.head_dim
            dense(stem + "attn_q", width, n, 2.0)
            dense(stem + "attn_k", kv, n, 2.0)
            dense(stem + "attn_v", kv, n)
            dense(stem + "attn_output", n, width)
        else:
            dense(stem + "attn_q", keys, n)
            dense(stem + "attn_k", keys * spec.updates, n)
            dense(stem + "attn_v", inner * spec.updates, n)
            dense(stem + "attn_gate", inner, n, 2.0)
            dense(stem + "ssm_alpha", spec.value_heads, n)
            dense(stem + "ssm_beta", spec.value_heads * spec.updates, n, 2.0)
            vector(stem + "ssm_a", spec.value_heads, -2.0, -0.05)
            vector(stem + "ssm_dt.bias", spec.value_heads, -4, 1)
            dense(stem + "ssm_conv1d", inner * spec.updates + keys * (spec.updates + 1), spec.conv, 2.0)
            vector(stem + "ssm_norm.weight", inner, 0.5, 1.5)
            dense(stem + "ssm_out", n, inner)
    return spec


def _q4_k(data: np.ndarray) -> np.ndarray:
    """Decode 144-byte super-blocks: scale and minimum of eight runs of 32."""
    d, low = (data[:, at : at + 2].copy().view("<f2").astype(np.float32) for at in (0, 2))
    a, b, c = (data[:, at : at + 4].astype(int) for at in (4, 8, 12))
    scale = np.concatenate([a & 63, (c & 15) | (a >> 6) << 4], axis=1)
    minimum = np.concatenate([b & 63, (c >> 4) | (b >> 6) << 4], axis=1)
    packed = data[:, 16:].reshape(-1, 4, 1, 32)
    quants = np.concatenate([packed & 15, packed >> 4], axis=2).reshape(-1, 8, 32)
    return (d * scale)[..., None] * quants - (low * minimum)[..., None]


def _q6_k(data: np.ndarray) -> np.ndarray:
    """Decode 210-byte super-blocks: sixteen signed scales of 16 values each."""
    low, high = data[:, :128].reshape(-1, 2, 1, 64), data[:, 128:192].reshape(-1, 2, 1, 32)
    fours = np.concatenate([low & 15, low >> 4], axis=2).reshape(-1, 8, 32)
    twos = np.concatenate([high >> shift & 3 for shift in (0, 2, 4, 6)], axis=2).reshape(-1, 8, 32)
    quants = (fours | twos << 4).astype(int) - 32
    scale = data[:, 192:208].view(np.int8).astype(np.float32) * data[:, 208:].copy().view("<f2")
    return quants.reshape(-1, 16, 16) * scale[..., None]


def with_q8_0(spec: Dory2Spec) -> Dory2Spec:
    """Round the matrices whose rows split into 32-blocks to Q8_0."""
    for name, values in spec.tensors.items():
        if values.ndim == 2 and values.shape[1] % 32 == 0 and name != "token_embd.weight":
            data = _q8_0_blocks(values)
            blocks = np.frombuffer(data, np.dtype([("scale", "<f2"), ("values", "i1", 32)]))
            spec.packed[name] = (Q8_0, data)
            spec.tensors[name] = (blocks["values"] * blocks["scale"].astype(np.float32)[:, None]
                                  ).reshape(values.shape)
    return spec


def with_k_quants(spec: Dory2Spec, seed: int = 9) -> Dory2Spec:
    """Replace the matrices 256 wide by random K-quant ones, mixed as the
    published Q4_K_M files are: any bytes under a sane scale are a valid block."""
    random = np.random.default_rng(seed)
    for name, values in spec.tensors.items():
        if values.ndim != 2 or values.shape[1] % 256 or name == "token_embd.weight":
            continue
        kind = Q6_K if any(part in name for part in ("attn_v", "ffn_down", "output")) else Q4_K
        blocks, size = values.size // 256, 210 if kind == Q6_K else 144
        data = random.integers(0, 256, (blocks, size), np.uint8)
        # Keep the tensor's own spread: 63 * 15 / 2 and 127 * 32 at the widest.
        spread = float(values.std())
        if kind == Q6_K:
            data[:, 208:] = np.full((blocks, 1), spread / 1300, "<f2").view(np.uint8).reshape(-1, 2)
        else:
            # A minimum 7.5 times the scale centres the four-bit values.
            for at, value in ((0, spread / 160), (2, spread * 7.5 / 160)):
                data[:, at : at + 2] = np.full((blocks, 1), value, "<f2").view(np.uint8).reshape(-1, 2)
            data[:, 8:12] = data[:, 4:8]
            data[:, 12:16] = data[:, 12:16] & 15 | (data[:, 12:16] & 15) << 4
        spec.packed[name] = (kind, data.tobytes())
        decoded = _q6_k(data) if kind == Q6_K else _q4_k(data)
        spec.tensors[name] = decoded.reshape(values.shape).astype(np.float32)
    return spec


def write_gguf(path: Path | str, spec: Dory2Spec, *,
               drop: tuple[str, ...] = (), **metadata) -> Path:
    """``metadata`` replaces ``dory2.*`` values (``__`` for a dot, None drops one)."""
    def u32(value): return struct.pack("<II", GGUF_UINT32, value)
    def f32(value): return struct.pack("<If", GGUF_FLOAT32, value)
    def text(value): return struct.pack("<I", GGUF_STRING) + _string(value)
    def flag(value): return struct.pack("<I?", GGUF_BOOL, value)
    def strings(values):
        return struct.pack("<IIQ", GGUF_ARRAY, GGUF_STRING, len(values)) + b"".join(map(_string, values))
    def counts(values):
        return (struct.pack("<IIQ", GGUF_ARRAY, GGUF_UINT32, len(values))
                + np.asarray(values, "<u4").tobytes())

    own = {
        "block_count": len(spec.pattern), "embedding_length": spec.hidden,
        "feed_forward_length": spec.feed, "context_length": 4096,
        "attention.head_count": spec.heads, "attention.head_count_kv": spec.kv_heads,
        "attention.key_length": spec.head_dim, "attention.value_length": spec.head_dim,
        "attention.layer_norm_rms_epsilon": spec.epsilon,
        "input_layer_count": spec.input_layers, "recurrent_layer_count": spec.recurrent_layers,
        "output_layer_count": spec.output_layers, "num_loops": spec.loops,
        "layer_pattern": spec.pattern, "recurrent_kv_cache_mode": "per_loop",
        "loop_conditioning.hidden_size": spec.condition,
        "loop_conditioning.max_loops": spec.max_loops, "loop_adapter_rank": spec.adapter,
        "loop_input_mixing": spec.input_mixing, "ssm.conv_kernel": spec.conv,
        "ssm.inner_size": spec.value_heads * spec.value_dim, "ssm.state_size": spec.key_dim,
        "ssm.time_step_rank": spec.value_heads, "ssm.group_count": spec.key_heads,
        "ssm.householder_count": spec.updates,
    }
    for key, value in metadata.items():
        key = key.replace("__", ".")
        if value is None:
            del own[key]
        else:
            own[key] = value
    writers = {bool: flag, int: u32, float: f32, str: text}
    alphabet = byte_alphabet()
    entries = {
        "general.architecture": text("dory2"), "general.name": text("Dory fixture"),
        **{"dory2." + key: writers[type(value)](value) for key, value in own.items()},
        "tokenizer.ggml.model": text("gpt2"), "tokenizer.ggml.pre": text("pixtral"),
        "tokenizer.ggml.bos_token_id": u32(1), "tokenizer.ggml.eos_token_id": u32(3),
        "tokenizer.ggml.tokens": strings(
            [*SPECIALS, *USER_DEFINED, *(alphabet[value] for value in range(256))]),
        "tokenizer.ggml.token_type": counts([3] * len(SPECIALS) + [4] * len(USER_DEFINED) + [1] * 256),
        "tokenizer.ggml.merges": strings(["H e"]),
    }
    directory, data, count = b"", b"", 0
    for name, values in spec.tensors.items():
        if name in drop:
            continue
        count += 1
        kind, payload = spec.packed.get(name) or (F32, values.astype(np.float32).tobytes())
        shape = values.shape[::-1]
        directory += _string(name) + struct.pack("<I", len(shape))
        directory += b"".join(struct.pack("<Q", size) for size in shape)
        directory += struct.pack("<IQ", kind, len(data))
        data += payload + b"\0" * (-len(payload) % ALIGNMENT)
    header = struct.pack("<4sIQQ", b"GGUF", 3, count, len(entries))
    header += b"".join(_string(key) + value for key, value in entries.items()) + directory
    header += b"\0" * (-len(header) % ALIGNMENT)
    Path(path).write_bytes(header + data)
    return Path(path)


class _RoundsInputs(np.ndarray):
    """A matrix whose products round their input to 8 bits a value, one scale
    for every 32, as the engine's int8 kernels do. A lone vector is the loop
    conditioning, which is worked out exactly."""

    def __rmatmul__(self, x):
        if x.ndim == 1:
            return x @ np.asarray(self)
        blocks = np.asarray(x, np.float32).reshape(len(x), -1, 32)
        scale = np.abs(blocks).max(-1, keepdims=True) / np.float32(127)
        scale[scale == 0] = 1
        rounded = np.rint(blocks / scale) * scale.astype(np.float16).astype(np.float32)
        return rounded.reshape(x.shape).astype(np.float64) @ np.asarray(self)


def rounding_inputs(spec: Dory2Spec) -> dict[str, np.ndarray]:
    """The tensors for a reference that rounds what the packed ones multiply."""
    return {name: values.view(_RoundsInputs) if name in spec.packed else values
            for name, values in spec.tensors.items()}


# --- The reference forward ------------------------------------------------------

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softplus(x):
    return np.logaddexp(0.0, x)


def _rms(x, epsilon):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + epsilon)


def _attention(spec, w, x, cache):
    T, D = len(x), spec.head_dim
    q = (x @ w("attn_q").T).reshape(T, spec.heads, D)
    share = spec.heads // spec.kv_heads
    k, v = (np.repeat(cached(x @ w(name).T, cache, D, stream).reshape(T, spec.kv_heads, D), share, axis=1)
            for stream, name in enumerate(("attn_k", "attn_v")))
    scores = np.einsum("thd,shd->hts", q, k) / np.sqrt(D)
    scores[:, np.triu(np.ones((T, T), bool), 1)] = -np.inf
    scores = np.exp(scores - scores.max(-1, keepdims=True))
    scores /= scores.sum(-1, keepdims=True)
    return np.einsum("hts,shd->thd", scores, v).reshape(T, -1) @ w("attn_output").T


def _delta(spec, w, x):
    T, M = len(x), spec.updates
    inner, keys = spec.value_heads * spec.value_dim, spec.key_heads * spec.key_dim
    raw = np.concatenate([x @ w(name).T for name in ("attn_v", "attn_k", "attn_q")], axis=1)
    padded = np.concatenate([np.zeros((spec.conv - 1, raw.shape[1])), raw])
    taps = w("ssm_conv1d")
    mixed = sum(padded[j : j + T] * taps[:, j] for j in range(spec.conv))
    mixed = mixed * _sigmoid(mixed)
    v = mixed[:, : M * inner].reshape(T, M, spec.value_heads, spec.value_dim)
    k = mixed[:, M * inner : M * (inner + keys)].reshape(T, M, spec.key_heads, spec.key_dim)
    q = mixed[:, M * (inner + keys) :].reshape(T, spec.key_heads, spec.key_dim)
    share = spec.value_heads // spec.key_heads
    k, q = (np.repeat(a / np.sqrt((a * a).sum(-1, keepdims=True) + 1e-6), share, axis=-2) for a in (k, q))
    decay = np.exp(_softplus(x @ w("ssm_alpha").T + w("ssm_dt.bias")) * w("ssm_a"))
    beta = _sigmoid(x @ w("ssm_beta").T).reshape(T, M, spec.value_heads)
    state = np.zeros((spec.value_heads, spec.key_dim, spec.value_dim))
    out = np.zeros((T, spec.value_heads, spec.value_dim))
    for t in range(T):
        state *= decay[t][:, None, None]
        for u in range(M):
            gap = v[t, u] - np.einsum("hk,hkv->hv", k[t, u], state)
            state += np.einsum("h,hk,hv->hkv", beta[t, u], k[t, u], gap)
        out[t] = np.einsum("hk,hkv->hv", q[t], state) / np.sqrt(spec.key_dim)
    z = x @ w("attn_gate").T
    out = out.reshape(T, inner) * z * _sigmoid(z)
    out = _rms(out.reshape(T, spec.key_heads, -1), spec.epsilon).reshape(T, inner)
    return (out * w("ssm_norm.weight")) @ w("ssm_out").T


def _layer(spec, tensors, index, x, condition, cache):
    def w(name):
        full = f"blk.{index}.{name}"
        return np.asanyarray(tensors[full if full in tensors else full + ".weight"], np.float64)

    def linear(name):
        return w(name + ".weight") @ condition + w(name + ".bias")

    residual = x
    x = _rms(x, spec.epsilon) * w("attn_norm.weight")
    if condition is not None:
        x = x * (1 + linear("loop_gamma")) + linear("loop_beta")
        if spec.adapter:
            x = x + ((x @ w("loop_adapter_down").T) * linear("loop_adapter_gate")) @ w("loop_adapter_up").T
    kind = spec.pattern[index]
    if kind == "-":
        x = np.maximum(x @ w("ffn_up").T, 0) ** 2 @ w("ffn_down").T
    else:
        x = _attention(spec, w, x, cache) if kind == "*" else _delta(spec, w, x)
    return residual + (x if condition is None else x * (1 + linear("loop_gate")))


def reference_logits(spec: Dory2Spec, tokens, loops: int | None = None,
                     tensors: Mapping[str, np.ndarray] | None = None,
                     cache: str = "f32") -> np.ndarray:
    """Every token's logits. ``cache`` rounds the attention's keys and values as
    a cache of that type does."""
    tensors = spec.tensors if tensors is None else tensors
    loops = loops or spec.loops

    def g(name):
        return np.asanyarray(tensors[name], np.float64)

    def linear(name, x):
        return x @ g(name + ".weight").T + g(name + ".bias")

    half = spec.condition // 2
    frequencies = 100.0 ** (-np.arange(half) / half)

    def condition(loop):
        waves = [f(100 * value * frequencies)
                 for value in ((loop + 1) / loops, loops / spec.max_loops) for f in (np.cos, np.sin)]
        up = linear("loop_cond_up", np.concatenate(waves))
        return linear("loop_cond_down", up * _sigmoid(up))

    x = np.asarray(tensors["token_embd.weight"][list(tokens)], np.float64)
    for index in range(spec.input_layers):
        x = _layer(spec, tensors, index, x, None, cache)
    given = state = x
    for loop in range(loops):
        c = condition(loop)
        loop_input = x = state + given
        if loop:
            x = (_rms(x, spec.epsilon) * g("loop_entry_norm.weight") * (1 + linear("loop_entry_gamma", c))
                 + linear("loop_entry_beta", c))
            if spec.input_mixing:
                x = x + given * linear("loop_input_mix", c)
        for index in range(spec.input_layers, spec.input_layers + spec.recurrent_layers):
            x = _layer(spec, tensors, index, x, c, cache)
        rate = _sigmoid(linear("state_update", loop_input)) * _softplus(g("state_alpha.weight"))
        state = state + rate * (x - state) * (linear("loop_exit_gate", c) + (loop == 0))
    x = state
    for index in range(spec.input_layers + spec.recurrent_layers, len(spec.pattern)):
        x = _layer(spec, tensors, index, x, c, cache)
    return (_rms(x, spec.epsilon) * g("output_norm.weight")) @ g("output.weight").T
