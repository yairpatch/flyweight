"""Mistral 5's tensor-core expert kernel, which only a real GPU runs.

The device suite emulates the kernels on the CPU backend, which has no tensor
cores, so batched experts there always take the float kernel. Here the same
chunk runs both ways on the GPU: the float kernel must stay exact, and the Q8
kernel within what quantizing the activations to 8 bits costs.
"""
from __future__ import annotations

import pytest

from flyweight.v2 import Mistral5Runtime, V2Model, _library
from tests.mistral5_gguf_fixture import make_spec, reference_logits, write_gguf
from tests.test_v2_mistral5_device import (
    EXACT, IQ2_SLOT_BYTES, IQ_SLOT_BYTES, _error, _iq2_spec, _iq_spec, _tokens,
)


def _gpu_available() -> bool:
    try:
        return _library().flyweight_v2_gpu_available() == 1
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _gpu_available(), reason="needs a GPU")


@pytest.mark.parametrize("mmq, tolerance", [("0", EXACT), ("1", 2e-2)], ids=["float", "q8"])
def test_batched_experts_match_the_reference(tmp_path, monkeypatch, mmq, tolerance):
    monkeypatch.setenv("FLYWEIGHT_MISTRAL5_HOST_ROUTES", "0")
    monkeypatch.setenv("FLYWEIGHT_MISTRAL5_EXPERT_MMQ", mmq)
    spec = make_spec(pattern="MEMEME", experts=40, used=5, latent=64, expert_hidden=96)
    tokens = _tokens(spec, 200)
    expected = reference_logits(spec, tokens)
    path = write_gguf(tmp_path / "m.gguf", spec)   # once: Windows locks a mapped file
    for cache_slots in (5, 1000):
        with Mistral5Runtime(
            V2Model(path), capacity=256, mode="gpu",
            chunk_tokens=64, expert_cache_bytes=cache_slots * 2 * 3328,
        ) as runtime:
            assert _error(runtime.eval(tokens[:150]), expected[149]) < tolerance
            for at in range(150, 160):
                assert _error(runtime.eval([tokens[at]]), expected[at]) < tolerance, at


@pytest.mark.parametrize("mmq, mx, tolerance", [
    ("0", "0", EXACT), ("1", "0", 2e-2), ("1", "1", 5e-2),
], ids=["float", "q8", "mx"])
@pytest.mark.parametrize("make, slot_bytes", [(_iq_spec, IQ_SLOT_BYTES), (_iq2_spec, IQ2_SLOT_BYTES)],
                         ids=["iq3", "iq2"])
def test_batched_iq_experts_match_the_reference(tmp_path, monkeypatch, make, slot_bytes, mmq, mx,
                                                tolerance):
    """IQ3_S and IQ3_XXS matrices beside MXFP4 ones (Unsloth's mixes), or a mix
    with every IQ2 type and no MXFP4, in
    chunks of 50 so that every expert takes the batched kernel. Those decode
    the IQ3 groups exactly: the int8 kernel stays within what its 8-bit
    activations cost. With the block-scaled kernel on (sm_120a), only the
    all-MXFP4 layer takes it, its inputs rounded to MXFP8; an IQ3 matrix read
    as MXFP4 would be garbage. (Decoded steps after a rounded chunk are left
    out: on this random fixture a near tie in the routing flips now and then.)"""
    monkeypatch.setenv("FLYWEIGHT_MISTRAL5_HOST_ROUTES", "0")
    monkeypatch.setenv("FLYWEIGHT_MISTRAL5_EXPERT_MMQ", mmq)
    monkeypatch.setenv("FLYWEIGHT_MISTRAL5_EXPERT_MX", mx)
    if mx == "1" and not _mx_kernels():
        pytest.skip("the block-scaled kernels need sm_120a")
    spec = make()
    tokens = _tokens(spec, 210)
    expected = reference_logits(spec, tokens)
    path = write_gguf(tmp_path / "m.gguf", spec)   # once: Windows locks a mapped file
    for cache_slots in (5, 1000):
        with Mistral5Runtime(
            V2Model(path), capacity=256, mode="gpu",
            chunk_tokens=64, expert_cache_bytes=cache_slots * slot_bytes,
        ) as runtime:
            for at in range(0, 200, 50):
                logits = runtime.eval(tokens[at : at + 50])
                assert _error(logits, expected[at + 49]) < tolerance, (cache_slots, at)
            if mmq == "0":
                for at in range(200, 210):
                    assert _error(runtime.eval([tokens[at]]), expected[at]) < tolerance, at


def test_mx_experts_round_as_mxfp8(tmp_path, monkeypatch):
    """The block-scaled kernel (sm_120a; expert sides multiples of 128) rounds
    the experts' inputs to MXFP8 and nothing else: against a reference that
    rounds the same way it is exact. One chunk, so that every expert has the
    routes to take the batched kernel (a decoded token's experts are float)."""
    monkeypatch.setenv("FLYWEIGHT_MISTRAL5_HOST_ROUTES", "0")
    spec = make_spec(pattern="MEMEME", experts=40, used=5, latent=128, expert_hidden=256)
    tokens = _tokens(spec, 150)
    rounded = reference_logits(spec, tokens, mx_experts=True)[-1]
    exact = reference_logits(spec, tokens)[-1]
    # A slot: both matrices' codes and scales, each 256-aligned.
    slot = 2 * (128 * 256 // 2 + 128 * 256 // 32)
    path = write_gguf(tmp_path / "m.gguf", spec)   # once: Windows locks a mapped file
    for cache_slots in (5, 1000):
        with Mistral5Runtime(
            V2Model(path), capacity=256, mode="gpu",
            chunk_tokens=150, expert_cache_bytes=cache_slots * slot,
        ) as runtime:
            if not _mx_kernels():
                pytest.skip("the block-scaled kernels need sm_120a")
            logits = runtime.eval(tokens)
            assert _error(logits, rounded) < 1e-3, cache_slots
            assert _error(logits, exact) > 1e-3   # the rounding is really there


def _mx_kernels() -> bool:
    try:
        return _library().flyweight_gpu_kernel_available(b"mistral5_expert_mx128") == 1
    except Exception:
        return False


def test_the_f32_gemm_is_bit_identical_to_tiled64(tmp_path, monkeypatch):
    """The fixture's dense matrices are fp32, so every product of a chunk
    takes mistral5_f32_gemm or, switched off, f32_matmul_tiled64. Both sum each
    output as one fmaf chain in the same order; the logits must not move. (The
    CPU backend runs both as one host kernel, so only a GPU can tell.)"""
    spec = make_spec(pattern="M*EME", heads=6, kv_heads=3, head_dim=24, index_dim=40)
    tokens = _tokens(spec, 90)
    answers = []
    for setting in ("0", "1"):
        monkeypatch.setenv("FLYWEIGHT_MISTRAL5_F32_GEMM", setting)
        with Mistral5Runtime(V2Model(write_gguf(tmp_path / f"m{setting}.gguf", spec)),
                             capacity=128, mode="gpu") as runtime:
            answers.append([runtime.eval(tokens[:70]), runtime.eval(tokens[70:])])
    for ours, theirs in zip(*answers):
        assert (ours == theirs).all()


def test_split_q8_rows_are_bit_identical(tmp_path, monkeypatch):
    """Q8_0 stacks whose inputs are a multiple of 256 are stored split (quants,
    then scales) for q80_q8_gemm_split and the split decode matvecs. A chunk,
    one decoded row and a few rows must give exactly the logits the Q8_0 blocks
    give. (The CPU backend has no tensor cores, so it never splits.)"""
    spec = make_spec(pattern="M*EME", hidden=256, heads=8, kv_heads=2, head_dim=32)
    tokens = _tokens(spec, 120)
    answers = []
    for setting in ("0", "1"):
        monkeypatch.setenv("FLYWEIGHT_MISTRAL5_Q8_SPLIT", setting)
        with Mistral5Runtime(V2Model(write_gguf(tmp_path / f"m{setting}.gguf", spec, dense_q8=True)),
                             capacity=256, mode="gpu") as runtime:
            answers.append([runtime.eval(tokens[:100]), runtime.eval(tokens[100:101]),
                            runtime.eval(tokens[101:106]), runtime.eval(tokens[106:])])
    for step, (ours, theirs) in enumerate(zip(*answers)):
        assert (ours == theirs).all(), step


def _wide_spec():
    """IQ experts wider than the 4096 values mistral5_expert_rows copies."""
    return _iq2_spec(expert_hidden=17 * 256)


@pytest.mark.parametrize("make, slot_bytes", [(None, 2 * 3328), (_iq2_spec, IQ2_SLOT_BYTES),
                                              (_wide_spec, 17 * IQ2_SLOT_BYTES)],
                         ids=["mxfp4", "iq2", "wide"])
@pytest.mark.parametrize("cache_slots", [14, 1000])
def test_the_doorbell_decodes_as_the_reference_does(tmp_path, monkeypatch, capfd, make, slot_bytes,
                                                    cache_slots):
    """Decoded tokens whose experts the device looks up itself, with the misses
    handed to the host through mapped memory. Two sequences take turns, and a
    short read in between changes the cache behind the device table's back. An
    f32 cache and float experts leave nothing to round, so an expert in the
    wrong place shows; and since admissions reach the table on a fixed lag, a
    second run gives the same bits."""
    monkeypatch.setenv("FLYWEIGHT_MISTRAL5_EXPERT_MMQ", "0")
    monkeypatch.setenv("FLYWEIGHT_DOORBELL", "1")
    spec = make() if make else make_spec(pattern="ME*EMEME", experts=40, used=5, latent=64,
                                         expert_hidden=96)
    tokens = _tokens(spec, 230)
    expected = reference_logits(spec, tokens)
    path = write_gguf(tmp_path / "m.gguf", spec)   # once: Windows locks a mapped file
    runs = []
    for _ in range(2):
        with Mistral5Runtime(
            V2Model(path), capacity=256, slots=2, mode="gpu", chunk_tokens=64,
            expert_cache_bytes=cache_slots * slot_bytes, cache_type_k="f32", cache_type_v="f32",
        ) as runtime:
            assert "doorbell decode" in capfd.readouterr().err
            seen = []
            for size in (100,) + (1,) * 40 + (30,) + (1,) * 40:
                for slot in (0, 1):
                    at = runtime.position(slot)
                    logits = runtime.eval(tokens[at : at + size], slot)
                    assert _error(logits, expected[at + size - 1]) < EXACT, (slot, at)
                    seen.append(bytes(memoryview(logits)))
            assert runtime.stats["expert_hits"] and (cache_slots > 14 or runtime.stats["expert_uploads"])
        runs.append(seen)
    assert runs[0] == runs[1]
