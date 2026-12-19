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
from tests.test_v2_mistral5_device import EXACT, _error, _tokens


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
    for cache_slots in (5, 1000):
        with Mistral5Runtime(
            V2Model(write_gguf(tmp_path / "m.gguf", spec)), capacity=256, mode="gpu",
            chunk_tokens=64, expert_cache_bytes=cache_slots * 2 * 3328,
        ) as runtime:
            assert _error(runtime.eval(tokens[:150]), expected[149]) < tolerance
            for at in range(150, 160):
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
    for cache_slots in (5, 1000):
        with Mistral5Runtime(
            V2Model(write_gguf(tmp_path / "m.gguf", spec)), capacity=256, mode="gpu",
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
