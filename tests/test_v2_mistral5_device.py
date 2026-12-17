"""Mistral 5's device path, with its kernels emulated on the host.

The CPU backend compiles the same kernel text the GPU runs, so the whole device
forward -- batched kernels, expert cache, streaming, saved state -- is checked
here without a GPU.
"""
from __future__ import annotations

import numpy as np
import pytest

from flyweight.v2 import Mistral5Runtime, V2Error, V2Model
from tests.mistral5_gguf_fixture import (
    make_spec, reference_logits, truncate_to_bf16, write_checkpoint, write_gguf,
)

EXACT = 3e-5      # float32 arithmetic against float64
ATTENTION = 1e-2  # the attention caches are half precision


@pytest.fixture(autouse=True)
def cpu_backend():
    V2Model.select_backend("cpu")
    yield
    V2Model.select_backend("auto")


def _tokens(spec, count, seed=1):
    return np.random.default_rng(seed).integers(spec.specials, spec.vocabulary, count).tolist()


def _error(actual, expected):
    return float(np.abs(np.asarray(actual) - expected).max() / np.abs(expected).max())


def _open(tmp_path, spec):
    return V2Model(write_gguf(tmp_path / "m.gguf", spec))


@pytest.mark.parametrize("shape, tolerance", [
    ({"pattern": "M-MEM"}, EXACT),
    ({"pattern": "*E*", "kv_heads": 2}, ATTENTION),
    ({}, ATTENTION),
    ({"pattern": "M-*EME", "lanes": 2}, ATTENTION),
], ids=["delta", "attention", "published-mix", "two-lanes"])
def test_steps_and_batches_match_the_reference(tmp_path, shape, tolerance):
    spec = make_spec(**shape)
    tokens = _tokens(spec, 40)
    expected = reference_logits(spec, tokens)
    with Mistral5Runtime(_open(tmp_path, spec), capacity=64, mode="gpu") as runtime:
        assert runtime.uses_gpu
        for at, token in enumerate(tokens):
            assert _error(runtime.eval([token]), expected[at]) < tolerance, at
        runtime.reset()
        assert _error(runtime.eval(tokens), expected[-1]) < tolerance
        # Chunks shorter than the convolution window, then one crossing top_k.
        runtime.reset()
        for size in (1, 2, 1, 17):
            at = runtime.position()
            logits = runtime.eval(tokens[at : at + size])
            assert _error(logits, expected[at + size - 1]) < tolerance, at


@pytest.mark.parametrize("cache_slots", [1, 5, 1000])
@pytest.mark.parametrize("host_routes", ["0", "4", "1000"], ids=["stream", "mixed", "host"])
def test_where_an_expert_runs_does_not_change_the_answer(
    tmp_path, monkeypatch, host_routes, cache_slots
):
    monkeypatch.setenv("FLYWEIGHT_MISTRAL5_HOST_ROUTES", host_routes)
    spec = make_spec(pattern="MEMEME", experts=40, used=5, latent=64, expert_hidden=96)
    tokens = _tokens(spec, 200)
    expected = reference_logits(spec, tokens)
    # Two MXFP4 matrices of 64 x 96, each rounded up to 256 bytes.
    slot_bytes = 2 * 3328
    with Mistral5Runtime(
        _open(tmp_path, spec), capacity=256, mode="gpu", chunk_tokens=64,
        expert_cache_bytes=cache_slots * slot_bytes,
    ) as runtime:
        assert runtime.stats["expert_slots"] == min(cache_slots, 3 * 40)
        assert runtime.stats["chunk_tokens"] == 64
        assert _error(runtime.eval(tokens[:150]), expected[149]) < EXACT
        for at in range(150, 200):
            assert _error(runtime.eval([tokens[at]]), expected[at]) < EXACT, at
        stats = runtime.stats
        assert stats["expert_uploads"] > 0
        if cache_slots == 1000:
            # Everything fits, so nothing is copied twice.
            assert stats["expert_uploads"] <= 3 * 40


def test_host_experts_of_another_type_still_run(tmp_path):
    spec = make_spec(pattern="MEME")
    tokens = _tokens(spec, 30)
    expected = reference_logits(spec, tokens)
    model = V2Model(write_gguf(tmp_path / "m.gguf", spec, expert_type=0))
    with Mistral5Runtime(model, capacity=32, mode="gpu") as runtime:
        assert runtime.stats["expert_slots"] == 0
        assert _error(runtime.eval(tokens), expected[-1]) < EXACT


def test_the_published_layout_streams_the_same_experts(tmp_path, monkeypatch):
    """Mistral stores an expert's codes and scales apart, the GGUF interleaved."""
    monkeypatch.setenv("FLYWEIGHT_MISTRAL5_HOST_ROUTES", "2")
    # Dense weights exact on both sides, so that only the experts could differ.
    monkeypatch.setenv("FLYWEIGHT_MISTRAL5_DENSE_FLOAT", "1")
    spec = truncate_to_bf16(make_spec(pattern="MEME", experts=24, used=4))
    tokens = _tokens(spec, 60)
    answers = []
    for path in (write_gguf(tmp_path / "m.gguf", spec), write_checkpoint(tmp_path / "nemo", spec)):
        with Mistral5Runtime(V2Model(path), capacity=64, mode="gpu", chunk_tokens=32) as runtime:
            answers.append([runtime.eval(tokens[:50]), *(runtime.eval([t]) for t in tokens[50:])])
    for ours, theirs in zip(*answers):
        assert _error(ours, theirs) < EXACT


def test_a_restored_sequence_continues_identically(tmp_path):
    spec = make_spec()
    tokens = _tokens(spec, 30)
    with Mistral5Runtime(_open(tmp_path, spec), capacity=64, slots=2, mode="gpu") as runtime:
        runtime.eval(tokens[:17])
        snapshot = runtime.save_state()
        expected = runtime.eval(tokens[17:])
        runtime.eval(tokens[5:9], slot=1)
        runtime.load_state(snapshot, slot=1)
        assert runtime.position(1) == 17
        np.testing.assert_allclose(runtime.eval(tokens[17:], slot=1), expected, rtol=0, atol=1e-4)
        assert runtime.position(0) == 30
        with pytest.raises(V2Error, match="truncated or does not match"):
            runtime.load_state(snapshot[:-2], slot=1)


def test_the_host_runs_the_model_by_default_on_the_cpu_backend(tmp_path):
    with Mistral5Runtime(_open(tmp_path, make_spec()), capacity=16) as runtime:
        assert not runtime.uses_gpu
