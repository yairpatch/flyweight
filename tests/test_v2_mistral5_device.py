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


@pytest.mark.parametrize("layout", ["llama", "wide"])
def test_the_other_gguf_layouts_match_the_reference(tmp_path, layout):
    spec = make_spec(pattern="M-M*EME")
    tokens = _tokens(spec, 40)
    expected = reference_logits(spec, tokens)
    model = V2Model(write_gguf(tmp_path / "m.gguf", spec, layout=layout))
    with Mistral5Runtime(model, capacity=64, mode="gpu") as runtime:
        assert runtime.stats["expert_slots"] > 0
        # Chunks shorter and longer than the convolutions' history.
        for size in (1, 1, 2, 1, 20, 1, 14):
            at = runtime.position()
            logits = runtime.eval(tokens[at : at + size])
            assert _error(logits, expected[at + size - 1]) < ATTENTION, at


# Rows of 2 x 16, which fill a Q8_0 block, and of 3 x 24, which pad the last.
# The index keys have 8 or 40 dimensions, and only 12 positions stay selected.
@pytest.mark.parametrize("shape", [
    {"kv_heads": 2, "head_dim": 16},
    {"heads": 6, "kv_heads": 3, "head_dim": 24, "index_dim": 40},
], ids=["whole-blocks", "padded"])
@pytest.mark.parametrize("types", [
    ("q8_0", "q8_0"), ("q8_0", "f16"), ("f16", "q8_0"), ("f16", "f16"),
], ids="/".join)
def test_each_cache_type_rounds_as_the_reference_does(tmp_path, shape, types):
    spec = make_spec(pattern="*E*", index_top_k=12, **shape)
    tokens = _tokens(spec, 40)
    expected = reference_logits(spec, tokens, types)
    with Mistral5Runtime(_open(tmp_path, spec), capacity=64, mode="gpu",
                         cache_type_k=types[0], cache_type_v=types[1]) as runtime:
        assert runtime.cache_types == types
        for size in (1, 3, 20, 1, 15):
            at = runtime.position()
            logits = runtime.eval(tokens[at : at + size])
            assert _error(logits, expected[at + size - 1]) < EXACT, at


def test_a_q8_cache_is_smaller(tmp_path):
    spec = make_spec(pattern="*", head_dim=64, index_dim=64)
    model = _open(tmp_path, spec)
    sizes = []
    for types in ("f16", "q8_0"):
        with Mistral5Runtime(model, capacity=4096, mode="gpu",
                             cache_type_k=types, cache_type_v=types) as runtime:
            sizes.append(runtime.stats["sequence_bytes"])
    assert sizes[1] == pytest.approx(sizes[0] * 34 / 64, rel=0.01)


def test_an_unknown_cache_type_is_refused(tmp_path):
    with pytest.raises(ValueError, match="f16, q8_0"):
        Mistral5Runtime(_open(tmp_path, make_spec()), cache_type_k="turbo4")


@pytest.mark.parametrize("cache", ["f16", "q8_0"])
def test_a_restored_sequence_continues_identically(tmp_path, cache):
    spec = make_spec()
    tokens = _tokens(spec, 30)
    with Mistral5Runtime(_open(tmp_path, spec), capacity=64, slots=2, mode="gpu",
                         cache_type_k=cache, cache_type_v=cache) as runtime:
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
