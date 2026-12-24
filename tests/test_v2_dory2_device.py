"""Dory 2.0's device path, with its kernels emulated on the host: the CPU
backend compiles the kernel text the GPU runs."""
from __future__ import annotations

import numpy as np
import pytest

from flyweight.v2 import Dory2Runtime, V2Error, V2Model
from tests.dory2_gguf_fixture import (
    make_spec, reference_logits, rounding_inputs, with_k_quants, with_q8_0, write_gguf,
)
from tests.test_v2_dory2 import SHAPES, TOLERANCE, _shape, error, tokens_of


ROUNDED = 0.03


@pytest.fixture(autouse=True)
def cpu_backend():
    V2Model.select_backend("cpu")
    yield
    V2Model.select_backend("auto")


# A value computed in float32 rather than float64 sometimes rounds one step the
# other way, which the coarser types show.
CACHES = {"f32": TOLERANCE, "f16": 5e-4, "bf16": 1e-3, "q8_0": 1e-3, "turbo3": 1e-2, "turbo4": 1e-2}


@pytest.mark.parametrize("shape", [name for name in SHAPES if name != "attention-only"])
def test_steps_and_batches_match_the_reference(tmp_path, shape):
    spec = make_spec(**_shape(shape))
    tokens = tokens_of(spec, 40)
    expected = reference_logits(spec, tokens)
    with V2Model(write_gguf(tmp_path / "m.gguf", spec)) as model, Dory2Runtime(
            model, capacity=64, mode="gpu", cache_type_k="f32", cache_type_v="f32",
            chunk_tokens=16) as runtime:
        assert runtime.uses_gpu
        for at, token in enumerate(tokens[:12]):
            assert error(runtime.eval([token]), expected[at]) < TOLERANCE, at
        runtime.reset()
        # Chunks shorter than the convolution window, then ones past the chunk
        # and past the 32 positions an attention block takes at a time.
        for size in (1, 2, 1, 17, 18, 1):
            at = runtime.position()
            logits = runtime.eval(tokens[at : at + size])
            assert error(logits, expected[at + size - 1]) < TOLERANCE, at


@pytest.mark.parametrize("cache", CACHES)
def test_attention_cache_types(tmp_path, cache):
    spec = make_spec(loops=2)
    tokens = tokens_of(spec, 36)
    expected = reference_logits(spec, tokens, cache=cache)
    with V2Model(write_gguf(tmp_path / "m.gguf", spec)) as model, Dory2Runtime(
            model, capacity=64, mode="gpu", cache_type_k=cache, cache_type_v=cache) as runtime:
        assert error(runtime.eval(tokens[:35]), expected[34]) < CACHES[cache]
        assert error(runtime.eval(tokens[35:]), expected[35]) < CACHES[cache]


def test_sequences_are_independent_and_restorable(tmp_path):
    spec = make_spec()
    first, second = tokens_of(spec, 20, seed=2), tokens_of(spec, 20, seed=3)
    with V2Model(write_gguf(tmp_path / "m.gguf", spec)) as model, \
            Dory2Runtime(model, capacity=32, slots=2, mode="gpu") as runtime:
        runtime.eval(first[:9], slot=0)
        snapshot = runtime.save_state(0)
        alone = runtime.eval(first[9:], slot=0)
        runtime.eval(second[:5], slot=1)
        runtime.load_state(snapshot, slot=1)
        assert runtime.position(1) == 9
        np.testing.assert_array_equal(runtime.eval(first[9:], slot=1), alone)
        with pytest.raises(V2Error, match="truncated|does not match"):
            runtime.load_state(snapshot[:-8], slot=1)


def test_heads_the_kernels_cannot_take_fall_back_to_the_host(tmp_path):
    spec = make_spec(value_dim=40)
    with V2Model(write_gguf(tmp_path / "m.gguf", spec)) as model:
        with pytest.raises(V2Error, match="wider than the GPU kernels"):
            Dory2Runtime(model, capacity=8, mode="gpu")

@pytest.mark.parametrize("pack, exact_steps", [(with_q8_0, True), (with_k_quants, False)],
                         ids=["q8_0", "k-quants"])
def test_packed_weights_match_the_reference(tmp_path, pack, exact_steps):
    """Single steps on K-quants round their inputs to 8 bits, where a value
    halfway may go either way, hence ROUNDED. Reads do so on tensor cores
    alone, which the GPU suite checks; here they take the float kernels."""
    spec = pack(make_spec(hidden=256, feed=256, loops=2))
    tokens = tokens_of(spec, 40)
    exact = reference_logits(spec, tokens)
    rounded = reference_logits(spec, tokens, tensors=rounding_inputs(spec))
    with V2Model(write_gguf(tmp_path / "m.gguf", spec)) as model, Dory2Runtime(
            model, capacity=64, mode="gpu", cache_type_k="f32", cache_type_v="f32") as runtime:
        expected, tolerance = (exact, TOLERANCE) if exact_steps else (rounded, ROUNDED)
        # Of a read, only the head takes one row, and so the steps' kernel.
        assert error(runtime.eval(tokens), exact[-1]) < tolerance
        runtime.reset()
        for at, token in enumerate(tokens[:8]):
            assert error(runtime.eval([token]), expected[at]) < tolerance, at
