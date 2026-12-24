"""Dory 2.0 on a real GPU: the tensor-core attention and the CUDA graphs, which
the emulated device suite cannot reach."""
from __future__ import annotations

import pytest

from flyweight.v2 import Dory2Runtime, V2Model, _library
from tests.dory2_gguf_fixture import (
    make_spec, reference_logits, rounding_inputs, with_k_quants, with_q8_0, write_gguf,
)
from tests.test_v2_dory2 import TOLERANCE, error, tokens_of


ROUNDED = 0.03


def _gpu_available() -> bool:
    try:
        return _library().flyweight_v2_gpu_available() == 1
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _gpu_available(), reason="needs a GPU")


# On the tensor cores a bf16 cache also rounds the queries and the softmax to
# bf16, which the reference does not.
@pytest.mark.parametrize("graphs", ["0", "1"], ids=["queued", "graphs"])
@pytest.mark.parametrize("cache, mma, tolerance", [
    ("f32", "1", TOLERANCE), ("f16", "0", 1e-3), ("f16", "1", 1e-3), ("bf16", "1", 1e-2),
], ids=["f32", "f16-simt", "f16-mma", "bf16-mma"])
@pytest.mark.parametrize("head_dim, heads", [(64, 6), (128, 6), (64, 2), (64, 8)])
def test_steps_and_batches_match_the_reference(
        tmp_path, monkeypatch, head_dim, heads, cache, mma, tolerance, graphs):
    monkeypatch.setenv("FLYWEIGHT_DORY2_ATTENTION_MMA", mma)
    monkeypatch.setenv("FLYWEIGHT_DORY2_GRAPHS", graphs)
    spec = make_spec(head_dim=head_dim, heads=heads, loops=2)
    tokens = tokens_of(spec, 300)
    expected = reference_logits(spec, tokens, cache=cache)
    with V2Model(write_gguf(tmp_path / "m.gguf", spec)) as model, Dory2Runtime(
            model, capacity=320, slots=2, mode="gpu", cache_type_k=cache, cache_type_v=cache,
            chunk_tokens=128) as runtime:
        for slot in (0, 1):
            # Reads whose blocks of tokens end mid-way, and single steps, whose
            # positions split over several blocks from 33 on.
            for size in (1, 1, 7, 1, 40, 1, 1, 200, 1, 1, 3, 1):
                at = runtime.position(slot)
                logits = runtime.eval(tokens[at : at + size], slot=slot)
                assert error(logits, expected[at + size - 1]) < tolerance, (slot, at, size)

@pytest.mark.parametrize("pack, exact_steps", [(with_q8_0, True), (with_k_quants, False)],
                         ids=["q8_0", "k-quants"])
def test_packed_weights_match_the_reference(tmp_path, pack, exact_steps):
    """Reads of 8 rows or more round their inputs to 8 bits, and so do single
    steps on K-quants. A value halfway may round either way, hence ROUNDED."""
    spec = pack(make_spec(hidden=256, feed=256, loops=2))
    tokens = tokens_of(spec, 40)
    exact = reference_logits(spec, tokens)
    rounded = reference_logits(spec, tokens, tensors=rounding_inputs(spec))
    with V2Model(write_gguf(tmp_path / "m.gguf", spec)) as model, Dory2Runtime(
            model, capacity=64, mode="gpu", cache_type_k="f32", cache_type_v="f32") as runtime:
        assert error(runtime.eval(tokens), rounded[-1]) < ROUNDED
        runtime.reset()
        expected, tolerance = (exact, TOLERANCE) if exact_steps else (rounded, ROUNDED)
        for at, token in enumerate(tokens[:8]):
            assert error(runtime.eval([token]), expected[at]) < tolerance, at


def test_a_full_chunk_stays_inside_its_buffers(tmp_path):
    """Reads that filled a chunk wrote their 8-bit scales past the buffer and
    into whatever came next: the model's own vectors, or as here, where each
    runtime's small buffers follow the last one's, another runtime's."""
    spec = with_q8_0(make_spec(hidden=256, feed=2048, loops=2))
    tokens = tokens_of(spec, 512)
    expected = reference_logits(spec, tokens[:4])
    with V2Model(write_gguf(tmp_path / "m.gguf", spec)) as model:
        runtimes = [Dory2Runtime(model, capacity=512, mode="gpu", chunk_tokens=512, cache_type_k="f32",
                                 cache_type_v="f32") for _ in range(4)]
        try:
            for runtime in runtimes:
                runtime.eval(tokens)
                runtime.reset()
            for which, runtime in enumerate(runtimes):
                for at in range(4):
                    assert error(runtime.eval([tokens[at]]), expected[at]) < TOLERANCE, (which, at)
        finally:
            for runtime in runtimes:
                runtime.close()
