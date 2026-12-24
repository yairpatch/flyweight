"""Nemotron-Labs Dory 2.0: the native forward against a float64 reference."""
from __future__ import annotations

import numpy as np
import pytest

from flyweight.v2 import Dory2Runtime, V2Error, V2Model
from tests.dory2_gguf_fixture import (
    SPECIALS, USER_DEFINED, make_spec, reference_logits, with_k_quants, with_q8_0, write_gguf,
)

TOLERANCE = 3e-5   # float32 against float64 over a whole toy model

SHAPES = {
    "published-mix": {},
    "no-adapter": {"adapter": 0},
    "no-input-mixing": {"input_mixing": False},
    "one-value-head-a-key-head": {"value_heads": 2, "updates": 1},
    "delta-only": {"pattern": "MMMM"},
    "attention-only": {"pattern": "****", "kv_heads": 6},
}


def _shape(name):
    shape = dict(SHAPES[name])
    if "pattern" in shape:
        shape.update(input_layers=1, recurrent_layers=2, output_layers=1)
    return shape


def tokens_of(spec, count, seed=1):
    first = len(SPECIALS) + len(USER_DEFINED)
    return np.random.default_rng(seed).integers(first, spec.vocabulary, count).tolist()


def error(actual, expected):
    return float(np.abs(np.asarray(actual) - expected).max() / np.abs(expected).max())


@pytest.mark.parametrize("shape", SHAPES)
def test_every_position_matches_the_reference(tmp_path, shape):
    spec = make_spec(**_shape(shape))
    tokens = tokens_of(spec, 14)
    expected = reference_logits(spec, tokens)
    with V2Model(write_gguf(tmp_path / "m.gguf", spec)) as model, \
            Dory2Runtime(model, capacity=32, mode="cpu") as runtime:
        for at, token in enumerate(tokens):
            assert error(runtime.eval([token]), expected[at]) < TOLERANCE, at
        assert runtime.position() == len(tokens)


@pytest.mark.parametrize("loops", [1, 2, 3, 4])
def test_the_loop_count_can_be_chosen(tmp_path, loops):
    spec = make_spec()
    tokens = tokens_of(spec, 9)
    with V2Model(write_gguf(tmp_path / "m.gguf", spec)) as model, \
            Dory2Runtime(model, capacity=16, mode="cpu", loops=loops) as runtime:
        assert (runtime.stats["loops"], runtime.stats["max_loops"]) == (loops, 4)
        assert error(runtime.eval(tokens), reference_logits(spec, tokens, loops)[-1]) < TOLERANCE


def test_the_checkpoints_own_loop_count_is_the_default(tmp_path):
    with V2Model(write_gguf(tmp_path / "m.gguf", make_spec())) as model:
        with Dory2Runtime(model, capacity=16, mode="cpu") as runtime:
            assert runtime.stats["loops"] == 3
        with pytest.raises(V2Error, match="1 to 4 loops, not 5"):
            Dory2Runtime(model, capacity=16, mode="cpu", loops=5)


def test_sequences_are_independent_and_restorable(tmp_path):
    spec = make_spec()
    first, second = tokens_of(spec, 16, seed=2), tokens_of(spec, 16, seed=3)
    with V2Model(write_gguf(tmp_path / "m.gguf", spec)) as model, \
            Dory2Runtime(model, capacity=32, slots=2, mode="cpu") as runtime:
        alone = runtime.eval(first)
        runtime.reset()
        runtime.eval(first[:9], slot=0)
        runtime.eval(second[:5], slot=1)
        snapshot = runtime.save_state(0)
        np.testing.assert_array_equal(runtime.eval(first[9:], slot=0), alone)
        runtime.load_state(snapshot, slot=1)
        assert runtime.position(1) == 9
        np.testing.assert_array_equal(runtime.eval(first[9:], slot=1), alone)
        with pytest.raises(V2Error, match="truncated|does not match"):
            runtime.load_state(snapshot[:-8], slot=1)
        # The refused state left the sequence unusable until it is reset.
        with pytest.raises(V2Error, match="reset it first"):
            runtime.eval(first[:1], slot=1)
        runtime.reset(1)
        np.testing.assert_array_equal(runtime.eval(first, slot=1), alone)


def test_a_state_of_another_loop_count_is_refused(tmp_path):
    spec = make_spec()
    with V2Model(write_gguf(tmp_path / "m.gguf", spec)) as model:
        with Dory2Runtime(model, capacity=16, mode="cpu", loops=2) as runtime:
            runtime.eval(tokens_of(spec, 4))
            snapshot = runtime.save_state()
        with Dory2Runtime(model, capacity=16, mode="cpu", loops=1) as runtime:
            with pytest.raises(V2Error, match="truncated|does not match"):
                runtime.load_state(snapshot)
                runtime.eval([10])


def test_bad_input_is_refused(tmp_path):
    spec = make_spec()
    with V2Model(write_gguf(tmp_path / "m.gguf", spec)) as model, \
            Dory2Runtime(model, capacity=8, mode="cpu") as runtime:
        with pytest.raises(V2Error, match="context is full"):
            runtime.eval(tokens_of(spec, 9))
        with pytest.raises(V2Error, match="out of range"):
            runtime.eval([spec.vocabulary])
        with pytest.raises(V2Error, match="dory2 runtime"):
            model.native_runtime()


@pytest.mark.parametrize("change, message", [
    ({"recurrent_kv_cache_mode": "last_loop"}, "only per_loop is supported"),
    ({"recurrent_kv_cache_mode": "sometimes"}, "recurrent_kv_cache_mode"),
    ({"input_layer_count": 5}, "layer counts"),
    ({"layer_pattern": "MMMMMMMMMX"}, "layer_pattern"),
    ({"num_loops": 5}, "num_loops"),
    ({"loop_conditioning__max_loops": None}, "num_loops"),
    ({"ssm__group_count": 4}, "ssm"),
    ({"ssm__householder_count": None}, "ssm"),
    ({"attention__value_length": 16}, "attention geometry"),
])
def test_impossible_metadata_is_refused_at_open(tmp_path, change, message):
    path = write_gguf(tmp_path / "m.gguf", make_spec(), **change)
    with pytest.raises(V2Error, match=message):
        V2Model(path)


def test_a_missing_tensor_is_named(tmp_path):
    path = write_gguf(tmp_path / "m.gguf", make_spec(), drop=("blk.4.loop_gate.bias",))
    with V2Model(path) as model, pytest.raises(V2Error, match="blk.4.loop_gate.bias"):
        Dory2Runtime(model, capacity=8, mode="cpu")


def test_chat_tags_are_single_tokens(tmp_path):
    """The template writes the user-defined tags as text, as Nemotron H's does."""
    with V2Model(write_gguf(tmp_path / "m.gguf", make_spec())) as model:
        assert model.tokenize("<|im_start|><think>a</think><|im_end|>") == [
            2, 4, 6 + ord("a"), 5, 3]


@pytest.mark.parametrize("pack", [with_q8_0, with_k_quants], ids=["q8_0", "k-quants"])
def test_packed_weights_match_the_reference(tmp_path, pack):
    spec = pack(make_spec(hidden=256, feed=256, loops=2))
    tokens = tokens_of(spec, 12)
    with V2Model(write_gguf(tmp_path / "m.gguf", spec)) as model, \
            Dory2Runtime(model, capacity=16, mode="cpu") as runtime:
        assert error(runtime.eval(tokens), reference_logits(spec, tokens)[-1]) < 2e-2
