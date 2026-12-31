"""Mistral 5's device path, with its kernels emulated on the host.

The CPU backend compiles the same kernel text the GPU runs, so the whole device
forward -- batched kernels, expert cache, streaming, saved state -- is checked
here without a GPU.
"""
from __future__ import annotations

import io
import types

import numpy as np
import pytest

from flyweight.v2 import Mistral5Runtime, V2Error, V2Model
from flyweight.vision import ImageInput
from tests.mistral5_gguf_fixture import (
    F32, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, make_spec, make_vision, reference_logits, reference_vision_rows,
    truncate_to_bf16, with_iq_experts, write_checkpoint, write_gguf,
)

EXACT = 3e-5      # float32 arithmetic against float64
ATTENTION = 1e-2  # the attention caches are half precision
# A bf16 cache keeps 8 bits of mantissa, so a key computed in float32 rather
# than float64 sometimes rounds one step the other way.
BF16_FLIP = 3e-4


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


@pytest.mark.parametrize("value_dim", [64, 40])
@pytest.mark.parametrize("fewest", ["32", "1"], ids=["long-reads", "every-read"])
def test_the_chunked_delta_product_matches_the_reference(tmp_path, monkeypatch, value_dim, fewest):
    """128-wide keys take the WY kernels for reads of `fewest` rows or more;
    the state they leave carries on into the sequential kernel and back."""
    monkeypatch.setenv("FLYWEIGHT_MISTRAL5_DELTA_WY", fewest)
    spec = make_spec(pattern="M-MEM", delta_heads=2, key_dim=128, value_dim=value_dim)
    tokens = _tokens(spec, 300)
    expected = reference_logits(spec, tokens)
    with Mistral5Runtime(_open(tmp_path, spec), capacity=320, mode="gpu", chunk_tokens=128) as runtime:
        # Over a chunk, under the window, single steps, and a partial WY chunk.
        for size in (150, 2, 1, 1, 40, 3, 70, 1):
            at = runtime.position()
            logits = runtime.eval(tokens[at : at + size])
            assert _error(logits, expected[at + size - 1]) < EXACT, (at, size)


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


def _iq_spec():
    """Unsloth's NemoChonk mixes keep every up projection MXFP4 and store some
    layers' down projections as IQ3_S or IQ3_XXS. Here one layer of each kind,
    and a third with an IQ3_S up projection besides."""
    spec = make_spec(pattern="MEMEME", experts=24, used=4, latent=256, expert_hidden=256)
    return with_iq_experts(spec, {"blk.1.ffn_down_exps": IQ3_S, "blk.2.ffn_down_exps": IQ3_XXS,
                                  "blk.2.ffn_up_exps": IQ3_S})


# The largest up and down matrices of any layer: MXFP4's 256 x 256, codes and scales.
IQ_SLOT_BYTES = 2 * (256 * 256 // 2 + 256 * 256 // 32)


def _iq2_spec(expert_hidden: int = 256):
    """A GSQ-RCO mix: no MXFP4 at all, every IQ2 type on both sides or beside
    an IQ3 one."""
    spec = make_spec(pattern="MEMEME", experts=24, used=4, latent=256,
                     expert_hidden=expert_hidden)
    return with_iq_experts(spec, {
        "blk.0.ffn_up_exps": IQ2_S, "blk.0.ffn_down_exps": IQ2_XS,
        "blk.1.ffn_up_exps": IQ2_XS, "blk.1.ffn_down_exps": IQ2_XXS,
        "blk.2.ffn_up_exps": IQ3_S, "blk.2.ffn_down_exps": IQ2_S})


# Its largest up (IQ3_S) and down (IQ2_S) matrices, 110 and 82 bytes a row.
IQ2_SLOT_BYTES = 256 * 110 + 256 * 82


@pytest.mark.parametrize("cache_slots", [1, 5, 1000])
@pytest.mark.parametrize("host_routes", ["0", "4", "1000"], ids=["stream", "mixed", "host"])
def test_iq2_experts_run_on_the_device(tmp_path, monkeypatch, host_routes, cache_slots):
    """IQ2_S and IQ2_XS scale the halves of a 32-weight group apart."""
    monkeypatch.setenv("FLYWEIGHT_MISTRAL5_HOST_ROUTES", host_routes)
    spec = _iq2_spec()
    tokens = _tokens(spec, 170)
    expected = reference_logits(spec, tokens)
    with Mistral5Runtime(
        _open(tmp_path, spec), capacity=256, mode="gpu", chunk_tokens=64,
        expert_cache_bytes=cache_slots * IQ2_SLOT_BYTES,
    ) as runtime:
        assert runtime.stats["expert_slots"] == min(cache_slots, 3 * 24)
        assert _error(runtime.eval(tokens[:150]), expected[149]) < EXACT
        for at in range(150, 170):
            assert _error(runtime.eval([tokens[at]]), expected[at]) < EXACT, at
        assert runtime.stats["expert_uploads"] > 0


@pytest.mark.parametrize("host_layer", [0, 1, 2])
def test_one_layer_the_device_cannot_read_leaves_the_others_cached(tmp_path, monkeypatch, host_layer):
    monkeypatch.setenv("FLYWEIGHT_MISTRAL5_HOST_ROUTES", "0")
    spec = with_iq_experts(_iq2_spec(), {f"blk.{host_layer}.ffn_down_exps": F32})
    tokens = _tokens(spec, 170)
    expected = reference_logits(spec, tokens)
    with Mistral5Runtime(
        _open(tmp_path, spec), capacity=256, mode="gpu", chunk_tokens=64,
    ) as runtime:
        assert runtime.stats["expert_slots"] == 2 * 24
        assert runtime.stats["expert_total"] == 3 * 24
        assert _error(runtime.eval(tokens[:150]), expected[149]) < EXACT
        for at in range(150, 170):
            assert _error(runtime.eval([tokens[at]]), expected[at]) < EXACT, at
        assert 0 < runtime.stats["expert_uploads"] <= 2 * 24


@pytest.mark.parametrize("cache_slots", [1, 5, 1000])
@pytest.mark.parametrize("host_routes", ["0", "4", "1000"], ids=["stream", "mixed", "host"])
def test_iq3_experts_run_beside_mxfp4_ones(tmp_path, monkeypatch, host_routes, cache_slots):
    """The device caches IQ3 matrices as the GGUF stores them, in the slots the
    MXFP4 layers use; wherever an expert runs the answer is the reference's."""
    monkeypatch.setenv("FLYWEIGHT_MISTRAL5_HOST_ROUTES", host_routes)
    spec = _iq_spec()
    tokens = _tokens(spec, 200)
    expected = reference_logits(spec, tokens)
    with Mistral5Runtime(
        _open(tmp_path, spec), capacity=256, mode="gpu", chunk_tokens=64,
        expert_cache_bytes=cache_slots * IQ_SLOT_BYTES,
    ) as runtime:
        assert runtime.stats["expert_slots"] == min(cache_slots, 3 * 24)
        assert _error(runtime.eval(tokens[:150]), expected[149]) < EXACT
        for at in range(150, 170):
            assert _error(runtime.eval([tokens[at]]), expected[at]) < EXACT, at
        assert runtime.stats["expert_uploads"] > 0


def test_iq3_experts_in_llamas_layout(tmp_path):
    """The layout of the published IQ3 mixes: llama.cpp's `nemochonk`."""
    spec = _iq_spec()
    tokens = _tokens(spec, 60)
    expected = reference_logits(spec, tokens)
    model = V2Model(write_gguf(tmp_path / "m.gguf", spec, layout="llama"))
    with Mistral5Runtime(model, capacity=64, mode="gpu") as runtime:
        assert runtime.stats["expert_slots"] > 0
        for size in (40, 1, 1, 2, 16):
            at = runtime.position()
            logits = runtime.eval(tokens[at : at + size])
            assert _error(logits, expected[at + size - 1]) < EXACT, at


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


# Turbo rotates whole heads, so these have a head size that is a power of two.
@pytest.mark.parametrize("shape", [
    {"kv_heads": 2, "head_dim": 32},
    {"heads": 4, "kv_heads": 1, "head_dim": 64, "index_dim": 40},
], ids=["two-heads", "one-head"])
@pytest.mark.parametrize("types", [
    ("f32", "bf16"), ("bf16", "f32"), ("turbo3", "turbo3"), ("turbo4", "turbo4"),
    ("turbo4", "f16"), ("q8_0", "turbo3"),
], ids="/".join)
def test_the_other_cache_types_round_as_the_reference_does(tmp_path, shape, types):
    spec = make_spec(pattern="*E*", index_top_k=12, **shape)
    tokens = _tokens(spec, 40)
    expected = reference_logits(spec, tokens, types)
    with Mistral5Runtime(_open(tmp_path, spec), capacity=64, mode="gpu",
                         cache_type_k=types[0], cache_type_v=types[1]) as runtime:
        assert runtime.cache_types == types
        for size in (1, 3, 20, 1, 15):
            at = runtime.position()
            logits = runtime.eval(tokens[at : at + size])
            tolerance = BF16_FLIP if "bf16" in types else EXACT
            assert _error(logits, expected[at + size - 1]) < tolerance, at


@pytest.mark.parametrize("types, row", [
    ("f32", 4 * 64), ("bf16", 2 * 64), ("q8_0", 34 * 2), ("turbo4", 18 * 2), ("turbo3", 14 * 2),
])
def test_each_cache_type_takes_its_size(tmp_path, types, row):
    # One attention block of a 64-wide key and value; turbo keys keep Q8_0 index keys.
    spec = make_spec(pattern="*", head_dim=64, index_dim=64)
    model = _open(tmp_path, spec)
    sizes = []
    for cache in ("f16", types):
        with Mistral5Runtime(model, capacity=4096, mode="gpu",
                             cache_type_k=cache, cache_type_v=cache) as runtime:
            sizes.append(runtime.stats["sequence_bytes"])
    index = 34 * 2 if types.startswith("turbo") else row
    assert sizes[1] == pytest.approx(sizes[0] * (2 * row + index) / (3 * 2 * 64), rel=0.01)


def test_an_unknown_cache_type_is_refused(tmp_path):
    with pytest.raises(ValueError, match="f16, bf16, q8_0"):
        Mistral5Runtime(_open(tmp_path, make_spec()), cache_type_k="q4_0")


def test_turbo_refuses_a_head_size_it_cannot_rotate(tmp_path):
    with pytest.raises(V2Error, match="power of two"):
        Mistral5Runtime(_open(tmp_path, make_spec(head_dim=24)), capacity=16, mode="gpu",
                        cache_type_k="turbo4", cache_type_v="turbo4")


@pytest.mark.parametrize("cache", ["f16", "q8_0", "turbo4"])
def test_a_restored_sequence_continues_identically(tmp_path, cache):
    spec = make_spec(head_dim=32)   # a head turbo can rotate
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


def test_a_few_rows_read_as_one_token_steps_do(tmp_path):
    # Mistral's folder holds BF16 dense weights, which the device keeps as
    # Q8_0: up to 8 rows go through mistral5_q8_matvec_rows, 9 and more through
    # the tiled products. A few rows (a draft's verification) must give the
    # logits the same tokens one at a time do.
    spec = truncate_to_bf16(make_spec(pattern="M*EME"))
    tokens = _tokens(spec, 60)
    with Mistral5Runtime(V2Model(write_checkpoint(tmp_path / "nemo", spec)), capacity=64,
                         mode="gpu", cache_type_k="f32", cache_type_v="f32") as runtime:
        runtime.eval(tokens[:20])
        start = runtime.save_state()
        steps = [runtime.eval([token]) for token in tokens[20:]]
        runtime.load_state(start)
        for size in (2, 3, 8, 1, 5, 9):
            at = runtime.position()
            logits = runtime.eval(tokens[at : at + size])
            assert _error(logits, steps[at + size - 1 - 20]) < 1e-5, (at, size)


def test_long_reads_borrow_their_chunk_from_the_expert_cache(tmp_path, monkeypatch):
    # Experts big enough for a chunk's buffers to fit in the cache, which holds
    # 120 of the 192. The first read (under the 512 rows of a micro-batch, so
    # not lent) admits experts by swapping them into the upload ring's slots,
    # the arena's last, which the next read then lends: those experts have to
    # move out first, the ring too. Giving the slots back fills them again.
    # The decoded tokens read moved and refilled experts.
    monkeypatch.setenv("FLYWEIGHT_MISTRAL5_LEND_PERCENT", "90")
    spec = make_spec(latent=128, expert_hidden=1024, experts=64)
    tokens = _tokens(spec, 1710)
    expected = reference_logits(spec, tokens)
    # An f32 cache leaves nothing to round: any expert in the wrong place shows.
    with Mistral5Runtime(_open(tmp_path, spec), capacity=1792, mode="gpu",
                         expert_cache_bytes=16 << 20, cache_type_k="f32",
                         cache_type_v="f32") as runtime:
        assert runtime.stats["chunk_tokens"] == 1024
        assert runtime.stats["expert_slots"] == 120
        # Not lent, lent, decoded, lent, decoded.
        for size in (500, 600, 2, 600) + (1,) * 8:
            at = runtime.position()
            logits = runtime.eval(tokens[at : at + size])
            assert _error(logits, expected[at + size - 1]) < EXACT, at
        assert runtime.stats["expert_slots"] == 120


def test_the_cache_is_ranked_for_the_reply_after_a_prompt(tmp_path, monkeypatch):
    # Replies that use the same few tokens over and over between prompts of
    # other text: ranked by earlier replies, the cache holds more of what the
    # next one routes to than ranked by the prompt just read.
    spec = make_spec(pattern="MEMEME", experts=64, used=4, latent=64, expert_hidden=96)
    text = _tokens(spec, 1200)
    path = write_gguf(tmp_path / "m.gguf", spec)
    reply = (text[:6] * 10)[:50]
    hits = {}
    for setting in ("0", "1"):
        monkeypatch.setenv("FLYWEIGHT_MISTRAL5_REPLY_RANK", setting)
        with Mistral5Runtime(V2Model(path), capacity=1400, mode="gpu",
                             expert_cache_bytes=40 * 2 * 3328) as runtime:
            hits[setting] = 0
            for turn in range(4):
                runtime.eval(text[300 * turn : 300 * turn + 250])
                before = runtime.stats["expert_hits"]
                for token in reply:
                    runtime.eval([token])
                if turn:
                    hits[setting] += runtime.stats["expert_hits"] - before
    assert hits["1"] > 1.05 * hits["0"], hits


def test_the_expert_cache_gives_way_to_the_video_memory_budget(tmp_path, monkeypatch):
    # Windows moves what a process holds over its video memory budget to
    # system memory. The cache frees whole segments of slots instead -- here 8
    # slots each, 7 of them, the half of the cache that may go -- keeping the
    # most used experts, and takes them back once the budget has room.
    import ctypes

    from flyweight.v2 import _library
    pretend = _library().flyweight_gpu_memory_budget_pretend
    pretend.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
    pretend.restype = None
    monkeypatch.setenv("FLYWEIGHT_GPU_YIELD_SEGMENT_KIB", "1088")
    monkeypatch.setenv("FLYWEIGHT_GPU_YIELD_CHECK_SECONDS", "0")
    monkeypatch.setenv("FLYWEIGHT_GPU_YIELD_CALM_SECONDS", "0")
    spec = make_spec(latent=128, expert_hidden=1024, experts=64)
    tokens = _tokens(spec, 1710)
    expected = reference_logits(spec, tokens)
    GiB = 1 << 30

    def read(runtime, sizes):
        for size in sizes:
            at = runtime.position()
            logits = runtime.eval(tokens[at : at + size])
            assert _error(logits, expected[at + size - 1]) < EXACT, at

    pretend(8 * GiB, 1 * GiB)
    try:
        with Mistral5Runtime(_open(tmp_path, spec), capacity=1792, mode="gpu",
                             expert_cache_bytes=16 << 20, cache_type_k="f32",
                             cache_type_v="f32") as runtime:
            assert runtime.stats["expert_slots"] == 120
            read(runtime, (500, 2))
            assert runtime.stats["expert_slots"] == 120
            # Over the budget: decoded, then a long read, on what is left.
            pretend(8 * GiB, 8 * GiB + 1)
            read(runtime, (1, 1, 600, 1))
            assert runtime.stats["expert_slots"] == 64
            # Room again: the first read notes it, the next takes the slots back.
            pretend(8 * GiB, 1 * GiB)
            read(runtime, (1, 1))
            assert runtime.stats["expert_slots"] == 120
            read(runtime, (500, 1, 1, 1))
    finally:
        pretend(0, 0)


def test_the_host_runs_the_model_by_default_on_the_cpu_backend(tmp_path):
    with Mistral5Runtime(_open(tmp_path, make_spec()), capacity=16) as runtime:
        assert not runtime.uses_gpu


@pytest.mark.parametrize("mode", ["gpu", "cpu"])
def test_embedded_rows_replace_token_embeddings(tmp_path, mode):
    """What an image's rows go through: they stand in for some tokens'
    embeddings, across chunk boundaries, on either path."""
    spec = make_spec(pattern="MEM-ME")   # no attention: its device caches are f16
    tokens = _tokens(spec, 90)
    rng = np.random.default_rng(4)
    at = [3, 4, 5, 31, 32, 33, 63, 64, 88]
    rows = (rng.standard_normal((len(at), spec.hidden)) * 0.5).astype(np.float32)
    expected = reference_logits(spec, tokens, embedded=(at, rows))
    plain = reference_logits(spec, tokens)
    assert _error(plain[-1], expected[-1]) > 1e-3   # the rows matter
    with Mistral5Runtime(_open(tmp_path, spec), capacity=128, mode=mode, chunk_tokens=32) as runtime:
        assert runtime.hidden_size == spec.hidden
        # In pieces too, so positions are counted from each call's start.
        runtime.eval_into(tokens[:30], embedded=([3, 4, 5], rows[:3]))
        logits = runtime.eval(tokens[30:], embedded=([p - 30 for p in at[3:]], rows[3:]))
        assert _error(logits, expected[-1]) < EXACT
        runtime.reset()
        runtime.set_progress(lambda done, total: True)   # one native call per chunk
        assert _error(runtime.eval(tokens, embedded=(at, rows)), expected[-1]) < EXACT


def test_embedded_rows_are_checked(tmp_path):
    spec = make_spec(pattern="M-")
    with Mistral5Runtime(_open(tmp_path, spec), capacity=32, mode="cpu") as runtime:
        row = np.zeros((2, spec.hidden), dtype=np.float32)
        with pytest.raises(ValueError, match="ascend"):
            runtime.eval([41, 42, 43], embedded=([2, 1], row))
        with pytest.raises(ValueError, match="ascend"):
            runtime.eval([41, 42, 43], embedded=([1, 3], row))
        with pytest.raises(ValueError, match="one row per position"):
            runtime.eval([41, 42, 43], embedded=([0, 1], np.zeros(5, dtype=np.float32)))
        with pytest.raises(ValueError, match="wide"):
            runtime.eval([41, 42, 43], embedded=([0, 1], row[:, :-1].copy()))


def _picture(height, width, seed=2):
    """[height][width][3], as the runtime takes it."""
    return np.random.default_rng(seed).uniform(-1.8, 2.1, (height, width, 3)).astype(np.float32)


def test_the_vision_tower_matches_the_reference(tmp_path):
    """Patch embedding, blocks with 2D rope, 2x2 merge and adapter, on the
    f32 path the CPU backend runs; from Mistral's folder, and from a GGUF
    with the folder beside it, as ox-ox's has no tower."""
    spec = make_spec(pattern="M-")
    vision = make_vision(spec)
    folder = write_checkpoint(tmp_path / "nemo", spec, vision=vision)
    pixels = _picture(56, 84)
    expected = reference_vision_rows(vision, pixels.transpose(2, 0, 1), spec.epsilon)
    assert expected.shape == (6, spec.hidden)
    for model, source in ((V2Model(folder), None),
                          (V2Model(write_gguf(tmp_path / "m.gguf", spec)), V2Model(folder))):
        with Mistral5Runtime(model, capacity=64, mode="gpu", image_max_tokens=8,
                             vision_model=source) as runtime:
            assert runtime.stats["image_max_tokens"] == 8
            assert runtime.stats["vision_bytes"] > 0
            rows = runtime.encode_image(pixels, 56, 84)
            assert rows.shape == expected.shape
            assert _error(rows, expected) < 1e-4
            # Not where it could be confused with a different picture.
            assert _error(runtime.encode_image(_picture(56, 84, seed=3), 56, 84), expected) > 1e-2


def test_the_vision_tower_refuses_what_it_cannot_take(tmp_path):
    spec = make_spec(pattern="M-")
    folder = write_checkpoint(tmp_path / "nemo", spec, vision=make_vision(spec))
    with Mistral5Runtime(V2Model(folder), capacity=64, mode="gpu") as runtime:
        assert runtime.stats["image_max_tokens"] == 0
        with pytest.raises(V2Error, match="without the vision tower"):
            runtime.encode_image(_picture(28, 28), 28, 28)
    with Mistral5Runtime(V2Model(folder), capacity=64, mode="gpu", image_max_tokens=2) as runtime:
        with pytest.raises(V2Error, match="sized for 2"):
            runtime.encode_image(_picture(56, 56), 56, 56)
        with pytest.raises(V2Error, match="multiples of 28"):
            runtime.encode_image(_picture(28, 42), 28, 42)
    with pytest.raises(V2Error, match="no vision tower"):
        Mistral5Runtime(V2Model(write_gguf(tmp_path / "m.gguf", spec)), capacity=64, mode="gpu",
                        image_max_tokens=4)


def _png(width, height, seed):
    from PIL import Image

    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return ImageInput.of(buffer.getvalue())


def test_a_served_picture_reaches_the_model_and_keys_the_cache(tmp_path):
    """Tokenizer, engine and tower together: a picture's tokens follow
    Mistral's layout, its rows reach the model, and a different picture of
    the same size (the same tokens) never reuses the first one's caches."""
    pytest.importorskip("PIL")
    from flyweight.v2_server import (
        BailingEngine, NativeV2InferenceService, NativeV2Tokenizer, _GREEDY,
    )
    from flyweight.vision import IMAGE_PLACEHOLDER

    # No attention: its device caches are f16. Text from a GGUF, the tower
    # from Mistral's folder, as for ox-ox's GGUF and --mmproj.
    spec = make_spec(pattern="MEM-ME")
    vision = make_vision(spec)
    model = _open(tmp_path, spec)
    source = V2Model(write_checkpoint(tmp_path / "nemo", spec, vision=vision))
    tokenizer = NativeV2Tokenizer(model)
    runtime = Mistral5Runtime(model, capacity=256, mode="gpu", image_max_tokens=8,
                              vision_model=source)
    tokenizer.attach_mistral5_vision(8)
    seen: list[np.ndarray] = []

    def sample(config=None, generated=None):
        seen.append(np.frombuffer(runtime._logits, dtype=np.float32).copy())
        return 0

    runtime.sample = sample
    engine = BailingEngine(runtime)
    engine._SNAPSHOT_PREFILL_THRESHOLD = 1

    def ask(picture):
        messages = [{"role": "user", "content": f"look {IMAGE_PLACEHOLDER} here",
                     "images": [picture]}]
        prompt = tokenizer.encode_messages(messages, enable_thinking=False)
        images = tokenizer.prompt_images(messages, prompt)
        _, queue = engine.submit(prompt, 1, (0,), _GREEDY, images=images)
        while queue.get(timeout=60)[0] not in ("done", "error"):
            pass
        return prompt, images[0]

    try:
        for seed in (1, 2, 1):
            # 56 x 40 px: two tokens across, two down (sides round up to 28 px).
            prompt, image = ask(_png(56, 40, seed))
            layout = [10, 10, 12, 10, 10, 13]
            assert prompt[image.token_offset : image.token_offset + 6] == layout
            pixels = np.frombuffer(image.pixels, dtype="<f4").reshape(image.height, image.width, 3)
            rows = reference_vision_rows(vision, pixels.transpose(2, 0, 1), spec.epsilon)
            at = [image.token_offset + p for p in (0, 1, 3, 4)]
            expected = reference_logits(spec, prompt, embedded=(at, rows.astype(np.float32)))
            assert _error(seen[-1], expected[-1]) < 1e-3
        # The third request was the first again, and only it could reuse.
        assert engine.reused_tokens == len(prompt) - 1
        # /health says so, which is what the web UI offers attachments on.
        service = NativeV2InferenceService.__new__(NativeV2InferenceService)
        service.mistral5_runtime, service.architecture = runtime, "mistral5"
        service.expert_mode, service.model_name, service.loaded_at = "hybrid", "m", 0
        service._active_requests, service.max_concurrent_requests = 0, 1
        service.context_window = 256
        service.generator = types.SimpleNamespace(tokenizer=tokenizer)
        vision = service.health()["execution"]["vision"]
        assert vision["image_max_tokens"] == 8 and vision["tower"] == "mistral5"
    finally:
        engine.close()
        runtime.close()
