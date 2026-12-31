"""Mistral 5's tensor-core expert kernel, which only a real GPU runs.

The device suite emulates the kernels on the CPU backend, which has no tensor
cores, so batched experts there always take the float kernel. Here the same
chunk runs both ways on the GPU: the float kernel must stay exact, and the Q8
kernel within what quantizing the activations to 8 bits costs.
"""
from __future__ import annotations

import numpy as np
import pytest

from flyweight.v2 import Mistral5Runtime, V2Error, V2Model, _library
from tests.mistral5_gguf_fixture import (
    make_draft, make_spec, reference_logits, write_draft_gguf, write_gguf,
)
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


DRAFT_SHAPE = dict(pattern="ME*EMEME", experts=40, used=5, latent=64, expert_hidden=96)


def _drafting(tmp_path, monkeypatch, spec, draft, slots=1, cache=1000, types=("f32", "f32")):
    monkeypatch.setenv("FLYWEIGHT_MISTRAL5_EXPERT_MMQ", "0")
    path = tmp_path / "m.gguf"
    if not path.exists():
        write_gguf(path, spec)
        write_draft_gguf(tmp_path / "mtp.gguf", draft)
    return Mistral5Runtime(
        V2Model(path, mtp_model=tmp_path / "mtp.gguf"), capacity=256, slots=slots, mode="gpu",
        chunk_tokens=64, expert_cache_bytes=cache * 2 * 3328, cache_type_k=types[0],
        cache_type_v=types[1], draft=True)


def _guess_error(found, expected):
    share = np.exp(expected - expected.max())
    share /= share.sum()
    assert found[0] == int(expected.argmax())
    return abs(found[1] - float(share.max()))


@pytest.mark.parametrize("cache_slots", [14, 1000])
def test_guesses_and_their_checks_match_the_reference(tmp_path, monkeypatch, cache_slots):
    """The draft block against its float64 reference, after prompts of several
    chunks, single tokens, held guesses and guesses taken back, in two slots
    whose turns mix, and across a saved state."""
    spec = make_spec(**DRAFT_SHAPE)
    draft = make_draft(spec)
    tokens = _tokens(spec, 170)
    expected, guesses = reference_logits(spec, tokens, draft=draft)
    random = np.random.default_rng(3)
    with _drafting(tmp_path, monkeypatch, spec, draft, 2, cache_slots) as runtime:
        assert runtime.drafts
        for slot, prompt in ((0, 100), (1, 7)):
            assert _error(runtime.eval(tokens[:prompt], slot), expected[prompt - 1]) < EXACT
        with pytest.raises(V2Error, match="no guess to take back"):
            runtime.take_back(0)
        seen = {"held": 0, "back": 0, "single": 0, "silent": 0}
        while min(runtime.position(s) for s in (0, 1)) < 160:
            slot = int(random.integers(2))
            at = runtime.position(slot)
            if at >= 165:
                continue
            if at % 23 == 0:
                state = runtime.save_state(slot)
                runtime.reset(slot)
                runtime.load_state(state, slot)
            turn = random.choice(list(seen))
            seen[turn] += 1
            if turn != "silent":   # a token need not be guessed behind
                assert _guess_error(runtime.guess(tokens[at], slot), guesses[at - 1]) < 1e-4, at
            if turn in ("single", "silent"):
                assert _error(runtime.eval([tokens[at]], slot), expected[at]) < EXACT, at
                continue
            following = tokens[at + 1]
            runtime.eval_pair(tokens[at], following if turn == "held" else (following + 9) % spec.vocabulary, slot)
            assert _error(np.array(runtime._logits), expected[at]) < EXACT, at
            if turn == "back":
                runtime.take_back(slot)
                assert runtime.position(slot) == at + 1
            else:
                runtime.keep_guess()
                assert _error(np.array(runtime._logits), expected[at + 1]) < EXACT, at
        assert min(seen.values()) > 10


def test_drafting_changes_no_word(tmp_path, monkeypatch):
    """Greedy replies with and without guesses, whatever the guesses are worth."""
    spec = make_spec(**DRAFT_SHAPE)
    draft = make_draft(spec)
    replies = []
    for drafts in (False, True):
        with _drafting(tmp_path, monkeypatch, spec, draft) as runtime:
            runtime.drafts, runtime.DRAFT_MIN_CHANCE = drafts, 0.0
            runtime._count_draft = lambda gain: None
            runtime.eval_into(_tokens(spec, 30))
            reply = [runtime.sample()]
            while len(reply) < 120:
                found = runtime.advance(reply[-1], runtime.sample, room=120 - len(reply))
                reply += found
                assert runtime.position() == 30 + len(reply) - 1
            replies.append(reply)
    assert replies[0] == replies[1]


def test_a_blocked_launch_does_not_stop_a_reply(tmp_path, monkeypatch, capfd):
    """Windows can hold a launch back until the device is idle, which it never
    is while a kernel waits for the host. The setting blocks the launching
    thread in just that way after every span and inside every guess: without
    the thread that answers in its place this test does not end."""
    monkeypatch.setenv("FLYWEIGHT_MISTRAL5_BELL_BLOCK", "1")
    spec = make_spec(**DRAFT_SHAPE)
    draft = make_draft(spec)
    tokens = _tokens(spec, 40)
    expected, guesses = reference_logits(spec, tokens, draft=draft)
    with _drafting(tmp_path, monkeypatch, spec, draft, cache=14) as runtime:
        runtime.eval_into(tokens[:20])
        for at in range(20, 30):
            assert _guess_error(runtime.guess(tokens[at]), guesses[at - 1]) < 1e-4, at
            assert _error(runtime.eval([tokens[at]]), expected[at]) < EXACT, at
        for at in range(30, 38, 2):
            runtime.eval_pair(tokens[at], tokens[at + 1])
            runtime.keep_guess()
            assert _error(np.array(runtime._logits), expected[at + 1]) < EXACT, at
    assert "another thread computes" in capfd.readouterr().err


def test_a_draft_block_is_loaded_only_when_asked_for(tmp_path, monkeypatch):
    spec = make_spec(**DRAFT_SHAPE)
    with _drafting(tmp_path, monkeypatch, spec, make_draft(spec)) as runtime:
        with_draft = runtime.stats["dense_bytes"]
    with Mistral5Runtime(V2Model(tmp_path / "m.gguf", mtp_model=tmp_path / "mtp.gguf"),
                         capacity=64, mode="gpu") as runtime:
        assert not runtime.drafts and runtime.stats["dense_bytes"] < with_draft
        runtime.eval([5])
        with pytest.raises(V2Error, match="no draft block"):
            runtime.guess(6)
