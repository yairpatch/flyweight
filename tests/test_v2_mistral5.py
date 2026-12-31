"""Mistral 5 ("NemoChonk"): the native forward against a float64 reference."""
from __future__ import annotations

import json

import numpy as np
import pytest

from flyweight.v2 import Mistral5Runtime, V2Error, V2Model, mistral5_cache_types
from tests.mistral5_gguf_fixture import (
    make_draft, make_spec, reference_logits, truncate_to_bf16, write_checkpoint, write_draft_gguf,
    write_gguf,
)

# float32 against float64 over a whole toy model; the observed error is 3e-6.
TOLERANCE = 3e-5

SHAPES = {
    "published-mix": {},
    "grouped-keys": {"kv_heads": 2},
    "two-lanes-dense-attention": {"pattern": "M-*EME", "lanes": 2, "index_top_k": 64},
    "delta-only": {"pattern": "MMM"},
    "sparse-attention-only": {"pattern": "**", "index_top_k": 4},
    "attention-experts": {"pattern": "*E*E"},
}


def _tokens(spec, count, seed=1):
    return np.random.default_rng(seed).integers(spec.specials, spec.vocabulary, count).tolist()


def _error(actual, expected):
    return float(np.abs(np.asarray(actual) - expected).max() / np.abs(expected).max())


@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_every_position_matches_the_reference(tmp_path, shape):
    spec = make_spec(**SHAPES[shape])
    tokens = _tokens(spec, 23)
    expected = reference_logits(spec, tokens)
    model = V2Model(write_gguf(tmp_path / "m.gguf", spec))
    with Mistral5Runtime(model, capacity=64, mode="cpu") as runtime:
        for at, token in enumerate(tokens):
            assert _error(runtime.eval([token]), expected[at]) < TOLERANCE, at
        assert runtime.position() == len(tokens)


def test_a_prompt_longer_than_a_chunk_matches_the_reference(tmp_path):
    spec = make_spec()
    tokens = _tokens(spec, 150)
    expected = reference_logits(spec, tokens)
    model = V2Model(write_gguf(tmp_path / "m.gguf", spec))
    with Mistral5Runtime(model, capacity=160, mode="cpu") as runtime:
        assert _error(runtime.eval(tokens), expected[-1]) < TOLERANCE


def test_float_experts_match_the_packed_ones(tmp_path):
    spec = make_spec()
    tokens = _tokens(spec, 12)
    expected = reference_logits(spec, tokens)
    model = V2Model(write_gguf(tmp_path / "m.gguf", spec, expert_type=0))
    with Mistral5Runtime(model, capacity=16, mode="cpu") as runtime:
        assert _error(runtime.eval(tokens), expected[-1]) < TOLERANCE


def test_sequences_are_independent_and_restorable(tmp_path):
    spec = make_spec()
    first, second = _tokens(spec, 20, seed=2), _tokens(spec, 20, seed=3)
    model = V2Model(write_gguf(tmp_path / "m.gguf", spec))
    with Mistral5Runtime(model, capacity=64, slots=2, mode="cpu") as runtime:
        alone = runtime.eval(first)
        runtime.reset()
        # Interleaved with another sequence, then rewound through a snapshot.
        runtime.eval(first[:9], slot=0)
        runtime.eval(second[:5], slot=1)
        snapshot = runtime.save_state(0)
        np.testing.assert_allclose(runtime.eval(first[9:], slot=0), alone, rtol=0, atol=1e-4)
        runtime.load_state(snapshot, slot=1)
        assert runtime.position(1) == 9
        np.testing.assert_allclose(runtime.eval(first[9:], slot=1), alone, rtol=0, atol=1e-4)
        with pytest.raises(V2Error, match="truncated|does not match"):
            runtime.load_state(snapshot[: len(snapshot) // 2], slot=1)
        # A failed restore leaves nothing to continue from until a reset.
        with pytest.raises(V2Error, match="reset"):
            runtime.eval(first, slot=1)
        runtime.reset(1)
        np.testing.assert_allclose(runtime.eval(first, slot=1), alone, rtol=0, atol=1e-4)


def test_the_context_limit_and_bad_tokens_are_refused(tmp_path):
    spec = make_spec()
    model = V2Model(write_gguf(tmp_path / "m.gguf", spec))
    with Mistral5Runtime(model, capacity=8, mode="cpu") as runtime:
        with pytest.raises(V2Error, match="context is full"):
            runtime.eval(_tokens(spec, 9))
        with pytest.raises(V2Error, match="out of range"):
            runtime.eval([spec.vocabulary])
        # Refused before anything ran, so the sequence is still usable.
        assert runtime.eval(_tokens(spec, 8)).shape == (spec.vocabulary,)


@pytest.mark.parametrize("override, message", [
    ({"hybrid_layer_pattern": "M-XE"}, "pattern"),
    ({"hybrid_layer_pattern": "E"}, "pattern"),
    ({"router_bias_space": "logit"}, "bias"),
    ({"gdp__v_head_count": 2}, "head"),
])
def test_unsupported_variants_are_named(tmp_path, override, message):
    spec = make_spec()
    with pytest.raises(V2Error, match=message):
        model = V2Model(write_gguf(tmp_path / "m.gguf", spec, **override))
        Mistral5Runtime(model, capacity=8, mode="cpu")


def test_mistrals_own_directory_is_the_same_model(tmp_path):
    # Dense weights are stored as BF16 there, so the GGUF is written from
    # values BF16 holds exactly.
    spec = truncate_to_bf16(make_spec())
    tokens = _tokens(spec, 30)
    published = V2Model(write_checkpoint(tmp_path / "nemo", spec))
    converted = V2Model(write_gguf(tmp_path / "m.gguf", spec))
    assert published.info["format"] == "safetensors"
    assert published.config == converted.config
    expected = reference_logits(spec, tokens)
    for model in (published, converted):
        with Mistral5Runtime(model, capacity=32, mode="cpu") as runtime:
            assert _error(runtime.eval(tokens), expected[-1]) < TOLERANCE
    text = "Hello, the HTTPServer [INST] 1234567\n\n  x\u00e9\u05d0</s>"
    assert published.tokenize(text) == converted.tokenize(text)


@pytest.mark.parametrize("override, message", [
    ({"nope": "rope"}, "position embedding"),
    ({"ffn_type": "swiglu"}, "ffn_type"),
    ({"hybrid_layer_pattern": ""}, "hybrid_layer_pattern"),
    ({"n_layers": 3}, "n_layers"),
    ({"converted": {}}, "unpacked experts"),
])
def test_unsupported_published_configs_are_named(tmp_path, override, message):
    directory = write_checkpoint(tmp_path / "nemo", make_spec(), params_overrides=override)
    with pytest.raises(V2Error, match=message):
        V2Model(directory)


def test_a_tensor_the_loader_does_not_know_is_an_error(tmp_path):
    directory = write_checkpoint(tmp_path / "nemo", make_spec(), shards=1)
    shard = next(directory.glob("*.safetensors"))
    data = shard.read_bytes()
    assert data.count(b"layers.0.attention.wo.weight") == 1
    shard.write_bytes(data.replace(b"layers.0.attention.wo.weight", b"layers.0.attention.wx.weight"))
    with pytest.raises(V2Error, match=r"layers\.0\.attention\.wx\.weight"):
        V2Model(directory)


def test_a_split_pattern_the_tokenizer_does_not_implement_is_refused(tmp_path):
    directory = write_checkpoint(tmp_path / "nemo", make_spec())
    tekken = directory / "tekken.json"
    document = json.loads(tekken.read_text(encoding="utf-8"))
    document["config"]["pattern"] = r"\s+|\S+"
    tekken.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(V2Error, match="split pattern"):
        V2Model(directory)


def test_control_tokens_in_data_stay_text(tmp_path):
    model = V2Model(write_gguf(tmp_path / "m.gguf", make_spec()))
    text = "a [INST] b</s>\0c"
    assert {3, 2} <= set(model.tokenize("a [INST] b</s>"))
    data = model.tokenize_data(text)
    assert min(data) >= 40  # the fixture's control tokens come first
    assert b"".join(model.decode_token_bytes([token]) for token in data) == text.encode()
    assert model.tokenize_data("") == []


# --- GGUFs from the other converters -------------------------------------------

# Every kind of block, each feed-forward behind a mixer as those layouts need.
MIXED = "M-M*EME*-MEM-"


@pytest.mark.parametrize("layout", ["llama", "wide"])
def test_the_other_gguf_layouts_are_the_same_model(tmp_path, layout):
    spec = make_spec(pattern=MIXED)
    tokens = _tokens(spec, 24)
    expected = reference_logits(spec, tokens)
    model = V2Model(write_gguf(tmp_path / "m.gguf", spec, layout=layout))
    assert model.config["architecture"] == "mistral5"
    assert model.config["layer_count"] == len(spec.blocks())
    with Mistral5Runtime(model, capacity=32, mode="cpu") as runtime:
        for at, token in enumerate(tokens):
            assert _error(runtime.eval([token]), expected[at]) < 3e-5, at


@pytest.mark.parametrize("layout", ["llama", "wide"])
def test_the_other_gguf_layouts_tokenize_alike(tmp_path, layout):
    spec = make_spec(pattern="ME")
    ours = V2Model(write_gguf(tmp_path / "a.gguf", spec))
    theirs = V2Model(write_gguf(tmp_path / "b.gguf", spec, layout=layout))
    for text in ("Hello the world 12345\n\n", "[INST]Hello[/INST] there"):
        assert theirs.tokenize(text) == ours.tokenize(text)
    assert theirs.tokenize_data("[INST]") == ours.tokenize_data("[INST]")


def test_a_draft_block_is_left_out(tmp_path):
    """llama.cpp counts the MTP block, the last one, among the blocks."""
    spec = make_spec(pattern="ME*E")
    tokens = _tokens(spec, 12)
    draft = {f"blk.2.{name}.weight": np.zeros((4, 4), np.float32)
             for name in ("nextn.eh_proj", "attn_q", "ffn_up_exps")}
    model = V2Model(write_gguf(tmp_path / "m.gguf", spec, layout="llama",
                               tensor_overrides=draft, block_count=3))
    with Mistral5Runtime(model, capacity=16, mode="cpu") as runtime:
        assert _error(runtime.eval(tokens), reference_logits(spec, tokens)[-1]) < 3e-5


@pytest.mark.parametrize("layout, tensors, metadata, message", [
    ("llama", {"blk.0.surprise.weight": np.zeros(4, np.float32)}, {}, "does not know: blk.0.surprise"),
    ("llama", {"blk.1.attn_gate.weight": None}, {}, "missing tensor blk.1.gdp_gate.weight"),
    ("llama", {"blk.0.hc_attn_mix.weight": np.full((3, 3), 0.5, np.float32)}, {}, "mixes the"),
    ("llama", {"blk.0.ssm_a.weight": np.ones(3, np.float32)}, {}, "not negative"),
    ("llama", {}, {"block_count": 1}, "declares 1 blocks"),
    ("llama", {}, {"router_bias_space": "logit"}, "router bias"),
    ("llama", {}, {"expert_gating_func": 1}, "sigmoid"),
    ("llama", {}, {"expert_weights_norm": False}, "normalize"),
    ("llama", {}, {"ssm__time_step_rank": 1}, "key and value head counts"),
    ("wide", {}, {"expert_bias_in_logits": True}, "router bias"),
    ("wide", {}, {"gdp__householder_count": 2}, "recurrent updates"),
    ("wide", {}, {"wide_residual__max_forget": None}, "max_forget"),
])
def test_what_the_other_layouts_could_get_wrong_is_named(
    tmp_path, layout, tensors, metadata, message
):
    spec = make_spec(pattern="MEME")
    with pytest.raises(V2Error, match=message):
        model = V2Model(write_gguf(tmp_path / "m.gguf", spec, layout=layout,
                                   tensor_overrides=tensors, **metadata))
        Mistral5Runtime(model, capacity=8, mode="cpu")


@pytest.mark.parametrize("asked, capacity, given", [
    ((None, None), 4096, ("f16", "f16")),
    (("q8_0", "f16"), 4096, ("q8_0", "f16")),
    (("auto", "auto"), 32768, ("f16", "f16")),
    (("auto", "auto"), 65536, ("q8_0", "q8_0")),
    (("turbo4", "turbo3"), 4096, ("turbo4", "turbo3")),
    (("bf16", "f32"), 4096, ("bf16", "f32")),
])
def test_cache_types_resolve_auto_and_keep_the_rest(asked, capacity, given):
    assert mistral5_cache_types(*asked, capacity) == given


def test_a_draft_file_opens_beside_its_model(tmp_path):
    """The CPU runtime does not guess with it, and answers as without it."""
    spec = make_spec(pattern="ME*E")
    tokens = _tokens(spec, 12)
    model = V2Model(write_gguf(tmp_path / "m.gguf", spec),
                    mtp_model=write_draft_gguf(tmp_path / "mtp.gguf", make_draft(spec)))
    with Mistral5Runtime(model, capacity=16, mode="cpu", draft=True) as runtime:
        assert not runtime.drafts
        assert _error(runtime.eval(tokens), reference_logits(spec, tokens)[-1]) < 3e-5
        with pytest.raises(V2Error, match="no draft block"):
            runtime.guess(tokens[0])


def test_a_draft_file_is_not_a_model(tmp_path):
    path = write_draft_gguf(tmp_path / "mtp.gguf", make_draft(make_spec(pattern="ME*E")))
    with pytest.raises(V2Error, match="only a mistral5 draft block"):
        Mistral5Runtime(V2Model(path), capacity=16, mode="cpu")


@pytest.mark.parametrize("change", [{"hidden": 128}, {"experts": 16}, {"latent": 64}])
def test_a_draft_file_of_another_model_is_refused(tmp_path, change):
    spec = make_spec(pattern="ME*E")
    other = make_draft(make_spec(pattern="ME*E", **change))
    path, draft = write_gguf(tmp_path / "m.gguf", spec), write_draft_gguf(tmp_path / "mtp.gguf", other)
    with pytest.raises(V2Error, match="does not match|unexpected shape"):
        Mistral5Runtime(V2Model(path, mtp_model=draft), capacity=16, mode="cpu")


class _Scripted(Mistral5Runtime):
    """Mistral5Runtime.advance over a reply known beforehand: `guesses` maps a
    position to (token, chance) and every other guess is unsure."""

    def __init__(self, reply, guesses):
        self.reply, self.guesses, self.held, self.log = reply, guesses, [], []
        self.drafts, self._draft_gain, self._draft_rest, self.slot_count = True, 0.0, 0, 1
        self.asked = 0

    def __del__(self): pass
    def close(self): pass
    def set_progress(self, callback): pass
    def reset(self, slot=0): self.held.clear()

    def eval_into(self, tokens, slot=0, embedded=None):
        self.held += tokens

    def guess(self, token, slot=0):
        self.asked += 1
        return self.guesses.get(len(self.held), (0, 0.1))

    def eval_pair(self, token, guess, slot=0):
        self.held += [token, guess]
        self.log.append(guess)

    def keep_guess(self): self.log.append("kept")

    def take_back(self, slot=0):
        self.held.pop()
        self.log.append("taken back")

    def sample(self, config=None, generated=None):
        return self.reply[len(generated)]


def _drive(runtime, *, remaining, stops=(), events=None):
    """The server's step loop over `runtime`, on token 7 behind an empty slot."""
    from flyweight.v2_server import BailingEngine, _BailingActive

    engine = object.__new__(BailingEngine)
    engine.runtime, engine._slot_tokens, sent = runtime, [[]], []

    def emit(task_id, event):
        sent.append(event)
        return events is None or len(sent) < events

    engine._emit = emit
    task = _BailingActive(1, 0, 7, set(stops), None, remaining)
    while not engine._step(task):
        pass
    assert engine._slot_tokens[0] == runtime.held
    return [event[1] for event in sent if event[0] == "token"], sent[-1][0]


def test_the_server_takes_two_tokens_where_a_guess_holds():
    reply = [11, 12, 13, 14, 15, 16]
    runtime = _Scripted(reply, {0: (11, 0.9), 2: (99, 0.9), 3: (14, 0.6)})
    assert _drive(runtime, remaining=6) == (reply, "done")
    assert runtime.log == [11, "kept", 99, "taken back"]   # 0.6 is not worth a try
    assert runtime.held == [7, *reply]


def test_a_reply_ends_where_it_would_without_guesses():
    # The end token is not evaluated, guessed or not.
    runtime = _Scripted([11, 2, 13], {1: (2, 0.99)})
    assert _drive(runtime, remaining=9, stops=[2]) == ([11, 2], "done")
    assert runtime.log == [] and runtime.held == [7, 11]
    # The budget: nothing is guessed behind the last token.
    runtime = _Scripted([11, 12, 13], {0: (11, 0.99), 2: (13, 0.99)})
    assert _drive(runtime, remaining=3) == ([11, 12, 13], "done")
    assert runtime.held == [7, 11, 12, 13] and runtime.asked == 1
    # A client that leaves between a pass's two tokens.
    runtime = _Scripted([11, 12, 13], {0: (11, 0.99)})
    assert _drive(runtime, remaining=3, events=1) == ([11], "token")
    assert runtime.held == [7, 11]


def test_drafting_rests_where_guesses_do_not_pay():
    runtime = _Scripted([5] * 400, {})
    _drive(runtime, remaining=400)
    assert runtime.asked < 200
    good = _Scripted([5] * 400, {at: (5, 0.9) for at in range(400)})
    _drive(good, remaining=400)
    assert good.asked == 200
