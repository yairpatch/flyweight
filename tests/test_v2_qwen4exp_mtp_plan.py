"""The qwen4exp nextn draft block loads, plans, and is kept out of the stack.

`build_qwen4exp_plan` had no draft-block branch at all -- the arch refused MTP
outright on the grounds that no released GGUF carried one. That was true of
UD-IQ1_S (block_count 48, zero nextn tensors) and false of UD-Q4_K_XL
(block_count 49, the block in shard 5) and of the standalone
Qwen3.8-Flash-Next-MTP GGUF. These tests pin the loading half of the fix and the
decode half: drafting on vs off must be token-identical, greedy and sampled.

CPU backend, synthetic fixture, no real checkpoint needed.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from flyweight.v2 import V2Model
from tests.qwen4exp_gguf_fixture import build_qwen4exp_gguf

PROMPT = [3, 9, 17, 4, 21, 33, 8, 12]
GENERATED = 24


class Qwen4ExpMtpPlanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._directory = tempfile.TemporaryDirectory()
        root = Path(cls._directory.name)
        cls.with_mtp = root / "qwen4exp-mtp.gguf"
        cls.without_mtp = root / "qwen4exp-plain.gguf"
        cls.spec = build_qwen4exp_gguf(cls.with_mtp, mtp=True)
        build_qwen4exp_gguf(cls.without_mtp, mtp=False)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._directory.cleanup()

    def setUp(self) -> None:
        V2Model.select_backend("cpu")
        self.addCleanup(V2Model.select_backend, "auto")

    def test_draft_block_is_detected_and_excluded_from_the_stack(self):
        """block_count includes the draft block; the executed stack must not.

        `detect_mtp_layer` truncates layer_count to the draft index. If that
        regressed, the runtime would execute the draft block as layer 48 of
        the trunk -- which runs, and quietly produces wrong logits.
        """
        with V2Model(str(self.with_mtp)) as model:
            with model.native_qwen_runtime(context_limit=128) as runtime:
                info = runtime.info
                self.assertEqual(info["mtp_available"], 1)
                self.assertEqual(info["mtp_layer"], self.spec.layers)
                self.assertEqual(info["layers"], self.spec.layers)

    def test_a_checkpoint_without_a_draft_block_reports_none(self):
        """UD-IQ1_S is this case, and it is why the old refusal looked right."""
        with V2Model(str(self.without_mtp)) as model:
            with model.native_qwen_runtime(context_limit=128) as runtime:
                info = runtime.info
                self.assertEqual(info["mtp_available"], 0)
                self.assertEqual(info["layers"], self.spec.layers)

    def test_drafts_are_accepted_with_a_block_and_refused_without(self):
        """The refusal must key off the checkpoint, not the architecture.

        It used to be a blanket arch check, which was right for UD-IQ1_S and
        wrong for every file that ships a draft block.
        """
        with V2Model(str(self.with_mtp)) as model:
            with model.native_qwen_runtime(context_limit=128, mtp_drafts=2) as runtime:
                self.assertEqual(runtime.info["mtp_enabled"], 1)
                self.assertEqual(runtime.info["mtp_drafts"], 2)
        with V2Model(str(self.without_mtp)) as model:
            with self.assertRaises(Exception) as caught:
                model.native_qwen_runtime(context_limit=128, mtp_drafts=2)
        self.assertIn("no draft block", str(caught.exception))


class Qwen4ExpMtpDecodeTest(unittest.TestCase):
    """Speculative decode must be invisible in the output.

    Verify re-scores every drafted token with the target model, so under greedy
    sampling MTP-on and MTP-off have to emit the identical sequence. This is
    the only check that actually exercises the stream-space plumbing end to
    end: the draft forward, the per-stream eh_proj fusion, the cache replay in
    qwen4exp_mtp_append_pair, the widened hand-over out of the rows verify, and
    the DeltaNet fold on rejection. Any of them can be wrong in a way that
    still produces fluent text -- but not in a way that keeps it identical.

    The fixture's draft block is random, so rejections are dense, which is
    exactly what the rollback path needs exercised.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls._directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls._directory.name) / "qwen4exp-mtp.gguf"
        cls.spec = build_qwen4exp_gguf(cls.path, mtp=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._directory.cleanup()

    def _generate(self, drafts: int, min_p: float | None = 0.0, prompt: list[int] = PROMPT,
                  generated: int = GENERATED) -> tuple[list[int], dict]:
        environment = {"FLYWEIGHT_MTP_ADAPTIVE": "0", "FLYWEIGHT_MTP_MIN_P": repr(min_p)}
        with mock.patch.dict(os.environ, environment):
            if min_p is None:
                del os.environ["FLYWEIGHT_MTP_MIN_P"]
            V2Model.select_backend("cpu")
            try:
                with V2Model(str(self.path)) as model:
                    with model.native_qwen_runtime(
                        context_limit=256, mtp_drafts=drafts
                    ) as runtime:
                        runtime.prepare()
                        tokens: list[int] = []
                        runtime.generate(prompt, generated, tokens.append)
                        return tokens, runtime.info
            finally:
                V2Model.select_backend("auto")

    def test_speculative_decode_matches_plain_decode(self) -> None:
        """Sweep the draft count -- one width is not enough.

        The bug this caught was invisible at drafts=1 (a single-row verify is
        just a plain decode step) and identical at 2, 3 and 4: the rollback
        restored the PLE dilated-conv ring and never replayed the accepted
        token into it, so the ring ran a token behind. Because that conv taps
        at 0/3/6/9 back, the drift did not surface until three tokens later.
        """
        plain, _ = self._generate(0)
        self.assertEqual(len(plain), GENERATED)
        for drafts in (1, 2, 3, 4):
            with self.subTest(drafts=drafts):
                drafted, info = self._generate(drafts)
                self.assertEqual(plain, drafted)
                # A run that never drafted would compare nothing.
                self.assertGreater(int(info["mtp_draft_tokens"]), 0)

    def test_confidence_gate_keeps_the_output(self) -> None:
        """FLYWEIGHT_MTP_MIN_P cuts the draft chain short, and a round whose
        first draft is unsure runs as a plain decode step instead.

        The fixture's drafter is near-uniform over its 96 tokens, so its top
        probabilities sit around 0.03-0.1: 0.05 gates part of the drafts, 0.08
        nearly all, and 1.0 every round -- the decode fallback alone.
        """
        plain, _ = self._generate(0)
        ungated, ungated_info = self._generate(3)
        for min_p in (0.05, 0.08, 1.0):
            with self.subTest(min_p=min_p):
                gated, info = self._generate(3, min_p)
                self.assertEqual(plain, gated)
                self.assertLess(int(info["mtp_draft_tokens"]),
                                int(ungated_info["mtp_draft_tokens"]))
                if min_p == 1.0:
                    self.assertEqual(int(info["mtp_draft_tokens"]), 0)

    def test_the_chain_is_judged_as_a_whole(self) -> None:
        """With no FLYWEIGHT_MTP_MIN_P a chain goes on while the chance that
        all of it holds is at least FLYWEIGHT_MTP_MIN_CHANCE. Every draft here
        has a probability under 0.3, which counts as a chance of 0.11: 0.0121
        for two in a row, 0.0013 for three. A chain cut there drafts, and
        keeps, what one with that many drafts at most does.
        """
        plain, _ = self._generate(0)
        keys = ("mtp_draft_tokens", "mtp_accepted_tokens", "mtp_rejected_tokens")
        for chance, drafts in (("0.2", 0), ("0.1", 1), ("0.01", 2), ("0.001", 3), ("0", 3)):
            with self.subTest(chance=chance), mock.patch.dict(
                os.environ, {"FLYWEIGHT_MTP_MIN_CHANCE": chance}
            ):
                judged, info = self._generate(3, None)
                self.assertEqual(plain, judged)
                _, bounded = self._generate(drafts)
                self.assertEqual([int(info[key]) for key in keys],
                                 [int(bounded[key]) for key in keys])

    def test_short_draft_vocabulary_keeps_the_output(self) -> None:
        """A draft scores only the first FLYWEIGHT_MTP_DRAFT_VOCAB tokens. The
        verifier scores all of them, so the reply cannot change; which drafts
        are made does, and a reply made of unlisted tokens goes back to the
        whole head and drafts exactly as before.
        """
        plain, _ = self._generate(0)
        keys = ("mtp_draft_tokens", "mtp_accepted_tokens", "mtp_rejected_tokens")
        for min_p in (0.0, 0.05):
            _, whole = self._generate(3, min_p)
            for listed in ("0", "1", "48", "96", "1000"):
                with self.subTest(min_p=min_p, listed=listed), mock.patch.dict(
                    os.environ, {"FLYWEIGHT_MTP_DRAFT_VOCAB": listed}
                ):
                    drafted, info = self._generate(3, min_p)
                    self.assertEqual(plain, drafted)
                    self.assertGreater(int(info["mtp_draft_tokens"]), 0)
                    if listed in ("0", "96", "1000"):
                        self.assertEqual([info[key] for key in keys],
                                         [whole[key] for key in keys])

    def test_prompt_chunks_build_the_same_draft_cache(self) -> None:
        """The draft block's K/V for a prompt is built a batch of rows at a
        time (append_draft_rows). A wrong one fails nothing -- the verifier
        guards the text and only acceptance suffers -- but it moves the draft
        head's probabilities, and with them how many drafts clear a cut in the
        middle of their range. One token at a time is the reference; chunks of
        7 hand a hidden row over from chunk to chunk.
        """
        prompt = [(t * 37 + 11) % 96 for t in range(60)]
        counts = {}
        for rows in ("1", "7", None):
            environment = {} if rows is None else {"FLYWEIGHT_PREFILL_ROWS": rows}
            with mock.patch.dict(os.environ, environment):
                for min_p in (0.04, 0.05, 0.06):
                    _, info = self._generate(3, min_p, prompt, 96)
                    counts.setdefault(rows, []).append(tuple(int(info[key]) for key in (
                        "mtp_draft_tokens", "mtp_accepted_tokens", "mtp_rejected_tokens")))
        self.assertGreater(len(set(counts["1"])), 1, "the cuts gate nothing")
        self.assertEqual(counts["7"], counts["1"])
        self.assertEqual(counts[None], counts["1"])


class Qwen4ExpMtpSidecarTest(unittest.TestCase):
    """A trunk with no draft block gets one from a companion GGUF.

    This is the shape that matters on this box: UD-IQ1_S is the only
    Qwen3.8-Flash-Next quant that fits, and it ships `block_count 48` with zero
    nextn tensors. The standalone MTP GGUF supplies `blk.48` and nothing else
    usable -- `flyweight_v2_model_attach_mtp` appends those descriptors while
    their bytes stay in the sidecar mapping (`Tensor::source`).

    Both fixtures are built from the same seed, so the trunk's blocks are
    byte-identical between them and the sidecar contributes only the draft
    block -- exactly how the real pair relates.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls._directory = tempfile.TemporaryDirectory()
        root = Path(cls._directory.name)
        cls.trunk = root / "trunk.gguf"
        cls.sidecar = root / "mtp.gguf"
        cls.spec = build_qwen4exp_gguf(cls.trunk, seed=9, mtp=False)
        build_qwen4exp_gguf(cls.sidecar, seed=9, mtp=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._directory.cleanup()

    def _generate(self, drafts: int, sidecar: bool) -> tuple[list[int], dict]:
        with mock.patch.dict(
            os.environ, {"FLYWEIGHT_MTP_ADAPTIVE": "0", "FLYWEIGHT_MTP_MIN_P": "0"}
        ):
            V2Model.select_backend("cpu")
            try:
                with V2Model(
                    str(self.trunk),
                    mtp_model=str(self.sidecar) if sidecar else None,
                ) as model:
                    with model.native_qwen_runtime(
                        context_limit=256, mtp_drafts=drafts
                    ) as runtime:
                        runtime.prepare()
                        tokens: list[int] = []
                        runtime.generate(PROMPT, GENERATED, tokens.append)
                        return tokens, runtime.info
            finally:
                V2Model.select_backend("auto")

    def test_sidecar_supplies_the_draft_block(self) -> None:
        _, plain = self._generate(0, sidecar=False)
        self.assertEqual(plain["mtp_available"], 0)
        _, attached = self._generate(0, sidecar=True)
        self.assertEqual(attached["mtp_available"], 1)
        self.assertEqual(attached["mtp_layer"], self.spec.layers)
        # The draft block must not join the executed stack.
        self.assertEqual(attached["layers"], self.spec.layers)

    def test_sidecar_drafting_matches_the_bare_trunk(self) -> None:
        """The sidecar must change speed, never output."""
        base, _ = self._generate(0, sidecar=False)
        for drafts in (1, 2, 3):
            with self.subTest(drafts=drafts):
                drafted, info = self._generate(drafts, sidecar=True)
                self.assertEqual(base, drafted)
                self.assertGreater(int(info["mtp_draft_tokens"]), 0)


class Qwen4ExpSampledMtpTest(unittest.TestCase):
    """A rejected round on qwen4exp takes the full-replay rollback (the PLE
    ring keeps the fold off). The replay used to write its own argmaxes over
    the tokens the sampler had chosen, so a penalized or sampled task came out
    as the bare greedy stream exactly where the sampler had overruled the
    draft. qwen35 never showed it: the fold path leaves the choices alone."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls._directory.name) / "qwen4exp-mtp.gguf"
        build_qwen4exp_gguf(cls.path, mtp=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._directory.cleanup()

    def _engine_tokens(self, drafts: int, min_p: float = 0.0, **sampling) -> tuple[list[int], dict]:
        environment = {"FLYWEIGHT_MTP_ADAPTIVE": "0", "FLYWEIGHT_MTP_MIN_P": repr(min_p)}
        with mock.patch.dict(os.environ, environment):
            V2Model.select_backend("cpu")
            try:
                with V2Model(str(self.path)) as model:
                    with model.native_qwen_runtime(
                        context_limit=256, mtp_drafts=drafts
                    ) as runtime:
                        runtime.prepare()
                        task_id = runtime.task_submit(PROMPT, GENERATED, **sampling)
                        tokens: list[int] = []
                        for _ in range(4096):
                            for event_task, token, kind in runtime.engine_step():
                                if event_task != task_id:
                                    continue
                                if kind == 0:
                                    tokens.append(token)
                                elif kind == 1:
                                    return tokens, runtime.info
                                elif kind == 2:
                                    raise AssertionError(
                                        "engine task failed: " + runtime.task_error(task_id)
                                    )
            finally:
                V2Model.select_backend("auto")
        raise AssertionError("engine task did not finish")

    def test_penalized_task_matches_after_replay_rollback(self) -> None:
        # A heavy penalty so that the random fixture's stream really is steered
        # away from its argmaxes over a 24-token run (1.1 leaves it unchanged).
        sampling = dict(repetition_penalty=1.8, penalty_window=64, forbid_tool_calls=True)
        plain, _ = self._engine_tokens(0, **sampling)
        drafted, info = self._engine_tokens(2, **sampling)
        self.assertGreater(int(info["mtp_rejected_tokens"]), 0)
        self.assertEqual(drafted, plain)
        bare, _ = self._engine_tokens(0, forbid_tool_calls=True)
        self.assertNotEqual(plain, bare)

    def test_sampled_task_matches_seed_for_seed(self) -> None:
        sampling = dict(temperature=0.8, top_k=20, top_p=0.95, seed=1234, forbid_tool_calls=True)
        plain, _ = self._engine_tokens(0, **sampling)
        drafted, info = self._engine_tokens(2, **sampling)
        self.assertGreater(int(info["mtp_rejected_tokens"]), 0)
        self.assertEqual(drafted, plain)

    def test_gated_rounds_sample_like_plain_decode(self) -> None:
        # A gated round's decode step goes through the task's own sampler.
        for sampling in (
            dict(temperature=0.8, top_k=20, top_p=0.95, seed=1234, forbid_tool_calls=True),
            dict(repetition_penalty=1.8, penalty_window=64, forbid_tool_calls=True),
        ):
            plain, _ = self._engine_tokens(0, **sampling)
            for min_p in (0.05, 1.0):
                with self.subTest(sampling=sampling, min_p=min_p):
                    gated, _ = self._engine_tokens(2, min_p, **sampling)
                    self.assertEqual(gated, plain)


if __name__ == "__main__":
    unittest.main()
