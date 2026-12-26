"""Differential path-parity harness.

The runtime reaches the same logical computation through several independent
paths: blocking generate vs the cooperative engine, chunked rows prefill vs the
single-token loop, a fresh prefill vs live/snapshot/host-cache prefix reuse,
and solo vs interleaved multi-sequence decode. Each pair is supposed to be
bit-identical for greedy requests, and history says divergence bugs here are
silent: a path that drops an expert's output or reuses a sampled token still
produces fluent text. This file runs the same requests through every pair and
asserts token equality, so a future change that splits the paths fails a test
instead of a bisection session.

All models are tiny synthetic GGUF fixtures; every test needs CUDA and skips
without it.
"""

from __future__ import annotations

import os
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from flyweight.v2 import V2Model

from tests.dense_gguf_fixture import DenseQwenSpec, build_dense_qwen35_gguf
from tests.laguna_gguf_fixture import build_laguna_gguf

_Q8_SWITCH = "FLYWEIGHT_IQ2_Q8_DECODE"
_saved_q8_switch: str | None = None


def setUpModule() -> None:
    # This harness detects LOGIC divergence between paths, which needs every
    # path to run identical arithmetic. The Q8-activation kernels do not
    # promise that: the tensor-core MMQ a chunked prefill takes and the warp
    # kernel a single token takes accumulate in different orders, and on a
    # random-weight fixture a near-tie flips. Pin the reconstruct-in-float
    # kernels for this module only; the Q8 kernels are checked numerically
    # in their own tests.
    global _saved_q8_switch
    _saved_q8_switch = os.environ.get(_Q8_SWITCH)
    os.environ[_Q8_SWITCH] = "0"


_WORKSPACES: list[tempfile.TemporaryDirectory] = []


def tearDownModule():
    for holder in _WORKSPACES:
        holder.cleanup()
    _WORKSPACES.clear()
    if _saved_q8_switch is None:
        os.environ.pop(_Q8_SWITCH, None)
    else:
        os.environ[_Q8_SWITCH] = _saved_q8_switch


def _workspace(prefix: str) -> Path:
    holder = tempfile.TemporaryDirectory(prefix=prefix)
    _WORKSPACES.append(holder)
    return Path(holder.name)


def _require_cuda():
    if not V2Model.gpu_info()["available"]:
        raise unittest.SkipTest("native CUDA runtime is unavailable")


def _prompts(vocabulary: int, lengths: tuple[int, ...]) -> list[list[int]]:
    # Deterministic and reproducible in a failure report; the lengths cross
    # the prefill-unit boundaries (1 = no chunk possible, 2 = below the
    # chunkable minimum, 3 = the smallest chunkable prompt, then one chunk,
    # and one prompt spanning multiple 256-row chunks plus the scalar tail).
    rng = random.Random(0xC0)
    return [[rng.randrange(vocabulary) for _ in range(n)] for n in lengths]


def _engine_run(runtime, prompt: list[int], max_tokens: int, **kw) -> list[int]:
    task_id = runtime.task_submit(prompt, max_tokens, **kw)
    tokens: list[int] = []
    for _ in range(64 + 4 * max_tokens):
        for event_task, token, kind in runtime.engine_step():
            if event_task != task_id:
                continue
            if kind == 0:
                tokens.append(token)
            elif kind == 1:
                return tokens
            elif kind == 2:
                raise AssertionError("engine task failed")
    raise AssertionError("engine task did not finish")


def _blocking_run(runtime, prompt: list[int], max_tokens: int) -> list[int]:
    tokens: list[int] = []
    runtime.generate(prompt, max_tokens, tokens.append)
    return tokens


class _ParityCase(unittest.TestCase):
    """Shared fixture plumbing; concrete classes pick the model."""

    maxDiff = None

    def _runtime(self, **options):
        _require_cuda()
        runtime = self._model.native_runtime(mtp_drafts=0, **self._options(options))
        runtime.prepare()
        self.addCleanup(runtime.close)
        return runtime

    def _options(self, overrides: dict) -> dict:
        options = dict(self._base_options)
        options.update(overrides)
        return options

    def _assert_same(self, label: str, expected: list[int], actual: list[int]):
        self.assertEqual(
            expected, actual,
            f"{label}: paths diverged (expected is the reference path)",
        )


class DensePathParityTests(_ParityCase):
    """Dense Qwen3.5 fixture: DeltaNet + attention, no experts."""

    LENGTHS = (1, 2, 3, 9, 40, 300)
    TOKENS = 6

    @classmethod
    def setUpClass(cls):
        path = _workspace("flyweight-parity-dense-") / "dense.gguf"
        cls._spec = build_dense_qwen35_gguf(path)
        cls._model = V2Model(path)
        cls._base_options = {"context_limit": 512}

    @classmethod
    def tearDownClass(cls):
        cls._model.close()

    def test_blocking_and_engine_paths_agree(self):
        # The engine's emit-then-compute order is documented to keep a
        # single-task run bit-identical to blocking generate.
        for prompt in _prompts(self._spec.vocabulary, self.LENGTHS):
            with self.subTest(prompt_tokens=len(prompt)):
                blocking = _blocking_run(self._runtime(), prompt, self.TOKENS)
                engine = _engine_run(self._runtime(), prompt, self.TOKENS)
                self._assert_same(f"len={len(prompt)}", blocking, engine)

    def test_chunked_and_single_token_prefill_agree(self):
        # FLYWEIGHT_PREFILL_ROWS=0 disables the batched rows forward, so the
        # whole prompt runs through single-token decode. Both must land on
        # the same state and the same continuation.
        for prompt in _prompts(self._spec.vocabulary, self.LENGTHS):
            with self.subTest(prompt_tokens=len(prompt)):
                chunked = _engine_run(self._runtime(), prompt, self.TOKENS)
                os.environ["FLYWEIGHT_PREFILL_ROWS"] = "0"
                try:
                    unchunked = _engine_run(self._runtime(), prompt, self.TOKENS)
                finally:
                    del os.environ["FLYWEIGHT_PREFILL_ROWS"]
                self._assert_same(f"len={len(prompt)}", chunked, unchunked)

    def test_live_continuation_and_exact_resend_match_fresh(self):
        prompt = _prompts(self._spec.vocabulary, (40,))[0]
        warmed = self._runtime()
        first = _engine_run(warmed, prompt, 4)
        # Exact re-send: a full-prompt prefix hit that reuses the remembered
        # greedy token instead of replaying the last prompt token.
        resent = _engine_run(warmed, prompt, 4)
        self._assert_same("exact resend", first, resent)
        # Continuation the way a client renders it: prompt + the reply the
        # runtime just generated + a new user token. The warmed runtime
        # extends live state; the fresh one prefills from scratch.
        continuation = prompt + first + [7]
        reused = _engine_run(warmed, continuation, self.TOKENS)
        self.assertGreater(
            warmed.info["prefix_cache_last_reused_tokens"], 0,
            "continuation did not exercise the reuse path",
        )
        fresh = _engine_run(self._runtime(), continuation, self.TOKENS)
        self._assert_same("live continuation", fresh, reused)

    def test_snapshot_reuse_after_divergence_matches_fresh(self):
        # Two prompts sharing a 24-token base but diverging after it: the
        # second cannot extend live state and must restore a mid-prefill
        # checkpoint. Tight interval so the tiny prompt gets checkpoints.
        vocabulary = self._spec.vocabulary
        rng = random.Random(7)
        base = [rng.randrange(vocabulary) for _ in range(24)]
        suffix_a = [rng.randrange(vocabulary) for _ in range(12)]
        suffix_b = [rng.randrange(vocabulary) for _ in range(12)]
        options = {"prefill_checkpoint_interval": 8, "prefill_checkpoint_slots": 4}
        warmed = self._runtime(**options)
        _engine_run(warmed, base + suffix_a, 4)
        diverged = _engine_run(warmed, base + suffix_b, self.TOKENS)
        self.assertGreater(
            warmed.info["prefix_cache_last_reused_tokens"], 0,
            "divergent prompt did not exercise the snapshot path",
        )
        fresh = _engine_run(self._runtime(**options), base + suffix_b, self.TOKENS)
        self._assert_same("snapshot reuse", fresh, diverged)

    def test_host_cache_restore_matches_fresh(self):
        # One GPU slot: the side request displaces the main conversation to
        # host RAM; its continuation restores the arena from RAM. The restored
        # continuation must match a runtime that never lost the slot.
        vocabulary = self._spec.vocabulary
        rng = random.Random(11)
        main = [rng.randrange(vocabulary) for _ in range(300)]
        side = [rng.randrange(vocabulary) for _ in range(300)]
        options = {"parallel_sequences": 1, "prompt_cache_mib": 64}
        warmed = self._runtime(**options)
        first = _engine_run(warmed, main, 1)
        _engine_run(warmed, side, 1)
        continuation = main + first + [7]
        restored = _engine_run(warmed, continuation, self.TOKENS)
        self.assertGreater(
            warmed.info["prefix_cache_last_reused_tokens"], 0,
            "continuation did not exercise the host-cache restore path",
        )
        fresh = self._runtime()
        _engine_run(fresh, main, 1)
        expected = _engine_run(fresh, continuation, self.TOKENS)
        self._assert_same("host-cache restore", expected, restored)

    def test_interleaved_tasks_match_solo_runs(self):
        # Two tasks share the engine round-robin but own separate KV arenas;
        # interleaving must not change either output.
        prompt_a, prompt_b = _prompts(self._spec.vocabulary, (40, 33))
        solo_a = _engine_run(self._runtime(), prompt_a, self.TOKENS)
        solo_b = _engine_run(self._runtime(), prompt_b, self.TOKENS)
        runtime = self._runtime(parallel_sequences=2)
        task_a = runtime.task_submit(prompt_a, self.TOKENS)
        task_b = runtime.task_submit(prompt_b, self.TOKENS)
        collected: dict[int, list[int]] = {task_a: [], task_b: []}
        finished: set[int] = set()
        for _ in range(64 + 8 * self.TOKENS):
            for event_task, token, kind in runtime.engine_step():
                if kind == 0:
                    collected[event_task].append(token)
                elif kind == 1:
                    finished.add(event_task)
                elif kind == 2:
                    raise AssertionError("engine task failed")
            if finished == {task_a, task_b}:
                break
        self.assertEqual(finished, {task_a, task_b}, "tasks did not finish")
        self._assert_same("interleaved task A", solo_a, collected[task_a])
        self._assert_same("interleaved task B", solo_b, collected[task_b])


class MoeBatchedDecodeParityTests(_ParityCase):
    """Qwen3.5 MoE fixture: the multi-sequence decode driver vs solo runs.

    CPU-routed experts with two sequence slots is the configuration where
    concurrent tasks share qwen_decode_multi; every scenario asserts the
    batched path actually engaged, so a gating change cannot quietly turn
    these into serial-path tests. First runs of this class caught the driver
    decoding non-Q8 shared experts as Q8_0 bytes.
    """

    TOKENS = 6
    SAMPLING = {"temperature": 0.9, "top_k": 8, "top_p": 0.95}

    @classmethod
    def setUpClass(cls):
        path = _workspace("flyweight-parity-qwen-moe-") / "moe.gguf"
        cls._spec = build_dense_qwen35_gguf(
            path, DenseQwenSpec(experts=8, experts_used=2)
        )
        cls._model = V2Model(path)
        cls._base_options = {
            "context_limit": 256,
            "expert_mode": "cpu",
        }

    @classmethod
    def tearDownClass(cls):
        cls._model.close()

    def _prompt_pair(self) -> tuple[list[int], list[int]]:
        return tuple(_prompts(self._spec.vocabulary, (40, 33)))

    def _run_pair(self, kw_a: dict, kw_b: dict) -> tuple[list[int], list[int]]:
        prompt_a, prompt_b = self._prompt_pair()
        runtime = self._runtime(parallel_sequences=2)
        task_a = runtime.task_submit(prompt_a, self.TOKENS, **kw_a)
        task_b = runtime.task_submit(prompt_b, self.TOKENS, **kw_b)
        collected: dict[int, list[int]] = {task_a: [], task_b: []}
        finished: set[int] = set()
        for _ in range(64 + 8 * self.TOKENS):
            for event_task, token, kind in runtime.engine_step():
                if kind == 0:
                    collected[event_task].append(token)
                elif kind == 1:
                    finished.add(event_task)
                elif kind == 2:
                    raise AssertionError("engine task failed")
            if finished == {task_a, task_b}:
                break
        self.assertEqual(finished, {task_a, task_b}, "tasks did not finish")
        self.assertGreater(
            runtime.info["multi_decode_batches"], 0,
            "the batched decode driver did not engage",
        )
        return collected[task_a], collected[task_b]

    def _solo(self, prompt: list[int], **kw) -> list[int]:
        return _engine_run(self._runtime(), prompt, self.TOKENS, **kw)

    def test_batched_greedy_tasks_match_solo_runs(self):
        prompt_a, prompt_b = self._prompt_pair()
        solo_a, solo_b = self._solo(prompt_a), self._solo(prompt_b)
        got_a, got_b = self._run_pair({}, {})
        self._assert_same("batched greedy A", solo_a, got_a)
        self._assert_same("batched greedy B", solo_b, got_b)

    def test_batched_sampled_tasks_match_solo_runs(self):
        # Fixed seeds: each task owns its RNG, so the batch must reproduce
        # the exact solo draw. This is the capability the batch gate used to
        # exclude -- sampled tasks decoded serially, one at a time.
        prompt_a, prompt_b = self._prompt_pair()
        solo_a = self._solo(prompt_a, seed=41, **self.SAMPLING)
        solo_b = self._solo(prompt_b, seed=42, **self.SAMPLING)
        got_a, got_b = self._run_pair(
            dict(seed=41, **self.SAMPLING), dict(seed=42, **self.SAMPLING)
        )
        self._assert_same("batched sampled A", solo_a, got_a)
        self._assert_same("batched sampled B", solo_b, got_b)

    def test_batched_mixed_tasks_match_solo_runs(self):
        prompt_a, prompt_b = self._prompt_pair()
        solo_a = self._solo(prompt_a)
        solo_b = self._solo(prompt_b, seed=42, **self.SAMPLING)
        got_a, got_b = self._run_pair({}, dict(seed=42, **self.SAMPLING))
        self._assert_same("mixed greedy A", solo_a, got_a)
        self._assert_same("mixed sampled B", solo_b, got_b)


class MoePathParityTests(_ParityCase):
    """Laguna fixture: routed experts on the CPU path, sliding windows."""

    LENGTHS = (1, 3, 9, 40)
    TOKENS = 6

    @classmethod
    def setUpClass(cls):
        path = _workspace("flyweight-parity-laguna-") / "laguna.gguf"
        cls._spec = build_laguna_gguf(path)
        cls._model = V2Model(path)
        cls._base_options = {"context_limit": 64, "expert_mode": "cpu"}

    @classmethod
    def tearDownClass(cls):
        cls._model.close()

    def test_blocking_engine_and_chunk_paths_agree(self):
        for prompt in _prompts(self._spec.vocabulary, self.LENGTHS):
            with self.subTest(prompt_tokens=len(prompt)):
                blocking = _blocking_run(self._runtime(), prompt, self.TOKENS)
                engine = _engine_run(self._runtime(), prompt, self.TOKENS)
                self._assert_same(f"len={len(prompt)} engine", blocking, engine)
                os.environ["FLYWEIGHT_PREFILL_ROWS"] = "0"
                try:
                    unchunked = _engine_run(self._runtime(), prompt, self.TOKENS)
                finally:
                    del os.environ["FLYWEIGHT_PREFILL_ROWS"]
                self._assert_same(f"len={len(prompt)} unchunked", blocking, unchunked)

    def test_layer_split_prefill_matches_cpu(self):
        # --n-gpu-layers pins the last MoE layers whole on the GPU, so a split
        # prefill runs every route of those layers there and skips their CPU
        # sweep. The combine still adds the CPU output buffer, which must then
        # be zero rather than the previous layer's routed sum.
        if V2Model.select_backend("auto") != "cuda":
            raise unittest.SkipTest("the CPU backend runs every expert on the CPU")
        for prompt in _prompts(self._spec.vocabulary, self.LENGTHS):
            with self.subTest(prompt_tokens=len(prompt)):
                expected = _blocking_run(self._runtime(), prompt, self.TOKENS)
                split = self._runtime(expert_mode="hybrid", gpu_layers=2)
                self._assert_same(
                    f"len={len(prompt)} layer split", expected,
                    _blocking_run(split, prompt, self.TOKENS))
                self.assertGreater(split.info["expert_cache_hits"], 0,
                                   "no expert ran on the GPU")


class PrefillExpertStreamParityTests(_ParityCase):
    """Qwen3.5 MoE fixture: streamed prefill experts vs the CPU's.

    Prefill expert streaming stages routed experts into a scratch arena and
    runs them on the GPU. The reference is the same prompt with every expert
    on the CPU, compared by the K/V each layer wrote: a layer's K/V carries
    what the experts of the layers before it added, where a few greedy tokens
    of a random-weight model say only that something differed.

    The GPU has two families of kernels for this. The float ones differ from
    the CPU only in the order they add, a few parts in 10,000. The 8-bit
    ones, which real checkpoints run, round the experts' input and can only
    be held to the size of that rounding, about 1%. A staging, routing or
    combine bug is far larger than either. The engagement counter guards
    against passing vacuously with the streaming path never taken.
    """

    TOKENS = 6
    PROMPT_TOKENS = 100

    @classmethod
    def setUpClass(cls):
        # The CPU backend forces every expert mode to `cpu`, so the streamed
        # side does not exist there -- and the streaming gate itself requires
        # the registered-mmap DMA path.
        if V2Model.select_backend("auto") != "cuda":
            raise unittest.SkipTest("prefill expert streaming needs real CUDA")
        path = _workspace("flyweight-parity-stream-") / "moe.gguf"
        # Q8_0: the grouped GPU expert kernels have no f32 entry, and f32
        # experts would silently fall both sides back to the CPU MoE.
        cls._spec = build_dense_qwen35_gguf(
            path, DenseQwenSpec(experts=8, experts_used=2), quantize="q8_0"
        )
        cls._model = V2Model(path)
        cls._base_options = {
            "context_limit": 256,
            "gpu_cache_bytes": 512 * 1024 * 1024,
            "prefill_cache_seed": 8,
            "expert_residency": "immutable",
        }

    @classmethod
    def tearDownClass(cls):
        cls._model.close()

    def _generate(self, **options):
        tokens, info = self._generate_info(**options)
        return tokens, int(info["prefill_streamed_bytes"])

    def _generate_info(self, **options):
        prompt = _prompts(self._spec.vocabulary, (40,))[0]
        # Closed before the next runtime opens, not deferred to test teardown:
        # mmap registration is exclusive, so a still-open runtime would leave
        # its successors on staged copies and gate streaming off.
        runtime = self._model.native_runtime(
            mtp_drafts=0, **self._options(options))
        try:
            runtime.prepare()
            tokens = _blocking_run(runtime, prompt, self.TOKENS)
            return tokens, runtime.info
        finally:
            runtime.close()

    def test_seed_places_experts(self):
        # The token comparisons below need decode placement to be the same on
        # both sides, but a seed that places nothing still passes them (both
        # sides then page on demand).
        _, info = self._generate_info(
            expert_mode="legacy-hybrid", hybrid_prefill="split")
        self.assertGreater(int(info["prefill_cache_seeded_experts"]), 0,
                           "the prefill cache seed placed no expert")

    def test_streaming_repeats_itself(self):
        streamed_a, streamed_bytes_a = self._generate(
            expert_mode="auto", prefill_expert_stream_mib=64)
        streamed_b, streamed_bytes_b = self._generate(
            expert_mode="auto", prefill_expert_stream_mib=64)
        self.assertGreater(streamed_bytes_a, 0,
                           "the streaming path did not engage")
        self.assertEqual(streamed_bytes_a, streamed_bytes_b,
                         "a fixed budget must stage the same bytes")
        self._assert_same("stream determinism", streamed_a, streamed_b)

    def _attention_model(self, width: int) -> tuple[V2Model, DenseQwenSpec]:
        """A Q8_0 MoE whose every layer is attention, so every layer has K/V,
        with `width` for both the hidden size and the experts' inner size."""
        path = _workspace("flyweight-parity-stream-kv-") / f"moe-{width}.gguf"
        spec = build_dense_qwen35_gguf(
            path,
            DenseQwenSpec(hidden=width, expert_intermediate=width, layers=4,
                          attention_every=1, experts=8, experts_used=2),
            quantize="q8_0")
        model = V2Model(path)
        self.addCleanup(model.close)
        return model, spec

    def _prompt_kv(self, model: V2Model, spec: DenseQwenSpec,
                   **options) -> tuple[list[np.ndarray], int]:
        """Each layer's K/V after a prompt, and the bytes streamed for it."""
        prompt = _prompts(spec.vocabulary, (self.PROMPT_TOKENS,))[0]
        dump = _workspace("flyweight-parity-kv-") / "kv.bin"
        runtime = model.native_runtime(
            mtp_drafts=0, **self._options(options))
        try:
            runtime.prepare()
            _blocking_run(runtime, prompt, 1)
            layers = []
            for layer in range(spec.layers):
                runtime.dump_kv(layer, str(dump))
                raw = dump.read_bytes()
                rows, width = np.frombuffer(raw, "<i4", 2)
                kv = np.frombuffer(raw, "<f4", offset=8).reshape(
                    2, spec.kv_heads, rows // spec.kv_heads, width)
                # The last prompt token goes through decode, not the prefill.
                layers.append(kv[:, :, :self.PROMPT_TOKENS - 1])
            return layers, int(runtime.info["prefill_streamed_bytes"])
        finally:
            runtime.close()

    def _worst_row(self, expected: np.ndarray, actual: np.ndarray) -> tuple[float, int]:
        """The largest relative gap of any K or V row, and its prompt token."""
        gap = (np.linalg.norm(expected - actual, axis=3)
               / np.linalg.norm(expected, axis=3))
        return float(gap.max()), int(gap.max(axis=(0, 1)).argmax())

    def test_streamed_float_kernels_match_the_cpu(self):
        # 128 is no multiple of the 8-bit kernels' 256-wide block, and
        # routed_moe=False keeps out the routed kernel that takes 128 anyway.
        model, spec = self._attention_model(128)
        expected, _ = self._prompt_kv(model, spec, expert_mode="cpu")
        streamed, streamed_bytes = self._prompt_kv(
            model, spec, expert_mode="auto", prefill_expert_stream_mib=64,
            routed_moe=False)
        self.assertGreater(streamed_bytes, 0,
                           "the streaming path did not engage")
        for layer in range(spec.layers):
            gap, token = self._worst_row(expected[layer], streamed[layer])
            # Measured: 0.0004 at the last layer. The 8-bit kernels give 0.02.
            self.assertLess(
                gap, 0.002,
                f"layer {layer}: prompt token {token} differs from the CPU's")

    def test_streamed_8_bit_kernels_stay_within_rounding(self):
        # Layer 1 is the first whose K/V has seen an expert. Later layers
        # amplify the rounding, so they say less about a bug.
        model, spec = self._attention_model(256)
        expected, _ = self._prompt_kv(model, spec, expert_mode="cpu")
        for routed in (None, False):
            with self.subTest(routed_moe=routed):
                streamed, streamed_bytes = self._prompt_kv(
                    model, spec, expert_mode="auto",
                    prefill_expert_stream_mib=64, routed_moe=routed)
                self.assertGreater(streamed_bytes, 0,
                                   "the streaming path did not engage")
                gap, token = self._worst_row(expected[1], streamed[1])
                # Measured: 0.021.
                self.assertLess(
                    gap, 0.05,
                    f"prompt token {token} is further from the CPU's than "
                    "8-bit rounding explains")

    def test_default_streams_and_zero_disables(self):
        # Streaming is on by default (auto budget); an explicit zero -- via
        # the option or the env override -- restores the CPU-only prefill.
        _, default_streamed = self._generate(expert_mode="auto")
        self.assertGreater(default_streamed, 0,
                           "the auto default did not engage")
        off_tokens, off_streamed = self._generate(
            expert_mode="auto", prefill_expert_stream_mib=0)
        self.assertEqual(off_streamed, 0, "an explicit zero must not stream")
        os.environ["FLYWEIGHT_PREFILL_EXPERT_STREAM_MIB"] = "0"
        try:
            env_tokens, env_streamed = self._generate(expert_mode="auto")
        finally:
            del os.environ["FLYWEIGHT_PREFILL_EXPERT_STREAM_MIB"]
        self.assertEqual(env_streamed, 0, "the env override must win")
        self._assert_same("option zero vs env zero", off_tokens, env_tokens)

    def test_option_and_env_budgets_agree(self):
        by_option, option_streamed = self._generate(
            expert_mode="auto", prefill_expert_stream_mib=64)
        os.environ["FLYWEIGHT_PREFILL_EXPERT_STREAM_MIB"] = "64"
        try:
            by_env, env_streamed = self._generate(expert_mode="auto")
        finally:
            del os.environ["FLYWEIGHT_PREFILL_EXPERT_STREAM_MIB"]
        self.assertEqual(option_streamed, env_streamed)
        self._assert_same("option vs env budget", by_option, by_env)


if __name__ == "__main__":
    unittest.main()
