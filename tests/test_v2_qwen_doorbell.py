"""The decode doorbell (on by default; FLYWEIGHT_DOORBELL=0 turns it off).

The doorbell moves the hybrid hit/miss split onto the GPU and hands misses to
the CPU worker through mapped memory. Two properties are exact:

* With every expert resident there are no misses, and the GPU path is the
  host split's Q8 grouped kernels in the same rank order: the same tokens.
  (Those runs warm up first: the doorbell sees the prompt's seeded experts
  one step late, so its very first step has misses the host split has not.)
* With a small cache, misses, admissions and evictions run every token.
  Admissions publish on a fixed lag, not when their copies happen to land,
  so residency follows the token history alone and a greedy run repeats
  exactly. (It need not match the host split here: that admits on its own
  schedule, and a GPU hit and a CPU miss of one expert differ in the last
  bits, enough to flip the near-ties of a random-weight fixture.)

Both hold for IQ4_NL experts and for NVFP4 ones whose per-expert
weight_scale_2 sits out of line, where the GPU's hit tables carry each hit's
role scales and the CPU folds the down scale into the miss's weight.

A speculative verify pass runs on the doorbell too, its rows sharing one
ring, and must give the tokens of the host-split verify pass. (Not those of
plain decode: the row kernels round differently from the one-row ones, by
some 1e-6, and that too flips a near-tie here. The CPU backend, where both
round alike, pins drafting against plain decode; see
test_v2_qwen4exp_mtp_plan.) The draft block is random, so most rounds reject
and roll back.

The switch is read once per process, so each run is a subprocess. Doorbell runs
leave it unset, so they also check that the default is on.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from flyweight.v2 import V2Model

from tests.qwen4exp_gguf_fixture import (
    GGML_IQ4_NL,
    GGML_NVFP4,
    GGML_Q8_0,
    Qwen4ExpSpec,
    build_qwen4exp_gguf,
)

# 16 experts on 8 layers: 128 expert slots fit the whole model.
SPEC = dict(hidden=256, expert_intermediate=64, ple_head_dim=64, experts=16)
PROMPT = [(t * 37 + 11) % 96 for t in range(48)]
CONTINUATION = 96

_CHILD = r"""
import json, sys
from flyweight.v2 import V2Model
path, prompt, n = sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3])
budget_mib, seed, drafts = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
options = {"context_limit": 256, **json.loads(sys.argv[7])}
warm = int(sys.argv[8])
V2Model.select_backend("auto")
out = []
with V2Model(path) as model:
    with model.native_qwen_runtime(expert_mode="hybrid",
                                   gpu_cache_bytes=budget_mib << 20,
                                   prefill_cache_seed=seed,
                                   mtp_drafts=drafts, **options) as runtime:
        runtime.prepare()
        if warm:
            runtime.generate(prompt[::-1], warm, lambda t: True)
            runtime.reset()
        runtime.generate(prompt, n, lambda t: (out.append(t) or len(out) < n))
        info = runtime.info
print(json.dumps({key: int(info[key]) for key in (
    "mtp_draft_tokens", "mtp_accepted_tokens", "mtp_rejected_tokens")}))
print(json.dumps(out))
"""


def _gpu_present() -> bool:
    try:
        return bool(V2Model.gpu_info()["available"])
    except Exception:
        return False


class _DoorbellCases:
    # Both types pack 0.5625 bytes per weight, so the budgets below fit the
    # same slot counts.
    expert_type: int
    expert_scales = False
    spec: dict = SPEC
    mixers: dict = {}
    options: dict = {}
    # What the base allocations take over the small shape's 40 MiB.
    extra_mib = 0

    @classmethod
    def setUpClass(cls) -> None:
        cls._dir = tempfile.TemporaryDirectory(prefix="flyweight-doorbell-")
        cls.path = Path(cls._dir.name) / "model.gguf"
        quantize = {name: cls.expert_type for name in (
            "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")}
        quantize.update(cls.mixers)
        extra = {"nvfp4_expert_scales": True} if cls.expert_scales else {}
        build_qwen4exp_gguf(cls.path, Qwen4ExpSpec(**cls.spec), quantize=quantize, **extra)
        cls.draft_path = Path(cls._dir.name) / "model-mtp.gguf"
        build_qwen4exp_gguf(cls.draft_path, Qwen4ExpSpec(**cls.spec), quantize=quantize,
                            mtp=True, **extra)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._dir.cleanup()

    def _run(self, doorbell: bool, budget_mib: int, seed: int,
             path: Path | None = None, graphs: bool = True, drafts: int = 0, warm: int = 0,
             timeout: float = 600, **environment: str) -> list[int]:
        # The budget covers the runtime's base allocations (some 40 MiB here,
        # with the prefill expert stream off) before any expert slot. IQ
        # experts reach the GPU cache only behind a seed.
        env = dict(os.environ, FLYWEIGHT_DOORBELL_TRACE="1",
                   FLYWEIGHT_PREFILL_EXPERT_STREAM_MIB="0",
                   FLYWEIGHT_DOORBELL_GRAPH="1" if graphs else "0",
                   FLYWEIGHT_MTP_ADAPTIVE="0", FLYWEIGHT_MTP_MIN_P="0")
        env.pop("FLYWEIGHT_DOORBELL", None)
        if not doorbell:
            env["FLYWEIGHT_DOORBELL"] = "0"
        env.update(environment)
        done = subprocess.run(
            [sys.executable, "-c", _CHILD, str(path or self.path), json.dumps(PROMPT),
             str(CONTINUATION), str(budget_mib + self.extra_mib), str(seed), str(drafts),
             json.dumps(self.options), str(warm)],
            env=env, capture_output=True, text=True, timeout=timeout)
        self.assertEqual(done.returncode, 0, done.stderr[-4000:])
        if doorbell:
            self.assertIn("doorbell decode", done.stderr,
                          "the doorbell did not engage:\n" + done.stderr[-4000:])
        counts, tokens = done.stdout.strip().splitlines()[-2:]
        self.draft_counts = json.loads(counts)
        self.trace = done.stderr
        return json.loads(tokens)

    def test_all_resident_matches_the_host_split(self) -> None:
        self.assertEqual(self._run(True, 80, 16, warm=8), self._run(False, 80, 16, warm=8))

    def test_a_churning_cache_repeats_exactly(self) -> None:
        # Some 80 of 128 slots: a third of the routes miss and admit.
        first = self._run(True, 45, 4)
        for _ in range(3):
            self.assertEqual(self._run(True, 45, 4), first)

    def test_layer_graphs_match_separate_launches(self) -> None:
        # The same kernels in the same order, replayed as one graph a layer.
        for budget_mib, seed in ((80, 16), (45, 4)):
            with self.subTest(budget_mib=budget_mib):
                self.assertEqual(self._run(True, budget_mib, seed),
                                 self._run(True, budget_mib, seed, graphs=False))

    def test_a_blocked_launch_does_not_stop_a_reply(self) -> None:
        # Windows can hold a launch back until the GPU is idle, which it never
        # is while it waits for the worker. The setting blocks the launching
        # thread in just that way behind every layer: a job handed over only
        # then would never be computed, and the run would not end.
        for path, budget_mib, drafts in ((None, 45, 0), (self.draft_path, 55, 3)):
            for graphs in (True, False):
                with self.subTest(drafts=drafts, graphs=graphs):
                    free = self._run(True, budget_mib, 4, path, graphs=graphs, drafts=drafts)
                    self.assertEqual(free, self._run(
                        True, budget_mib, 4, path, graphs=graphs, drafts=drafts,
                        timeout=60, FLYWEIGHT_DOORBELL_BLOCK="1"))

    def test_drafting_matches_the_host_split_verify(self) -> None:
        # All resident, so both run every expert on the GPU.
        for drafts in (1, 3):
            with self.subTest(drafts=drafts):
                bell = self._run(True, 90, 16, self.draft_path, drafts=drafts, warm=8)
                self.assertGreater(self.draft_counts["mtp_rejected_tokens"], 0)
                self.assertIn("64 tokens: hit", self.trace,
                              "the verify passes did not take the doorbell")
                self.assertEqual(bell, self._run(
                    True, 90, 16, self.draft_path, drafts=drafts, warm=8,
                    FLYWEIGHT_DOORBELL_VERIFY="0"))
                self.assertNotIn("64 tokens: hit", self.trace)

    def test_drafting_graphs_match_separate_launches(self) -> None:
        for budget_mib, seed in ((90, 16), (50, 4)):
            with self.subTest(budget_mib=budget_mib):
                self.assertEqual(
                    self._run(True, budget_mib, seed, self.draft_path, drafts=3),
                    self._run(True, budget_mib, seed, self.draft_path, graphs=False,
                              drafts=3, FLYWEIGHT_MTP_GRAPHS="0"))

    def test_drafting_with_a_churning_cache_repeats_exactly(self) -> None:
        first = self._run(True, 50, 4, self.draft_path, drafts=3)
        for _ in range(2):
            self.assertEqual(self._run(True, 50, 4, self.draft_path, drafts=3), first)

    def test_reading_each_expert_once_keeps_the_tokens(self) -> None:
        # A verify pass reads a cached expert once for all its words on the
        # GPU (NVFP4) and a missing one once on the CPU. Both give the bits of
        # an expert read again for every word, so turning them off changes
        # nothing, with every expert cached or a third of them missing. Seven
        # drafts put an expert in up to eight words.
        for drafts in (1, 3, 7):
            for budget_mib, seed in ((90, 16), (50, 4)):
                with self.subTest(drafts=drafts, budget_mib=budget_mib):
                    once = self._run(True, budget_mib, seed, self.draft_path, drafts=drafts)
                    self.assertGreater(self.draft_counts["mtp_draft_tokens"], 0)
                    self.assertEqual(once, self._run(
                        True, budget_mib, seed, self.draft_path, drafts=drafts,
                        FLYWEIGHT_SHARED_EXPERTS="0"))


@unittest.skipUnless(_gpu_present(), "needs a GPU")
class DoorbellIq4NlTests(_DoorbellCases, unittest.TestCase):
    # A type with the counted Q8 grouped kernels the doorbell launches (the
    # same macro as the K-quants) and no role scales.
    expert_type = GGML_IQ4_NL


@unittest.skipUnless(_gpu_present(), "needs a GPU")
class DoorbellNvfp4ScaledTests(_DoorbellCases, unittest.TestCase):
    # NVFP4 with weight_scale_2 out of line: a wrong or missing scale on
    # either side changes tokens (see test_v2_qwen4exp_nvfp4_expert_scales).
    expert_type = GGML_NVFP4
    expert_scales = True

    def test_a_churning_cache_matches_the_folded_file(self) -> None:
        # The same weights with each expert's power-of-two scale folded into
        # its block scales: exact on both sides, so the tokens agree. Pins
        # the CPU misses' down scale, which the all-resident test never
        # reaches and the repeat test cannot see.
        folded = Path(self._dir.name) / "folded.gguf"
        quantize = {name: GGML_NVFP4 for name in (
            "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")}
        build_qwen4exp_gguf(folded, Qwen4ExpSpec(**SPEC), quantize=quantize)
        self.assertEqual(self._run(True, 45, 4), self._run(True, 45, 4, folded))

    def test_a_batch_of_copies_may_outgrow_the_last(self) -> None:
        # The copies a pass may start follow the words it checked: behind a
        # plain step's sixteen can come sixty-four. Where the file is not
        # pinned they go through a staging buffer, which has to grow with
        # them. How an expert travels changes no token.
        wide = Path(self._dir.name) / "wide-mtp.gguf"
        quantize = {name: GGML_NVFP4 for name in (
            "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")}
        build_qwen4exp_gguf(wide, Qwen4ExpSpec(**dict(SPEC, experts=48)), quantize=quantize,
                            mtp=True, nvfp4_expert_scales=True)
        runs = []
        for paging in ("staged", "auto"):
            self.options = dict(expert_paging=paging)
            runs.append(self._run(True, 50, 4, wide, drafts=7, FLYWEIGHT_MTP_MIN_P="0.1"))
        self.assertEqual(*runs)

    def test_drafts_apply_the_expert_scales(self) -> None:
        # Drafts are verified, so a drafter that skips its experts' scales
        # still gives the right tokens, only fewer per round. The confidence
        # gate shows it: the two files must draft the same number.
        folded = Path(self._dir.name) / "folded-mtp.gguf"
        quantize = {name: GGML_NVFP4 for name in (
            "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")}
        build_qwen4exp_gguf(folded, Qwen4ExpSpec(**SPEC), quantize=quantize, mtp=True)
        for min_p in ("0.03", "0.05"):
            with self.subTest(min_p=min_p):
                scaled_tokens = self._run(True, 50, 4, self.draft_path, drafts=3,
                                          FLYWEIGHT_MTP_MIN_P=min_p)
                scaled_counts = self.draft_counts
                folded_tokens = self._run(True, 50, 4, folded, drafts=3,
                                          FLYWEIGHT_MTP_MIN_P=min_p)
                self.assertEqual(scaled_counts, self.draft_counts)
                self.assertEqual(scaled_tokens, folded_tokens)
                self.assertGreater(scaled_counts["mtp_draft_tokens"], 0)


@unittest.skipUnless(_gpu_present(), "needs a GPU")
class DoorbellReleaseShapeTests(_DoorbellCases, unittest.TestCase):
    # Qwen4-35B-A3B's attention (256-dim heads, eight to a KV head, over a
    # q8_0 cache) and its Q8_0 mixers and projections: the shapes the verify
    # pass has its own rows kernels for, and the draft block its fused steps. The run crosses two 64-token tiles, so some passes
    # have a row whose last tile is empty.
    expert_type = GGML_NVFP4
    spec = dict(SPEC, heads=16, kv_heads=2, head_dim=256, hc_low_rank=256)
    mixers = {f"hc_{kind}_{role}.weight": GGML_Q8_0
              for kind in ("attn", "ffn") for role in ("down", "up", "inject")}
    mixers.update({name: GGML_Q8_0 for name in (
        "nextn.eh_proj.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
        "attn_output.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight")})
    options = dict(context_limit=4096, cache_type_k="q8_0", cache_type_v="q8_0")
    extra_mib = 194

    def test_rows_attention_matches_row_by_row(self) -> None:
        for drafts in (1, 3):
            with self.subTest(drafts=drafts):
                self.assertEqual(
                    self._run(True, 90, 16, self.draft_path, drafts=drafts),
                    self._run(True, 90, 16, self.draft_path, drafts=drafts,
                              FLYWEIGHT_VERIFY_ATTENTION_ROWS="0"))

    def test_the_batched_refresh_stores_what_single_ones_do(self) -> None:
        # The native check appends every round's tokens both ways and throws
        # where the K/V differ by more than the int8 activations can.
        self.options = dict(self.options, cache_type_k="f32", cache_type_v="f32")
        for drafts in (1, 3, 7):
            with self.subTest(drafts=drafts):
                self._run(True, 90, 16, self.draft_path, drafts=drafts,
                          FLYWEIGHT_MTP_REFRESH_CHECK="1")
                self.assertIn(f"refresh check: {drafts} tokens", self.trace)

    def test_the_fused_draft_block_guesses_like_the_float_chain(self) -> None:
        # Every expert is resident, so a guess moves no expert and the reply
        # cannot depend on it. That also hides a drafter that guesses
        # nonsense; the confidence gate shows it, through how many drafts it
        # lets pass. The int8 activations move a few across the line.
        for min_p in ("0", "0.05"):
            with self.subTest(min_p=min_p):
                fused = self._run(True, 90, 16, self.draft_path, drafts=3, warm=8,
                                  FLYWEIGHT_MTP_MIN_P=min_p)
                counts = self.draft_counts
                chain = self._run(True, 90, 16, self.draft_path, drafts=3, warm=8,
                                  FLYWEIGHT_MTP_MIN_P=min_p, FLYWEIGHT_MTP_FUSED="0")
                self.assertGreater(counts["mtp_draft_tokens"], 0)
                if min_p == "0":
                    self.assertEqual(fused, chain)
                self.assertAlmostEqual(
                    counts["mtp_draft_tokens"], self.draft_counts["mtp_draft_tokens"],
                    delta=0.15 * self.draft_counts["mtp_draft_tokens"])


@unittest.skipUnless(_gpu_present(), "needs a GPU")
class DoorbellSparseAttentionTests(_DoorbellCases, unittest.TestCase):
    # The release shapes again with the indexer budget cut to 64 tokens, so
    # sparse attention starts inside the run and its 67-token lists take two
    # tiles.
    expert_type = GGML_NVFP4
    spec = dict(SPEC, heads=16, kv_heads=2, head_dim=256, indexer_top_k=64)
    options = dict(context_limit=4096, cache_type_k="q8_0", cache_type_v="q8_0")
    extra_mib = 194

    def test_row_tiles_match_the_host_split(self) -> None:
        # The same kernels from the doorbell's replayed graphs, from separate
        # launches and from the host split. Against the other sparse attention
        # kernels only rounding differs, which this random model's near ties
        # turn into other tokens: test_v2_qsa_kernels measures those.
        for drafts in (1, 3):
            with self.subTest(drafts=drafts):
                runs = []
                for doorbell, graphs in ((True, True), (True, False), (False, True)):
                    settings = {} if graphs else {"FLYWEIGHT_MTP_GRAPHS": "0"}
                    runs.append(self._run(doorbell, 90, 16, self.draft_path, graphs=graphs,
                                          drafts=drafts, warm=8, FLYWEIGHT_QSA_TRACE="1",
                                          **settings))
                    self.assertIn("[qsa] row tiles", self.trace)
                    self.assertNotIn("tiles=1\n", self.trace)
                self.assertEqual(runs[0], runs[1])
                self.assertEqual(runs[0], runs[2])


@unittest.skipUnless(_gpu_present(), "needs a GPU")
class DoorbellWholeLayerTests(_DoorbellCases, unittest.TestCase):
    # The release's indexer too, four heads of 128: a sparse-attention layer
    # replays as one graph that reads its position on the device.
    expert_type = GGML_NVFP4
    spec = dict(SPEC, heads=16, kv_heads=2, head_dim=256, indexer_top_k=64,
                indexer_heads=4, indexer_key_dim=128)
    options = dict(context_limit=4096, cache_type_k="q8_0", cache_type_v="q8_0")
    extra_mib = 194

    def test_the_whole_layer_graph_matches_separate_launches(self) -> None:
        # Replayed at one position after another, the graph must read each
        # pass's own; launched one by one the same kernels cannot go stale.
        for drafts in (1, 3):
            with self.subTest(drafts=drafts):
                runs = []
                for graphs in (True, False):
                    settings = {} if graphs else {"FLYWEIGHT_MTP_GRAPHS": "0",
                                                  "FLYWEIGHT_DOORBELL_GRAPH": "0"}
                    runs.append(self._run(True, 90, 16, self.draft_path, graphs=graphs,
                                          drafts=drafts, warm=8, FLYWEIGHT_QSA_TRACE="1",
                                          **settings))
                    self.assertIn("[qsa] whole layer", self.trace)
                self.assertEqual(runs[0], runs[1])

    def test_the_fused_small_steps_change_nothing(self) -> None:
        # Routing with publishing, and the shared expert's gate, up and
        # product: the separate launches' arithmetic in their order.
        for drafts in (1, 3, 7):
            with self.subTest(drafts=drafts):
                self.assertEqual(
                    self._run(True, 90, 16, self.draft_path, drafts=drafts,
                              FLYWEIGHT_VERIFY_FUSED="3"),
                    self._run(True, 90, 16, self.draft_path, drafts=drafts,
                              FLYWEIGHT_VERIFY_FUSED="1"))


if __name__ == "__main__":
    unittest.main()
