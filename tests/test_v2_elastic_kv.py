"""Conversation memory that grows out of the expert cache (v2_elastic_kv.inc).

The slot arena is backed only as far as the conversation reaches; the pages of
the rest hold extra expert slots and change hands as conversations grow, end
and come back from the host prompt cache. What must hold:

* The conversation is the one a fixed arena would have. With every expert on
  the CPU, where placement cannot change a bit, the tokens are the same.
* Experts survive being moved: FLYWEIGHT_ELASTIC_KV_CHECK compares each
  resident one with the checkpoint after every move.
* A run repeats exactly, since residency follows the token history alone.

The switches are read once per process, so each run is a subprocess.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from flyweight.v2 import V2Model

from tests.qwen4exp_gguf_fixture import GGML_NVFP4, Qwen4ExpSpec, build_qwen4exp_gguf

# Qwen4-35B-A3B's cache rows, and experts large enough that a page of the
# arena is worth several slots.
SPEC = dict(hidden=256, expert_intermediate=512, ple_head_dim=64, experts=32,
            heads=16, kv_heads=2, head_dim=256)

_CHILD = r"""
import json, sys
from flyweight.v2 import V2Model
path, options, generate = sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3])
words = lambda n, seed: [(t * 37 + seed * t // 7 + seed) % 96 for t in range(n)]
V2Model.select_backend("auto")
out = []
with V2Model(path) as model:
    with model.native_qwen_runtime(expert_mode="hybrid", **options) as runtime:
        runtime.prepare()
        def turn(history):
            reply = []
            runtime.generate(history, generate, lambda t: (reply.append(t) or len(reply) < generate))
            out.append(reply)
            return history + reply
        history = turn(words(1500, 11))
        history = turn(history + words(5000, 5))   # grows
        turn(words(300, 3))                        # another conversation: shrinks
        history = turn(history + words(400, 9))    # comes back from host RAM
        turn(history + words(3000, 2))             # grows further
        info = runtime.info
print(json.dumps({key: int(info[key]) for key in ("expert_cache_hits", "expert_cache_slots")}))
print(json.dumps(out))
"""


# Room for a hundred-odd of the 256 experts beside a full context, without and
# with the draft block, and for about 190 and 230 beside an empty one.
BUDGET_MIB, DRAFT_BUDGET_MIB = 180, 220


def _gpu_present() -> bool:
    try:
        return bool(V2Model.gpu_info()["available"])
    except Exception:
        return False


@unittest.skipUnless(_gpu_present(), "needs a GPU")
class ElasticKvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._dir = tempfile.TemporaryDirectory(prefix="flyweight-elastic-")
        cls.path = Path(cls._dir.name) / "model-mtp.gguf"
        build_qwen4exp_gguf(cls.path, Qwen4ExpSpec(**SPEC), mtp=True, quantize={
            name: GGML_NVFP4 for name in (
                "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")})

    @classmethod
    def tearDownClass(cls) -> None:
        cls._dir.cleanup()

    def _run(self, elastic: bool, *, generate: int = 48, environment: dict | None = None,
             **options) -> list[list[int]]:
        options = {"context_limit": 16384, "cache_type_k": "q8_0", "cache_type_v": "q8_0",
                   "prompt_cache_mib": 256, "prefill_cache_seed": 16, **options}
        budget = DRAFT_BUDGET_MIB if options.get("mtp_drafts") else BUDGET_MIB
        options.setdefault("gpu_cache_bytes", budget << 20)
        env = dict(os.environ, FLYWEIGHT_PREFILL_EXPERT_STREAM_MIB="0", FLYWEIGHT_PREFILL_ROWS="256",
                   FLYWEIGHT_MTP_ADAPTIVE="0", FLYWEIGHT_MTP_MIN_P="0",
                   FLYWEIGHT_ELASTIC_KV="1" if elastic else "0",
                   FLYWEIGHT_ELASTIC_KV_STEP="128", FLYWEIGHT_ELASTIC_KV_TRACE="1",
                   FLYWEIGHT_ELASTIC_KV_CHECK="1", **(environment or {}))
        done = subprocess.run(
            [sys.executable, "-c", _CHILD, str(self.path), json.dumps(options), str(generate)],
            env=env, capture_output=True, text=True, timeout=600)
        self.assertEqual(done.returncode, 0, done.stderr[-4000:])
        self.trace = done.stderr
        counts, tokens = done.stdout.strip().splitlines()[-2:]
        self.counts = json.loads(counts)
        return json.loads(tokens)

    def _moves(self) -> tuple[list[int], int]:
        """Slots after each move, and how many experts moved in all."""
        found = re.findall(r"\[elastic\] \d+ tokens backed, (\d+) expert slots, (\d+) moved",
                           self.trace)
        return [int(slots) for slots, _ in found], int(found[-1][1]) if found else 0

    def test_the_conversation_matches_a_fixed_arena(self) -> None:
        # No seed and no admissions: every expert runs on the CPU.
        on_cpu = dict(prefill_cache_seed=0, expert_residency="immutable")
        for drafts in (0, 3):
            with self.subTest(drafts=drafts):
                grown = self._run(True, mtp_drafts=drafts, **on_cpu)
                slots, _ = self._moves()
                self.assertLess(min(slots), slots[0], "never grew:\n" + self.trace[-2000:])
                self.assertTrue(any(b > a for a, b in zip(slots, slots[1:])), "never shrank")
                self.assertEqual(self.counts["expert_cache_hits"], 0)
                fixed = self._run(False, mtp_drafts=drafts, **on_cpu)
                self.assertNotIn("conversation memory grows", self.trace)
                self.assertEqual(grown, fixed)

    def test_moved_experts_stay_intact_and_runs_repeat(self) -> None:
        for drafts in (0, 3):
            with self.subTest(drafts=drafts):
                first = self._run(True, mtp_drafts=drafts)
                self.assertGreater(self._moves()[1], 0, "no expert moved")
                self.assertGreater(self.counts["expert_cache_hits"], 0)
                self.assertEqual(self._run(True, mtp_drafts=drafts), first)

    def test_it_grows_while_writing(self) -> None:
        self._run(True, generate=700, mtp_drafts=3)
        backed = [int(t) for t in re.findall(r"\[elastic\] (\d+) tokens backed", self.trace)]
        # A reply longer than the step cannot be backed by the prompt alone.
        self.assertTrue(any(0 < b - a <= 256 for a, b in zip(backed, backed[1:])),
                        self.trace[-2000:])

    def test_several_slots_keep_the_fixed_arena(self) -> None:
        self._run(True, parallel_sequences=2, gpu_cache_bytes=2 * BUDGET_MIB << 20)
        self.assertNotIn("conversation memory grows", self.trace)


if __name__ == "__main__":
    unittest.main()
