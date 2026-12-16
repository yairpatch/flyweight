"""The decode doorbell (FLYWEIGHT_DOORBELL=1).

The doorbell moves the hybrid hit/miss split onto the GPU and hands misses to
the CPU worker through mapped memory. Two properties are exact:

* With every expert resident there are no misses, and the GPU path is the
  host split's Q8 grouped kernels in the same rank order: the same tokens.
* With a small cache, misses, admissions and evictions run every token.
  Admissions publish on a fixed lag, not when their copies happen to land,
  so residency follows the token history alone and a greedy run repeats
  exactly. (It need not match the host split here: that admits on its own
  schedule, and a GPU hit and a CPU miss of one expert differ in the last
  bits, enough to flip the near-ties of a random-weight fixture.)

Both hold for IQ4_NL experts and for NVFP4 ones whose per-expert
weight_scale_2 sits out of line, where the GPU's hit tables carry each hit's
role scales and the CPU folds the down scale into the miss's weight.

The switch is read once per process, so each run is a subprocess.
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
budget_mib, seed = int(sys.argv[4]), int(sys.argv[5])
V2Model.select_backend("auto")
out = []
with V2Model(path) as model:
    with model.native_qwen_runtime(context_limit=256, expert_mode="hybrid",
                                   gpu_cache_bytes=budget_mib << 20,
                                   prefill_cache_seed=seed) as runtime:
        runtime.prepare()
        runtime.generate(prompt, n, lambda t: (out.append(t) or len(out) < n))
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

    @classmethod
    def setUpClass(cls) -> None:
        cls._dir = tempfile.TemporaryDirectory(prefix="flyweight-doorbell-")
        cls.path = Path(cls._dir.name) / "model.gguf"
        quantize = {name: cls.expert_type for name in (
            "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")}
        extra = {"nvfp4_expert_scales": True} if cls.expert_scales else {}
        build_qwen4exp_gguf(cls.path, Qwen4ExpSpec(**SPEC), quantize=quantize, **extra)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._dir.cleanup()

    def _run(self, doorbell: bool, budget_mib: int, seed: int,
             path: Path | None = None, graphs: bool = True) -> list[int]:
        # The budget covers the runtime's base allocations (some 40 MiB here,
        # with the prefill expert stream off) before any expert slot. IQ
        # experts reach the GPU cache only behind a seed.
        env = dict(os.environ, FLYWEIGHT_DOORBELL="1" if doorbell else "0",
                   FLYWEIGHT_DOORBELL_TRACE="1", FLYWEIGHT_PREFILL_EXPERT_STREAM_MIB="0",
                   FLYWEIGHT_DOORBELL_GRAPH="1" if graphs else "0")
        done = subprocess.run(
            [sys.executable, "-c", _CHILD, str(path or self.path), json.dumps(PROMPT),
             str(CONTINUATION), str(budget_mib), str(seed)],
            env=env, capture_output=True, text=True, timeout=600)
        self.assertEqual(done.returncode, 0, done.stderr[-4000:])
        if doorbell:
            self.assertIn("doorbell decode", done.stderr,
                          "the doorbell did not engage:\n" + done.stderr[-4000:])
        return json.loads(done.stdout.strip().splitlines()[-1])

    def test_all_resident_matches_the_host_split(self) -> None:
        self.assertEqual(self._run(True, 80, 16), self._run(False, 80, 16))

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


if __name__ == "__main__":
    unittest.main()
