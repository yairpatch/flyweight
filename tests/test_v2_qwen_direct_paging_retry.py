"""Direct expert paging survives a prepare retry.

When the expert cache cannot lend the prefill workspace, or 4096-row prompt
chunks leave too little VRAM for it, prepare tears the first attempt down
and runs again. The teardown cancels the background registration of the
expert tensors through a flag that nothing reset, so the retried runtime's
own registration stopped before its first range: every expert layer stayed
on staged copies with --expert-paging direct requested, and the runtime
still reported direct_paging=1.

The fixture here takes that retry at a 45 MiB budget (the stderr check pins
it), and paging_registered_layers reports what actually landed. Its IQ4_NL
experts reach the GPU cache, and so the paging path, only behind a seed.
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

from tests.qwen4exp_gguf_fixture import GGML_IQ4_NL, Qwen4ExpSpec, build_qwen4exp_gguf

SPEC = dict(hidden=256, expert_intermediate=64, ple_head_dim=64, experts=16)
PROMPT = [(t * 37 + 11) % 96 for t in range(48)]

_CHILD = r"""
import json, sys, time
from flyweight.v2 import V2Model
V2Model.select_backend("auto")
with V2Model(sys.argv[1]) as model:
    with model.native_qwen_runtime(context_limit=256, expert_mode="hybrid",
                                   gpu_cache_bytes=45 << 20,
                                   prefill_cache_seed=4,
                                   expert_paging="direct") as runtime:
        runtime.prepare()
        # Registration runs in the background and is taken up at a decode
        # token's start; this fixture's few MiB register in milliseconds.
        time.sleep(1.0)
        runtime.generate(json.loads(sys.argv[2]), 4, lambda token: True)
        info = runtime.info
print(json.dumps({"requested": info["direct_paging"],
                  "registered": info["paging_registered_layers"]}))
"""


def _gpu_present() -> bool:
    try:
        return bool(V2Model.gpu_info()["available"])
    except Exception:
        return False


@unittest.skipUnless(_gpu_present(), "needs a GPU")
class DirectPagingRetryTest(unittest.TestCase):
    def test_registration_lands_after_a_prepare_retry(self) -> None:
        with tempfile.TemporaryDirectory(prefix="flyweight-paging-") as directory:
            path = Path(directory) / "model.gguf"
            quantize = {name: GGML_IQ4_NL for name in (
                "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")}
            build_qwen4exp_gguf(path, Qwen4ExpSpec(**SPEC), quantize=quantize)
            env = dict(os.environ, FLYWEIGHT_PREFILL_EXPERT_STREAM_MIB="0")
            done = subprocess.run(
                [sys.executable, "-c", _CHILD, str(path), json.dumps(PROMPT)],
                env=env, capture_output=True, text=True, timeout=600)
        self.assertEqual(done.returncode, 0, done.stderr[-4000:])
        retried = ("too small to lend" in done.stderr
                   or "using 1024-row chunks" in done.stderr)
        self.assertTrue(retried, "the fixture no longer takes a prepare retry:\n"
                        + done.stderr[-4000:])
        info = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual(info["requested"], 1)
        self.assertEqual(info["registered"], SPEC_LAYERS, done.stderr[-4000:])


SPEC_LAYERS = Qwen4ExpSpec(**SPEC).layers


if __name__ == "__main__":
    unittest.main()
