"""What a Qwen4 runtime reads from pinned host memory instead of the GPU's.

The token table, the prompt checkpoints and most of the KV staging buffer used
to take GPU memory that now holds experts, and a streamed prompt's small tables
used to be uploads that held up the experts behind them in the copy queue. None
of it may change a reply.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from flyweight.v2 import V2Model

from tests.qwen4exp_gguf_fixture import (
    GGML_NVFP4,
    GGML_Q8_0,
    Qwen4ExpSpec,
    build_qwen4exp_gguf,
)

EXPERTS = {f"ffn_{role}_exps.weight": GGML_NVFP4 for role in ("gate", "up", "down")}


def _gpu_present() -> bool:
    try:
        return bool(V2Model.gpu_info()["available"])
    except Exception:
        return False


@unittest.skipUnless(_gpu_present(), "needs a GPU")
class HostMemoryTests(unittest.TestCase):
    VOCABULARY = 12288
    ON_THE_GPU = {"FLYWEIGHT_TOKEN_TABLE_HOST": "0", "FLYWEIGHT_CHECKPOINTS_HOST": "0",
                  "FLYWEIGHT_SHORT_KV_STAGE": "0"}

    @classmethod
    def setUpClass(cls) -> None:
        cls._directory = tempfile.TemporaryDirectory(prefix="flyweight-host-memory-")
        cls.path = Path(cls._directory.name) / "model-mtp.gguf"
        build_qwen4exp_gguf(
            cls.path,
            Qwen4ExpSpec(hidden=256, expert_intermediate=64, ple_head_dim=64, experts=16,
                         vocabulary=cls.VOCABULARY, heads=16, kv_heads=2, head_dim=256),
            quantize={**EXPERTS, "output.weight": GGML_Q8_0, "token_embd.weight": GGML_Q8_0},
            mtp=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._directory.cleanup()

    def _replies(self, prompts: list[list[int]], drafts: int,
                 environment: dict[str, str]) -> tuple[list[list[int]], list[int], dict]:
        """Each prompt's reply, one after another, how much of the prompt each
        found in memory, and the runtime's numbers."""
        settings = {"FLYWEIGHT_MTP_ADAPTIVE": "0", "FLYWEIGHT_MTP_MIN_P": "0", **environment}
        replies: list[list[int]] = []
        reused: list[int] = []
        with mock.patch.dict(os.environ, settings):
            V2Model.select_backend("auto")
            with V2Model(str(self.path)) as model:
                # Room for every expert, so both runs place them alike.
                with model.native_qwen_runtime(
                        context_limit=8192, expert_mode="hybrid",
                        gpu_cache_bytes=600 << 20, prefill_expert_stream_mib=16,
                        prefill_checkpoint_interval=64, mtp_drafts=drafts,
                        cache_type_k="q8_0", cache_type_v="q8_0") as runtime:
                    runtime.prepare()
                    for prompt in prompts:
                        reply: list[int] = []
                        runtime.generate(
                            prompt, 24,
                            lambda token: (reply.append(token) or len(reply) < 24))
                        replies.append(reply)
                        reused.append(int(runtime.info["prefix_cache_last_reused_tokens"]))
                    return replies, reused, dict(runtime.info)

    def _prompt(self, length: int, step: int = 7) -> list[int]:
        return [(step * i + 3) % (self.VOCABULARY - 100) + 6 for i in range(length)]

    def test_replies_are_the_same(self) -> None:
        # The second prompt goes on from a checkpoint of the first, and the
        # third is longer than the staging buffer that sparse layers keep.
        first = self._prompt(600)
        prompts = [first, first[:500] + self._prompt(100, 5), self._prompt(5000, 11)]
        for drafts in (0, 3):
            with self.subTest(drafts=drafts):
                here, reused, host = self._replies(prompts, drafts, {})
                self.assertEqual(reused, [0, 400, 0])
                there, reused, device = self._replies(prompts, drafts, self.ON_THE_GPU)
                self.assertEqual(reused, [0, 400, 0])
                self.assertEqual(here, there)
                # A Q8_0 row: 34 bytes for every 32 values.
                self.assertGreaterEqual(
                    device["static_tensor_bytes"] - host["static_tensor_bytes"],
                    self.VOCABULARY * 256 * 34 // 32)
                self.assertGreater(device["gpu_allocated_bytes"],
                                   host["gpu_allocated_bytes"])


_CHILD = r"""
import hashlib, json, os, sys, tempfile
from flyweight.v2 import V2Model
path, layers, lengths = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3])
V2Model.select_backend("auto")
runs = []
with V2Model(path) as model:
    with model.native_qwen_runtime(expert_mode="auto", context_limit=max(lengths) + 64,
                                   gpu_cache_bytes=200 << 20,
                                   prefill_expert_stream_mib=16) as runtime:
        runtime.prepare()
        for length in lengths:
            prompt = [(t * 37 + t // 7 * 5 + length) % 90 + 6 for t in range(length)]
            reply, state = [], hashlib.sha256()
            before = int(runtime.info["prefill_streamed_bytes"])
            runtime.generate(prompt, 4, lambda t: (reply.append(t) or len(reply) < 4))
            with tempfile.TemporaryDirectory() as folder:
                for layer in layers:
                    dump = os.path.join(folder, "kv.bin")
                    runtime.dump_kv(layer, dump)
                    state.update(open(dump, "rb").read())
            assert int(runtime.info["prefill_streamed_bytes"]) > before, "nothing streamed"
            runs.append([reply, state.hexdigest()])
print(json.dumps(runs))
"""


@unittest.skipUnless(_gpu_present(), "needs a GPU")
class StreamedTableTests(unittest.TestCase):
    """A streamed prompt whose tables and routes cross in pinned memory.

    The switch is read once per process, so each run is a subprocess.
    """

    LAYERS = 8
    ATTENTION_EVERY = 4

    @classmethod
    def setUpClass(cls) -> None:
        cls._directory = tempfile.TemporaryDirectory(prefix="flyweight-tables-")
        cls.path = Path(cls._directory.name) / "model.gguf"
        # Every token takes eight of the sixteen experts: 1.3 KB of tables.
        build_qwen4exp_gguf(
            cls.path,
            Qwen4ExpSpec(hidden=256, expert_intermediate=256, ple_head_dim=64,
                         layers=cls.LAYERS, attention_every=cls.ATTENTION_EVERY,
                         experts=16, experts_used=8),
            quantize=EXPERTS)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._directory.cleanup()

    def _run(self, lengths: list[int], ring: str) -> list:
        layers = [layer for layer in range(self.LAYERS)
                  if (layer + 1) % self.ATTENTION_EVERY == 0]
        done = subprocess.run(
            [sys.executable, "-c", _CHILD, str(self.path), json.dumps(layers),
             json.dumps(lengths)],
            # Sub-spans too: their routes come back through the same kernel.
            env=dict(os.environ, FLYWEIGHT_TABLE_RING=ring,
                     FLYWEIGHT_PREFILL_CORE_ROWS="256"),
            capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 0, done.stderr[-4000:])
        return json.loads(done.stdout.strip().splitlines()[-1])

    def test_a_streamed_prompt_reads_the_same_tables(self) -> None:
        # The longer prompt fills the ring's 16 MiB more than once, so its
        # halves are written again behind kernels that have read them.
        lengths = [1500, 15000]
        self.assertEqual(self._run(lengths, "1"), self._run(lengths, "0"))


if __name__ == "__main__":
    unittest.main()
