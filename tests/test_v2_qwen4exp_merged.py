"""qwen4exp GGUFs with fused shared-input weights run as the split ones do.

llama.cpp's current converter -- the one behind unsloth's Qwen4-35B-A3B GGUFs
-- writes the matmuls that read one input as a single weight, rows
[first | second]: hc_{attn,ffn}_down_inject, attn_qkv_gate and
ssm_beta_alpha. The loader splits each back into the two descriptors the plan
builder names, over the same bytes. A fused and a split fixture of one seed
are the same model, so every path must produce the same tokens from both.

CPU backend, synthetic fixture, no real checkpoint needed.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from flyweight.v2 import V2Model
from tests.qwen4exp_gguf_fixture import (
    SHARED_INPUT_MERGES,
    Qwen4ExpSpec,
    build_qwen4exp_gguf,
)

PROMPT = [(7 * i + 3) % 88 + 6 for i in range(40)]
GENERATED = 16


class Qwen4ExpMergedTensorsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._directory = tempfile.TemporaryDirectory()
        root = Path(cls._directory.name)
        cls.split_path = root / "qwen4exp-split.gguf"
        cls.merged_path = root / "qwen4exp-merged.gguf"
        cls.spec = build_qwen4exp_gguf(cls.split_path, Qwen4ExpSpec(), mtp=True)
        cls.merged_spec = build_qwen4exp_gguf(
            cls.merged_path, Qwen4ExpSpec(), mtp=True, merged=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._directory.cleanup()

    def setUp(self) -> None:
        V2Model.select_backend("cpu")
        self.addCleanup(V2Model.select_backend, "auto")

    def test_fixture_writes_the_fused_layout(self) -> None:
        # Guards the test itself: a merged build that silently kept the split
        # names would make every comparison below trivially true.
        names = set(self.merged_spec.tensors)
        for fused, first, second in SHARED_INPUT_MERGES:
            self.assertTrue(any(name.endswith("." + fused) for name in names), fused)
            self.assertFalse(any(name.endswith("." + first) for name in names), first)
            self.assertFalse(any(name.endswith("." + second) for name in names), second)

    def _generate(self, path: Path, drafts: int = 0) -> tuple[list[int], dict]:
        environment = {"FLYWEIGHT_MTP_ADAPTIVE": "0", "FLYWEIGHT_MTP_MIN_P": "0"}
        with mock.patch.dict(os.environ, environment):
            with V2Model(str(path)) as model:
                with model.native_qwen_runtime(
                    context_limit=256, mtp_drafts=drafts
                ) as runtime:
                    runtime.prepare()
                    tokens: list[int] = []
                    runtime.generate(PROMPT, GENERATED, tokens.append)
                    return tokens, runtime.info

    def test_merged_and_split_generate_the_same_tokens(self) -> None:
        split, split_info = self._generate(self.split_path)
        merged, merged_info = self._generate(self.merged_path)
        self.assertEqual(len(split), GENERATED)
        self.assertEqual(split, merged)
        self.assertEqual(merged_info["layers"], self.spec.layers)
        self.assertEqual(merged_info["mtp_available"], 1)

    def test_merged_draft_block_drafts_like_the_split_one(self) -> None:
        # The draft block carries fused hc_*_down_inject too.
        plain, _ = self._generate(self.split_path)
        drafted, info = self._generate(self.merged_path, drafts=2)
        self.assertEqual(plain, drafted)
        self.assertGreater(info["mtp_draft_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
