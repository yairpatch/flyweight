"""qwen4exp NVFP4 experts read their out-of-line weight_scale_2.

The released NVFP4 conversions of Qwen4-35B-A3B divide each expert by a power
of two before quantizing and store it as ``blk.N.ffn_{gate,up,down}_exps.scale``
(one f32 per expert). The qwen4exp plan builder used to leave those unread, so
every expert came out larger by that factor and the model wrote garbage.

Two fixture files decode to the same weights bit for bit: one with the factor
folded into the E4M3 block scales, one with it moved out into the ``.scale``
tensors (block exponents raised by k, scale 2^-k). A power of two multiplies
exactly, so the runtime must generate the same tokens from both; without the
scales it reads expert e as 2^k times too large and does not.

The CPU expert policy also used to drop the down scale: qwen_cpu_moe expects
it folded into the routing weight, which only the hybrid callers did.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.qwen4exp_gguf_fixture import (
    GGML_NVFP4,
    Qwen4ExpSpec,
    build_qwen4exp_gguf,
)

PROMPT = [(7 * i + 3) % 88 + 6 for i in range(40)]
GENERATED = 16
# NVFP4 blocks are 64 wide, so both expert input widths must divide by 64.
SPEC = dict(expert_intermediate=64)
EXPERTS = {
    f"ffn_{role}_exps.weight": GGML_NVFP4 for role in ("gate", "up", "down")
}


class Qwen4ExpNvfp4ExpertScalesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._directory = tempfile.TemporaryDirectory()
        root = Path(cls._directory.name)
        cls.folded = root / "qwen4exp-nvfp4-folded.gguf"
        cls.scaled = root / "qwen4exp-nvfp4-scaled.gguf"
        cls.folded_spec = build_qwen4exp_gguf(
            cls.folded, Qwen4ExpSpec(**SPEC), quantize=EXPERTS)
        cls.scaled_spec = build_qwen4exp_gguf(
            cls.scaled, Qwen4ExpSpec(**SPEC), quantize=EXPERTS,
            nvfp4_expert_scales=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._directory.cleanup()

    # Each run in its own interpreter: the backend is chosen once per process.
    def _generate(self, path: Path, backend: str) -> list[int]:
        script = f"""
import json, sys
from flyweight.v2 import V2Model
V2Model.select_backend({backend!r})
with V2Model(sys.argv[1]) as model:
    with model.native_qwen_runtime(context_limit=256) as runtime:
        runtime.prepare()
        tokens = []
        runtime.generate({PROMPT!r}, {GENERATED}, tokens.append)
print(json.dumps(tokens))
"""
        result = subprocess.run(
            [sys.executable, "-c", script, str(path)], env=dict(os.environ),
            capture_output=True, text=True, timeout=600,
            cwd=Path(__file__).resolve().parents[1])
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        return json.loads(result.stdout.strip().splitlines()[-1])

    def test_the_two_files_differ_only_where_intended(self) -> None:
        # Guards the comparison below: it would pass just as well over two
        # copies of one file.
        scales = [n for n in self.scaled_spec.tensors if n.endswith("_exps.scale")]
        self.assertEqual(len(scales), 3 * Qwen4ExpSpec(**SPEC).layers)
        self.assertFalse(any(n.endswith("_exps.scale") for n in self.folded_spec.tensors))
        for name, values in self.scaled_spec.tensors.items():
            if name in self.folded_spec.tensors:
                np.testing.assert_array_equal(values, self.folded_spec.tensors[name], name)
        self.assertNotEqual(self.folded.read_bytes(), self.scaled.read_bytes())

    # CPU backend only: it runs the same kernel source, and the plan wiring
    # under test is backend-independent. On CUDA this random-weight model has
    # a near-tie at token 7 that run-to-run noise in the GPU path tips either
    # way even for one file, so an exact token comparison there would flake.
    def test_out_of_line_scales_match_the_folded_file(self) -> None:
        folded = self._generate(self.folded, "cpu")
        scaled = self._generate(self.scaled, "cpu")
        self.assertEqual(len(folded), GENERATED)
        self.assertEqual(scaled, folded)


if __name__ == "__main__":
    unittest.main()
