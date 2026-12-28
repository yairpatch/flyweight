"""qwen4exp hyper-connection mixers stored as Q8_0 take the fused kernels.

The unsloth Qwen4-35B-A3B GGUFs store hc_{attn,ffn}_{down,up,inject} as Q8_0,
which hc_pre runs through quantize + qwen4_hc_down_inject_q8 +
qwen4_hc_up_mix_q8 instead of the generic seven-launch chain. The fused pair,
and the generic chain (FLYWEIGHT_HC_FUSED=0) must generate the same tokens,
and the fixture's Q8_0 bytes must decode to the values it reports.

There is no f32-twin comparison: every Q8_0 dense projection reads its
activation quantized to int8, and on a random-weight model that rounding alone
flips near-tie tokens, so a twin would fail for the generic chain as well.

CPU backend, synthetic fixture: the backend runs the same CUDA kernel source,
so this covers the kernels without a GPU.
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

from flyweight.deepseek4 import matvec
from flyweight.v2 import V2Model
from tests.qwen4exp_gguf_fixture import (
    GGML_Q8_0,
    Qwen4ExpSpec,
    build_qwen4exp_gguf,
)

PROMPT = [(7 * i + 3) % 88 + 6 for i in range(40)]
GENERATED = 16
# The release's low rank. Both chains round the low-rank vector to int8 there;
# below 256 values the generic one runs the float matvec instead.
SPEC = dict(hc_low_rank=256)
MIXERS = {
    f"hc_{kind}_{role}.weight": GGML_Q8_0
    for kind in ("attn", "ffn")
    for role in ("down", "up", "inject")
}


class Qwen4ExpQ8MixersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._directory = tempfile.TemporaryDirectory()
        root = Path(cls._directory.name)
        cls.q8_path = root / "qwen4exp-q8-mixers.gguf"
        cls.spec = build_qwen4exp_gguf(
            cls.q8_path, Qwen4ExpSpec(**SPEC), quantize=MIXERS)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._directory.cleanup()

    # FLYWEIGHT_HC_FUSED is read once per process, so each variant runs in
    # its own interpreter; patching the environment in this one would compare
    # the first variant with itself.
    def _generate(self, path: Path, fused: bool) -> list[int]:
        script = f"""
import json, sys
from flyweight.v2 import V2Model
V2Model.select_backend("cpu")
with V2Model(sys.argv[1]) as model:
    with model.native_qwen_runtime(context_limit=256) as runtime:
        runtime.prepare()
        tokens = []
        runtime.generate({PROMPT!r}, {GENERATED}, tokens.append)
print(json.dumps(tokens))
"""
        environment = dict(os.environ, FLYWEIGHT_HC_FUSED="1" if fused else "0")
        result = subprocess.run(
            [sys.executable, "-c", script, str(path)], env=environment,
            capture_output=True, text=True, timeout=600,
            cwd=Path(__file__).resolve().parents[1])
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        return json.loads(result.stdout.strip().splitlines()[-1])

    def test_the_q8_mixers_decode_to_the_packed_values(self) -> None:
        # Guards the fixture: the comparison below would pass just as well
        # over bytes that decode to something else.
        V2Model.select_backend("cpu")
        self.addCleanup(V2Model.select_backend, "auto")
        rng = np.random.default_rng(5)
        with V2Model(str(self.q8_path)) as model:
            for role in ("down", "up", "inject"):
                name = f"blk.1.hc_ffn_{role}.weight"
                weights = self.spec.tensors[name]
                x = rng.standard_normal(weights.shape[1]).astype(np.float32)
                got = matvec(model, name, x, weights.shape[0])
                np.testing.assert_allclose(got, weights @ x, rtol=1e-4, atol=1e-4)

    def test_fused_q8_mixers_match_the_generic_chain(self) -> None:
        fused = self._generate(self.q8_path, fused=True)
        generic = self._generate(self.q8_path, fused=False)
        self.assertEqual(len(fused), GENERATED)
        self.assertEqual(fused, generic)


if __name__ == "__main__":
    unittest.main()
