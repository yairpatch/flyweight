"""qwen4exp QSA prefill in batches agrees with the per-row loop and decode.

With QSA on, a prompt chunk that reaches past the indexer budget used to
attend row by row: one host round-trip per row per QSA layer for the block
selection, plus three launches per row. The batched path projects the whole
span's indexer queries, then per batch of rows scores every block, selects on
the device (bit-identical to qwen_qsa_select) and runs one sparse attention
launch. It covers a q8_0 cache with 256-dim heads in groups of at most 8, so
the fixture here takes that shape; the indexer budget is shrunk to 8 tokens
(2 blocks of 4) so selection starts at position 11 and the first 16-row
chunk mixes dense-prefix rows with selecting ones.

Each run is its own interpreter: the backend is chosen once per process.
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
from tests.qwen4exp_gguf_fixture import Qwen4ExpSpec, build_qwen4exp_gguf

PROMPT = [(7 * i + 3) % 88 + 6 for i in range(52)]
CONTINUATION = 8
TRACE = "[qsa] batched prefill"
UNION_TRACE = "[qsa] union attention"
TILES_TRACE = "[qsa] row tiles"
SHAPES = {
    "group2": dict(head_dim=256, rotary_dim=64, indexer_top_k=8),
    "group8": dict(head_dim=256, rotary_dim=64, indexer_top_k=8,
                   heads=16, kv_heads=2),
}
# A budget of 256 tokens makes lists of up to 259, several 64-token tiles.
TILES_SHAPE = dict(SHAPES["group8"], indexer_top_k=256)
TILES_PROMPT = [(7 * i + i // 88 + 3) % 88 + 6 for i in range(600)]


class Qwen4ExpQsaBatchedTest(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._directory = tempfile.TemporaryDirectory()
        root = Path(cls._directory.name)
        cls.paths = {}
        for name, spec in SHAPES.items():
            cls.paths[name] = root / f"qwen4exp-qsa-{name}.gguf"
            build_qwen4exp_gguf(cls.paths[name], Qwen4ExpSpec(**spec))
        cls.backends = ["cpu"]
        if V2Model.gpu_info()["available"]:
            cls.backends.append("cuda")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._directory.cleanup()

    def _run(self, path: Path, backend: str, mode: str,
             batched: bool = True,
             host_select: bool = False,
             cache_type: str = "q8_0",
             qsa: str | None = "1",
             union: bool = True,
             prompt: list[int] = PROMPT, context: int = 256,
             **settings: str) -> tuple[list[int], str]:
        """`generate`: chunked rows prefill, then decode. `decode`: the whole
        prompt token by token, then the same continuation."""
        script = f"""
import json, sys
from flyweight.v2 import V2Model
V2Model.select_backend({backend!r})
with V2Model(sys.argv[1]) as model:
    with model.native_qwen_runtime(context_limit={context}, cache_type_k={cache_type!r},
                                   cache_type_v={cache_type!r}) as runtime:
        runtime.prepare()
        if {mode!r} == "generate":
            out = []
            runtime.generate({prompt!r}, {CONTINUATION},
                             lambda t: out.append(t) or len(out) < {CONTINUATION})
        else:
            out = [[runtime.decode(t) for t in {prompt!r}][-1]]
            while len(out) < {CONTINUATION}:
                out.append(runtime.decode(out[-1]))
print(json.dumps(out))
"""
        environment = dict(
            os.environ, FLYWEIGHT_QSA_TRACE="1",
            FLYWEIGHT_PREFILL_ROWS="16",
            FLYWEIGHT_QSA_BATCHED="1" if batched else "0",
            FLYWEIGHT_QSA_UNION="1" if union else "0",
            FLYWEIGHT_QSA_HOST_SELECT="1" if host_select else "0")
        environment.pop("FLYWEIGHT_QSA", None)
        if qsa is not None:
            environment["FLYWEIGHT_QSA"] = qsa
        environment.update(settings)
        result = subprocess.run(
            [sys.executable, "-c", script, str(path)], env=environment,
            capture_output=True, text=True, timeout=600,
            cwd=Path(__file__).resolve().parents[1])
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        return json.loads(result.stdout.strip().splitlines()[-1]), result.stderr

    def test_batched_prefill_matches_the_row_loop_and_decode(self) -> None:
        for name, path in self.paths.items():
            for backend in self.backends:
                with self.subTest(shape=name, backend=backend):
                    batched, trace = self._run(path, backend, "generate")
                    # Guards the comparison: without the trace the batched
                    # path never ran and the test compares the loop to itself.
                    self.assertIn(TRACE, trace)
                    looped, loop_trace = self._run(
                        path, backend, "generate", batched=False)
                    self.assertNotIn(TRACE, loop_trace)
                    decoded, _ = self._run(path, backend, "decode")
                    self.assertEqual(len(batched), CONTINUATION)
                    self.assertEqual(batched, looped)
                    self.assertEqual(batched, decoded)

    def test_union_attention_matches_the_row_loop(self) -> None:
        """On the GPU, groups of exactly 8 attend a whole span at once over
        the union of each 16-row tile's selections (qsa_union_attention_*),
        on a q8_0 cache and on f16, which the per-batch kernels do not
        cover. Each row still attends exactly its own slot list."""
        if "cuda" not in self.backends:
            self.skipTest("the union attention runs on the GPU only")
        path = self.paths["group8"]
        for cache_type in ("q8_0", "f16"):
            with self.subTest(cache=cache_type):
                union, trace = self._run(path, "cuda", "generate", cache_type=cache_type)
                self.assertIn(UNION_TRACE, trace)
                looped, _ = self._run(path, "cuda", "generate", batched=False,
                                      cache_type=cache_type)
                self.assertEqual(len(union), CONTINUATION)
                self.assertEqual(union, looped)
                if cache_type == "q8_0":
                    per_batch, batch_trace = self._run(
                        path, "cuda", "generate", union=False)
                    self.assertIn(TRACE, batch_trace)
                    self.assertNotIn(UNION_TRACE, batch_trace)
                    self.assertEqual(union, per_batch)

    def test_row_tiles_match_the_row_loop(self) -> None:
        """Up to 8 rows, an MTP verify pass or the end of a prompt, split
        their lists along the keys (qsa_attention_row_tiles_gqa_q8_256).
        Eight rows a chunk sends the whole prompt that way."""
        if "cuda" not in self.backends:
            self.skipTest("the row tiles run on the GPU only")
        path = Path(self._directory.name) / "qwen4exp-qsa-tiles.gguf"
        build_qwen4exp_gguf(path, Qwen4ExpSpec(**TILES_SHAPE))
        shared = dict(prompt=TILES_PROMPT, context=16384)
        for rows in ("2", "8"):
            with self.subTest(rows=rows):
                tiles, trace = self._run(path, "cuda", "generate", **shared,
                                         FLYWEIGHT_PREFILL_ROWS=rows)
                self.assertIn(TILES_TRACE, trace)
                self.assertNotIn("tiles=1\n", trace)
                self.assertEqual(len(tiles), CONTINUATION)
                union, union_trace = self._run(
                    path, "cuda", "generate", **shared, FLYWEIGHT_PREFILL_ROWS=rows,
                    FLYWEIGHT_VERIFY_ATTENTION_ROWS="0")
                self.assertNotIn(TILES_TRACE, union_trace)
                self.assertIn(UNION_TRACE, union_trace)
                self.assertEqual(tiles, union)
                looped, _ = self._run(path, "cuda", "generate", batched=False, **shared,
                                      FLYWEIGHT_PREFILL_ROWS=rows)
                self.assertEqual(tiles, looped)

    def test_device_selection_in_decode_matches_the_host(self) -> None:
        """Decode selects on the device (qsa_select_rows for one row, no
        sync); FLYWEIGHT_QSA_HOST_SELECT=1 keeps qwen_qsa_select, the
        reference it must reproduce."""
        for name, path in self.paths.items():
            for backend in self.backends:
                with self.subTest(shape=name, backend=backend):
                    device, _ = self._run(path, backend, "decode")
                    host, _ = self._run(path, backend, "decode", host_select=True)
                    self.assertEqual(len(device), CONTINUATION)
                    self.assertEqual(device, host)

    def test_default_runs_qsa_only_on_a_q8_0_cache(self) -> None:
        """Unset, FLYWEIGHT_QSA turns QSA on only where its fast kernels run.
        On the default f16 cache it fell to the per-row loop, and a 14K-token
        prompt read 7x slower than dense, so f16 now runs those layers dense:
        the same tokens as FLYWEIGHT_QSA=0, and not those of forced QSA."""
        path = self.paths["group8"]
        for backend in self.backends:
            with self.subTest(backend=backend):
                _, q8_trace = self._run(path, backend, "generate", qsa=None)
                self.assertIn(TRACE, q8_trace)
                f16_default, f16_trace = self._run(
                    path, backend, "generate", cache_type="f16", qsa=None)
                self.assertNotIn(TRACE, f16_trace)
                f16_dense, _ = self._run(
                    path, backend, "generate", cache_type="f16", qsa="0")
                f16_forced, _ = self._run(
                    path, backend, "generate", cache_type="f16", qsa="1")
                self.assertEqual(f16_default, f16_dense)
                # Guards the comparison: selection must change the output,
                # or "same as dense" says nothing about QSA being off.
                self.assertNotEqual(f16_forced, f16_dense)


if __name__ == "__main__":
    unittest.main()
