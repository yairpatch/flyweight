"""qwen4exp n-gram rows: the direct reader and its row cache agree with the
mapping.

A prompt's rows go through PleReader::read_bulk once a chunk needs 2048 of
them, and rows already read are served from a row cache shared by the
runtime's reader and the prompt prefetch worker's. Whatever path a row takes
-- the mapping, a direct read, the cache -- the embedding it feeds must be the
same, so every variant here must produce the reference tokens. The trace
(FLYWEIGHT_PLE_TRACE=1) proves each variant took the path it names: without
it a broken cache that is never consulted would pass.

The fixture has 4 n-gram heads, so 512-token chunks are the smallest that
take the bulk path; shorter chunks (the prompt is also cut at checkpoint
boundaries) take the decode tickets, which share the same cache. Each run is
its own interpreter: the backend is chosen once per process.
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
from tests.qwen4exp_gguf_fixture import Qwen4ExpSpec, build_qwen4exp_gguf

PROMPT = [(7 * i + 3 * (i // 5)) % 88 + 6 for i in range(1100)]
CONTINUATION = 6
BULK = re.compile(r"\[ple\] bulk rows=(\d+) distinct=(\d+) cached=(\d+) read=(\d+)")


class Qwen4ExpPleReaderTest(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls._directory.name) / "qwen4exp-ple.gguf"
        build_qwen4exp_gguf(cls.path, Qwen4ExpSpec())
        cls.backends = ["cpu"]
        if V2Model.gpu_info()["available"]:
            cls.backends.append("cuda")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._directory.cleanup()

    def _run(self, backend: str, passes: int, **settings: str):
        """Generate PROMPT `passes` times in one runtime (reset between), so a
        later pass can find the rows an earlier one read. Returns each pass's
        tokens and the bulk trace lines."""
        script = f"""
import json, sys
from flyweight.v2 import V2Model
V2Model.select_backend({backend!r})
results = []
with V2Model(sys.argv[1]) as model:
    with model.native_qwen_runtime(context_limit=2048) as runtime:
        runtime.prepare()
        for _ in range({passes}):
            out = []
            runtime.generate({PROMPT!r}, {CONTINUATION},
                             lambda t: out.append(t) or len(out) < {CONTINUATION})
            results.append(out)
            runtime.reset()
print(json.dumps(results))
"""
        environment = dict(os.environ, FLYWEIGHT_PLE_TRACE="1",
                           FLYWEIGHT_PREFILL_ROWS="512")
        for name in ("FLYWEIGHT_PLE_DIRECT", "FLYWEIGHT_PLE_ROW_CACHE",
                     "FLYWEIGHT_PLE_BULK_THREADS", "FLYWEIGHT_PLE_PREFETCH"):
            environment.pop(name, None)
        environment.update(settings)
        result = subprocess.run(
            [sys.executable, "-c", script, str(self.path)], env=environment,
            capture_output=True, text=True, timeout=600,
            cwd=Path(__file__).resolve().parents[1])
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        passes_out = json.loads(result.stdout.strip().splitlines()[-1])
        bulk = [tuple(int(v) for v in m.groups()) for m in BULK.finditer(result.stderr)]
        return passes_out, bulk

    def test_direct_reads_and_row_cache_match_the_mapping(self) -> None:
        for backend in self.backends:
            with self.subTest(backend=backend):
                (reference,), mapped = self._run(backend, 1, FLYWEIGHT_PLE_DIRECT="0")
                self.assertEqual(len(reference), CONTINUATION)
                self.assertEqual(mapped, [])  # the mapping takes no bulk pass

                # No cache: each bulk pass reads every distinct row once.
                (uncached,), bulk = self._run(backend, 1, FLYWEIGHT_PLE_ROW_CACHE="0")
                self.assertEqual(uncached, reference)
                if sys.platform == "win32":
                    # The direct reader is not used there: every row comes
                    # from the mapping, so there is no bulk pass to inspect.
                    self.assertEqual(bulk, [])
                    continue
                self.assertGreaterEqual(len(bulk), 1)
                for rows, distinct, cached, read in bulk:
                    self.assertEqual(cached, 0, bulk)
                    self.assertEqual(read, distinct, bulk)
                    self.assertLess(distinct, rows, bulk)  # repeats read once

                # Cache on, the prompt twice: the second pass's bulk reads
                # find every row the first pass read.
                (first, second), bulk = self._run(backend, 2)
                self.assertEqual(first, reference)
                self.assertEqual(second, reference)
                self.assertEqual(len(bulk) % 2, 0, bulk)
                for rows, distinct, cached, read in bulk[len(bulk) // 2:]:
                    self.assertEqual(read, 0, bulk)
                    self.assertEqual(cached, distinct, bulk)

if __name__ == "__main__":
    unittest.main()
