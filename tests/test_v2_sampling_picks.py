"""The sampler's candidates, picked on the GPU inside the pass that made them.

A pass whose words will be sampled keeps every row's scores, and four kernels
(sampling_rows_*) bring back the best few of all rows at once. Without them the
sampler multiplies by the whole output matrix again for each word. The picks
must be what that path finds: same candidates, same order, same scores.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from flyweight.v2 import V2Model

from tests.qwen4exp_gguf_fixture import (
    GGML_NVFP4,
    GGML_Q8_0,
    Qwen4ExpSpec,
    build_qwen4exp_gguf,
)
from tests.test_v2_q8_matvec import Q8KernelHarness, _cuda_available

COLLECTED = 1024  # the most scores sampling_rows_collect keeps of a row


def _best(row: np.ndarray, count: int) -> np.ndarray:
    """The tokens of a row's `count` best scores: NaN last, ties by token."""
    missing = np.isnan(row)
    scores = np.where(missing, 0.0, row).astype(np.float64)
    return np.lexsort((np.arange(len(row)), -scores, missing))[:count]


@unittest.skipUnless(_cuda_available(), "CUDA is unavailable")
class PickKernelTests(Q8KernelHarness, unittest.TestCase):
    def _buffer(self, size: int) -> int:
        pointer = self._alloc(size)
        self.addCleanup(self._lib.flyweight_gpu_free, pointer)
        return pointer

    def _pick(self, scores: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
        """Each row's best `count` tokens and scores, as the engine asks for them."""
        rows, vocabulary = scores.shape
        groups = (vocabulary + 255) // 256
        source = self._buffer(scores.nbytes)
        self.assertEqual(self._lib.flyweight_gpu_upload_sync(
            source, scores.ctypes.data_as(ctypes.c_void_p), scores.nbytes), 0)
        maxima, floors, counts = (
            self._buffer(size) for size in (rows * groups * 4, rows * 4, rows * 4))
        tokens, values = (self._buffer(rows * COLLECTED * 4) for _ in range(2))
        picked, picked_scores = (self._buffer(rows * count * 4) for _ in range(2))
        at = ctypes.c_uint64
        n = ctypes.c_int32
        blocks = (vocabulary + 2047) // 2048
        self._launch("sampling_rows_maxima", blocks, 256,
                     [at(source), at(maxima), n(vocabulary), n(groups)], grid_y=rows)
        self._launch("sampling_rows_floor", rows, 256,
                     [at(maxima), at(floors), at(counts), n(groups), n(count)])
        self._launch("sampling_rows_collect", blocks, 256,
                     [at(source), at(maxima), at(floors), at(counts), at(tokens),
                      at(values), n(vocabulary), n(groups)], grid_y=rows)
        self._launch("sampling_rows_finish", rows, 256,
                     [at(tokens), at(values), at(counts), at(picked), at(picked_scores),
                      n(count)])
        found = self._download(picked, rows * count).view(np.int32)
        return found.reshape(rows, count), self._download(
            picked_scores, rows * count).reshape(rows, count)

    def _rows(self, vocabulary: int) -> np.ndarray:
        rng = np.random.default_rng(5)
        rows = rng.normal(0, 2.5, (9, vocabulary)).astype(np.float32)
        rows[1] = np.round(rows[1] * 4) / 4 + 0.125     # many equal scores
        rows[2] = -1.0                                  # a run of equal best ones
        rows[2, vocabulary // 2: vocabulary // 2 + 300] = 7.5
        rows[3] = np.sort(rows[3])                      # the best at the very end
        rows[4, 5:8] = np.nan, np.inf, -np.inf
        rows[5] = 0.25                                  # nothing stands out
        return rows

    def test_picks_match_a_sort(self) -> None:
        for vocabulary in (248320, 20000, 900):
            rows = self._rows(vocabulary)
            for count in (1, 20, 40, 64, 256):
                with self.subTest(vocabulary=vocabulary, count=count):
                    tokens, scores = self._pick(rows, count)
                    for index, row in enumerate(rows):
                        expected = _best(row, count)
                        # At or above the count-th best group's best score.
                        best = np.array([
                            np.nanmax(row[start:start + 256], initial=-np.inf)
                            for start in range(0, vocabulary, 256)])
                        floor = np.sort(best)[::-1][count - 1] if count <= len(best) else None
                        held = vocabulary if floor is None else int((row >= floor).sum())
                        if held > COLLECTED:
                            # Too many to sort in one go: the row is given up.
                            self.assertEqual(int(tokens[index, 0]), -1, f"row {index}")
                            continue
                        np.testing.assert_array_equal(tokens[index], expected, f"row {index}")
                        np.testing.assert_array_equal(scores[index], row[expected])

    def test_one_row_is_one_of_many(self) -> None:
        rows = self._rows(20000)
        together = self._pick(rows, 40)
        for index in range(len(rows)):
            with self.subTest(row=index):
                alone = self._pick(rows[index:index + 1], 40)
                if together[0][index, 0] == -1:
                    # Given up, so there is nothing else in it to compare.
                    self.assertEqual(alone[0][0, 0], -1)
                    continue
                np.testing.assert_array_equal(alone[0][0], together[0][index])
                np.testing.assert_array_equal(alone[1][0], together[1][index])


# 48 groups of 256: the kernels have a floor to go by up to 48 candidates.
VOCABULARY = 12288
PROMPT = [(t * 37 + 11) % 9000 + 6 for t in range(48)]
SAMPLING = {
    "drawn": dict(temperature=0.8, top_k=20, top_p=0.95, seed=1234),
    "wide draw": dict(temperature=1.1, top_k=40, top_p=1.0, seed=7),
    # Without a floor the kernels give every row up, and past 256 candidates
    # nobody asks them: the sampler reads the scores itself.
    "too wide": dict(temperature=0.8, top_k=100, top_p=0.95, seed=1234),
    "too wide to ask": dict(temperature=0.8, top_k=300, top_p=0.95, seed=1234),
    "penalized": dict(repetition_penalty=1.8, penalty_window=64),
    "served": dict(temperature=0.6, top_k=20, top_p=0.95, seed=42,
                   repetition_penalty=1.1, penalty_window=64, forbid_tool_calls=True),
}

_CHILD = r"""
import json, sys
from flyweight.v2 import V2Model
path, prompt, cases = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3])
V2Model.select_backend("auto")
out = {}
for drafts in (0, 3):
    with V2Model(path) as model:
        with model.native_qwen_runtime(context_limit=256, expert_mode="hybrid",
                                       gpu_cache_bytes=200 << 20, mtp_drafts=drafts,
                                       prefill_expert_stream_mib=0) as runtime:
            runtime.prepare()
            for name, sampling in cases.items():
                before = int(runtime.info["sampling_gpu_topk_calls"])
                task, tokens, done = runtime.task_submit(prompt, 48, **sampling), [], False
                while not done:
                    for owner, token, kind in runtime.engine_step():
                        assert owner == task and kind != 2, runtime.task_error(task)
                        if kind == 0:
                            tokens.append(token)
                        done = done or kind == 1
                calls = int(runtime.info["sampling_gpu_topk_calls"]) - before
                out[f"{name}, {drafts} drafts"] = [tokens, calls]
print(json.dumps(out))
"""


def _gpu_present() -> bool:
    try:
        return bool(V2Model.gpu_info()["available"])
    except Exception:
        return False


@unittest.skipUnless(_gpu_present(), "needs a GPU")
class PickedReplyTests(unittest.TestCase):
    """The switches are read once per process, so each run is a subprocess."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._directory = tempfile.TemporaryDirectory(prefix="flyweight-picks-")
        cls.path = Path(cls._directory.name) / "model-mtp.gguf"
        build_qwen4exp_gguf(
            cls.path,
            Qwen4ExpSpec(hidden=256, expert_intermediate=64, ple_head_dim=64,
                         experts=16, vocabulary=VOCABULARY),
            quantize={"output.weight": GGML_Q8_0, "ffn_gate_exps.weight": GGML_NVFP4,
                      "ffn_up_exps.weight": GGML_NVFP4, "ffn_down_exps.weight": GGML_NVFP4},
            mtp=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._directory.cleanup()

    def _run(self, **environment: str) -> dict:
        done = subprocess.run(
            [sys.executable, "-c", _CHILD, str(self.path), json.dumps(PROMPT),
             json.dumps(SAMPLING)],
            env=dict(os.environ, FLYWEIGHT_MTP_ADAPTIVE="0", FLYWEIGHT_MTP_MIN_P="0",
                     **environment),
            capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 0, done.stderr[-4000:])
        return json.loads(done.stdout.strip().splitlines()[-1])

    def test_replies_do_not_change(self) -> None:
        picked = self._run()
        read = self._run(FLYWEIGHT_SAMPLING_PICKS="0")
        # With the sampler's own GPU sort off, every call left is a pick.
        only = self._run(FLYWEIGHT_SAMPLING_GPU_TOPK="0")
        for case, (tokens, _) in read.items():
            with self.subTest(case):
                self.assertEqual(len(tokens), 48)
                self.assertEqual(picked[case][0], tokens)
                self.assertEqual(only[case][0], tokens)
                if case.startswith("too wide"):
                    self.assertEqual(only[case][1], 0)
                else:
                    self.assertGreaterEqual(only[case][1], 47)


if __name__ == "__main__":
    unittest.main()
