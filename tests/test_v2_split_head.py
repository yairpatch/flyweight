"""A Q8_0 word table split by bits on the card, and the two-step word choice.

The upper four bits of the codes rule out nearly every word at half the reads;
the rest are scored exactly. Winners, picks and scores must be those of the
kernels that read the whole table, bit for bit.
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

from tests.qwen4exp_gguf_fixture import (
    GGML_NVFP4,
    GGML_Q8_0,
    Qwen4ExpSpec,
    build_qwen4exp_gguf,
)
from tests.test_v2_q8_matvec import Q8KernelHarness, _cuda_available
from tests.test_v2_sampling_picks import _CHILD, _gpu_present

WIDTH = 2048  # the kernels are built for it
GROUPS = WIDTH // 32
WORDS = 16384
BLOCKS = WORDS // 256
STRIDE = GROUPS * 2
MARGIN = 0.18  # as qwen_settle_words

at = ctypes.c_uint64
n = ctypes.c_int32


@unittest.skipUnless(_cuda_available(), "CUDA is unavailable")
class SplitHeadKernelTests(Q8KernelHarness, unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        rng = np.random.default_rng(5)
        # Bell-shaped codes, as a trained table has them.
        cls.codes = np.clip(np.rint(rng.normal(0, 38, (WORDS, GROUPS, 32))), -127, 127).astype(np.int8)
        cls.scales = rng.uniform(0.002, 0.004, (WORDS, GROUPS)).astype(np.float16)
        cls.table = np.concatenate(
            [cls.scales[:, :, None].view(np.uint8), cls.codes.view(np.uint8)], axis=2)

    def _buffer(self, size: int, source: np.ndarray | None = None) -> int:
        pointer = self._alloc(size)
        self.addCleanup(self._lib.flyweight_gpu_free, pointer)
        if source is None:
            self.assertEqual(self._lib.flyweight_gpu_memset(pointer, 0, size, 0), 0)
        else:
            data = np.ascontiguousarray(source)
            self.assertEqual(self._lib.flyweight_gpu_upload_sync(
                pointer, data.ctypes.data_as(ctypes.c_void_p), data.nbytes), 0)
        return pointer

    def _split(self) -> tuple[int, int, int]:
        whole = self._buffer(self.table.nbytes, self.table)
        split = self._buffer(self.table.nbytes, self.table)
        distances = self._buffer(WORDS * 4)
        self._launch("q80p_split", WORDS // 16, 256, [at(split), at(distances)])
        return whole, split, distances

    def _quantized(self, rows: int, seed: int) -> tuple[int, int]:
        rng = np.random.default_rng(seed)
        # Each row leans towards a word, as a hidden state does.
        words = self.codes[rng.integers(0, WORDS, rows)].astype(np.float32)
        vectors = words.reshape(rows, WIDTH) * 0.02 + rng.normal(0, 1, (rows, WIDTH))
        source = self._buffer(rows * WIDTH * 4, vectors.astype(np.float32))
        codes, scales = self._buffer(rows * WIDTH), self._buffer(rows * STRIDE * 2)
        self._launch("quantize_q8_blocks_rows", WIDTH // 256, 256,
                     [at(source), at(codes), at(scales), n(WIDTH), n(STRIDE)], grid_y=rows)
        return codes, scales

    def _whole(self, prefix: str, table: int, vectors: tuple[int, int],
               rows: int) -> tuple[np.ndarray, np.ndarray]:
        winners, scores = self._buffer(9 * 8), self._buffer(rows * WORDS * 4)
        suffix = "_rows_r2" if rows <= 2 else "_rows_r4" if rows <= 4 else "_rows"
        self._launch(f"{prefix}_q8_lm_head_argmax_warp{suffix}", WORDS // 8, 256,
                     [at(table), at(vectors[0]), at(vectors[1]), at(winners), n(WIDTH),
                      n(WORDS), n(rows), n(STRIDE), at(scores)])
        return (self._download(winners, 2 * rows).view(np.uint64),
                self._download(scores, rows * WORDS).reshape(rows, WORDS))

    def _screen(self, table: int, vectors: tuple[int, int], distances: int, scores: int,
                maxima: int, rows: int) -> None:
        self._launch("q80p_screen_rows", BLOCKS, 128,
                     [at(table), at(vectors[0]), at(vectors[1]), at(distances), at(scores),
                      at(maxima), n(WORDS), n(rows), n(STRIDE), ctypes.c_float(MARGIN)])

    def test_the_split_table_reads_the_same(self) -> None:
        whole, split, _ = self._split()
        for rows in (1, 3, 9):
            with self.subTest(rows=rows):
                vectors = self._quantized(rows, rows)
                expected = self._whole("q80", whole, vectors, rows)
                found = self._whole("q80p", split, vectors, rows)
                np.testing.assert_array_equal(found[0], expected[0])
                np.testing.assert_array_equal(found[1], expected[1])
        vectors = self._quantized(1, 77)
        outputs = []
        for kernel, table in (("q80_q8_matvec_transposed_warp", whole),
                              ("q80p_q8_matvec_transposed_warp", split)):
            out = self._buffer(WORDS * 4)
            self._launch(kernel, WORDS, 128, [at(table), at(vectors[0]), at(vectors[1]),
                                              at(out), n(WIDTH), n(WORDS)])
            outputs.append(self._download(out, WORDS))
        np.testing.assert_array_equal(outputs[1], outputs[0])

    def test_no_score_is_above_its_limit(self) -> None:
        whole, split, distances = self._split()
        rows = 8
        vectors = self._quantized(rows, 21)
        exact = self._whole("q80", whole, vectors, rows)[1]
        estimates, limits, maxima = (self._buffer(rows * WORDS * 4) for _ in range(3))
        self._screen(split, vectors, 0, estimates, 0, rows)
        self._screen(split, vectors, distances, limits, maxima, rows)
        middle = self._download(estimates, rows * WORDS).reshape(rows, WORDS)
        upper = self._download(limits, rows * WORDS).reshape(rows, WORDS)
        # The middle of the sixteen codes an upper half may stand for.
        middles = ((self.codes >> 4) * 16.0 + 7.5) * self.scales[:, :, None].astype(np.float64)
        codes = self._download(vectors[0], rows * WIDTH // 4).view(np.int8)
        factors = self._download(vectors[1], rows * STRIDE // 2).view(np.float16)
        inputs = codes.reshape(rows, GROUPS, 32) * factors.reshape(rows, STRIDE)[
            :, :GROUPS, None].astype(np.float64)
        expected = inputs.reshape(rows, WIDTH) @ middles.reshape(WORDS, WIDTH).T
        np.testing.assert_allclose(middle, expected, rtol=0, atol=2e-6 * np.abs(expected).max())
        slack = upper - middle
        self.assertGreater(slack.min(), 0.0)
        self.assertLess((np.abs(exact - middle) / slack).max(), 0.9)
        self.assertGreater((np.abs(exact - middle) / slack).max(), 0.4)

    def test_settled_words_are_the_whole_tables(self) -> None:
        whole, split, distances = self._split()
        for rows, count in ((1, 1), (2, 20), (5, 1), (8, 20), (8, 40)):
            with self.subTest(rows=rows, count=count):
                vectors = self._quantized(rows, 100 * rows + count)
                winners, exact = self._whole("q80", whole, vectors, rows)
                scores = self._buffer(rows * WORDS * 4)
                maxima = self._buffer(rows * BLOCKS * 4)
                floors, counts, found = (self._buffer(9 * 8) for _ in range(3))
                self._screen(split, vectors, distances, scores, maxima, rows)
                floor_args = [at(maxima), at(floors), at(counts), n(BLOCKS), n(count)]
                self._launch("sampling_rows_floor", rows, 256, floor_args)
                self._launch("q80p_settle_rows", WORDS // 2048, 256,
                             [at(split), at(vectors[0]), at(vectors[1]), at(scores),
                              at(floors), at(maxima), at(found), n(WORDS), n(STRIDE)],
                             grid_y=rows)
                np.testing.assert_array_equal(
                    self._download(found, 2 * rows).view(np.uint64), winners)
                settled = self._download(scores, rows * WORDS).reshape(rows, WORDS)
                kept = np.isfinite(settled)
                np.testing.assert_array_equal(settled[kept], exact[kept])
                self.assertLess(kept.sum(1).max(), WORDS // 2)
                best = np.argsort(-exact, axis=1, kind="stable")[:, :count]
                self.assertTrue(np.take_along_axis(kept, best, 1).all())
                # And what the pick kernels go on to read finds them.
                self._launch("sampling_rows_floor", rows, 256, floor_args)
                tokens, values = (self._buffer(rows * 1024 * 4) for _ in range(2))
                picked, picked_scores = (self._buffer(rows * count * 4) for _ in range(2))
                self._launch("sampling_rows_collect", WORDS // 2048, 256,
                             [at(scores), at(maxima), at(floors), at(counts), at(tokens),
                              at(values), n(WORDS), n(BLOCKS)], grid_y=rows)
                self._launch("sampling_rows_finish", rows, 256,
                             [at(tokens), at(values), at(counts), at(picked),
                              at(picked_scores), n(count)])
                np.testing.assert_array_equal(
                    self._download(picked, rows * count).view(np.int32).reshape(rows, count), best)
                np.testing.assert_array_equal(
                    self._download(picked_scores, rows * count).reshape(rows, count),
                    np.take_along_axis(exact, best, 1))


VOCABULARY = 12288
PROMPT = [(t * 37 + 11) % 9000 + 6 for t in range(48)]
SAMPLING = {
    "greedy": dict(),
    "drawn": dict(temperature=0.8, top_k=20, top_p=0.95, seed=1234),
    # Gives rows up, so the sampler reads the split table itself.
    "too wide": dict(temperature=0.8, top_k=100, top_p=0.95, seed=1234),
}


@unittest.skipUnless(_gpu_present(), "needs a GPU")
class SplitHeadReplyTests(unittest.TestCase):
    """The switch is read when a model loads, so each run is a subprocess."""

    def test_replies_do_not_change(self) -> None:
        with tempfile.TemporaryDirectory(prefix="flyweight-split-") as directory:
            path = Path(directory) / "model-mtp.gguf"
            build_qwen4exp_gguf(
                path,
                Qwen4ExpSpec(hidden=WIDTH, layers=4, expert_intermediate=64, ple_head_dim=512,
                             experts=8, vocabulary=VOCABULARY),
                quantize={"output.weight": GGML_Q8_0, "ffn_gate_exps.weight": GGML_NVFP4,
                          "ffn_up_exps.weight": GGML_NVFP4,
                          "ffn_down_exps.weight": GGML_NVFP4},
                mtp=True)
            replies = []
            for setting in ("1", "0"):
                done = subprocess.run(
                    [sys.executable, "-c", _CHILD.replace("200 << 20", "900 << 20"), str(path),
                     json.dumps(PROMPT), json.dumps(SAMPLING)],
                    env=dict(os.environ, FLYWEIGHT_MTP_ADAPTIVE="0", FLYWEIGHT_MTP_MIN_P="0",
                             FLYWEIGHT_SPLIT_HEAD=setting),
                    capture_output=True, text=True, timeout=300)
                self.assertEqual(done.returncode, 0, done.stderr[-4000:])
                self.assertEqual("word table split" in done.stderr, setting == "1")
                replies.append(json.loads(done.stdout.strip().splitlines()[-1]))
        for case, (tokens, _) in replies[1].items():
            with self.subTest(case):
                self.assertEqual(len(tokens), 48)
                self.assertEqual(replies[0][case][0], tokens)


if __name__ == "__main__":
    unittest.main()
