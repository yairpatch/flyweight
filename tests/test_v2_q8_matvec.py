"""Group-decode matvec kernels against the per-element kernels they replaced.

Every quantized projection has two GPU implementations: a reference that calls
``<type>_value()`` once per weight, and a kernel that quantizes the activation
to 32-value Q8 blocks and dots whole weight groups with DP4A. The second is
what decode actually runs, and nothing else in the suite exercises it -- the
published dense checkpoints are all several GB, so the end-to-end parity check
cannot run here.

The weights are random bytes everywhere except the fp16 super-block scales,
which are written explicitly: an arbitrary 16-bit pattern is NaN or Inf about
one time in sixteen, and a single one poisons the whole row. Every other field
-- 2/3/4/5/6-bit quants, 4/6-bit packed scales, sign selectors, codebook
indices -- decodes any byte pattern to something finite, so randomness there is
legitimate and correctness is agreement between the two decoders, not realism.

The activation is chosen to survive Q8 quantization exactly (integers in
[-127, 127] with a 127 in each block, so the block scale is 1.0), which leaves
float accumulation order as the only source of disagreement.
"""

from __future__ import annotations

import ctypes
import tempfile
import unittest
from pathlib import Path

import numpy as np

from flyweight.v2 import V2Model, V2QwenRuntime, _library

from tests.dense_gguf_fixture import DenseQwenSpec, build_dense_qwen35_gguf


# type -> (super-block bytes, reference kernel, prefix, fp16 scale offsets)
FORMATS = {
    "Q2_K": (84, "q2k_matvec_transposed", "q2k", (80, 82)),
    "Q3_K": (110, "q3k_matvec_transposed", "q3k", (108,)),
    "Q4_K": (144, "q4k_matvec_transposed", "q4k", (0, 2)),
    "Q5_K": (176, "q5k_matvec_transposed", "q5k", (0, 2)),
    "Q6_K": (210, "q6k_matvec_transposed", "q6k", (208,)),
    "IQ2_XXS": (66, "iq2xxs_matvec_transposed", "iq2xxs", (0,)),
    "IQ3_XXS": (98, "iq3xxs_matvec_transposed", "iq3xxs", (0,)),
    "IQ2_S": (82, "iq2s_matvec_transposed", "iq2s", (0,)),
    "IQ2_XS": (74, "iq2xs_matvec_transposed", "iq2xs", (0,)),
}

# The LM head has no Q8 group-decode variant for these; they never carry an
# output projection in the checkpoints that use them.
NO_Q8_LM_HEAD = {"IQ2_S", "IQ2_XS"}

# The 27B hybrid's hidden width: 160 groups, so every warp of a 128-thread
# block has work and leaves a nonzero slot in the block reduction.
COLUMNS = 5120
ROWS = 96

# Rows per launch of the *_q8_matvec_transposed_rows kernels; FLYWEIGHT_Q8_ROWS
# in native/include/flyweight_v2_qwen_kernels.hpp.
Q8_ROW_BATCH = 8
# Row-cap twins FLYWEIGHT_Q8_MATVEC_ROWS emits next to the full-cap kernel.
ROW_CAP_TWINS = (2, 3, 4, 5, 6, 7)

# Formats with a batched multi-row matvec. Prefill dispatches on these; see the
# rows_kernel switch in native/src/v2_mtp_verifier.inc.
BATCHED_ROWS = ("IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ3_XXS")


def _cuda_available() -> bool:
    return bool(V2Model.gpu_info()["available"])


class Q8KernelHarness:
    """Device buffers and raw kernel launches, shared by the cases below.

    Not a TestCase itself so unittest does not collect it, and so the cases
    that mix it in do not inherit each other's tests.
    """

    @classmethod
    def setUpClass(cls):
        if not _cuda_available():
            raise unittest.SkipTest("CUDA is unavailable")
        # An earlier test may have left the process on the CPU backend, which
        # has no tensor-core kernels to launch.
        V2Model.select_backend("auto")
        cls._workspace = tempfile.TemporaryDirectory()
        path = Path(cls._workspace.name) / "tiny.gguf"
        build_dense_qwen35_gguf(path, DenseQwenSpec(layers=2))
        cls._model = V2Model(path)
        # Only to get the kernel module compiled; the buffers below are ours.
        cls._runtime = V2QwenRuntime(cls._model, context_limit=128)
        cls._runtime.prepare()

        cls._lib = _library()
        cls._lib.flyweight_gpu_alloc.argtypes = [
            ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]
        cls._lib.flyweight_gpu_upload_sync.argtypes = [
            ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64]
        cls._lib.flyweight_gpu_download.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        cls._lib.flyweight_gpu_launch_named.argtypes = [
            ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p)]
        cls._lib.flyweight_gpu_stream_sync.argtypes = [ctypes.c_uint64]
        # Without this the 64-bit device pointer is marshalled as a C int and
        # the memset lands somewhere else entirely.
        cls._lib.flyweight_gpu_memset.argtypes = [
            ctypes.c_uint64, ctypes.c_int32, ctypes.c_uint64, ctypes.c_uint64]
        cls._lib.flyweight_gpu_free.argtypes = [ctypes.c_uint64]

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "_runtime"):
            cls._runtime.close()
            cls._model.close()
            cls._workspace.cleanup()

    def _alloc(self, size: int) -> int:
        pointer = ctypes.c_uint64()
        self.assertEqual(
            self._lib.flyweight_gpu_alloc(size, ctypes.byref(pointer)), 0,
            "device allocation failed")
        return pointer.value

    def _launch(self, name: str, grid: int, block: int, args: list,
                grid_y: int = 1) -> None:
        array = (ctypes.c_void_p * len(args))(
            *[ctypes.addressof(value) for value in args])
        self.assertEqual(
            self._lib.flyweight_gpu_launch_named(
                name.encode(), grid, grid_y, block, 0, 0, array),
            0, f"launch failed: {name}")

    def _download(self, pointer: int, count: int) -> np.ndarray:
        out = np.zeros(count, dtype=np.float32)
        self.assertEqual(self._lib.flyweight_gpu_stream_sync(0), 0)
        self.assertEqual(
            self._lib.flyweight_gpu_download(
                out.ctypes.data_as(ctypes.c_void_p), pointer,
                out.nbytes, 0), 0)
        self.assertEqual(self._lib.flyweight_gpu_stream_sync(0), 0)
        return out

    def _packed_weights(self, label: str, size: int, seed: int) -> np.ndarray:
        """Random payload with finite fp16 super-block scales.

        A uniformly random 16-bit word is NaN or Inf roughly one time in
        sixteen (all-ones exponent), and one of those propagates through the
        whole row dot, so the scale fields are written rather than drawn.
        """
        superblock, _, _, scale_offsets = FORMATS[label]
        rng = np.random.default_rng(seed)
        packed = rng.integers(0, 256, size=size, dtype=np.uint8)
        blocks = size // superblock
        for offset in scale_offsets:
            values = rng.uniform(0.01, 0.2, size=blocks).astype(np.float16)
            raw = values.view(np.uint8).reshape(blocks, 2)
            for block in range(blocks):
                base = block * superblock + offset
                packed[base:base + 2] = raw[block]
        return packed

    def _exact_q8_activation(self, seed: int) -> np.ndarray:
        """A vector whose Q8 block quantization is lossless.

        quantize_q8_blocks divides each 32-value block by absmax/127, so a
        block of integers containing a +/-127 round-trips exactly.
        """
        rng = np.random.default_rng(seed)
        vector = rng.integers(-126, 127, size=COLUMNS).astype(np.float32)
        for start in range(0, COLUMNS, 32):
            vector[start] = 127.0
        return vector


class Q80FlatMmqTests(Q8KernelHarness, unittest.TestCase):
    """q80_q8_mmq_k32: the tensor-core MMQ over flat 32-value Q8_0 blocks, for
    rows a multiple of 32 but not of 256 (qwen4exp's 320- and 640-wide
    hyper-connection projections). Against an exact product: the activations
    quantize losslessly, so only fp32 accumulation order separates them."""

    TOKENS = 128
    OUTPUTS = 256
    # The wide MMQ tile the GPU module is built with (qwen_mmq_shape): 128
    # rows x 128 tokens, 512 threads, two staged copies in dynamic shared.
    TILE_ROWS = 128
    TILE_TOKENS = 128
    THREADS = 512
    SHARED = 2 * (TILE_ROWS + TILE_TOKENS) * 9 * 16 + 2 * (TILE_ROWS + TILE_TOKENS) * 4 * 4

    def _run(self, columns: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        blocks = columns // 32
        quants = rng.integers(-127, 128, size=(self.OUTPUTS, blocks, 32)).astype(np.int8)
        scales = rng.uniform(0.01, 0.2, size=(self.OUTPUTS, blocks)).astype(np.float16)
        packed = np.zeros((self.OUTPUTS, blocks, 34), dtype=np.uint8)
        packed[:, :, :2] = scales.view(np.uint8).reshape(self.OUTPUTS, blocks, 2)
        packed[:, :, 2:] = quants.view(np.uint8)
        activation = rng.integers(-126, 127, size=(self.TOKENS, columns)).astype(np.float32)
        activation[:, ::32] = 127.0
        weights_f = (quants.astype(np.float64) * scales.astype(np.float64)[:, :, None]).reshape(
            self.OUTPUTS, columns)
        expected = activation.astype(np.float64) @ weights_f.T

        weights = self._alloc(packed.nbytes)
        self.assertEqual(self._lib.flyweight_gpu_upload_sync(
            weights, packed.ctypes.data_as(ctypes.c_void_p), packed.nbytes), 0)
        source = self._alloc(activation.nbytes)
        self.assertEqual(self._lib.flyweight_gpu_upload_sync(
            source, activation.ctypes.data_as(ctypes.c_void_p), activation.nbytes), 0)
        scale_stride = blocks * 2
        q8 = self._alloc(self.TOKENS * columns)
        q8_scales = self._alloc(self.TOKENS * scale_stride * 2)
        out = self._alloc(self.TOKENS * self.OUTPUTS * 4)
        width = ctypes.c_int32(columns)
        stride = ctypes.c_int32(scale_stride)
        self._launch("quantize_q8_blocks_rows", (columns + 255) // 256, 256,
                     [ctypes.c_uint64(source), ctypes.c_uint64(q8), ctypes.c_uint64(q8_scales),
                      width, stride], grid_y=self.TOKENS)
        args = [ctypes.c_uint64(weights), ctypes.c_uint64(q8), ctypes.c_uint64(q8_scales),
                ctypes.c_uint64(out), width, ctypes.c_int32(self.OUTPUTS),
                ctypes.c_int32(self.TOKENS), stride]
        array = (ctypes.c_void_p * len(args))(*[ctypes.addressof(value) for value in args])
        self.assertEqual(self._lib.flyweight_gpu_launch_named(
            b"q80_q8_mmq_k32", (self.OUTPUTS + self.TILE_ROWS - 1) // self.TILE_ROWS,
            (self.TOKENS + self.TILE_TOKENS - 1) // self.TILE_TOKENS, self.THREADS,
            self.SHARED, 0, array), 0)
        got = self._download(out, self.TOKENS * self.OUTPUTS).reshape(self.TOKENS, self.OUTPUTS)
        scale = np.abs(expected).max()
        self.assertLess(np.abs(got - expected).max() / scale, 1e-5,
                        f"q80_q8_mmq_k32 at {columns} columns")
        for pointer in (weights, source, q8, q8_scales, out):
            self._lib.flyweight_gpu_free(pointer)

    def test_flat_widths_match_the_exact_product(self) -> None:
        for columns, seed in ((320, 1), (640, 2), (96, 3)):
            with self.subTest(columns=columns):
                self._run(columns, seed)


class Q80DenseGemmTests(Q8KernelHarness, unittest.TestCase):
    """q80_q8_gemm and q80_q8_skinny: the dense Q8_0 prefill kernels the
    verifier picks over q80_q8_mmq on the GPU. Against an exact product, as
    above: the activations quantize losslessly, so only fp32 rounding order
    separates them. The shapes leave partial tiles in both directions, so
    rows past the matrix and tokens past the batch are computed from clamped
    copies that must never be stored."""

    GEMM_THREADS = 256
    # 2 stages x (128 weight windows + 128 activation rows) x 144 bytes
    # + 2 x 128 tokens x 8 bytes of scales; Q80_GEMM_STAGE_BYTES.
    GEMM_SHARED = 2 * (128 * 144 + 128 * 144 + 128 * 8)

    def _run(self, name: str, columns: int, outputs: int, tokens: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        blocks = columns // 32
        quants = rng.integers(-128, 128, size=(outputs, blocks, 32)).astype(np.int8)
        scales = rng.uniform(0.01, 0.2, size=(outputs, blocks)).astype(np.float16)
        packed = np.zeros((outputs, blocks, 34), dtype=np.uint8)
        packed[:, :, :2] = scales.view(np.uint8).reshape(outputs, blocks, 2)
        packed[:, :, 2:] = quants.view(np.uint8)
        activation = rng.integers(-126, 127, size=(tokens, columns)).astype(np.float32)
        activation[:, ::32] = 127.0
        weights_f = (quants.astype(np.float64) * scales.astype(np.float64)[:, :, None]).reshape(
            outputs, columns)
        expected = activation.astype(np.float64) @ weights_f.T

        weights = self._alloc(packed.nbytes)
        self.assertEqual(self._lib.flyweight_gpu_upload_sync(
            weights, packed.ctypes.data_as(ctypes.c_void_p), packed.nbytes), 0)
        source = self._alloc(activation.nbytes)
        self.assertEqual(self._lib.flyweight_gpu_upload_sync(
            source, activation.ctypes.data_as(ctypes.c_void_p), activation.nbytes), 0)
        scale_stride = blocks * 2
        q8 = self._alloc(tokens * columns)
        q8_scales = self._alloc(tokens * scale_stride * 2)
        # Poison the output so a missing store cannot pass as a zero.
        out = self._alloc(tokens * outputs * 4)
        self._lib.flyweight_gpu_memset(out, 0xff, tokens * outputs * 4, 0)  # NaN
        width = ctypes.c_int32(columns)
        stride = ctypes.c_int32(scale_stride)
        self._launch("quantize_q8_blocks_rows", (columns + 255) // 256, 256,
                     [ctypes.c_uint64(source), ctypes.c_uint64(q8), ctypes.c_uint64(q8_scales),
                      width, stride], grid_y=tokens)
        args = [ctypes.c_uint64(weights), ctypes.c_uint64(q8), ctypes.c_uint64(q8_scales),
                ctypes.c_uint64(out), width, ctypes.c_int32(outputs),
                ctypes.c_int32(tokens), stride]
        array = (ctypes.c_void_p * len(args))(*[ctypes.addressof(value) for value in args])
        if name == "q80_q8_gemm":
            grid = ((outputs + 127) // 128, (tokens + 127) // 128, 256, self.GEMM_SHARED)
        elif name == "q80_q8_gemm_few":
            grid = ((outputs + 63) // 64, 1, 128, 0)
        else:
            grid = ((outputs + 3) // 4, (tokens + 7) // 8, 256, 0)
        self.assertEqual(self._lib.flyweight_gpu_launch_named(
            name.encode(), *grid, 0, array), 0, name)
        got = self._download(out, tokens * outputs).reshape(tokens, outputs)
        scale = np.abs(expected).max()
        self.assertTrue(np.isfinite(got).all(), f"{name}: an output was never written")
        self.assertLess(np.abs(got - expected).max() / scale, 1e-5,
                        f"{name} at {columns}x{outputs}, {tokens} tokens")
        for pointer in (weights, source, q8, q8_scales, out):
            self._lib.flyweight_gpu_free(pointer)

    def test_gemm_matches_the_exact_product(self) -> None:
        if not self._lib.flyweight_gpu_kernel_available(b"q80_q8_gemm"):
            self.skipTest("q80_q8_gemm needs sm_80")
        # Two steps (K=256), a partial row tile and a partial token tile;
        # then a long K with a full and a partial token tile.
        for columns, outputs, tokens, seed in ((256, 200, 150, 1), (2048, 128, 257, 2),
                                                (768, 300, 33, 3)):
            with self.subTest(columns=columns, outputs=outputs, tokens=tokens):
                self._run("q80_q8_gemm", columns, outputs, tokens, seed)

    def test_few_tokens_match_the_exact_product(self) -> None:
        if not self._lib.flyweight_gpu_kernel_available(b"q80_q8_gemm_few"):
            self.skipTest("q80_q8_gemm_few needs sm_80")
        # Every batch a verify pass can bring, partial row tiles included.
        for tokens in range(1, 9):
            for columns, outputs in ((256, 100), (512, 2048), (2048, 320), (4096, 70)):
                with self.subTest(columns=columns, outputs=outputs, tokens=tokens):
                    self._run("q80_q8_gemm_few", columns, outputs, tokens, tokens)

    def test_few_token_routers_match_the_exact_product(self) -> None:
        if not self._lib.flyweight_gpu_kernel_available(b"f32_matmul_few"):
            self.skipTest("f32_matmul_few is a GPU kernel")
        columns, outputs = 2048, 256
        rng = np.random.default_rng(9)
        matrix = rng.normal(size=(outputs, columns)).astype(np.float32)
        weights = self._alloc(matrix.nbytes)
        self.assertEqual(self._lib.flyweight_gpu_upload_sync(
            weights, matrix.ctypes.data_as(ctypes.c_void_p), matrix.nbytes), 0)
        for tokens in range(1, 9):
            with self.subTest(tokens=tokens):
                vectors = rng.normal(size=(tokens, columns)).astype(np.float32)
                source = self._alloc(vectors.nbytes)
                self.assertEqual(self._lib.flyweight_gpu_upload_sync(
                    source, vectors.ctypes.data_as(ctypes.c_void_p), vectors.nbytes), 0)
                out = self._alloc(8 * outputs * 4)
                self._lib.flyweight_gpu_memset(out, 0xff, 8 * outputs * 4, 0)
                self._launch("f32_matmul_few", outputs, 128, [
                    ctypes.c_uint64(weights), ctypes.c_uint64(source), ctypes.c_uint64(out),
                    ctypes.c_int32(columns), ctypes.c_int32(outputs), ctypes.c_int32(tokens)])
                got = self._download(out, 8 * outputs).reshape(8, outputs)
                expected = vectors.astype(np.float64) @ matrix.astype(np.float64).T
                self.assertLess(np.abs(got[:tokens] - expected).max() / np.abs(expected).max(), 1e-5)
                self.assertTrue(np.isnan(got[tokens:]).all(), "wrote past the batch")
                for pointer in (source, out):
                    self._lib.flyweight_gpu_free(pointer)
        self._lib.flyweight_gpu_free(weights)

    def test_skinny_matches_the_exact_product(self) -> None:
        for columns, outputs, tokens, seed in ((8192, 4, 77, 4), (2048, 6, 9, 5), (288, 1, 16, 6)):
            with self.subTest(columns=columns, outputs=outputs, tokens=tokens):
                self._run("q80_q8_skinny", columns, outputs, tokens, seed)


class DraftStepTests(Q8KernelHarness, unittest.TestCase):
    """The fused steps of a Qwen4 draft against what they compute."""

    def _put(self, data: np.ndarray) -> int:
        pointer = self._alloc(data.nbytes)
        self.assertEqual(self._lib.flyweight_gpu_upload_sync(
            pointer, data.ctypes.data_as(ctypes.c_void_p), data.nbytes), 0)
        self.addCleanup(self._lib.flyweight_gpu_free, pointer)
        return pointer

    def test_pairs_are_the_normed_halves_quantized(self) -> None:
        hc, epsilon = 4, 1e-6
        for hidden in (256, 2048):
            for tokens in (1, 3, 8):
                with self.subTest(hidden=hidden, tokens=tokens):
                    rng = np.random.default_rng(hidden + tokens)
                    embedding = rng.normal(size=(tokens, hidden)).astype(np.float32)
                    streams = rng.normal(size=(tokens, hc, hidden)).astype(np.float32) * 3
                    embedding[:, 32:64] = 0  # an empty block keeps a scale of 1
                    norm_e = rng.uniform(0.5, 2, hidden).astype(np.float32)
                    norm_h = rng.uniform(0.5, 2, (hc, hidden)).astype(np.float32)
                    stride = 2 * hidden // 32 * 2
                    q8 = self._put(np.full((tokens, hc, 2 * hidden), -128, np.int8))
                    # Two halves a block, the second left alone.
                    scales = self._put(np.full((tokens, hc, stride), np.nan, np.float16))
                    self._launch("qwen4_mtp_pair_rows_q8", tokens, 1024, [
                        ctypes.c_uint64(self._put(embedding)), ctypes.c_uint64(self._put(streams)),
                        ctypes.c_uint64(self._put(norm_e)), ctypes.c_uint64(self._put(norm_h)),
                        ctypes.c_uint64(q8), ctypes.c_uint64(scales), ctypes.c_int32(hc),
                        ctypes.c_int32(hidden), ctypes.c_float(epsilon), ctypes.c_int32(stride)])
                    left = embedding / np.sqrt(
                        (embedding.astype(np.float64) ** 2).mean(1, keepdims=True) + epsilon) * norm_e
                    # One rms over a token's whole stream row, not one a stream.
                    right = streams / np.sqrt(
                        (streams.astype(np.float64) ** 2).mean((1, 2), keepdims=True) + epsilon) * norm_h
                    pairs = np.concatenate(
                        [np.repeat(left[:, None], hc, 1), right], 2).reshape(tokens, hc, -1, 32)
                    count = tokens * hc * 2 * hidden
                    got = self._download(q8, count // 4).view(np.int8).reshape(pairs.shape)
                    halves = self._download(scales, tokens * hc * stride // 2).view(
                        np.float16).reshape(tokens, hc, stride)[:, :, :stride // 2]
                    self.assertTrue(np.isfinite(halves).all())
                    largest = np.abs(pairs).max(3)
                    np.testing.assert_allclose(
                        halves, np.where(largest > 0, largest / 127, 1), rtol=2e-3)
                    # Half a step, and the half-precision scale's own rounding.
                    error = np.abs(got * halves[..., None].astype(np.float64) - pairs)
                    self.assertLess((error / (largest[..., None] / 127 + 1e-9)).max(), 0.6)

    def test_two_launches_find_the_top_and_its_probability(self) -> None:
        rng = np.random.default_rng(5)
        cases = {f"random {n}": rng.normal(size=n).astype(np.float32) * 4
                 for n in (96, 1000, 65536, 262144)}
        cases["a tie"] = np.zeros(65536, np.float32)
        cases["a tie"][[40000, 700, 65535]] = 9
        cases["the last"] = np.arange(5000, dtype=np.float32) / 100
        cases["all below zero"] = -100 - rng.random(3000).astype(np.float32)
        cases["with NaN"] = rng.normal(size=4096).astype(np.float32)
        cases["with NaN"][::7] = np.nan
        for name, logits in cases.items():
            with self.subTest(name):
                parts = self._put(np.full(96, 0xffffffff, np.uint32))
                out = self._put(np.full(2, 0xffffffff, np.uint32))
                self._launch("qwen_logits_top_blocks", 32, 256, [
                    ctypes.c_uint64(self._put(logits)), ctypes.c_int32(logits.size),
                    ctypes.c_uint64(parts)])
                self._launch("qwen_logits_top_merge", 1, 32, [
                    ctypes.c_uint64(parts), ctypes.c_int32(32), ctypes.c_uint64(out)])
                got = self._download(out, 2)
                known = logits[~np.isnan(logits)].astype(np.float64)
                self.assertEqual(int(got.view(np.uint32)[0]), int(np.nanargmax(logits)))
                self.assertAlmostEqual(
                    float(got[1]), 1 / np.exp(known - known.max()).sum(), delta=1e-5)


class SwigluFewTests(Q8KernelHarness, unittest.TestCase):
    """q80_q8_swiglu_few_*: gate, up and their product for a verify pass's rows."""

    def test_matches_the_three_launches_bit_for_bit(self) -> None:
        rng = np.random.default_rng(17)
        width, outputs = 2048, 96

        def upload(array: np.ndarray) -> int:
            pointer = self._alloc(array.nbytes)
            self.assertEqual(self._lib.flyweight_gpu_upload_sync(
                pointer, array.ctypes.data_as(ctypes.c_void_p), array.nbytes), 0)
            return pointer

        def values(*args) -> list:
            return [ctypes.c_uint64(v) if v > 0x7FFFFFFF else ctypes.c_int32(v) for v in args]

        def matrix() -> int:
            blocks = outputs * width // 32
            packed = rng.integers(0, 256, size=(blocks, 34), dtype=np.uint8)
            packed[:, :2] = rng.uniform(0.002, 0.01, size=(blocks, 1)).astype(
                np.float16).view(np.uint8)
            return upload(packed)

        gate, up = matrix(), matrix()
        stride = width // 32 * 2
        vectors = upload(rng.integers(-127, 128, size=(8, width)).astype(np.int8))
        scales = upload(rng.uniform(0.002, 0.02, size=(8, stride)).astype(np.float16))
        for rows in range(1, 9):
            with self.subTest(rows=rows):
                pair, expected, fused = (self._alloc(rows * outputs * 4 * n) for n in (2, 1, 1))
                for weights, target in ((gate, pair), (up, pair + rows * outputs * 4)):
                    self._launch("q80_q8_matvec_transposed_rows", outputs, 64, values(
                        weights, vectors, scales, target, width, outputs, rows, stride))
                self._launch("silu_mul", (rows * outputs + 255) // 256, 256,
                             values(pair, expected, rows * outputs))
                kernel = f"q80_q8_swiglu_few_{2 if rows <= 2 else 4 if rows <= 4 else 8}"
                self._launch(kernel, outputs // 2, 256, values(
                    gate, up, vectors, scales, fused, outputs, rows, stride))
                left = self._download(expected, rows * outputs)
                self.assertTrue(np.isfinite(left).all() and np.abs(left).max() > 0)
                np.testing.assert_array_equal(
                    self._download(fused, rows * outputs).view(np.uint32), left.view(np.uint32))


@unittest.skipUnless(_cuda_available(), "CUDA is unavailable")
class BackendSwitchTests(unittest.TestCase):
    def test_gpu_kernels_do_not_outlive_a_switch_to_the_cpu(self) -> None:
        # A process that ran on the GPU keeps its module loaded. On the CPU
        # backend a GPU-only kernel found there would be launched on the host.
        lib = _library()
        self.addCleanup(V2Model.select_backend, "auto")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tiny.gguf"
            build_dense_qwen35_gguf(path, DenseQwenSpec(layers=2))
            for backend, gpu_only in (("auto", 1), ("cpu", 0), ("auto", 1)):
                with self.subTest(backend=backend):
                    V2Model.select_backend(backend)
                    with V2Model(path) as model, V2QwenRuntime(model, context_limit=128) as runtime:
                        runtime.prepare()
                        self.assertEqual(
                            lib.flyweight_gpu_kernel_available(b"f32_matmul_few"), gpu_only)
                        self.assertEqual(
                            lib.flyweight_gpu_kernel_available(b"qwen_f32_matmul_rows"), 1)


class KQuantOneMmqTests(Q8KernelHarness, unittest.TestCase):
    """q4k/q5k_q8_mmq_one: the single-scale k32 tile with the per-group
    minimum folded in, against the _MIN tile it replaces. Same arithmetic up
    to float rounding order (the k16 halves fold into one int32 first)."""

    TOKENS = 200  # one full 128-token tile and a partial one
    COLUMNS = 1024
    OUTPUTS = 320
    # qwen_mmq_shape's wide tile plus the two offset arrays
    # (qwen_mmq_dynamic_shared with offsets).
    TILE_ROWS = 128
    TILE_TOKENS = 128
    THREADS = 512
    SHARED = 2 * (TILE_ROWS + TILE_TOKENS) * 9 * 16 + 2 * 2 * (TILE_ROWS + TILE_TOKENS) * 4 * 4
    # The _MIN tile (kQ8MmqMinRows / kQ8MmqMinTokens / kQ8MmqMinThreads).
    MIN_ROWS = 32
    MIN_TOKENS = 64
    MIN_THREADS = 512

    def _run(self, label: str, seed: int) -> None:
        superblock, _, prefix, _ = FORMATS[label]
        packed = self._packed_weights(label, self.OUTPUTS * self.COLUMNS // 256 * superblock, seed)
        rng = np.random.default_rng(seed)
        activation = rng.uniform(-3.0, 3.0, size=(self.TOKENS, self.COLUMNS)).astype(np.float32)
        weights = self._alloc(packed.nbytes)
        self.assertEqual(self._lib.flyweight_gpu_upload_sync(
            weights, packed.ctypes.data_as(ctypes.c_void_p), packed.nbytes), 0)
        source = self._alloc(activation.nbytes)
        self.assertEqual(self._lib.flyweight_gpu_upload_sync(
            source, activation.ctypes.data_as(ctypes.c_void_p), activation.nbytes), 0)
        scale_stride = self.COLUMNS // 32 * 2
        q8 = self._alloc(self.TOKENS * self.COLUMNS)
        q8_scales = self._alloc(self.TOKENS * scale_stride * 2)
        self._launch("quantize_q8_blocks_rows", (self.COLUMNS + 255) // 256, 256,
                     [ctypes.c_uint64(source), ctypes.c_uint64(q8), ctypes.c_uint64(q8_scales),
                      ctypes.c_int32(self.COLUMNS), ctypes.c_int32(scale_stride)],
                     grid_y=self.TOKENS)
        results = {}
        for name, rows, tokens, threads, shared in (
                (f"{prefix}_q8_mmq", self.MIN_ROWS, self.MIN_TOKENS, self.MIN_THREADS, 0),
                (f"{prefix}_q8_mmq_one", self.TILE_ROWS, self.TILE_TOKENS, self.THREADS, self.SHARED)):
            out = self._alloc(self.TOKENS * self.OUTPUTS * 4)
            args = [ctypes.c_uint64(weights), ctypes.c_uint64(q8), ctypes.c_uint64(q8_scales),
                    ctypes.c_uint64(out), ctypes.c_int32(self.COLUMNS), ctypes.c_int32(self.OUTPUTS),
                    ctypes.c_int32(self.TOKENS), ctypes.c_int32(scale_stride)]
            array = (ctypes.c_void_p * len(args))(*[ctypes.addressof(value) for value in args])
            self.assertEqual(self._lib.flyweight_gpu_launch_named(
                name.encode(), (self.OUTPUTS + rows - 1) // rows,
                (self.TOKENS + tokens - 1) // tokens, threads, shared, 0, array), 0, name)
            results[name] = self._download(out, self.TOKENS * self.OUTPUTS)
            self._lib.flyweight_gpu_free(out)
        reference, got = results[f"{prefix}_q8_mmq"], results[f"{prefix}_q8_mmq_one"]
        self.assertTrue(np.isfinite(reference).all())
        self.assertLess(np.abs(got - reference).max() / np.abs(reference).max(), 1e-5,
                        f"{prefix}_q8_mmq_one against the _MIN tile")
        for pointer in (weights, source, q8, q8_scales):
            self._lib.flyweight_gpu_free(pointer)

    def test_matches_the_min_tile(self) -> None:
        for label, seed in (("Q4_K", 11), ("Q5_K", 12)):
            with self.subTest(label=label):
                self._run(label, seed)


class RoutedWideMmqTests(Q8KernelHarness, unittest.TestCase):
    """The 128-token routed MMQ tile (`_w`) against the 32-token one, over the
    mixed block table prefill builds (flyweight_v2_moe_align.hpp,
    align_blocks_mixed): an expert's routes fill whole 128-token blocks, one
    more when at least 65 are left, the rest 32-token blocks. Q8_0 experts so
    the exact product is the reference; the two tiles must agree bit for bit."""

    TOKENS = 128
    TOP_K = 4
    COLUMNS = 256
    OUTPUTS = 256
    COUNTS = (5, 70, 160, 277)  # one expert per regime: narrow, wide, split, both

    @staticmethod
    def _table(experts_of, counts, wide_min):
        """(block_experts, sorted_routes, wide_blocks) as align_blocks_mixed
        lays them out."""
        wide_count = [c - c % 128 + (c % 128 if wide_min and c % 128 >= wide_min else 0)
                      if wide_min else 0 for c in counts]
        by_expert = [[r for r, e in enumerate(experts_of) if e == x] for x in range(len(counts))]
        block_experts, sorted_routes = [], []
        for size, part in ((128, lambda x: by_expert[x][:wide_count[x]]),
                           (32, lambda x: by_expert[x][wide_count[x]:])):
            for expert in range(len(counts)):
                routes = part(expert)
                blocks = (len(routes) + size - 1) // size
                block_experts += [expert] * blocks
                sorted_routes += routes + [-1] * (blocks * size - len(routes))
            if size == 128:
                wide_blocks = len(block_experts)
        return block_experts, sorted_routes, wide_blocks

    def test_wide_tile_matches_narrow_and_exact(self) -> None:
        rng = np.random.default_rng(7)
        experts = len(self.COUNTS)
        blocks = self.COLUMNS // 32
        quants = rng.integers(-127, 128, size=(experts, self.OUTPUTS, blocks, 32)).astype(np.int8)
        scales = rng.uniform(0.01, 0.2, size=(experts, self.OUTPUTS, blocks)).astype(np.float16)
        packed = np.zeros((experts, self.OUTPUTS, blocks, 34), dtype=np.uint8)
        packed[..., :2] = scales.view(np.uint8).reshape(experts, self.OUTPUTS, blocks, 2)
        packed[..., 2:] = quants.view(np.uint8)
        activation = rng.integers(-126, 127, size=(self.TOKENS, self.COLUMNS)).astype(np.float32)
        activation[:, ::32] = 127.0
        weights_f = (quants.astype(np.float64) * scales.astype(np.float64)[..., None]).reshape(
            experts, self.OUTPUTS, self.COLUMNS)
        experts_of = rng.permutation(np.repeat(np.arange(experts), self.COUNTS)).tolist()
        self.assertEqual(len(experts_of), self.TOKENS * self.TOP_K)

        expert_bytes = packed[0].nbytes
        weights = self._alloc(packed.nbytes)
        self.assertEqual(self._lib.flyweight_gpu_upload_sync(
            weights, packed.ctypes.data_as(ctypes.c_void_p), packed.nbytes), 0)
        pointers = np.array([weights + e * expert_bytes for e in range(experts)], dtype=np.uint64)
        table = self._alloc(pointers.nbytes)
        self.assertEqual(self._lib.flyweight_gpu_upload_sync(
            table, pointers.ctypes.data_as(ctypes.c_void_p), pointers.nbytes), 0)
        source = self._alloc(activation.nbytes)
        self.assertEqual(self._lib.flyweight_gpu_upload_sync(
            source, activation.ctypes.data_as(ctypes.c_void_p), activation.nbytes), 0)
        scale_stride = blocks * 2
        q8 = self._alloc(self.TOKENS * self.COLUMNS)
        q8_scales = self._alloc(self.TOKENS * scale_stride * 2)
        self._launch("quantize_q8_blocks_rows", (self.COLUMNS + 255) // 256, 256,
                     [ctypes.c_uint64(source), ctypes.c_uint64(q8), ctypes.c_uint64(q8_scales),
                      ctypes.c_int32(self.COLUMNS), ctypes.c_int32(scale_stride)],
                     grid_y=self.TOKENS)
        allocated = [weights, table, source, q8, q8_scales]

        def run(wide_min):
            block_experts, sorted_routes, wide_blocks = self._table(
                experts_of, self.COUNTS, wide_min)
            be = np.array(block_experts, dtype=np.int32)
            sr = np.array(sorted_routes, dtype=np.int32)
            be_dev, sr_dev = self._alloc(be.nbytes), self._alloc(sr.nbytes)
            out = self._alloc(sr.size * self.OUTPUTS * 4)
            allocated.extend((be_dev, sr_dev, out))
            for pointer, array in ((be_dev, be), (sr_dev, sr)):
                self.assertEqual(self._lib.flyweight_gpu_upload_sync(
                    pointer, array.ctypes.data_as(ctypes.c_void_p), array.nbytes), 0)
            wide_slots = wide_blocks * 128
            for name, first, count, slot in (
                    ("q80_q8_mmq_routed_w", 0, wide_blocks, 0),
                    ("q80_q8_mmq_routed", wide_blocks, len(block_experts) - wide_blocks,
                     wide_slots)):
                if not count:
                    continue
                self._launch(name, self.OUTPUTS // 128, 256,
                             [ctypes.c_uint64(table), ctypes.c_uint64(be_dev + 4 * first),
                              ctypes.c_uint64(sr_dev + 4 * slot), ctypes.c_uint64(q8),
                              ctypes.c_uint64(q8_scales), ctypes.c_uint64(out + 4 * slot * self.OUTPUTS),
                              ctypes.c_int32(self.COLUMNS), ctypes.c_int32(self.OUTPUTS),
                              ctypes.c_int32(self.TOP_K), ctypes.c_int32(scale_stride),
                              ctypes.c_int32(count), ctypes.c_uint64(0)],
                             grid_y=count)
            got = self._download(out, sr.size * self.OUTPUTS).reshape(sr.size, self.OUTPUTS)
            by_route = {int(r): got[i] for i, r in enumerate(sorted_routes) if r >= 0}
            return by_route, wide_blocks

        narrow, none_wide = run(0)
        mixed, wide_blocks = run(65)
        self.assertEqual(none_wide, 0)
        self.assertEqual(wide_blocks, 0 + 1 + 1 + 2)  # 70 -> 1, 160 -> 1 (+32s), 277 -> 2 (+21)
        self.assertEqual(sorted(mixed), list(range(self.TOKENS * self.TOP_K)))
        scale = 0.0
        worst = 0.0
        for route, expert in enumerate(experts_of):
            expected = weights_f[expert] @ activation[route // self.TOP_K].astype(np.float64)
            scale = max(scale, np.abs(expected).max())
            worst = max(worst, np.abs(mixed[route] - expected).max())
            np.testing.assert_array_equal(mixed[route], narrow[route])
        self.assertLess(worst / scale, 1e-5)
        for pointer in allocated:
            self._lib.flyweight_gpu_free(pointer)

    def test_nvfp4_tiles_with_expert_scales(self) -> None:
        """NVFP4 (type 40) on both tiles, each expert with its own
        weight_scale_2, against the exact product. Integer activations with
        127 in every 32-wide group make the Q8 rounding exact, so what is left
        is the decode, the expert's factor and float accumulation."""
        rng = np.random.default_rng(40)
        experts = len(self.COUNTS)
        blocks = self.COLUMNS // 64
        codes = rng.integers(0, 16, size=(experts, self.OUTPUTS, blocks, 64))
        # Positive finite UE4M3 scales, exponent 1..14 (2^-6 .. 2^7).
        scale_bits = (rng.integers(1, 15, size=(experts, self.OUTPUTS, blocks, 4)) << 3) \
            | rng.integers(0, 8, size=(experts, self.OUTPUTS, blocks, 4))
        packed = np.zeros((experts, self.OUTPUTS, blocks, 36), dtype=np.uint8)
        packed[..., :4] = scale_bits.astype(np.uint8)
        for sub in range(4):
            low = codes[..., sub * 16:sub * 16 + 8]
            high = codes[..., sub * 16 + 8:sub * 16 + 16]
            packed[..., 4 + sub * 8:12 + sub * 8] = (low | (high << 4)).astype(np.uint8)
        e2m1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
        exponent, mantissa = scale_bits >> 3, scale_bits & 7
        sub_scale = np.ldexp(1.0 + mantissa / 8.0, exponent - 7)
        values = e2m1[codes] * np.repeat(sub_scale, 16, axis=-1)
        expert_scale = np.array([0.25, 2.0, 0.5, 4.0], dtype=np.float32)
        weights_f = values.reshape(experts, self.OUTPUTS, self.COLUMNS) \
            * expert_scale.astype(np.float64)[:, None, None]
        activation = rng.integers(-126, 127, size=(self.TOKENS, self.COLUMNS)).astype(np.float32)
        activation[:, ::32] = 127.0
        experts_of = rng.permutation(np.repeat(np.arange(experts), self.COUNTS)).tolist()

        allocated = []

        def upload(array) -> int:
            pointer = self._alloc(array.nbytes)
            allocated.append(pointer)
            self.assertEqual(self._lib.flyweight_gpu_upload_sync(
                pointer, array.ctypes.data_as(ctypes.c_void_p), array.nbytes), 0)
            return pointer

        weights = upload(packed)
        expert_bytes = packed[0].nbytes
        table = upload(np.array([weights + e * expert_bytes for e in range(experts)],
                                dtype=np.uint64))
        scales_dev = upload(expert_scale)
        source = upload(activation)
        scale_stride = (self.COLUMNS // 32) * 2
        q8 = self._alloc(self.TOKENS * self.COLUMNS)
        q8_scales = self._alloc(self.TOKENS * scale_stride * 2)
        allocated += [q8, q8_scales]
        self._launch("quantize_q8_blocks_rows", (self.COLUMNS + 255) // 256, 256,
                     [ctypes.c_uint64(source), ctypes.c_uint64(q8), ctypes.c_uint64(q8_scales),
                      ctypes.c_int32(self.COLUMNS), ctypes.c_int32(scale_stride)],
                     grid_y=self.TOKENS)

        def run(wide_min):
            block_experts, sorted_routes, wide_blocks = self._table(
                experts_of, self.COUNTS, wide_min)
            be_dev = upload(np.array(block_experts, dtype=np.int32))
            sr = np.array(sorted_routes, dtype=np.int32)
            sr_dev = upload(sr)
            out = self._alloc(sr.size * self.OUTPUTS * 4)
            allocated.append(out)
            for name, first, count, slot in (
                    ("nvfp4_q8_mmq_routed_w", 0, wide_blocks, 0),
                    ("nvfp4_q8_mmq_routed", wide_blocks, len(block_experts) - wide_blocks,
                     wide_blocks * 128)):
                if not count:
                    continue
                self._launch(name, self.OUTPUTS // 128, 256,
                             [ctypes.c_uint64(table), ctypes.c_uint64(be_dev + 4 * first),
                              ctypes.c_uint64(sr_dev + 4 * slot), ctypes.c_uint64(q8),
                              ctypes.c_uint64(q8_scales), ctypes.c_uint64(out + 4 * slot * self.OUTPUTS),
                              ctypes.c_int32(self.COLUMNS), ctypes.c_int32(self.OUTPUTS),
                              ctypes.c_int32(self.TOP_K), ctypes.c_int32(scale_stride),
                              ctypes.c_int32(count), ctypes.c_uint64(scales_dev)],
                             grid_y=count)
            got = self._download(out, sr.size * self.OUTPUTS).reshape(sr.size, self.OUTPUTS)
            return {int(r): got[i] for i, r in enumerate(sorted_routes) if r >= 0}, wide_blocks

        narrow, none_wide = run(0)
        mixed, wide_blocks = run(65)
        self.assertEqual(none_wide, 0)
        self.assertGreater(wide_blocks, 0)
        self.assertEqual(sorted(mixed), list(range(self.TOKENS * self.TOP_K)))
        scale = worst = 0.0
        for route, expert in enumerate(experts_of):
            expected = weights_f[expert] @ activation[route // self.TOP_K].astype(np.float64)
            scale = max(scale, np.abs(expected).max())
            worst = max(worst, np.abs(mixed[route] - expected).max(),
                        np.abs(narrow[route] - expected).max())
        self.assertLess(worst / scale, 1e-5)
        for pointer in allocated:
            self._lib.flyweight_gpu_free(pointer)


class Q8MatvecParityTests(Q8KernelHarness, unittest.TestCase):
    """Each group-decode kernel must agree with its per-element reference."""

    def _run_format(self, label: str, seed: int):
        superblock, reference_kernel, prefix, _ = FORMATS[label]
        weight_bytes = (COLUMNS // 256) * ROWS * superblock

        packed = self._packed_weights(label, weight_bytes, seed)
        activation = self._exact_q8_activation(seed)

        weights = self._alloc(weight_bytes)
        self.assertEqual(self._lib.flyweight_gpu_upload_sync(
            weights, packed.ctypes.data_as(ctypes.c_void_p), weight_bytes), 0)
        vector_f32 = self._alloc(COLUMNS * 4)
        self.assertEqual(self._lib.flyweight_gpu_upload_sync(
            vector_f32, activation.ctypes.data_as(ctypes.c_void_p),
            COLUMNS * 4), 0)
        quantized = self._alloc(COLUMNS)
        scales = self._alloc((COLUMNS // 32) * 2)
        reference_out = self._alloc(ROWS * 4)
        group_out = self._alloc(ROWS * 4)

        columns = ctypes.c_int32(COLUMNS)
        rows = ctypes.c_int32(ROWS)
        packed_ptr = ctypes.c_uint64(weights)
        f32_ptr = ctypes.c_uint64(vector_f32)
        q8_ptr = ctypes.c_uint64(quantized)
        scale_ptr = ctypes.c_uint64(scales)

        # Reference: one block per row, a decode call per weight.
        self._launch(reference_kernel, ROWS, 256,
                     [packed_ptr, f32_ptr, ctypes.c_uint64(reference_out),
                      columns, rows])
        expected = self._download(reference_out, ROWS)

        self._launch("quantize_q8_blocks", (COLUMNS + 31) // 32, 32,
                     [f32_ptr, q8_ptr, scale_ptr, columns])
        self._launch(f"{prefix}_q8_matvec_transposed_warp", ROWS, 128,
                     [packed_ptr, q8_ptr, scale_ptr,
                      ctypes.c_uint64(group_out), columns, rows])
        actual = self._download(group_out, ROWS)
        return expected, actual

    def test_group_decode_matches_per_element_reference(self):
        for index, label in enumerate(FORMATS):
            with self.subTest(quantization=label):
                expected, actual = self._run_format(label, seed=11 + index)
                self.assertTrue(
                    np.isfinite(actual).all(), f"{label} produced non-finite output")
                # Both sides sum the same products; only the order differs, so
                # the tolerance covers float reassociation, not decode error.
                scale = max(1.0, float(np.abs(expected).max()))
                np.testing.assert_allclose(
                    actual, expected, rtol=2e-3, atol=2e-3 * scale,
                    err_msg=f"{label} group decode disagrees with per-element decode")

    def test_reference_output_is_not_degenerate(self):
        """Guard the guard: a kernel returning zeros would pass a loose compare."""
        expected, _ = self._run_format("Q4_K", seed=5)
        self.assertGreater(float(np.abs(expected).max()), 1e-3)
        self.assertGreater(int(np.count_nonzero(expected)), ROWS // 2)

    def test_lm_head_argmax_matches_matvec(self):
        """The fused LM head must pick the row the matvec's maximum names."""
        for index, label in enumerate(FORMATS):
            if label in NO_Q8_LM_HEAD:
                continue
            with self.subTest(quantization=label):
                superblock, _, prefix, _ = FORMATS[label]
                weight_bytes = (COLUMNS // 256) * ROWS * superblock
                packed = self._packed_weights(label, weight_bytes, 29 + index)
                activation = self._exact_q8_activation(29 + index)

                weights = self._alloc(weight_bytes)
                self._lib.flyweight_gpu_upload_sync(
                    weights, packed.ctypes.data_as(ctypes.c_void_p), weight_bytes)
                vector_f32 = self._alloc(COLUMNS * 4)
                self._lib.flyweight_gpu_upload_sync(
                    vector_f32, activation.ctypes.data_as(ctypes.c_void_p),
                    COLUMNS * 4)
                quantized = self._alloc(COLUMNS)
                scales = self._alloc((COLUMNS // 32) * 2)
                logits = self._alloc(ROWS * 4)
                winner = self._alloc(8)

                columns = ctypes.c_int32(COLUMNS)
                rows = ctypes.c_int32(ROWS)
                packed_ptr = ctypes.c_uint64(weights)
                f32_ptr = ctypes.c_uint64(vector_f32)
                q8_ptr = ctypes.c_uint64(quantized)
                scale_ptr = ctypes.c_uint64(scales)

                self._launch("quantize_q8_blocks", (COLUMNS + 31) // 32, 32,
                             [f32_ptr, q8_ptr, scale_ptr, columns])
                self._launch(f"{prefix}_q8_matvec_transposed_warp", ROWS, 128,
                             [packed_ptr, q8_ptr, scale_ptr,
                              ctypes.c_uint64(logits), columns, rows])
                projected = self._download(logits, ROWS)

                self.assertEqual(self._lib.flyweight_gpu_memset(winner, 0, 8, 0), 0)
                self._launch(f"{prefix}_q8_lm_head_argmax_warp",
                             (ROWS + 7) // 8, 256,
                             [packed_ptr, q8_ptr, scale_ptr,
                              ctypes.c_uint64(winner), columns, rows])
                self.assertEqual(self._lib.flyweight_gpu_stream_sync(0), 0)
                packed_winner = ctypes.c_uint64()
                self.assertEqual(self._lib.flyweight_gpu_download(
                    ctypes.byref(packed_winner), winner, 8, 0), 0)
                self.assertEqual(self._lib.flyweight_gpu_stream_sync(0), 0)
                # The kernels pack ~row in the low word, matching decode's
                # 0xffffffff - value unpacking.
                chosen = 0xFFFFFFFF - (packed_winner.value & 0xFFFFFFFF)
                self.assertEqual(
                    chosen, int(np.argmax(projected)),
                    f"{label} LM head chose a different row than the matvec")


class BatchedRowsTests(Q8KernelHarness, unittest.TestCase):
    """The batched matvecs must match the single-row ones they replace.

    Prefill runs a batch of token rows through one weight matrix.
    ``<prefix>_q8_matvec_transposed_rows`` decodes each weight group once and
    dots it against every row, so unlike the single-row kernel it reads the
    matrix once per launch rather than once per row -- the whole point, and also
    the only place a row-indexing mistake can hide, since row 0 is laid out
    identically either way and would pass on its own.

    The scale rows are deliberately on the padded stride the runtime uses
    (float-sized, though the values are halves): a kernel that ignored
    ``scale_stride`` and packed the rows tightly would still get row 0 right.
    """

    def _single_row_reference(self, label: str, packed_ptr,
                              activations: np.ndarray, batch: int) -> np.ndarray:
        """Per-row quantize + single-row matvec, the path being replaced."""
        prefix = FORMATS[label][2]
        expected = np.zeros((batch, ROWS), dtype=np.float32)
        columns = ctypes.c_int32(COLUMNS)
        rows = ctypes.c_int32(ROWS)
        for row in range(batch):
            vector_f32 = self._alloc(COLUMNS * 4)
            contiguous = np.ascontiguousarray(activations[row])
            self.assertEqual(self._lib.flyweight_gpu_upload_sync(
                vector_f32, contiguous.ctypes.data_as(ctypes.c_void_p),
                COLUMNS * 4), 0)
            quantized = self._alloc(COLUMNS)
            scales = self._alloc((COLUMNS // 32) * 2)
            output = self._alloc(ROWS * 4)
            self._launch("quantize_q8_blocks", (COLUMNS + 31) // 32, 32,
                         [ctypes.c_uint64(vector_f32), ctypes.c_uint64(quantized),
                          ctypes.c_uint64(scales), columns])
            self._launch(f"{prefix}_q8_matvec_transposed_warp", ROWS, 128,
                         [packed_ptr, ctypes.c_uint64(quantized),
                          ctypes.c_uint64(scales), ctypes.c_uint64(output),
                          columns, rows])
            expected[row] = self._download(output, ROWS)
        return expected

    def _upload_weights(self, label: str, seed: int):
        superblock = FORMATS[label][0]
        weight_bytes = (COLUMNS // 256) * ROWS * superblock
        packed = self._packed_weights(label, weight_bytes, seed)
        weights = self._alloc(weight_bytes)
        self.assertEqual(self._lib.flyweight_gpu_upload_sync(
            weights, packed.ctypes.data_as(ctypes.c_void_p), weight_bytes), 0)
        return ctypes.c_uint64(weights)

    def test_batched_rows_match_single_row_kernel(self):
        for index, label in enumerate(BATCHED_ROWS):
            prefix = FORMATS[label][2]
            packed_ptr = self._upload_weights(label, seed=41 + index)
            # 1 and the full batch are the edges; 3 leaves the tail of the
            # unrolled row loop predicated off, which is where an unpredicated
            # accumulator would read another row's activations. 2..7 also
            # fill each row-cap twin exactly.
            for batch in (1, 2, 3, 4, 5, 6, 7, Q8_ROW_BATCH):
                with self.subTest(quantization=label, batch=batch):
                    activations = np.stack([
                        self._exact_q8_activation(41 + row)
                        for row in range(batch)])
                    expected = self._single_row_reference(
                        label, packed_ptr, activations, batch)

                    # Halves per scale row: the runtime lays these out on a
                    # float-sized stride even though the kernels write __half.
                    scale_stride = (COLUMNS // 32) * 2
                    vectors_f32 = self._alloc(batch * COLUMNS * 4)
                    flat = np.ascontiguousarray(activations.reshape(-1))
                    self.assertEqual(self._lib.flyweight_gpu_upload_sync(
                        vectors_f32, flat.ctypes.data_as(ctypes.c_void_p),
                        batch * COLUMNS * 4), 0)
                    quantized = self._alloc(batch * COLUMNS)
                    scales = self._alloc(batch * scale_stride * 2)
                    output = self._alloc(batch * ROWS * 4)

                    columns = ctypes.c_int32(COLUMNS)
                    rows = ctypes.c_int32(ROWS)
                    count = ctypes.c_int32(batch)
                    stride = ctypes.c_int32(scale_stride)
                    q8_ptr = ctypes.c_uint64(quantized)
                    scale_ptr = ctypes.c_uint64(scales)

                    self._launch(
                        "quantize_q8_blocks_rows", (COLUMNS + 31) // 32, 32,
                        [ctypes.c_uint64(vectors_f32), q8_ptr, scale_ptr,
                         columns, stride], grid_y=batch)
                    # The full-cap kernel and every row-cap twin that holds
                    # this batch, at each block width qwen_q8_matvec_block can
                    # pick. Below 128 threads the block has fewer than four
                    # warps, and a reduction that reads four warp slots picks
                    # up whatever an earlier block left in shared memory.
                    kernels = [f"{prefix}_q8_matvec_transposed_rows"] + [
                        f"{prefix}_q8_matvec_transposed_rows_r{cap}"
                        for cap in ROW_CAP_TWINS if batch <= cap]
                    scale = max(1.0, float(np.abs(expected).max()))
                    for kernel in kernels:
                        # 128 first: it fills all four warp slots, so a
                        # narrower launch that reads four finds stale data.
                        for threads in (128, 96, 64):
                            # Unwritten outputs read as 3.4e38, not 0.
                            self.assertEqual(self._lib.flyweight_gpu_memset(
                                output, 0x7f, batch * ROWS * 4, 0), 0)
                            self._launch(
                                kernel, ROWS, threads,
                                [packed_ptr, q8_ptr, scale_ptr,
                                 ctypes.c_uint64(output),
                                 columns, rows, count, stride])
                            actual = self._download(
                                output, batch * ROWS).reshape(batch, ROWS)
                            self.assertTrue(
                                np.isfinite(actual).all(),
                                f"{kernel} at {threads} threads produced "
                                "non-finite output")
                            # Both kernels sum the same products in the same
                            # order; only the final scale multiply is
                            # reassociated.
                            np.testing.assert_allclose(
                                actual, expected, rtol=2e-4, atol=2e-4 * scale,
                                err_msg=f"{kernel} at {threads} threads "
                                        "disagrees with the single-row kernel")

    def test_reference_rows_are_distinct(self):
        """Guard the guard: identical rows would pass any row-indexing bug."""
        for index, label in enumerate(BATCHED_ROWS):
            with self.subTest(quantization=label):
                packed_ptr = self._upload_weights(label, seed=41 + index)
                activations = np.stack([
                    self._exact_q8_activation(41 + row) for row in range(3)])
                expected = self._single_row_reference(
                    label, packed_ptr, activations, 3)
                for row in range(1, 3):
                    self.assertGreater(
                        float(np.abs(expected[row] - expected[0]).max()), 1e-3,
                        "reference rows are too similar to detect a mix-up")


# The rows LM head variants FLYWEIGHT_Q8_LM_HEAD_ROWS emits, by row cap.
LM_HEAD_ROWS_VARIANTS = (("_rows_r2", 2), ("_rows_r4", 4), ("_rows", 9))


def _unpack_winner(packed: int) -> tuple[int, float]:
    """(vocab row, logit) from the LM heads' ordered-float << 32 | ~row word."""
    row = 0xFFFFFFFF - (packed & 0xFFFFFFFF)
    ordered = packed >> 32
    bits = ordered ^ 0x80000000 if ordered & 0x80000000 else (~ordered) & 0xFFFFFFFF
    return row, float(np.array([bits], dtype=np.uint32).view(np.float32)[0])


class BatchedLmHeadTests(Q8KernelHarness, unittest.TestCase):
    """MTP verification's LM head: one pass over the table for every row.

    ``<prefix>_q8_lm_head_argmax_warp_rows*`` decodes each weight group once and
    dots it against up to nine activation rows, writing row r's packed argmax
    to winners[r]. Each row must name the vocab row the single-row matvec's
    maximum names, with the same logit up to summation order. Covers both the
    symmetric decode and the asymmetric K-quants' activation-sum path, and
    ROWS=96 spreads the vocab over twelve blocks, so the cross-block atomicMax
    is exercised too.
    """

    # Borrowed rather than inherited, so BatchedRowsTests' own cases do not
    # run a second time under this class.
    _single_row_reference = BatchedRowsTests._single_row_reference
    _upload_weights = BatchedRowsTests._upload_weights

    def test_batched_lm_head_matches_single_row_matvec(self):
        for index, label in enumerate(FORMATS):
            if label in NO_Q8_LM_HEAD:
                continue
            prefix = FORMATS[label][2]
            packed_ptr = self._upload_weights(label, seed=61 + index)
            for batch in (1, 2, 3, 4, 5, 9):
                with self.subTest(quantization=label, batch=batch):
                    activations = np.stack([
                        self._exact_q8_activation(61 + row)
                        for row in range(batch)])
                    expected = self._single_row_reference(
                        label, packed_ptr, activations, batch)
                    scale_stride = (COLUMNS // 32) * 2
                    vectors_f32 = self._alloc(batch * COLUMNS * 4)
                    flat = np.ascontiguousarray(activations.reshape(-1))
                    self.assertEqual(self._lib.flyweight_gpu_upload_sync(
                        vectors_f32, flat.ctypes.data_as(ctypes.c_void_p),
                        batch * COLUMNS * 4), 0)
                    quantized = self._alloc(batch * COLUMNS)
                    scales = self._alloc(batch * scale_stride * 2)
                    winners = self._alloc(9 * 8)
                    scores = self._alloc(batch * ROWS * 4)
                    stride = ctypes.c_int32(scale_stride)
                    q8_ptr = ctypes.c_uint64(quantized)
                    scale_ptr = ctypes.c_uint64(scales)
                    self._launch(
                        "quantize_q8_blocks_rows", (COLUMNS + 255) // 256, 256,
                        [ctypes.c_uint64(vectors_f32), q8_ptr, scale_ptr,
                         ctypes.c_int32(COLUMNS), stride], grid_y=batch)
                    for suffix, cap in LM_HEAD_ROWS_VARIANTS:
                        if batch > cap:
                            continue
                        kernel = f"{prefix}_q8_lm_head_argmax_warp{suffix}"
                        self.assertEqual(self._lib.flyweight_gpu_memset(
                            winners, 0, 9 * 8, 0), 0)
                        self._launch(
                            kernel, (ROWS + 7) // 8, 256,
                            [packed_ptr, q8_ptr, scale_ptr,
                             ctypes.c_uint64(winners), ctypes.c_int32(COLUMNS),
                             ctypes.c_int32(ROWS), ctypes.c_int32(batch), stride,
                             ctypes.c_uint64(0)])
                        self.assertEqual(self._lib.flyweight_gpu_stream_sync(0), 0)
                        packed = (ctypes.c_uint64 * 9)()
                        self.assertEqual(self._lib.flyweight_gpu_download(
                            packed, winners, 9 * 8, 0), 0)
                        self.assertEqual(self._lib.flyweight_gpu_stream_sync(0), 0)
                        for row in range(batch):
                            chosen, logit = _unpack_winner(packed[row])
                            self.assertEqual(
                                chosen, int(np.argmax(expected[row])),
                                f"{kernel} row {row} chose another vocab row")
                            best = float(expected[row].max())
                            self.assertAlmostEqual(
                                logit, best, delta=2e-4 * max(1.0, abs(best)),
                                msg=f"{kernel} row {row} logit")
                        # Rows past the batch stay untouched.
                        for row in range(batch, 9):
                            self.assertEqual(packed[row], 0,
                                             f"{kernel} wrote past the batch")
                        # Asked for the scores as well, it keeps every one and
                        # picks the same winners.
                        self._launch(
                            kernel, (ROWS + 7) // 8, 256,
                            [packed_ptr, q8_ptr, scale_ptr,
                             ctypes.c_uint64(winners), ctypes.c_int32(COLUMNS),
                             ctypes.c_int32(ROWS), ctypes.c_int32(batch), stride,
                             ctypes.c_uint64(scores)])
                        kept = self._download(scores, batch * ROWS).reshape(batch, ROWS)
                        np.testing.assert_allclose(
                            kept, expected.reshape(batch, ROWS), rtol=2e-4,
                            # Small scores are what is left of large terms.
                            atol=1e-6 * float(np.abs(expected).max()),
                            err_msg=f"{kernel} scores")
                        again = (ctypes.c_uint64 * 9)()
                        self.assertEqual(self._lib.flyweight_gpu_download(
                            again, winners, 9 * 8, 0), 0)
                        self.assertEqual(self._lib.flyweight_gpu_stream_sync(0), 0)
                        self.assertEqual(list(again), list(packed), kernel)
                        for row in range(batch):
                            self.assertEqual(
                                _unpack_winner(packed[row])[1], float(kept[row].max()),
                                f"{kernel} row {row} kept another score than it picked by")


if __name__ == "__main__":
    unittest.main()


class GroupedExpertQ8Tests(Q8KernelHarness, unittest.TestCase):
    """The Q8-activation grouped expert kernels must match the float ones.

    ``<format>_q8_grouped_swiglu`` and ``_q8_grouped_down`` replaced the
    float grouped kernels for K-quant and codebook expert stacks in decode and in the rows
    forward (MTP verify). Each serves both callers -- decode with no counts (one
    activation row shared by every expert) and the rows forward with per-token
    counts -- so both modes are checked, against an activation whose Q8 blocks
    are lossless: only summation order separates the two paths.
    """

    EXPERT_FORMATS = ("Q4_K", "Q5_K", "Q6_K", "IQ2_XXS", "IQ3_XXS", "IQ2_S", "IQ2_XS")
    EXPERTS = 3

    def _expert_weights(self, label: str, seed: int) -> list:
        superblock = FORMATS[label][0]
        size = (COLUMNS // 256) * ROWS * superblock
        pointers = []
        for expert in range(self.EXPERTS):
            packed = self._packed_weights(label, size, seed + expert)
            device = self._alloc(size)
            self.assertEqual(self._lib.flyweight_gpu_upload_sync(
                device, packed.ctypes.data_as(ctypes.c_void_p), size), 0)
            pointers.append(device)
        return pointers

    def _upload(self, array: np.ndarray) -> int:
        array = np.ascontiguousarray(array)
        device = self._alloc(array.nbytes)
        self.assertEqual(self._lib.flyweight_gpu_upload_sync(
            device, array.ctypes.data_as(ctypes.c_void_p), array.nbytes), 0)
        return device

    def _quantize_rows(self, vectors: np.ndarray) -> tuple:
        rows = vectors.shape[0]
        scale_stride = (COLUMNS // 32) * 2
        source = self._upload(vectors.astype(np.float32).reshape(-1))
        q8 = self._alloc(rows * COLUMNS)
        scales = self._alloc(rows * scale_stride * 2)
        self._launch("quantize_q8_blocks_rows", (COLUMNS + 255) // 256, 256,
                     [ctypes.c_uint64(source), ctypes.c_uint64(q8),
                      ctypes.c_uint64(scales), ctypes.c_int32(COLUMNS),
                      ctypes.c_int32(scale_stride)], grid_y=rows)
        return q8, scales, scale_stride

    def _assert_close(self, actual, expected, what):
        self.assertTrue(np.isfinite(actual).all(), f"{what}: non-finite output")
        scale = max(1.0, float(np.abs(expected).max()))
        np.testing.assert_allclose(actual, expected, rtol=2e-4,
                                   atol=2e-4 * scale, err_msg=what)

    def test_q8_swiglu_matches_float_grouped_swiglu(self):
        for index, label in enumerate(self.EXPERT_FORMATS):
            prefix = FORMATS[label][2]
            gate = self._expert_weights(label, 300 + 10 * index)
            up = self._expert_weights(label, 400 + 10 * index)
            gate_table = self._upload(np.array(gate, dtype=np.uint64))
            up_table = self._upload(np.array(up, dtype=np.uint64))
            vector = self._exact_q8_activation(51 + index)
            with self.subTest(quantization=label, mode="decode"):
                expected = self._alloc(self.EXPERTS * ROWS * 4)
                self._launch(f"{prefix}_grouped_swiglu", ROWS, 256,
                             [ctypes.c_uint64(gate_table), ctypes.c_uint64(up_table),
                              ctypes.c_uint64(self._upload(vector)),
                              ctypes.c_uint64(expected), ctypes.c_int32(COLUMNS),
                              ctypes.c_int32(ROWS), ctypes.c_int32(self.EXPERTS)],
                             grid_y=self.EXPERTS)
                q8, scales, _ = self._quantize_rows(vector[None, :])
                actual = self._alloc(self.EXPERTS * ROWS * 4)
                for threads in (128, 96, 64):
                    self.assertEqual(self._lib.flyweight_gpu_memset(
                        actual, 0x7f, self.EXPERTS * ROWS * 4, 0), 0)
                    self._launch(f"{prefix}_q8_grouped_swiglu", ROWS, threads,
                                 [ctypes.c_uint64(gate_table), ctypes.c_uint64(up_table),
                                  ctypes.c_uint64(q8), ctypes.c_uint64(scales),
                                  ctypes.c_uint64(actual), ctypes.c_int32(COLUMNS),
                                  ctypes.c_int32(ROWS), ctypes.c_int32(self.EXPERTS),
                                  ctypes.c_uint64(0), ctypes.c_int32(0),
                                  ctypes.c_int32(1), ctypes.c_int32(COLUMNS // 32 * 2)],
                                 grid_y=self.EXPERTS)
                    self._assert_close(
                        self._download(actual, self.EXPERTS * ROWS),
                        self._download(expected, self.EXPERTS * ROWS),
                        f"{label} q8 swiglu (decode, {threads} threads)")
            with self.subTest(quantization=label, mode="rows"):
                # Two tokens, top_k 3: token 0 uses all three routes, token 1
                # two, so its third route slot must stay untouched.
                top_k, rows = 3, 2
                counts = self._upload(np.array([3, 2], dtype=np.int32))
                routes = rows * top_k
                gate_rows = self._upload(np.array(
                    [gate[r % self.EXPERTS] for r in range(routes)], dtype=np.uint64))
                up_rows = self._upload(np.array(
                    [up[(r + 1) % self.EXPERTS] for r in range(routes)], dtype=np.uint64))
                vectors = np.stack([self._exact_q8_activation(61 + index + t)
                                    for t in range(rows)])
                expected = self._alloc(routes * ROWS * 4)
                actual = self._alloc(routes * ROWS * 4)
                for buffer in (expected, actual):
                    self.assertEqual(self._lib.flyweight_gpu_memset(
                        buffer, 0, routes * ROWS * 4, 0), 0)
                self._launch(f"{prefix}_grouped_swiglu_rows", ROWS, 256,
                             [ctypes.c_uint64(gate_rows), ctypes.c_uint64(up_rows),
                              ctypes.c_uint64(counts),
                              ctypes.c_uint64(self._upload(vectors.reshape(-1))),
                              ctypes.c_uint64(expected), ctypes.c_int32(COLUMNS),
                              ctypes.c_int32(ROWS), ctypes.c_int32(top_k),
                              ctypes.c_int32(rows)], grid_y=routes)
                q8, scales, stride = self._quantize_rows(vectors)
                self._launch(f"{prefix}_q8_grouped_swiglu", ROWS, 128,
                             [ctypes.c_uint64(gate_rows), ctypes.c_uint64(up_rows),
                              ctypes.c_uint64(q8), ctypes.c_uint64(scales),
                              ctypes.c_uint64(actual), ctypes.c_int32(COLUMNS),
                              ctypes.c_int32(ROWS), ctypes.c_int32(0),
                              ctypes.c_uint64(counts), ctypes.c_int32(top_k),
                              ctypes.c_int32(rows), ctypes.c_int32(stride)],
                             grid_y=routes)
                self._assert_close(self._download(actual, routes * ROWS),
                                   self._download(expected, routes * ROWS),
                                   f"{label} q8 swiglu (rows)")

    def test_q8_down_matches_float_grouped_accumulate(self):
        for index, label in enumerate(self.EXPERT_FORMATS):
            prefix = FORMATS[label][2]
            down = self._expert_weights(label, 500 + 10 * index)
            with self.subTest(quantization=label, mode="decode"):
                table = self._upload(np.array(down, dtype=np.uint64))
                weights = self._upload(np.array([0.5, 0.3, 0.2], dtype=np.float32))
                activated = np.stack([self._exact_q8_activation(71 + index + e)
                                      for e in range(self.EXPERTS)])
                expected = self._alloc(ROWS * 4)
                actual = self._alloc(ROWS * 4)
                for buffer in (expected, actual):
                    self.assertEqual(self._lib.flyweight_gpu_memset(
                        buffer, 0, ROWS * 4, 0), 0)
                self._launch(f"{prefix}_grouped_accumulate", ROWS, 256,
                             [ctypes.c_uint64(table),
                              ctypes.c_uint64(self._upload(activated.reshape(-1))),
                              ctypes.c_uint64(expected), ctypes.c_uint64(weights),
                              ctypes.c_int32(COLUMNS), ctypes.c_int32(ROWS),
                              ctypes.c_int32(self.EXPERTS)])
                q8, scales, stride = self._quantize_rows(activated)
                self._launch(f"{prefix}_q8_grouped_down", ROWS, 128,
                             [ctypes.c_uint64(table), ctypes.c_uint64(q8),
                              ctypes.c_uint64(scales), ctypes.c_uint64(actual),
                              ctypes.c_uint64(weights), ctypes.c_uint64(0),
                              ctypes.c_int32(COLUMNS), ctypes.c_int32(ROWS),
                              ctypes.c_int32(0), ctypes.c_int32(self.EXPERTS),
                              ctypes.c_int32(stride)])
                self._assert_close(self._download(actual, ROWS),
                                   self._download(expected, ROWS),
                                   f"{label} q8 down (decode)")
            with self.subTest(quantization=label, mode="rows"):
                top_k, rows = 3, 2
                routes = rows * top_k
                counts = self._upload(np.array([3, 2], dtype=np.int32))
                table = self._upload(np.array(
                    [down[r % self.EXPERTS] for r in range(routes)], dtype=np.uint64))
                weights = self._upload(np.array(
                    [0.5, 0.3, 0.2, 0.6, 0.4, 0.0], dtype=np.float32))
                activated = np.stack([self._exact_q8_activation(81 + index + r)
                                      for r in range(routes)])
                expected = self._alloc(rows * ROWS * 4)
                actual = self._alloc(rows * ROWS * 4)
                for buffer in (expected, actual):
                    self.assertEqual(self._lib.flyweight_gpu_memset(
                        buffer, 0, rows * ROWS * 4, 0), 0)
                self._launch(f"{prefix}_grouped_accumulate_rows", ROWS, 256,
                             [ctypes.c_uint64(table),
                              ctypes.c_uint64(self._upload(activated.reshape(-1))),
                              ctypes.c_uint64(expected), ctypes.c_uint64(weights),
                              ctypes.c_uint64(counts), ctypes.c_int32(COLUMNS),
                              ctypes.c_int32(ROWS), ctypes.c_int32(top_k),
                              ctypes.c_int32(rows)], grid_y=rows)
                q8, scales, stride = self._quantize_rows(activated)
                self._launch(f"{prefix}_q8_grouped_down", ROWS, 128,
                             [ctypes.c_uint64(table), ctypes.c_uint64(q8),
                              ctypes.c_uint64(scales), ctypes.c_uint64(actual),
                              ctypes.c_uint64(weights), ctypes.c_uint64(counts),
                              ctypes.c_int32(COLUMNS), ctypes.c_int32(ROWS),
                              ctypes.c_int32(top_k), ctypes.c_int32(0),
                              ctypes.c_int32(stride)], grid_y=rows)
                self._assert_close(self._download(actual, rows * ROWS),
                                   self._download(expected, rows * ROWS),
                                   f"{label} q8 down (rows)")



class GroupedExpertQ8FlatDownTests(GroupedExpertQ8Tests):
    """The 640-wide expert down rows of the flat formats (Q2_0, IQ4_NL): not a
    whole number of 256-value super-blocks, so the Q8 grouped down has to find
    its row bases the way q8_weight_row does rather than by super-blocks."""

    # label -> (block bytes, prefix, values per block)
    FLAT = {"IQ4_NL": (18, "iq4nl", 32), "Q2_0": (18, "q20", 64)}
    WIDTH = 640

    # Borrows the parent's helpers, not its K-quant/codebook cases.
    test_q8_swiglu_matches_float_grouped_swiglu = None
    test_q8_down_matches_float_grouped_accumulate = None

    def _flat_weights(self, label: str, seed: int) -> int:
        block, _, values = self.FLAT[label]
        blocks = self.WIDTH // values * ROWS
        rng = np.random.default_rng(seed)
        packed = rng.integers(0, 256, size=blocks * block, dtype=np.uint8).reshape(blocks, block)
        packed[:, :2] = rng.uniform(0.01, 0.2, size=blocks).astype(np.float16).view(
            np.uint8).reshape(blocks, 2)
        return self._upload(packed.reshape(-1))

    def test_q8_down_matches_float_on_flat_640_rows(self):
        width, top_k, rows = self.WIDTH, 3, 2
        routes = rows * top_k
        scale_stride = (width // 32) * 2
        for index, (label, (_, prefix, _)) in enumerate(self.FLAT.items()):
            with self.subTest(quantization=label):
                experts = [self._flat_weights(label, 900 + 10 * index + e) for e in range(3)]
                table = self._upload(np.array(
                    [experts[r % 3] for r in range(routes)], dtype=np.uint64))
                counts = self._upload(np.array([3, 2], dtype=np.int32))
                weights = self._upload(np.array(
                    [0.5, 0.3, 0.2, 0.6, 0.4, 0.0], dtype=np.float32))
                activated = np.stack([self._exact_q8_activation(91 + index + r)[:width]
                                      for r in range(routes)])
                source = self._upload(activated.reshape(-1))
                expected = self._alloc(rows * ROWS * 4)
                actual = self._alloc(rows * ROWS * 4)
                for buffer in (expected, actual):
                    self.assertEqual(self._lib.flyweight_gpu_memset(
                        buffer, 0, rows * ROWS * 4, 0), 0)
                self._launch(f"{prefix}_grouped_accumulate_rows", ROWS, 256,
                             [ctypes.c_uint64(table), ctypes.c_uint64(source),
                              ctypes.c_uint64(expected), ctypes.c_uint64(weights),
                              ctypes.c_uint64(counts), ctypes.c_int32(width),
                              ctypes.c_int32(ROWS), ctypes.c_int32(top_k),
                              ctypes.c_int32(rows)], grid_y=rows)
                q8 = self._alloc(routes * width)
                scales = self._alloc(routes * scale_stride * 2)
                self._launch("quantize_q8_blocks_rows", (width + 255) // 256, 256,
                             [ctypes.c_uint64(source), ctypes.c_uint64(q8),
                              ctypes.c_uint64(scales), ctypes.c_int32(width),
                              ctypes.c_int32(scale_stride)], grid_y=routes)
                self._launch(f"{prefix}_q8_grouped_down", ROWS, 32,
                             [ctypes.c_uint64(table), ctypes.c_uint64(q8),
                              ctypes.c_uint64(scales), ctypes.c_uint64(actual),
                              ctypes.c_uint64(weights), ctypes.c_uint64(counts),
                              ctypes.c_int32(width), ctypes.c_int32(ROWS),
                              ctypes.c_int32(top_k), ctypes.c_int32(0),
                              ctypes.c_int32(scale_stride)], grid_y=rows)
                self._assert_close(self._download(actual, rows * ROWS),
                                   self._download(expected, rows * ROWS),
                                   f"{label} q8 down (640-wide rows)")


class Bf16RowsKernelTests(GroupedExpertQ8Tests):
    """The MTP verify bf16 projections: the split-K (few long rows) and short-
    row (many rows of a few hundred columns) kernels must match the warp form
    they replace for qwen4exp's hyper-connection shapes."""

    test_q8_swiglu_matches_float_grouped_swiglu = None
    test_q8_down_matches_float_grouped_accumulate = None

    def _bf16(self, count: int, seed: int) -> int:
        values = np.random.default_rng(seed).standard_normal(count).astype(np.float32)
        return self._upload((values.view(np.uint32) >> 16).astype(np.uint16))

    def _warp(self, weights, vectors, rows, columns, tokens):
        out = self._alloc(tokens * rows * 4)
        self._launch("bf16_matvec_rows_warp", (rows + 7) // 8, 256,
                     [ctypes.c_uint64(weights), ctypes.c_uint64(vectors), ctypes.c_uint64(out),
                      ctypes.c_int32(rows), ctypes.c_int32(columns), ctypes.c_int32(tokens)])
        return self._download(out, tokens * rows)

    def test_split_and_short_match_warp(self):
        for rows, columns, chunk in ((4, 10240, 1024), (320, 10240, 5120), (48, 2560, 2560)):
            for tokens in (2, 3, 8):
                with self.subTest(kernel="split", rows=rows, columns=columns, tokens=tokens):
                    weights = self._bf16(rows * columns, rows)
                    vectors = self._upload(np.random.default_rng(tokens).standard_normal(
                        tokens * columns).astype(np.float32))
                    splits = -(-columns // chunk)
                    out = self._alloc(tokens * rows * 4)
                    self.assertEqual(self._lib.flyweight_gpu_memset(out, 0, tokens * rows * 4, 0), 0)
                    self._launch("bf16_matvec_rows_split", rows, 128,
                                 [ctypes.c_uint64(weights), ctypes.c_uint64(vectors),
                                  ctypes.c_uint64(out), ctypes.c_int32(rows),
                                  ctypes.c_int32(columns), ctypes.c_int32(tokens),
                                  ctypes.c_int32(chunk)], grid_y=splits)
                    self._assert_close(self._download(out, tokens * rows),
                                       self._warp(weights, vectors, rows, columns, tokens),
                                       f"split {rows}x{columns} x{tokens}")
        for rows, columns in ((10240, 320), (2050, 512)):
            for tokens in (2, 3, 8):
                with self.subTest(kernel="short", rows=rows, columns=columns, tokens=tokens):
                    weights = self._bf16(rows * columns, rows)
                    vectors = self._upload(np.random.default_rng(tokens).standard_normal(
                        tokens * columns).astype(np.float32))
                    out = self._alloc(tokens * rows * 4)
                    self._launch("bf16_matvec_rows_short", (rows + 31) // 32, 256,
                                 [ctypes.c_uint64(weights), ctypes.c_uint64(vectors),
                                  ctypes.c_uint64(out), ctypes.c_int32(rows),
                                  ctypes.c_int32(columns), ctypes.c_int32(tokens)])
                    self._assert_close(self._download(out, tokens * rows),
                                       self._warp(weights, vectors, rows, columns, tokens),
                                       f"short {rows}x{columns} x{tokens}")
