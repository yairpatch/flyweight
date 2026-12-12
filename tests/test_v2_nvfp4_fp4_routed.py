"""The W4A4 routed NVFP4 expert kernels against an exact reference.

nvfp4_quantize_rows must reproduce every value within half an E2M1 step of
its block's scale, with the row scale amax / (6 * 448). The block-scaled FP4
products (nvfp4_fp4_routed_swiglu and nvfp4_fp4_routed, 32-slot and 128-slot)
must then equal the product of the decoded planes with the decoded GGUF
weight blocks: slots reading their route's token (or their own row), padded
slots storing zero, the per-row and per-expert scales applied, and the SwiGLU
pair formed from the same output's gate and up rows. The reference decodes
the GPU's own activation planes, so the products are checked exactly up to
f32 accumulation, independent of the quantizer.

The kernels exist only in a corpus compiled for sm_120a / sm_121a; anywhere
else the tests skip.
"""

from __future__ import annotations

import ctypes
import unittest

import numpy as np

from tests.test_v2_q8_matvec import Q8KernelHarness

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
                dtype=np.float64)


def _e4m3(codes: np.ndarray) -> np.ndarray:
    codes = codes.astype(np.int64)
    exponent, mantissa = (codes >> 3) & 15, codes & 7
    value = np.where(exponent == 0, mantissa * 2.0 ** -9,
                     (1 + mantissa / 8.0) * 2.0 ** (exponent - 7.0))
    return np.where((codes & 0x7F) == 0x7F, 0.0, value)


def _sub_block_values(code_bytes: np.ndarray) -> np.ndarray:
    """[..., 8] code bytes -> [..., 16] E2M1 values (j low, j + 8 high)."""
    low = E2M1[code_bytes & 15]
    high = E2M1[code_bytes >> 4]
    return np.concatenate([low, high], axis=-1)


def _decode_planes(codes: np.ndarray, scales: np.ndarray, globals_: np.ndarray,
                   rows: int, width: int) -> np.ndarray:
    values = _sub_block_values(codes[: rows * width // 2].reshape(rows, width // 16, 8))
    block = _e4m3(scales[: rows * width // 16].reshape(rows, width // 16))
    return (values * block[..., None]).reshape(rows, width) * globals_[:rows, None]


def _decode_weights(blob: np.ndarray, rows: int, width: int) -> np.ndarray:
    blocks = blob.reshape(rows, width // 64, 36)
    scale = _e4m3(blocks[..., :4])
    values = _sub_block_values(blocks[..., 4:].reshape(rows, width // 64, 4, 8))
    return (values * scale[..., None]).reshape(rows, width)


def _weights(rng: np.random.Generator, rows: int, width: int) -> np.ndarray:
    blob = rng.integers(0, 256, size=(rows, width // 64, 36), dtype=np.uint8)
    # Block scales 0.125 .. 1.75 (E4M3 0x28 .. 0x3e), as real checkpoints run.
    blob[..., :4] = rng.integers(0x28, 0x3F, size=(rows, width // 64, 4))
    return blob.reshape(-1)


def _silu_mul(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    return gate / (1.0 + np.exp(-gate)) * up


class Nvfp4Fp4RoutedTests(Q8KernelHarness, unittest.TestCase):
    HIDDEN, INTERMEDIATE, TOKENS, TOP_K, EXPERTS = 256, 128, 50, 2, 3

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls._lib.flyweight_gpu_kernel_available.argtypes = [ctypes.c_char_p]
        if not cls._lib.flyweight_gpu_kernel_available(b"nvfp4_fp4_routed"):
            cls.tearDownClass()
            raise unittest.SkipTest("no block-scaled FP4 MMA in this corpus (needs sm_120a)")

    def _upload(self, array: np.ndarray) -> int:
        array = np.ascontiguousarray(array)
        pointer = self._alloc(max(array.nbytes, 16))
        self.assertEqual(self._lib.flyweight_gpu_upload_sync(
            pointer, array.ctypes.data_as(ctypes.c_void_p), array.nbytes), 0)
        return pointer

    def _bytes(self, pointer: int, count: int) -> np.ndarray:
        words = self._download(pointer, (count + 3) // 4)
        return words.view(np.uint8)[:count]

    def _run(self, name: str, grid_x: int, grid_y: int, shared: int, args: list) -> None:
        array = (ctypes.c_void_p * len(args))(*[ctypes.addressof(v) for v in args])
        self.assertEqual(self._lib.flyweight_gpu_launch_named(
            name.encode(), grid_x, grid_y, 256, shared, 0, array), 0, name)

    def _quantize(self, rows_dev: int, rows: int, width: int, capacity: int):
        codes = self._alloc(capacity * width // 2 + capacity * width // 16)
        scales = codes + capacity * width // 2
        globals_ = self._alloc(capacity * 4)
        self._run("nvfp4_quantize_rows", (rows + 7) // 8, 1, 0,
                  [ctypes.c_uint64(rows_dev), ctypes.c_uint64(codes),
                   ctypes.c_uint64(scales), ctypes.c_uint64(globals_),
                   ctypes.c_int32(rows), ctypes.c_int32(width)])
        return (codes, scales, globals_,
                self._bytes(codes, rows * width // 2), self._bytes(scales, rows * width // 16),
                self._download(globals_, rows).astype(np.float64))

    def test_quantizer_reproduces_each_value_within_half_a_step(self) -> None:
        rng = np.random.default_rng(2)
        rows, width = 21, 512
        x = rng.standard_normal((rows, width)).astype(np.float32)
        x[3] = 0.0                                    # an all-zero row
        x[4] *= 1e-6                                  # a tiny one
        x[5, :16] = 0.0                               # a zero block
        x[6, 7] = 300.0                               # one outlier
        _, _, _, codes, scales, globals_ = self._quantize(self._upload(x), rows, width, rows)
        peak = np.abs(x).max(axis=1)
        np.testing.assert_array_equal(
            globals_.astype(np.float32), peak * np.float32(1.0 / (6.0 * 448.0)))
        decoded = _decode_planes(codes, scales, globals_, rows, width)
        step = (_e4m3(scales.reshape(rows, width // 16)) * globals_[:, None]).repeat(16, axis=1)
        self.assertTrue(np.all(np.abs(decoded - x) <= 0.5 * 2 * step + 1e-30),
                        np.abs(decoded - x).max())
        self.assertTrue(np.all(decoded[3] == 0) and np.all(decoded[5, :16] == 0))
        # Within a block the error is at most one E2M1 step of its scale; overall
        # the planes keep most of the signal.
        self.assertLess(np.abs(decoded - x).mean() / np.abs(x).mean(), 0.15)

    def _routes(self, rng: np.random.Generator, block: int):
        routes = self.TOKENS * self.TOP_K
        expert_of = rng.integers(0, self.EXPERTS, size=routes)
        sorted_routes, block_experts = [], []
        for expert in range(self.EXPERTS):
            mine = [r for r in range(routes) if expert_of[r] == expert]
            for start in range(0, len(mine), block):
                chunk = mine[start:start + block]
                sorted_routes += chunk + [-1] * (block - len(chunk))
                block_experts.append(expert)
        return (np.array(sorted_routes, np.int32), np.array(block_experts, np.int32))

    def test_routed_products_match_the_decoded_planes(self) -> None:
        for suffix, block in (("", 32), ("_w", 128)):
            with self.subTest(block=block):
                self._check_routed(suffix, block, np.random.default_rng(block))

    def _check_routed(self, suffix: str, block: int, rng: np.random.Generator) -> None:
        hidden, inter = self.HIDDEN, self.INTERMEDIATE
        weights = {role: [_weights(rng, inter if role != "down" else hidden,
                                   hidden if role != "down" else inter)
                          for _ in range(self.EXPERTS)] for role in ("gate", "up", "down")}
        tables = {role: self._upload(np.array([self._upload(w) for w in mats], np.uint64))
                  for role, mats in weights.items()}
        gate_scales = rng.uniform(0.5, 2.0, self.EXPERTS).astype(np.float32)
        updown_scales = rng.uniform(0.5, 2.0, self.EXPERTS).astype(np.float32)
        sorted_routes, block_experts = self._routes(rng, block)
        blocks, slots = len(block_experts), len(sorted_routes)
        tokens = (rng.standard_normal((self.TOKENS, hidden)) * 0.5).astype(np.float32)
        t_codes, t_scales, t_globals, codes, scales, globals_ = self._quantize(
            self._upload(tokens), self.TOKENS, hidden, self.TOKENS)
        token_planes = _decode_planes(codes, scales, globals_, self.TOKENS, hidden)
        silu = self._alloc(slots * inter * 4)
        shared = 3 * (block * 88 + 128 * 80)
        common = [ctypes.c_uint64(self._upload(block_experts)),
                  ctypes.c_uint64(self._upload(sorted_routes))]
        self._run("nvfp4_fp4_routed_swiglu" + suffix, inter // 64, blocks, shared,
                  [ctypes.c_uint64(tables["gate"]), ctypes.c_uint64(tables["up"])] + common +
                  [ctypes.c_uint64(t_codes), ctypes.c_uint64(t_scales),
                   ctypes.c_uint64(t_globals), ctypes.c_uint64(silu),
                   ctypes.c_int32(hidden), ctypes.c_int32(inter),
                   ctypes.c_int32(self.TOP_K), ctypes.c_int32(blocks),
                   ctypes.c_uint64(self._upload(gate_scales)),
                   ctypes.c_uint64(self._upload(updown_scales))])
        got_h = self._download(silu, slots * inter).reshape(slots, inter)
        decoded = {role: [_decode_weights(w, *((inter, hidden) if role != "down"
                                               else (hidden, inter))) for w in mats]
                   for role, mats in weights.items()}
        expect_h = np.zeros((slots, inter))
        for slot, route in enumerate(sorted_routes):
            if route < 0:
                continue
            expert = block_experts[slot // block]
            row = token_planes[route // self.TOP_K]
            gate = (decoded["gate"][expert] @ row) * gate_scales[expert]
            up = (decoded["up"][expert] @ row) * updown_scales[expert]
            expect_h[slot] = _silu_mul(gate, up)
        np.testing.assert_allclose(got_h, expect_h, rtol=2e-4,
                                   atol=2e-4 * np.abs(expect_h).max())
        h_codes, h_scales, h_globals, codes, scales, globals_ = self._quantize(
            silu, slots, inter, slots)
        h_planes = _decode_planes(codes, scales, globals_, slots, inter)
        down = self._alloc(slots * hidden * 4)
        self._run("nvfp4_fp4_routed" + suffix, hidden // 128, blocks, shared,
                  [ctypes.c_uint64(tables["down"]), ctypes.c_uint64(0)] + common +
                  [ctypes.c_uint64(h_codes), ctypes.c_uint64(h_scales),
                   ctypes.c_uint64(h_globals), ctypes.c_uint64(down),
                   ctypes.c_int32(inter), ctypes.c_int32(hidden), ctypes.c_int32(0),
                   ctypes.c_int32(blocks), ctypes.c_uint64(0), ctypes.c_uint64(0)])
        got_down = self._download(down, slots * hidden).reshape(slots, hidden)
        expect_down = np.zeros((slots, hidden))
        for slot, route in enumerate(sorted_routes):
            if route >= 0:
                expect_down[slot] = decoded["down"][block_experts[slot // block]] @ h_planes[slot]
        np.testing.assert_allclose(got_down, expect_down, rtol=2e-4,
                                   atol=2e-4 * np.abs(expect_down).max())
        self.assertTrue(np.all(got_down[sorted_routes < 0] == 0))


if __name__ == "__main__":
    unittest.main()
