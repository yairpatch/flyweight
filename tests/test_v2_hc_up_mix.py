"""The hyper-connection up projection against the separate kernels it fuses.

qwen4_hc_up_mix_q8 (one row, plain decode) and qwen4_hc_up_mix_q8_rows (a
speculative verify's rows) do silu, the int8 rounding of the low-rank vector,
the Q8_0 up projection and the gated mean over the streams in one launch. A row
must come out the same alone, beside any other rows, and from the separate
kernels, or drafting would change replies.
"""

from __future__ import annotations

import ctypes
import unittest

import numpy as np

from tests.test_v2_q8_matvec import Q8KernelHarness

HIDDEN = 64
ROWS = 8


class HcUpMixTests(Q8KernelHarness, unittest.TestCase):
    def _put(self, values: np.ndarray) -> ctypes.c_uint64:
        values = np.ascontiguousarray(values)
        pointer = self._alloc(values.nbytes)
        self.addCleanup(self._lib.flyweight_gpu_free, pointer)
        self.assertEqual(self._lib.flyweight_gpu_upload_sync(
            pointer, values.ctypes.data_as(ctypes.c_void_p), values.nbytes), 0)
        return ctypes.c_uint64(pointer)

    def _launch_shared(self, name: str, grid: int, block: int, shared: int, args: list) -> None:
        array = (ctypes.c_void_p * len(args))(*[ctypes.addressof(value) for value in args])
        self.assertEqual(self._lib.flyweight_gpu_launch_named(
            name.encode(), grid, 1, block, shared, 0, array), 0, f"launch failed: {name}")

    def _case(self, hc: int, low_rank: int) -> None:
        rng = np.random.default_rng(100 * hc + low_rank)
        wide, groups = hc * HIDDEN, low_rank // 32
        packed = np.zeros((wide, groups, 34), dtype=np.uint8)
        packed[:, :, :2] = rng.uniform(1e-4, 4e-3, (wide, groups)).astype(np.float16).view(
            np.uint8).reshape(wide, groups, 2)
        quants = rng.integers(-127, 128, (wide, groups, 32)).astype(np.int8)
        packed[:, :, 2:] = quants.view(np.uint8)
        low = rng.normal(0, 3, (ROWS, low_rank)).astype(np.float32)
        low[1, :32] = 0  # a group whose maximum is zero
        normed = rng.normal(0, 1, (ROWS, wide)).astype(np.float32)
        up = self._put(packed)
        c_hc, c_hidden, c_low = ctypes.c_int(hc), ctypes.c_int(HIDDEN), ctypes.c_int(low_rank)
        c_wide, divisor = ctypes.c_int(wide), ctypes.c_float(hc)

        chain, single = [], []
        for row in range(ROWS):
            activated, z = self._put(low[row]), self._put(normed[row])
            out = self._put(np.zeros(HIDDEN, np.float32))
            self._launch_shared("qwen4_hc_up_mix_q8", (HIDDEN + 7) // 8, 256, low_rank * 4,
                                [activated, up, z, out, c_hc, c_hidden, c_low, divisor])
            single.append(self._download(out.value, HIDDEN))
            codes, scales = self._put(np.zeros(low_rank, np.int8)), self._put(
                np.zeros(2 * groups, np.uint16))
            product = self._put(np.zeros(wide, np.float32))
            self._launch("qwen4_silu_scale", (low_rank + 255) // 256, 256,
                         [activated, c_low, divisor])
            self._launch("quantize_q8_blocks", groups, 32, [activated, codes, scales, c_low])
            self._launch("q80_q8_matvec_transposed_warp", wide, 128,
                         [up, codes, scales, product, c_low, c_wide])
            self._launch("qwen4_hc_mix", (HIDDEN + 255) // 256, 256,
                         [z, product, out, c_hc, c_hidden])
            chain.append(self._download(out.value, HIDDEN))
        self.assertGreater(float(np.abs(np.stack(chain)).max()), 0.01)
        np.testing.assert_array_equal(np.stack(single), np.stack(chain))

        for batch in (1, 2, 5, 8):
            out = self._put(np.full((ROWS, HIDDEN), 7, np.float32))
            self._launch_shared(
                "qwen4_hc_up_mix_q8_rows", (HIDDEN + 7) // 8, 256, batch * low_rank * 4,
                [self._put(low[:batch]), up, self._put(normed[:batch]), out, c_hc, c_hidden,
                 c_low, divisor, ctypes.c_int(batch)])
            got = self._download(out.value, ROWS * HIDDEN).reshape(ROWS, HIDDEN)
            np.testing.assert_array_equal(got[:batch], np.stack(single)[:batch])
            np.testing.assert_array_equal(got[batch:], 7)

    def test_every_batch_matches_the_one_row_kernel_and_the_chain(self) -> None:
        for hc, low_rank in ((4, 256), (4, 32), (2, 128), (3, 224)):
            with self.subTest(hc=hc, low_rank=low_rank):
                self._case(hc, low_rank)


if __name__ == "__main__":
    unittest.main()
