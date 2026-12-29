"""The QSA indexer and attention kernels against an exact reference.

qsa_attention_rows_q8_256 (one row and KV head per block, f32: the CPU
backend's) and qsa_attention_rows_gqa_q8_256 (one row and KV head per block,
the head group as the tensor-core mma's N) must both attend each row over
exactly its own slot list. Selections here are random rather than scored, so
neighbouring rows overlap only partly, and every row has a tail.

The decode scorer must match qsa_block_scores bit for bit, and the device
selection must pick what the host's sort picks, ties and non-finite scores
included, at every block size it is launched with. The verify pass's scorer
adds in another order, so its scores are compared to rounding and its picks
must be the same; qsa_verify_prepare must write what the launches it stands
for write, byte for byte.
"""

from __future__ import annotations

import ctypes
import unittest

import numpy as np

from tests.test_v2_q8_matvec import Q8KernelHarness

HEADS, KV_HEADS, DIM = 16, 2, 256
CAPACITY = 640
RATIO = 4


def _q8_cache(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A q8_0 cache [kv_heads][capacity] of 256-dim rows, and its values."""
    blocks = DIM // 32
    quants = rng.integers(-127, 128, size=(KV_HEADS, CAPACITY, blocks, 32)).astype(np.int8)
    scales = rng.uniform(0.002, 0.02, size=(KV_HEADS, CAPACITY, blocks)).astype(np.float16)
    packed = np.zeros((KV_HEADS, CAPACITY, blocks, 34), dtype=np.uint8)
    packed[..., :2] = scales.view(np.uint8).reshape(KV_HEADS, CAPACITY, blocks, 2)
    packed[..., 2:] = quants.view(np.uint8)
    values = (scales.astype(np.float32)[..., None] * quants).reshape(KV_HEADS, CAPACITY, DIM)
    return packed, values


class QsaAttentionKernelTests(Q8KernelHarness, unittest.TestCase):
    ROWS = 40
    BASE = 300
    BUDGET_BLOCKS = 24

    def _slot_lists(self, rng: np.random.Generator) -> list[list[int]]:
        lists = []
        for row in range(self.ROWS):
            position = self.BASE + row
            complete = (position + 1) // RATIO
            chosen = np.sort(rng.choice(complete, self.BUDGET_BLOCKS, replace=False))
            slots = [int(b) * RATIO + j for b in chosen for j in range(RATIO)]
            slots += list(range(complete * RATIO, position + 1))
            lists.append(slots)
        return lists

    def _upload(self, array: np.ndarray) -> int:
        pointer = self._alloc(max(array.nbytes, 4))
        self.assertEqual(self._lib.flyweight_gpu_upload_sync(
            pointer, array.ctypes.data_as(ctypes.c_void_p), array.nbytes), 0)
        return pointer

    def test_f32_kernel_attends_each_row_over_its_own_slots(self) -> None:
        rng = np.random.default_rng(11)
        packed, cache = _q8_cache(rng)
        value_packed, value_cache = _q8_cache(rng)
        keys, values = self._upload(packed), self._upload(value_packed)

        queries = rng.standard_normal((self.ROWS, HEADS, DIM)).astype(np.float32)
        gates = rng.standard_normal((self.ROWS, HEADS, DIM)).astype(np.float32)
        lists = self._slot_lists(rng)
        stride = max(len(s) for s in lists)
        slots = np.zeros((self.ROWS, stride), dtype=np.int32)
        for row, s in enumerate(lists):
            slots[row, :len(s)] = s
        counts = np.array([len(s) for s in lists], dtype=np.int32)
        scale = 1.0 / np.sqrt(DIM)

        expected = np.zeros((self.ROWS, HEADS, DIM), dtype=np.float64)
        for row, s in enumerate(lists):
            for head in range(HEADS):
                kv = head // (HEADS // KV_HEADS)
                k = cache[kv, s].astype(np.float64)
                v = value_cache[kv, s].astype(np.float64)
                logits = k @ queries[row, head] * scale
                weights = np.exp(logits - logits.max())
                out = weights @ v / weights.sum()
                expected[row, head] = out / (1.0 + np.exp(-np.clip(gates[row, head], -80, 80)))

        q_ptr, g_ptr = self._upload(queries), self._upload(gates)
        slot_ptr, count_ptr = self._upload(slots), self._upload(counts)
        out_bytes = queries.nbytes

        def args(*values):
            return list(values)

        # The f32 kernel.
        simt_out = self._alloc(out_bytes)
        self._launch("qsa_attention_rows_q8_256", self.ROWS, 256, args(
            ctypes.c_uint64(q_ptr), ctypes.c_uint64(g_ptr), ctypes.c_uint64(keys),
            ctypes.c_uint64(values), ctypes.c_uint64(slot_ptr), ctypes.c_int32(stride),
            ctypes.c_uint64(count_ptr), ctypes.c_uint64(simt_out), ctypes.c_int32(HEADS),
            ctypes.c_int32(KV_HEADS), ctypes.c_int32(CAPACITY), ctypes.c_float(scale)),
            grid_y=KV_HEADS)
        simt = self._download(simt_out, queries.size).reshape(queries.shape)
        np.testing.assert_allclose(simt, expected, rtol=1e-4, atol=1e-5)

    def test_gqa_kernel_attends_each_row_over_its_own_slots(self) -> None:
        """Lists of every length the kernel's windows split differently: one
        entry, part of a window, fewer windows than warps, and the full
        selections (several windows a warp, the last one partial)."""
        rng = np.random.default_rng(23)
        packed, cache = _q8_cache(rng)
        value_packed, value_cache = _q8_cache(rng)
        keys, values = self._upload(packed), self._upload(value_packed)
        queries = rng.standard_normal((self.ROWS, HEADS, DIM)).astype(np.float32)
        gates = rng.standard_normal((self.ROWS, HEADS, DIM)).astype(np.float32)
        lists = self._slot_lists(rng)
        for row, length in enumerate((1, 5, 16, 17, 40, 63, 64, 65)):
            lists[row] = lists[row][:length]
        stride = max(len(s) for s in lists)
        slots = np.zeros((self.ROWS, stride), dtype=np.int32)
        for row, s in enumerate(lists):
            slots[row, :len(s)] = s
        counts = np.array([len(s) for s in lists], dtype=np.int32)
        scale = 1.0 / np.sqrt(DIM)
        expected = np.zeros((self.ROWS, HEADS, DIM), dtype=np.float64)
        for row, s in enumerate(lists):
            for head in range(HEADS):
                kv = head // (HEADS // KV_HEADS)
                logits = cache[kv, s].astype(np.float64) @ queries[row, head] * scale
                weights = np.exp(logits - logits.max())
                out = weights @ value_cache[kv, s].astype(np.float64) / weights.sum()
                expected[row, head] = out / (1.0 + np.exp(-np.clip(gates[row, head], -80, 80)))
        out_ptr = self._alloc(queries.nbytes)
        self._launch("qsa_attention_rows_gqa_q8_256", KV_HEADS, 128, [
            ctypes.c_uint64(self._upload(queries)), ctypes.c_uint64(self._upload(gates)),
            ctypes.c_uint64(keys), ctypes.c_uint64(values),
            ctypes.c_uint64(self._upload(slots)), ctypes.c_int32(stride),
            ctypes.c_uint64(self._upload(counts)), ctypes.c_uint64(out_ptr),
            ctypes.c_int32(HEADS), ctypes.c_int32(KV_HEADS), ctypes.c_int32(CAPACITY),
            ctypes.c_float(scale), ctypes.c_uint64(0), ctypes.c_int32(0)], grid_y=self.ROWS)
        got = self._download(out_ptr, queries.size).reshape(queries.shape)
        np.testing.assert_allclose(got, expected, rtol=2e-2, atol=2e-3)

    def test_gqa_kernel_tiles_one_row_for_the_decode_merge(self) -> None:
        """Decode's form: row 0's list in tiles of tile_keys entries (the last
        one partial, one shorter than a warp's window), the records merged by
        kv_attention_fused_merge256 into ungated rows. The length is the word
        after the list, as both decode selections write it."""
        rng = np.random.default_rng(5)
        packed, cache = _q8_cache(rng)
        value_packed, value_cache = _q8_cache(rng)
        keys, values = self._upload(packed), self._upload(value_packed)
        queries = rng.standard_normal((HEADS, DIM)).astype(np.float32)
        slots_list = self._slot_lists(rng)[-1]
        stride = len(slots_list) + 3
        buffer = np.zeros(stride + 1, dtype=np.int32)
        buffer[:len(slots_list)] = slots_list
        buffer[stride] = len(slots_list)
        scale = 1.0 / np.sqrt(DIM)
        expected = np.zeros((HEADS, DIM), dtype=np.float64)
        for head in range(HEADS):
            kv = head // (HEADS // KV_HEADS)
            logits = cache[kv, slots_list].astype(np.float64) @ queries[head] * scale
            weights = np.exp(logits - logits.max())
            expected[head] = weights @ value_cache[kv, slots_list].astype(np.float64) / weights.sum()
        slots_ptr = self._upload(buffer)
        for tile_keys in (32, 40, 96, 4096):
            with self.subTest(tile_keys=tile_keys):
                tiles = -(-len(slots_list) // tile_keys)
                partial = self._alloc(HEADS * tiles * (DIM + 2) * 4)
                out_ptr = self._alloc(queries.nbytes)
                self._launch("qsa_attention_rows_gqa_q8_256", KV_HEADS, 128, [
                    ctypes.c_uint64(self._upload(queries)), ctypes.c_uint64(0),
                    ctypes.c_uint64(keys), ctypes.c_uint64(values),
                    ctypes.c_uint64(slots_ptr), ctypes.c_int32(stride),
                    ctypes.c_uint64(slots_ptr + stride * 4), ctypes.c_uint64(out_ptr),
                    ctypes.c_int32(HEADS), ctypes.c_int32(KV_HEADS), ctypes.c_int32(CAPACITY),
                    ctypes.c_float(scale), ctypes.c_uint64(partial), ctypes.c_int32(tile_keys)],
                    grid_y=tiles)
                self._launch("kv_attention_fused_merge256", HEADS, 256, [
                    ctypes.c_uint64(partial), ctypes.c_uint64(out_ptr), ctypes.c_int32(HEADS),
                    ctypes.c_int32(DIM), ctypes.c_int32(tiles)])
                got = self._download(out_ptr, queries.size).reshape(queries.shape)
                np.testing.assert_allclose(got, expected, rtol=2e-2, atol=2e-3)

    def test_row_tiles_attend_each_row_over_its_own_slots(self) -> None:
        """The verify pass's form: every row's list in tiles of tile_keys
        entries in one launch, merged and gated by
        kv_attention_fused_merge_gate_rows256. Lists of different lengths, so
        the shorter rows end in empty tiles, which must add nothing."""
        rng = np.random.default_rng(31)
        packed, cache = _q8_cache(rng)
        value_packed, value_cache = _q8_cache(rng)
        keys, values = self._upload(packed), self._upload(value_packed)
        lists = self._slot_lists(rng)[-8:]
        for row, length in enumerate((1, 31, 32, 33, 64)):
            lists[row + 1] = lists[row + 1][:length]
        rows, stride = len(lists), max(len(s) for s in lists)
        queries = rng.standard_normal((rows, HEADS, DIM)).astype(np.float32)
        gates = rng.standard_normal((rows, HEADS, DIM)).astype(np.float32)
        # Entries past a list point at a real slot: reading one changes the row.
        slots = np.full((rows, stride), 7, dtype=np.int32)
        for row, s in enumerate(lists):
            slots[row, :len(s)] = s
        counts = np.array([len(s) for s in lists], dtype=np.int32)
        scale = 1.0 / np.sqrt(DIM)
        expected = np.zeros((rows, HEADS, DIM), dtype=np.float64)
        for row, s in enumerate(lists):
            for head in range(HEADS):
                kv = head // (HEADS // KV_HEADS)
                logits = cache[kv, s].astype(np.float64) @ queries[row, head] * scale
                weights = np.exp(logits - logits.max())
                out = weights @ value_cache[kv, s].astype(np.float64) / weights.sum()
                expected[row, head] = out / (1.0 + np.exp(-np.clip(gates[row, head], -80, 80)))
        query_ptr, gate_ptr = self._upload(queries), self._upload(gates)
        slot_ptr, count_ptr = self._upload(slots), self._upload(counts)
        for tile_keys in (32, 48, 64, 4096):
            with self.subTest(tile_keys=tile_keys):
                tiles = -(-stride // tile_keys)
                partial = self._alloc(rows * HEADS * tiles * (DIM + 2) * 4)
                out_ptr = self._alloc(queries.nbytes)
                self._launch("qsa_attention_row_tiles_gqa_q8_256", KV_HEADS, 128, [
                    ctypes.c_uint64(query_ptr), ctypes.c_uint64(keys), ctypes.c_uint64(values),
                    ctypes.c_uint64(slot_ptr), ctypes.c_int32(stride),
                    ctypes.c_uint64(count_ptr), ctypes.c_int32(HEADS),
                    ctypes.c_int32(KV_HEADS), ctypes.c_int32(CAPACITY), ctypes.c_float(scale),
                    ctypes.c_uint64(partial), ctypes.c_int32(tile_keys), ctypes.c_int32(tiles)],
                    grid_y=tiles * rows)
                self._launch("kv_attention_fused_merge_gate_rows256", HEADS, 256, [
                    ctypes.c_uint64(partial), ctypes.c_uint64(gate_ptr),
                    ctypes.c_uint64(out_ptr), ctypes.c_int32(HEADS), ctypes.c_int32(DIM),
                    ctypes.c_int32(tiles)], grid_y=rows)
                got = self._download(out_ptr, queries.size).reshape(queries.shape)
                np.testing.assert_allclose(got, expected, rtol=2e-2, atol=2e-3)


class QsaIndexerKernelTests(Q8KernelHarness, unittest.TestCase):
    def _upload(self, array: np.ndarray) -> int:
        pointer = self._alloc(max(array.nbytes, 4))
        self.assertEqual(self._lib.flyweight_gpu_upload_sync(
            pointer, array.ctypes.data_as(ctypes.c_void_p), array.nbytes), 0)
        return pointer

    def test_one_row_scorer_matches_the_per_block_kernel_bit_for_bit(self) -> None:
        rng = np.random.default_rng(5)
        for blocks, heads, key_len in ((1000, 4, 128), (77, 3, 64), (33, 8, 128)):
            with self.subTest(blocks=blocks, heads=heads, key_len=key_len):
                query = rng.standard_normal((heads, key_len)).astype(np.float32)
                keys = rng.standard_normal((blocks, key_len)).astype(np.float32)
                query_dev, keys_dev = self._upload(query), self._upload(keys)
                results = []
                for name, block in (("qsa_block_scores", 256), ("qsa_block_scores_one", 128)):
                    scores = self._alloc(blocks * 4)
                    args = [ctypes.c_uint64(query_dev), ctypes.c_uint64(keys_dev),
                            ctypes.c_uint64(scores), ctypes.c_int32(blocks),
                            ctypes.c_int32(heads), ctypes.c_int32(key_len)]
                    self._launch(name, (blocks + block - 1) // block if block == 256
                                 else (blocks + 31) // 32, block, args)
                    results.append(self._download(scores, blocks))
                expected = np.maximum(query @ keys.T, 0).sum(0) / np.sqrt(key_len)
                np.testing.assert_allclose(results[0], expected, rtol=1e-5, atol=1e-5)
                np.testing.assert_array_equal(results[1].view(np.uint32),
                                              results[0].view(np.uint32))

    def _values(self, *values) -> list:
        """Launch arguments: device pointers, floats, and ints."""
        return [ctypes.c_float(v) if isinstance(v, float) else
                ctypes.c_uint64(v) if v > 0x7FFFFFFF else ctypes.c_int32(v) for v in values]

    def _bytes(self, pointer: int, size: int) -> np.ndarray:
        return self._download(pointer, size // 4).view(np.uint8)

    def test_the_verify_scorer_picks_the_same_blocks(self) -> None:
        rng = np.random.default_rng(9)
        base, budget = 21000, 512
        blocks, stride = (base + 8) // RATIO, (base + 8) // RATIO + 5
        keys = (rng.standard_normal((blocks, 128)) + rng.standard_normal((1, 128)))
        keys_dev = self._upload(keys.astype(np.float32))
        position = self._upload(np.int32([base]))
        slot_stride = budget * RATIO + RATIO - 1
        for rows in range(1, 9):
            kernel = f"qsa_block_scores_few_{2 if rows <= 2 else 4 if rows <= 4 else 8}"
            queries = self._upload(rng.standard_normal((rows, 4, 128)).astype(np.float32))
            for grid in (7, 92):
                with self.subTest(rows=rows, grid=grid):
                    serial, scores = self._alloc(rows * stride * 4), self._alloc(rows * stride * 4)
                    self._launch("qsa_block_scores_rows", (blocks + 31) // 32, 256, self._values(
                        queries, keys_dev, serial, stride, base, rows, RATIO, 4, 128))
                    self._launch(kernel, grid, 256, self._values(
                        queries, keys_dev, scores, stride, position, rows, RATIO))
                    lists = []
                    for source, name, where in ((serial, "qsa_select_rows", base),
                                                (scores, "qsa_select_rows_at", position)):
                        slots = self._alloc(rows * (slot_stride + 1) * 4)
                        self._launch(name, rows, 512, self._values(
                            source, stride, slots, slot_stride, slots + rows * slot_stride * 4,
                            where, RATIO, budget))
                        out = self._download(slots, rows * (slot_stride + 1)).view(np.int32)
                        counts = out[rows * slot_stride:]
                        lists.append([out[r * slot_stride:r * slot_stride + counts[r]].tolist()
                                      for r in range(rows)])
                    left = self._download(serial, rows * stride).reshape(rows, stride)
                    right = self._download(scores, rows * stride).reshape(rows, stride)
                    for r in range(rows):
                        seen = (base + r + 1) // RATIO
                        np.testing.assert_allclose(right[r, :seen], left[r, :seen],
                                                   rtol=0, atol=2e-6 * left[r, :seen].max())
                    self.assertEqual(lists[0], lists[1])

    def test_prepare_writes_what_the_separate_launches_write(self) -> None:
        rng = np.random.default_rng(13)
        capacity, key_len, index_heads = 400, 128, 4
        theta, epsilon = 1.0e6, 1.0e-6

        def floats(*shape) -> int:
            return self._upload(rng.standard_normal(shape).astype(np.float32))

        def zeros(size: int) -> int:
            return self._upload(np.zeros(size, dtype=np.uint8))

        norms = [floats(DIM) for _ in range(4)]
        for rows in range(1, 9):
            for base in (200, 201, 203):
                query, key, value = floats(rows, HEADS * 512), floats(rows, 512), floats(rows, 512)
                raw = floats(rows, key_len)
                index = rng.standard_normal((rows, index_heads, key_len)).astype(np.float32)
                ring = rng.standard_normal((RATIO, key_len)).astype(np.float32)
                sizes = (rows * HEADS * 1024, rows * HEADS * 1024, KV_HEADS * capacity * 272,
                         KV_HEADS * capacity * 272, ring.nbytes,
                         (capacity // RATIO + 2) * key_len * 4, index.nbytes)
                results = []
                for fused in (False, True):
                    out = [zeros(size) for size in sizes]
                    self._lib.flyweight_gpu_free(out[4])
                    out[4] = self._upload(ring)
                    queries, gates, cache_k, cache_v, ring_dev, blocks, index_out = out
                    if fused:
                        out[6] = index_out = self._upload(index)
                        self._launch("qsa_verify_prepare",
                                     rows * (HEADS + 2 * KV_HEADS + index_heads) + 1, 256,
                                     self._values(
                            self._upload(np.int32([base])), query, key, value, index_out, raw,
                            *norms, queries, gates, cache_k, cache_v, ring_dev, blocks, rows,
                            HEADS, KV_HEADS, index_heads, key_len, DIM, key_len, capacity,
                            RATIO, theta, epsilon))
                    else:
                        roped = zeros(rows * 2048)
                        self._launch("qwen_attention_query_mrope_rows", HEADS, 256, self._values(
                            query, norms[0], queries, gates, HEADS, DIM, DIM, base, theta,
                            epsilon, base, base, 0, 0, 0, 0, HEADS * 512, HEADS * DIM,
                            HEADS * DIM), rows)
                        self._launch("qwen_attention_key_mrope_rows", KV_HEADS, 256, self._values(
                            key, norms[1], roped, KV_HEADS, DIM, DIM, base, theta, epsilon,
                            base, base, 0, 0, 0, 0, 512, 512), rows)
                        for source, cache in ((roped, cache_k), (value, cache_v)):
                            self._launch("kv_store_q8_rows", KV_HEADS, 256, self._values(
                                source, cache, KV_HEADS, DIM, base, capacity, 512), rows)
                        completing = (base + rows) // RATIO - base // RATIO
                        if completing:
                            self._launch("qsa_key_store_rows", completing, 256, self._values(
                                raw, ring_dev, blocks, norms[3], base, rows, RATIO, key_len,
                                key_len, theta, epsilon))
                        self._launch("qsa_ring_rows", 1, 256, self._values(
                            raw, ring_dev, base, rows, RATIO, key_len))
                        self._launch("qsa_query_rows", index_heads, 256, self._values(
                            self._upload(index), norms[2], index_out, index_heads, key_len,
                            key_len, base, theta, epsilon), rows)
                    results.append([self._bytes(p, size) for p, size in zip(out, sizes)])
                for name, left, right in zip(("queries", "gates", "K", "V", "ring", "blocks",
                                              "index queries"), *results):
                    with self.subTest(rows=rows, base=base, part=name):
                        np.testing.assert_array_equal(left, right)

    def test_select_picks_what_the_host_sort_picks(self) -> None:
        rng = np.random.default_rng(3)
        budget = 512
        stride = budget * RATIO + RATIO
        slots = self._alloc(stride * 4 + 64)
        for position in (budget * RATIO + 3, 2100 * RATIO, 8192 * RATIO + 17, 83000):
            complete = (position + 1) // RATIO
            base = rng.standard_normal(complete).astype(np.float32)
            sets = {
                "distinct": np.abs(base),
                "rounded": np.round(np.abs(base), 1),
                "coarse": np.floor(np.abs(base) * 3),
                "all equal": np.full(complete, 0.75),
                "mostly zero": np.where(rng.random(complete) < 0.99, 0.0, np.abs(base)),
                "signed zeros": np.where(rng.random(complete) < 0.5, -0.0, 0.0),
                "non-finite": np.where(rng.random(complete) < 0.1, np.nan,
                                       np.where(rng.random(complete) < 0.1, np.inf, base)),
            }
            for label, values in sets.items():
                scores = values.astype(np.float32)
                scores_dev = self._upload(scores)
                # qwen_qsa_select's order: score descending (non-finite as
                # -FLT_MAX, -0 equal to +0), then block ascending.
                rank = np.where(np.isfinite(scores), scores, np.float32(-3.4028235e38))
                order = sorted(range(complete), key=lambda b: (-float(rank[b]), b))
                expected = sorted(p for b in order[:budget]
                                  for p in range(b * RATIO, b * RATIO + RATIO))
                expected += list(range(complete * RATIO, position + 1))
                for threads in (64, 256, 1024):
                    with self.subTest(position=position, scores=label, threads=threads):
                        args = [ctypes.c_uint64(scores_dev), ctypes.c_int32(complete),
                                ctypes.c_uint64(slots), ctypes.c_int32(stride),
                                ctypes.c_uint64(slots + stride * 4),
                                ctypes.c_int32(position), ctypes.c_int32(RATIO),
                                ctypes.c_int32(budget)]
                        self._launch("qsa_select_rows", 1, threads, args)
                        out = self._download(slots, stride + 1).view(np.int32)
                        self.assertEqual(int(out[stride]), len(expected))
                        self.assertEqual(out[:len(expected)].tolist(), expected)
                self._lib.flyweight_gpu_free(scores_dev)


if __name__ == "__main__":
    unittest.main()
