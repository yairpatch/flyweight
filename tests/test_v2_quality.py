"""The scoring call and the quality tool built on it."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.qwen4exp_gguf_fixture import GGML_NVFP4, GGML_Q8_0, Qwen4ExpSpec, build_qwen4exp_gguf
from tests.test_v2_sampling_picks import _gpu_present

_spec = importlib.util.spec_from_file_location(
    "quality_kld", Path(__file__).resolve().parents[1] / "tools/quality/kld.py")
assert _spec and _spec.loader
kld = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kld)

VOCABULARY = 12288
TEXT = [(t * 37 + 11) % 9000 + 6 for t in range(96)]
FIRST = 48


def _write_reference(path: Path, tokens, roles, conversations, rows) -> None:
    """rows: for each token, the (ids, logprobs, leftover) of what follows it, or None."""
    widths = [len(row[0]) if row else 0 for row in rows]
    arrays = {
        "tokens": np.array(tokens, np.int32), "roles": np.array(roles, np.uint8),
        "conv_off": np.array(conversations, np.int64),
        "row_off": np.concatenate([[0], np.cumsum(widths)]).astype(np.int64),
        "topk_ids": np.concatenate([row[0] for row in rows if row]).astype(np.int32),
        "topk_lp": np.concatenate([row[1] for row in rows if row]).astype(np.float32),
        "leftover": np.array([row[2] if row else 0 for row in rows], np.float32),
    }
    names = {np.dtype(v): k for k, v in kld._TYPES.items()}
    header, blob = {"__metadata__": {"model": "test"}}, b""
    for name, value in arrays.items():
        header[name] = {"dtype": names[value.dtype], "shape": list(value.shape),
                        "data_offsets": [len(blob), len(blob) + value.nbytes]}
        blob += value.tobytes()
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(len(text).to_bytes(8, "little") + text + blob)


class QualityMeasureTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory(prefix="flyweight-quality-")
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "ref.safetensors"

    def _reference(self):
        rng = np.random.default_rng(3)
        self.scores = rng.normal(0, 2, (7, 50))
        self.scores -= np.log(np.exp(self.scores).sum(1, keepdims=True))
        rows = []
        for row in self.scores:
            ids = np.argsort(-row)[:20]
            rows.append((ids, row[ids], 1 - np.exp(row[ids]).sum()))
        roles = [2, 2, 1, 1, 2, 1, 1]
        kept = [rows[i] if i + 1 < 7 and roles[i + 1] == 1 else None for i in range(7)]
        # The next words are likely ones, the last a word the reference left out.
        tokens = [0, 0, *(int(rows[i][0][1]) for i in (1, 2)), 0, int(rows[4][0][0]),
                  int(np.argmin(self.scores[5]))]
        _write_reference(self.path, tokens, roles, [0, 7], kept)
        return kld.Reference(self.path)

    def test_replies_are_found(self) -> None:
        self.assertEqual(list(self._reference().replies(0)), [(2, 4), (5, 7)])

    def test_measures(self) -> None:
        reference = self._reference()
        rows = np.array([1, 2, 4, 5])
        ids = np.stack([reference.words(r)[0] for r in rows])
        exact = np.take_along_axis(self.scores[rows], ids, 1)
        value, same, loss = kld.compare_rows(reference, rows, exact, ids[:, 0])
        np.testing.assert_allclose(value, 0, atol=1e-5)
        self.assertTrue(same.all())
        np.testing.assert_allclose(loss[:3], 0, atol=1e-5)
        self.assertTrue(np.isnan(loss[3]))
        # Another distribution: the kept words exactly, the others as one.
        other = self.scores[rows] + np.random.default_rng(4).normal(0, 0.5, (4, 50))
        other -= np.log(np.exp(other).sum(1, keepdims=True))
        value, _, loss = kld.compare_rows(
            reference, rows, np.take_along_axis(other, ids, 1), other.argmax(1))
        for index, row in enumerate(rows):
            p, q = (np.exp(s) for s in (self.scores[row], other[index]))
            kept = np.zeros(50, bool)
            kept[ids[index]] = True
            expected = (p[kept] * np.log(p[kept] / q[kept])).sum() + p[~kept].sum() * np.log(
                p[~kept].sum() / q[~kept].sum())
            self.assertAlmostEqual(value[index], expected, places=5)
        self.assertGreater(value.min(), 0)

    def test_error_bar_counts_conversations_not_words(self) -> None:
        rng = np.random.default_rng(1)
        owner = np.repeat(np.arange(100), 50)
        values = np.repeat(rng.normal(0, 1, 100), 50)  # one opinion a conversation
        mean, error = kld.spread(values, owner)
        self.assertAlmostEqual(mean, values.mean())
        self.assertAlmostEqual(error, values.std() / 10, delta=0.02)


_CHILD = r"""
import json, sys
import numpy as np
from flyweight.v2 import V2Error, V2Model
path, text, first = sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3])
V2Model.select_backend("auto")
out = {}
with V2Model(path) as model:
    with model.native_qwen_runtime(context_limit=256, expert_mode="hybrid", gpu_cache_bytes=900 << 20,
                                   mtp_drafts=3, prefill_expert_stream_mib=0) as runtime:
        runtime.prepare()
        def read(**how):
            runtime.reset()
            got = runtime.score(text, first, **how)
            return {k: v.tolist() for k, v in got.items()}
        read()  # experts settle on the GPU, which rounds differently from the CPU
        out["one"] = read(top=8)
        out["again"] = read(top=8)
        out["four"] = read(window=4, top=8)
        out["all"] = read(top=int(model.config["vocabulary_size"]))
        ids = np.array(out["one"]["ids"], np.uint32); ids[:, 5:] = 0xFFFFFFFF
        out["given"] = read(ids=ids)
        # What the engine itself would write after the same text.
        reply = []
        runtime.reset(); runtime.generate(text[:first], 12, reply.append)
        runtime.reset(); out["reply"] = reply
        out["picked"] = runtime.score(text[:first] + reply, first)["picked"].tolist()
        out["refused"] = []
        for how in (dict(first=1), dict(window=5), dict(first=len(text))):
            try: runtime.score(text, **{"first": first, **how})
            except (V2Error, ValueError): out["refused"].append(1)
print(json.dumps(out))
"""


@unittest.skipUnless(_gpu_present(), "needs a GPU")
class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with tempfile.TemporaryDirectory(prefix="flyweight-score-") as directory:
            path = Path(directory) / "model-mtp.gguf"
            build_qwen4exp_gguf(
                path,
                Qwen4ExpSpec(hidden=2048, layers=4, expert_intermediate=64, ple_head_dim=512,
                             experts=8, vocabulary=VOCABULARY),
                quantize={"output.weight": GGML_Q8_0, "ffn_gate_exps.weight": GGML_NVFP4,
                          "ffn_up_exps.weight": GGML_NVFP4, "ffn_down_exps.weight": GGML_NVFP4},
                mtp=True)
            done = subprocess.run(
                [sys.executable, "-c", _CHILD, str(path), json.dumps(TEXT), str(FIRST)],
                env=dict(os.environ, FLYWEIGHT_MTP_ADAPTIVE="0"),
                capture_output=True, text=True, timeout=300)
        if done.returncode:
            raise AssertionError(done.stderr[-4000:])
        cls.got = json.loads(done.stdout.strip().splitlines()[-1])

    def test_probabilities_add_up(self) -> None:
        everything = np.array(self.got["all"]["logprobs"])
        self.assertEqual(everything.shape, (len(TEXT) - FIRST, VOCABULARY))
        np.testing.assert_allclose(np.exp(everything).sum(1), 1, atol=1e-4)
        self.assertTrue((np.diff(everything, axis=1) <= 0).all())

    def test_words_match_their_probabilities(self) -> None:
        ids, logprobs = (np.array(self.got["all"][k]) for k in ("ids", "logprobs"))
        at = np.argmax(ids == np.array(TEXT[FIRST:])[:, None], 1)
        np.testing.assert_array_equal(
            np.take_along_axis(logprobs, at[:, None], 1)[:, 0], self.got["one"]["target"])
        given = np.array(self.got["given"]["logprobs"])
        np.testing.assert_array_equal(given[:, :5], np.array(self.got["one"]["logprobs"])[:, :5])
        self.assertTrue(np.isneginf(given[:, 5:]).all())

    def test_the_pick_is_the_best_word(self) -> None:
        for how in ("one", "four", "all", "given"):
            with self.subTest(how):
                self.assertEqual(self.got[how]["picked"], self.got[how]["best"])

    def test_drafted_passes_score_as_single_steps(self) -> None:
        one, four = (np.array(self.got[k]["target"]) for k in ("one", "four"))
        self.assertLess(np.abs(four - one).mean(), 0.05)

    def test_reads_repeat_exactly(self) -> None:
        self.assertEqual(self.got["again"], self.got["one"])

    def test_scoring_follows_the_engine(self) -> None:
        """Fed its own reply, the engine must choose every word of it again."""
        self.assertEqual(self.got["picked"], self.got["reply"])

    def test_wrong_requests_are_refused(self) -> None:
        self.assertEqual(len(self.got["refused"]), 3)


if __name__ == "__main__":
    unittest.main()
