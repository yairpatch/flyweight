"""The expert counts saved between runs, and the GPU cache they fill.

A server that starts with an empty expert cache runs most experts of its first
replies on the CPU. flyweight.expert_profile keeps what earlier replies used in
a small file, and the next start fills the cache from it.
"""

from __future__ import annotations

import math
import os
import struct
import tempfile
import unittest
from array import array
from pathlib import Path
from unittest import mock

from flyweight import expert_profile
from flyweight.expert_profile import (
    KEPT_USES,
    MAGIC,
    ExpertProfile,
    merge,
    profile_path,
    read_profile,
    write_profile,
)
from flyweight.v2 import V2Model

from tests.qwen4exp_gguf_fixture import GGML_NVFP4, Qwen4ExpSpec, build_qwen4exp_gguf


class FakeRuntime:
    """What ExpertProfile needs of a runtime."""

    def __init__(self, uses: list[float], refuse: bool = False) -> None:
        self.uses = uses
        self.refuse = refuse
        self.loaded: list[float] | None = None

    def read_expert_profile(self) -> array:
        return array("f", self.uses)

    def load_expert_profile(self, uses) -> int:
        if self.refuse:
            raise RuntimeError("the expert profile was recorded on another model")
        self.loaded = list(uses)
        return 3


class ProfileFileTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.path = self.folder / "kept" / "model.prof"

    def test_counts_come_back_as_written(self) -> None:
        uses = array("f", [0.0, 1.0, 2.5, 1e6])
        write_profile(self.path, uses)
        self.assertEqual(read_profile(self.path), uses)
        self.assertEqual([p.name for p in self.path.parent.iterdir()], ["model.prof"])

    def test_a_file_that_cannot_be_used_is_no_profile(self) -> None:
        self.assertIsNone(read_profile(self.path))
        write_profile(self.path, array("f", [1.0, 2.0]))
        good = self.path.read_bytes()
        head = len(MAGIC)
        for name, data in {
            "empty": b"",
            "cut short": good[:-1],
            "too long": good + b"\0",
            "another kind": b"X" + good[1:],
            "no counts": MAGIC + struct.pack("<I", 0),
            "only a head": good[:head],
        }.items():
            with self.subTest(name):
                self.path.write_bytes(data)
                self.assertIsNone(read_profile(self.path))

    def test_a_failed_write_keeps_the_old_counts(self) -> None:
        old = array("f", [1.0, 2.0])
        write_profile(self.path, old)
        with mock.patch.object(expert_profile.os, "replace", side_effect=OSError("busy")):
            with self.assertRaises(OSError):
                write_profile(self.path, array("f", [5.0, 5.0]))
        self.assertEqual(read_profile(self.path), old)
        self.assertEqual([p.name for p in self.path.parent.iterdir()], ["model.prof"])

    def test_runs_add_up_and_old_ones_fade(self) -> None:
        run = array("f", [1.0, 3.0])
        self.assertEqual(merge(None, run), run)
        self.assertEqual(merge(array("f", [2.0, 0.0]), run), array("f", [3.0, 3.0]))
        # Counts of another shape are another model's.
        self.assertEqual(merge(array("f", [9.0]), run), run)
        full = array("f", [KEPT_USES, 0.0])
        both = merge(full, array("f", [0.0, KEPT_USES / 4]))
        self.assertAlmostEqual(sum(both), KEPT_USES, delta=KEPT_USES * 1e-6)
        self.assertAlmostEqual(both[1], KEPT_USES / 4)
        # A run longer than all that is kept replaces what was there.
        self.assertEqual(merge(full, array("f", [0.0, 2.0 * KEPT_USES]))[0], 0.0)

    def test_where_the_file_lives(self) -> None:
        model = self.folder / "Some Model (Q6).gguf"
        model.write_bytes(b"12345")
        with mock.patch.object(expert_profile, "data_dir", return_value=self.folder):
            with mock.patch.dict(os.environ, {"FLYWEIGHT_EXPERT_PROFILE": ""}):
                first = profile_path(model)
                assert first is not None
                self.assertEqual(first.parent, self.folder / "expert-profiles")
                self.assertRegex(first.name, r"^Some-Model-Q6-?-[0-9a-f]{12}\.prof$")
                # The file it was counted on, not just any of that name.
                model.write_bytes(b"123456")
                self.assertNotEqual(profile_path(model), first)
                self.assertIsNone(profile_path(self.folder / "gone.gguf"))
            with mock.patch.dict(os.environ, {"FLYWEIGHT_EXPERT_PROFILE": "0"}):
                self.assertIsNone(profile_path(model))
            with mock.patch.dict(os.environ, {"FLYWEIGHT_EXPERT_PROFILE": str(self.path)}):
                self.assertEqual(profile_path(model), self.path)

    def test_the_suite_keeps_to_itself(self) -> None:
        # The models someone really uses have counts worth keeping.
        self.assertEqual(os.environ.get("FLYWEIGHT_EXPERT_PROFILE"), "0")


class ProfileOfARunTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "model.prof"
        patch = mock.patch.object(expert_profile, "SAVE_EVERY", 10)
        patch.start()
        self.addCleanup(patch.stop)

    def test_saves_once_there_is_something_new(self) -> None:
        write_profile(self.path, array("f", [100.0, 0.0]))
        profile = ExpertProfile(self.path)
        runtime = FakeRuntime([4.0, 5.0])
        self.assertEqual(profile.load(runtime), 3)
        self.assertEqual(runtime.loaded, [100.0, 0.0])
        self.assertFalse(profile.save(runtime))
        runtime.uses = [4.0, 6.0]
        self.assertTrue(profile.save(runtime))
        self.assertFalse(profile.save(runtime))
        # A run's counts only grow: a later save replaces the earlier one's
        # share instead of adding it again.
        runtime.uses = [4.0, 16.0]
        self.assertTrue(profile.save(runtime))
        self.assertEqual(read_profile(self.path), array("f", [104.0, 16.0]))

    def test_no_file_yet(self) -> None:
        profile = ExpertProfile(self.path)
        runtime = FakeRuntime([0.0, 12.0])
        self.assertEqual(profile.load(runtime), 0)
        self.assertIsNone(runtime.loaded)
        self.assertTrue(profile.save(runtime))
        self.assertEqual(read_profile(self.path), array("f", [0.0, 12.0]))

    def test_counts_the_engine_refuses_are_replaced(self) -> None:
        write_profile(self.path, array("f", [100.0, 0.0]))
        profile = ExpertProfile(self.path)
        runtime = FakeRuntime([0.0, 12.0], refuse=True)
        self.assertEqual(profile.load(runtime), 0)
        self.assertTrue(profile.save(runtime))
        self.assertEqual(read_profile(self.path), array("f", [0.0, 12.0]))


def _gpu_present() -> bool:
    try:
        return bool(V2Model.gpu_info()["available"])
    except Exception:
        return False


LAYERS, EXPERTS, USED = 8, 16, 2
PROMPT = [(t * 37 + 11) % 90 + 6 for t in range(48)]
REPLY = 33


class _EngineCase(unittest.TestCase):
    backend = "auto"
    budget = 60 << 20

    @classmethod
    def setUpClass(cls) -> None:
        cls._directory = tempfile.TemporaryDirectory(prefix="flyweight-profile-")
        cls.folder = Path(cls._directory.name)
        cls.path = cls.folder / "model.gguf"
        build_qwen4exp_gguf(
            cls.path,
            Qwen4ExpSpec(hidden=256, expert_intermediate=256, ple_head_dim=64,
                         layers=LAYERS, experts=EXPERTS, experts_used=USED),
            quantize={f"ffn_{role}_exps.weight": GGML_NVFP4
                      for role in ("gate", "up", "down")})

    @classmethod
    def tearDownClass(cls) -> None:
        cls._directory.cleanup()

    def _runtime(self, prepare: bool = True):
        V2Model.select_backend(self.backend)
        self.addCleanup(V2Model.select_backend, "auto")
        model = V2Model(str(self.path))
        self.addCleanup(model.close)
        runtime = model.native_qwen_runtime(
            context_limit=256, expert_mode="auto", gpu_cache_bytes=self.budget)
        self.addCleanup(runtime.close)
        if prepare:
            runtime.prepare()
        return runtime

    def _reply(self, runtime) -> list[int]:
        reply: list[int] = []
        runtime.generate(
            PROMPT, REPLY, lambda token: (reply.append(token) or len(reply) < REPLY))
        return reply


@unittest.skipUnless(_gpu_present(), "needs a GPU")
class GpuProfileTests(_EngineCase):
    def test_counts_what_replies_use(self) -> None:
        runtime = self._runtime()
        self.assertEqual(len(runtime.read_expert_profile()), 0)
        self._reply(runtime)
        uses = runtime.read_expert_profile()
        self.assertEqual(len(uses), LAYERS * EXPERTS)
        # The prompt's own routes are not the reply's.
        for layer in range(LAYERS):
            self.assertEqual(
                sum(uses[layer * EXPERTS:(layer + 1) * EXPERTS]), USED * (REPLY - 1))

    def test_a_profile_fills_the_cache(self) -> None:
        # Every layer's last expert first: what no empty cache would hold.
        uses = [float(expert + 1) for _ in range(LAYERS) for expert in range(EXPERTS)]
        runtime = self._runtime()
        slots = int(runtime.info["expert_cache_slots"])
        self.assertLess(slots, LAYERS * EXPERTS, "the cache holds every expert anyway")
        self.assertEqual(runtime.load_expert_profile(uses), slots)
        self.assertEqual(runtime.load_expert_profile(uses), 0)
        self.assertEqual(int(runtime.info["expert_cache_misses"]), 0)

    def test_a_profiled_start_misses_less(self) -> None:
        cold = self._runtime()
        self._reply(cold)
        learned = cold.read_expert_profile()
        misses = int(cold.info["expert_cache_misses"])
        cold.close()
        warm = self._runtime()
        self.assertGreater(warm.load_expert_profile(learned), 0)
        self._reply(warm)
        self.assertLess(int(warm.info["expert_cache_misses"]), misses)

    def test_counts_that_cannot_be_right_are_refused(self) -> None:
        good = [1.0] * (LAYERS * EXPERTS)
        runtime = self._runtime(prepare=False)
        with self.assertRaisesRegex(RuntimeError, "after preparing"):
            runtime.load_expert_profile(good)
        runtime.prepare()
        for bad, reason in (
            (good[:-1], "another model"),
            ([], "another model"),
            ([math.nan] + good[1:], "invalid count"),
            ([math.inf] + good[1:], "invalid count"),
            ([-1.0] + good[1:], "invalid count"),
        ):
            with self.subTest(reason=reason, bad=bad[:1]):
                with self.assertRaisesRegex(RuntimeError, reason):
                    runtime.load_expert_profile(bad)
        # Nothing used yet: nothing to go by.
        self.assertEqual(runtime.load_expert_profile([0.0] * len(good)), 0)
        self.assertEqual(len(self._reply(runtime)), REPLY)

    def test_the_idle_engine_saves_and_the_next_one_loads(self) -> None:
        path = self.folder / "between-runs.prof"
        with mock.patch.dict(os.environ, {"FLYWEIGHT_EXPERT_PROFILE": str(path)}), \
                mock.patch.object(expert_profile, "SAVE_EVERY", 100):
            first = self._runtime()
            self.assertEqual(first.open_expert_profile(self.path), 0)
            first.engine_idle_maintenance()
            self.assertFalse(path.exists(), "saved a run that has replied nothing")
            self._reply(first)
            first.engine_idle_maintenance()
            self.assertEqual(read_profile(path), first.read_expert_profile())
            first.close()
            second = self._runtime()
            self.assertGreater(second.open_expert_profile(self.path), 0)


class CpuProfileTests(_EngineCase):
    # No GPU cache to fill: nothing is counted, loaded or written.
    backend = "cpu"
    budget = 0

    def test_nothing_to_do(self) -> None:
        path = self.folder / "cpu.prof"
        with mock.patch.dict(os.environ, {"FLYWEIGHT_EXPERT_PROFILE": str(path)}):
            runtime = self._runtime()
            self.assertEqual(runtime.open_expert_profile(self.path), 0)
            self.assertIsNone(runtime.expert_profile)
            self.assertEqual(len(runtime.read_expert_profile()), 0)
            runtime.engine_idle_maintenance()
        self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
