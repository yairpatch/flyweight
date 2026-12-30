"""`flyweight tune --advise`: what is tried, what is adopted, and what is reported."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from flyweight import advise, models, sysmon, tune
from flyweight.tune import Features, Measurement

GPU_MOE = Features(moe=True, gpu=True, mtp=False, dense_bf16=True, cpus=16)
HEALTH = {"execution": {"backend": "native-v2-cpp-cuda", "cuda_ready": True, "expert_count": 8,
                        "mtp_available": 0}}


class FakeBench(advise.UseBench):
    """Speeds from a rule instead of from servers; each measurement takes ten seconds."""

    def __init__(self, rule, use: str = "chat", context: int = 32768) -> None:
        super().__init__(advise.USES[use], "m.gguf", context, 600, 256, 2, 60.0,
                         lambda v: [], None, lambda line: None)
        self.rule, self.now, self.seen = rule, 0.0, []
        self.thinking: dict[str, Any] | None = {"thinking": 3000, "answer": 500, "cut": False}

    def measure(self, values: dict[str, Any], label: str) -> Measurement:
        self.now += 10
        self.seen.append(dict(values))
        speeds = self.rule(values)
        if speeds is None:
            return Measurement(False, error="CUDA out of memory")
        return Measurement(True, speeds[1], speeds[0], ttft=1.0, health=HEALTH)

    def think(self, values: dict[str, Any]) -> dict[str, Any] | None:
        self.now += 10
        return self.thinking


def run(bench: FakeBench, base: dict[str, Any] | None = None, model: str = "m.gguf",
        around=lambda: set(), limit: float = 3600.0, thorough: bool = False,
        own_guesser: bool = True) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with patch.object(tune, "_has_bf16_dense", return_value=False):
        advise.advise(bench, base or {}, model=model, own_guesser=own_guesser, thorough=thorough,
                      time_limit=limit, emit=events.append, clock=lambda: bench.now, around=around)
    return events


def named(events: list[dict[str, Any]], kind: str) -> dict[str, dict[str, Any]]:
    return {str(e.get("id") or e.get("name")): e for e in events if e["event"] == kind}


class LeverTests(unittest.TestCase):
    def levers(self, base=None, features=GPU_MOE, context=32768, thorough=True):
        return {v.id: v for v in advise.levers_for("m.gguf", base or {}, features, True, context, thorough)}

    def test_whatever_changes_answers_is_never_free(self) -> None:
        exact = {"mtp_drafts", "mtp_model", "cpu_threads", "expert_paging"}
        for lever in self.levers(context=131072).values():
            touched = {k for c in lever.choices for k in c.changes}
            self.assertEqual(lever.free, touched <= exact, lever.id)
            if not lever.free:
                self.assertNotEqual(lever.choices[0].cost, "Nothing.", lever.id)

    def test_only_what_applies_is_tried(self) -> None:
        dense = self.levers(features=Features(False, True, False, False, 16))
        self.assertEqual(set(dense), {"guess", "pack-q8_0", "pack-turbo4"})
        self.assertEqual(set(self.levers(features=Features(False, False, False, False, 16))),
                         {"guess", "threads"})
        self.assertNotIn("short", self.levers(context=32768))
        self.assertIn("short", self.levers(context=131072))

    def test_what_is_already_on_can_be_switched_off(self) -> None:
        levers = self.levers({"kv_dtype": "turbo4", "route_tail_skip": 6, "route_prior": 1.0})
        self.assertTrue(levers["pack-turbo4"].on and levers["skip"].on and levers["prior"].on)
        self.assertFalse(levers["pack-q8_0"].on)
        self.assertEqual(levers["skip"].choices[0].changes, {"route_tail_skip": 6})
        self.assertEqual(levers["skip"].restore, {"route_tail_skip": None})

    def test_a_guessing_file_beside_the_model_is_tried(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "Big-7B-Q8_0.gguf"
            for name in ("Big-7B-Q8_0.gguf", "mtp-Big-7B-Q8_0.gguf", "mtp-Other-7B-Q8_0.gguf", "mtp-Big-7B-Q4_K_M.gguf"):
                (Path(tmp) / name).write_bytes(b"GGUF blk.0.nextn.eh_proj" + bytes(2 << 20))
            (Path(tmp) / "mtp-Big-7B-Q8_0-new.gguf").write_bytes(b"GGUF nothing here" + bytes(2 << 20))
            self.assertEqual([p.name for p in models.guessers(model)],
                             ["mtp-Big-7B-Q8_0.gguf", "mtp-Big-7B-Q4_K_M.gguf"])
            guess = advise.levers_for(str(model), {}, GPU_MOE, False, 32768, False)[0]
            self.assertEqual(guess.choices[0].changes,
                             {"mtp_drafts": 7, "mtp_model": str(Path(tmp) / "mtp-Big-7B-Q8_0.gguf")})
            self.assertEqual(guess.restore, {"mtp_drafts": None, "mtp_model": None})


class SearchTests(unittest.TestCase):
    @staticmethod
    def rule(values: dict[str, Any]):
        reply = 100.0 * {7: 1.3, 1: 1.1}.get(values.get("mtp_drafts") or 0, 1.0)
        if values.get("route_tail_skip"):
            reply *= 1.2
        if values.get("cpu_threads"):
            reply *= 0.9
        return None if values.get("hybrid_prefill") else (reply, 1000.0)

    def test_free_gains_are_adopted_and_the_others_only_reported(self) -> None:
        bench = FakeBench(self.rule)
        events = run(bench)
        levers = named(events, "lever")
        self.assertEqual(set(levers), {"guess", "skip", "think"})
        self.assertTrue(levers["guess"]["on"])
        self.assertAlmostEqual(levers["guess"]["reply"], 1.3)
        self.assertFalse(levers["skip"]["on"])
        self.assertAlmostEqual(levers["skip"]["reply"], 1.2)
        # Everything costly was measured on top of the free gain, and none of it was kept.
        costly = [v for v in bench.seen if v.get("route_tail_skip")]
        self.assertEqual(costly, [{"mtp_drafts": 7, "route_tail_skip": 7}] * 2)
        self.assertEqual(named(events, "useless")["Prefer experts already on the card"]["why"],
                         "No gain beyond normal ups and downs.")
        self.assertEqual(events[-1]["stopped"], "done")

    def test_a_gain_that_does_not_repeat_is_not_kept(self) -> None:
        bench = FakeBench(None)
        bench.rule = lambda v: (130.0 if v.get("mtp_drafts") == 7 and len(bench.seen) == 3 else 100.0, 1000.0)
        events = run(bench)
        self.assertNotIn("guess", named(events, "lever"))
        self.assertIn("not when tested again", named(events, "useless")["Guess ahead (MTP), 7 words"]["why"])

    def test_two_close_ones_are_both_measured_again(self) -> None:
        bench = FakeBench(None)
        speeds = {7: [120.0, 110.0], 1: [118.0, 121.0]}
        bench.rule = lambda v: (speeds[v["mtp_drafts"]].pop(0) if v.get("mtp_drafts") and
                                speeds[v["mtp_drafts"]] else 100.0, 1000.0)
        guess = named(run(bench), "lever")["guess"]
        self.assertEqual(guess["changes"]["mtp_drafts"], 1)
        self.assertAlmostEqual(guess["reply"], 1.195)

    def test_every_setup_reads_the_same_texts(self) -> None:
        bench = advise.UseBench(advise.USES["code"], "m.gguf", 32768, 600, 256, 2, 60.0,
                                lambda v: [], None, lambda line: None)
        seen: list[list[str]] = []
        with patch.object(tune.Bench, "measure", side_effect=lambda *a: seen.append(
                [bench.text(300), bench.text(300)]) or Measurement(True)):
            for values in ({}, {}, {"cache_dir": "x"}):
                bench.measure(values, "")
        self.assertEqual(seen[0], seen[1])
        self.assertNotEqual(seen[0][0], seen[0][1])
        self.assertNotEqual(seen[1], seen[2])

    def test_one_that_is_on_is_measured_by_turning_it_off(self) -> None:
        bench = FakeBench(self.rule)
        skip = named(run(bench, {"route_tail_skip": 7}), "lever")["skip"]
        self.assertTrue(skip["on"])
        self.assertAlmostEqual(skip["reply"], 1.2)
        self.assertIn({"mtp_drafts": 7}, bench.seen)

    def test_the_time_limit_says_what_was_not_tried(self) -> None:
        events = run(FakeBench(self.rule), limit=45)
        self.assertEqual(events[-1]["stopped"], "time")
        self.assertIn("Not tried", named(events, "useless")["Skip the least important experts"]["why"])

    def test_another_program_on_the_card_ends_the_search(self) -> None:
        bench = FakeBench(self.rule)
        events = run(bench, around=lambda: {"Blender"} if len(bench.seen) >= 4 else set())
        self.assertEqual([e["why"] for e in events if e["event"] == "disturbed"],
                         ["Blender started using the graphics card"])
        self.assertEqual(events[-1]["stopped"], "disturbed")
        self.assertEqual(len(bench.seen), 4)
        self.assertEqual(len(named(events, "row")) and [e for e in events if e["event"] == "row"][-1]["flags"],
                         "--mtp-drafts 7")

    def test_a_small_gain_that_repeats_is_kept_whatever_the_use(self) -> None:
        for use in advise.USES:
            events = run(FakeBench(lambda v: (106.0 if v.get("kv_dtype") else 80.0 if v.get("route_prior")
                                              else 100.0, 2000.0 if v.get("hybrid_prefill") else 1000.0), use=use))
            self.assertEqual("pack-q8_0" in named(events, "lever"), use != "documents", use)
            self.assertEqual(named(events, "useless")["Prefer experts already on the card"]["why"],
                             "Slower than without it.")

    def test_unplugging_the_computer_ends_the_search(self) -> None:
        bench = FakeBench(self.rule)
        events = run(bench, around=lambda: {advise.BATTERY} if len(bench.seen) >= 5 else set())
        self.assertEqual([e["why"] for e in events if e["event"] == "disturbed"], ["The computer was unplugged"])

    def test_a_costly_gain_has_to_repeat_too(self) -> None:
        bench = FakeBench(None)
        lucky = [150.0]
        bench.rule = lambda v: (lucky.pop() if v.get("route_tail_skip") and lucky else 100.0, 1000.0)
        events = run(bench)
        self.assertNotIn("skip", named(events, "lever"))
        self.assertIn("not when tested again", named(events, "useless")["Skip the least important experts"]["why"])

    def test_a_computer_that_got_slower_is_not_blamed_on_a_setting(self) -> None:
        bench = FakeBench(None)
        bench.rule = lambda v: (100.0 if len(bench.seen) <= 6 else 50.0, 1000.0)
        events = run(bench)
        self.assertTrue(any(e["event"] == "slowed" for e in events))
        self.assertFalse([e for e in events if e["event"] == "useless" and "Slower than without" in e["why"]])

    def test_a_long_text_use_also_tries_the_ways_to_read(self) -> None:
        events = run(FakeBench(self.rule, use="documents"))
        self.assertIn("does not fit", named(events, "useless")["Read prompts on the graphics card too"]["why"])

    def test_a_model_that_does_not_start_says_why(self) -> None:
        events = run(FakeBench(lambda v: None))
        self.assertEqual(events[-1], {"event": "failed", "error": "It does not fit on this computer."})

    def test_a_model_told_not_to_think_is_not_asked_a_hard_question(self) -> None:
        events = run(FakeBench(self.rule), {"reasoning_effort": "none"})
        self.assertFalse([e for e in events if e["event"] == "thinking"])

    def test_short_thinking_needs_no_limit(self) -> None:
        bench = FakeBench(self.rule)
        bench.thinking = {"thinking": 600, "answer": 300, "cut": False}
        events = run(bench)
        self.assertNotIn("think", named(events, "lever"))
        self.assertIn("Stop thinking after 750 words", named(events, "useless"))


class ReportTests(unittest.TestCase):
    def test_the_choice_is_checked_as_a_whole(self) -> None:
        bench = FakeBench(SearchTests.rule)
        events: list[dict[str, Any]] = []
        with patch.object(bench, "holds_context", return_value=(False, "CUDA out of memory")) as held:
            self.assertFalse(advise.check(bench, {"mtp_drafts": 7}, emit=events.append))
        self.assertEqual(held.call_args.args[0], {"mtp_drafts": 7})
        self.assertEqual((events[-1]["ok"], events[-1]["error"]), (False, "It does not fit on this computer."))

    def test_a_check_beside_another_program_says_so(self) -> None:
        for around in ([set()] * 3, [set(), {"Blender"}, set()]):
            events: list[dict[str, Any]] = []
            bench = FakeBench(SearchTests.rule)
            with patch.object(bench, "holds_context", return_value=(True, "")), \
                    patch.object(advise, "surroundings", side_effect=around):
                self.assertTrue(advise.check(bench, {}, emit=events.append))
            self.assertEqual(events[-1]["busy"], {"Blender"} in around)

    def test_the_terminal_report_names_gains_and_costs(self) -> None:
        text = advise.format_advice(run(FakeBench(SearchTests.rule)))
        self.assertIn("Guess ahead (MTP), 7 words: replies +30%", text)
        self.assertIn("--route-tail-skip 7", text)
        self.assertIn("You give up: Exactness.", text)
        json.dumps(run(FakeBench(SearchTests.rule)))

    def test_programs_are_named_as_people_know_them(self) -> None:
        self.assertEqual(sysmon.program_name(r"C:\UE\Binaries\Win64\UnrealEditor-Cmd.exe"), "Unreal Editor")
        self.assertEqual(sysmon.program_name("/usr/bin/blender"), "Blender")
        self.assertEqual(sysmon.program_name("[Insufficient Permissions]"), "")


if __name__ == "__main__":
    unittest.main()
