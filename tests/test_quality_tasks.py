"""The marking of tools/quality/tasks.py: right replies pass, wrong ones do not."""

from __future__ import annotations

import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "quality_tasks", Path(__file__).resolve().parents[1] / "tools/quality/tasks.py")
assert _spec and _spec.loader
tasks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tasks)


def reply(text: str = "", calls: list | None = None, thinking: str = "") -> dict:
    return {"text": text, "calls": calls or [], "thinking": thinking, "tokens": 1}


def call(name: str, **arguments) -> dict:
    return {"function": {"name": name, "arguments": json.dumps(arguments)}}


class MarkingTests(unittest.TestCase):
    def test_same_seed_same_questions(self) -> None:
        for make in (tasks.maths, tasks.rules, tasks.tools):
            one, two = ([q[1] for q in make(random.Random("s"), 12)] for _ in range(2))
            self.assertEqual(one, two)
            self.assertEqual(len({json.dumps(q) for q in one}), 12)

    def test_last_number(self) -> None:
        for text, value in (("so 3 * 4 = 12\n**1,234**", 1234), ("$ -5.", -5), ("0.5", 0.5), ("none", None)):
            self.assertEqual(tasks.last_number(text), value)

    def test_maths_answers(self) -> None:
        questions = tasks.maths(random.Random("s"), 8)
        for _, request, check in questions:
            text = request["messages"][0]["content"]
            if "remainder when" in text:
                a, b, c, m = map(int, tasks.re.findall(r"\d+", text)[:4])
                self.assertTrue(check(reply(f"Step 1...\n{(a * b + c) % m}")))
            self.assertFalse(check(reply("123456789")))
            self.assertFalse(check(reply("")))

    def test_code_is_run(self) -> None:
        _, _, check = tasks.code(random.Random("s"), 12)[3]
        self.assertFalse(check(reply("def lcs(a, b): return 0")))
        tests = tasks.PROBLEMS[3][1]
        good = ("```python\nfrom functools import lru_cache\ndef lcs(a, b):\n    @lru_cache(None)\n"
                "    def f(i, j):\n        if i == len(a) or j == len(b): return 0\n"
                "        if a[i] == b[j]: return 1 + f(i + 1, j + 1)\n"
                "        return max(f(i + 1, j), f(i, j + 1))\n    return f(0, 0)\n```")
        self.assertTrue(tasks.passes(good, tests))
        self.assertFalse(tasks.passes(good.replace("return 1 +", "return 2 +"), tests))
        self.assertFalse(tasks.passes("I cannot do that.", tests))

    def test_code_that_reaches_out_is_not_run(self) -> None:
        for source in ("import os", "from subprocess import run", "open('x')", "().__class__", "__import__('os')",
                       "from . import x", "getattr(1, 'real')", "def broken(:"):
            self.assertFalse(tasks.harmless(source), source)

    def test_the_process_is_locked_too(self) -> None:
        """What slips through the reading of the source must still fail."""
        with tempfile.TemporaryDirectory() as place:
            path = (Path(place) / "made").as_posix()
            allowed, tasks.harmless = tasks.harmless, lambda _: True
            try:
                self.assertTrue(tasks.passes("x = 1", "assert x == 1"))
                for source in (f"open({path!r}, 'w')", f"import os; os.mkdir({path!r})",
                               "import socket; socket.socket()", "import subprocess; subprocess.run(['whoami'])"):
                    self.assertFalse(tasks.passes(source, ""), source)
            finally:
                tasks.harmless = allowed
            self.assertEqual(list(Path(place).iterdir()), [])

    def test_rules(self) -> None:
        for name, request, check in tasks.rules(random.Random("s"), 4):
            text = request["messages"][0]["content"]
            n = int((tasks.re.findall(r"\d+", text.replace("exactly 3 columns", "")) or [0])[0])
            style = int(name.split("-")[1]) % 4
            if style == 0:
                word = text.split()[-1].rstrip(".")
                good = "\n".join(["* a fact"] * (n - 1) + [f"* the last {word}."])
                bad = [good + "\n* one more", good.replace("* a", "- a"), good.replace(word, "")]
            elif style == 1:
                keys = text.split("keys ")[1].split(", in that")[0].split(", ")
                good = json.dumps(dict.fromkeys(keys, "x"))
                bad = [f"```json\n{good}\n```", json.dumps(dict.fromkeys(keys[::-1], "x")), "{}"]
            elif style == 2:
                good = " ".join(["it is so."] * n)
                bad = [good + " more.", good.replace("it", "It", 1), good.replace("is so", "is, so", 1)]
            else:
                good = "\n".join(["| a | b | c |", "|---|---|---|", *["| 1 | 2 | 3 |"] * n])
                bad = [good + "\n| 1 | 2 | 3 |", "Here it is:\n" + good, good.replace("| 1 | 2 | 3 |", "| 1 | 2 |")]
            self.assertTrue(check(reply(good)), name)
            for text in bad:
                self.assertFalse(check(reply(text)), (name, text))

    def test_tools(self) -> None:
        _, request, check = tasks.tools(random.Random("s"), 1)[0]
        a, b, path = tasks.re.search(r"lines (\d+) to (\d+) of (\S+)\.$", request["messages"][1]["content"]).groups()
        right = dict(path=path, first_line=int(a), last_line=int(b))
        self.assertTrue(check(reply(calls=[call("read_file", **right)])))
        self.assertFalse(check(reply(calls=[call("read_file", **{**right, "last_line": 1})])))
        self.assertFalse(check(reply(calls=[call("search", **right)])))
        self.assertFalse(check(reply(calls=[call("read_file", **right)] * 2)))
        self.assertFalse(check(reply("read_file")))

    def test_session_asks_for_what_it_said(self) -> None:
        class Reader:
            """Finds the answer in the conversation, as a perfect model would."""
            def ask(self, request: dict) -> dict:
                asked = request["messages"][-1]["content"]
                thing, place, report = tasks.re.search(
                    r"serial number of the (\w+) at (\w+) station in report (\d+)\?", asked).groups()
                everything = "\n".join(m["content"] for m in request["messages"])
                return reply(tasks.re.findall(
                    rf"the {thing} at {place} station; its serial number in report {report} is (\d+)", everything)[-1])

        results, _ = tasks.session(Reader(), random.Random("s"), 6, 30)
        self.assertEqual([r["right"] for r in results], [True] * 6)

    def test_loops(self) -> None:
        plain = [f"Step {i}: consider case {i * 7} of the plan and what follows from it" for i in range(200)]
        self.assertFalse(tasks.loops("\n".join(plain)))
        circling = ["Go.", "Writing it now.", "OK.", "Let me write it.", "Yes.", "Now."] * 12
        self.assertTrue(tasks.loops("\n".join(plain + circling)))
        self.assertFalse(tasks.loops("\n".join(plain + circling[:12])))
        draft = "```python\n" + "\n".join(f"line_{i} = {i}" for i in range(40)) + "\n```\n"
        self.assertFalse(tasks.loops("Once more:\n".join([draft] * 4)))

    def test_chance(self) -> None:
        self.assertEqual(tasks.chance(0, 0), 1)
        self.assertEqual(tasks.chance(3, 3), 1)
        self.assertAlmostEqual(tasks.chance(0, 6), 2 / 64)


if __name__ == "__main__":
    unittest.main()
