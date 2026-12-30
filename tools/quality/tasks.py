#!/usr/bin/env python3
"""Does the model still get things right? Questions with checkable answers.

kld.py sees small damage early but cannot say whether an answer is right. This
asks a running server questions a program can mark:

  * maths     several steps, one number as the answer;
  * code      a function, run against tests the model does not see;
  * rules     a reply that must follow exact formatting rules;
  * tools     the right function called with the right arguments;
  * session   facts from a long conversation that grows turn by turn, as an
              agent's does, so the prompt is read in steps;
  * thinking  long reasoning at the end of that conversation, watched for loops.

    python tools/quality/tasks.py run a.json --url http://127.0.0.1:8080
    python tools/quality/tasks.py compare a.json b.json

Every question comes from a seed, so two servers get the same ones, and any
OpenAI-compatible server will do. Code the model writes is checked for
anything but plain computation before it runs, in a separate process.
"""
from __future__ import annotations

import argparse
import ast
import http.client
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable

Check = Callable[[dict[str, Any]], bool]
Question = tuple[str, dict[str, Any], Check]  # id, request, is this reply right?


class Server:
    def __init__(self, url: str, timeout: float):
        self.at, self.timeout = urllib.parse.urlsplit(url), timeout

    def ask(self, request: dict[str, Any]) -> dict[str, Any]:
        """One reply, as {text, thinking, calls, finish, tokens}."""
        body = json.dumps({"model": "x", "stream": False, **request}).encode()
        for attempt in range(8):
            line = http.client.HTTPConnection(self.at.hostname or "", self.at.port, timeout=self.timeout)
            try:
                line.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
                answer = line.getresponse()
                data = answer.read()
            except (OSError, http.client.HTTPException):
                # Security software on some machines cuts local connections.
                if attempt == 7:
                    raise
                time.sleep(1)
                continue
            finally:
                line.close()
            if answer.status != 200:
                raise SystemExit(f"the server refused a question: {answer.status} {data[:300]!r}")
            reply = json.loads(data)
            choice = reply["choices"][0]
            message = choice["message"]
            return {"text": message.get("content") or "",
                    "thinking": message.get("reasoning_content") or "",
                    "calls": message.get("tool_calls") or [], "finish": choice.get("finish_reason"),
                    "tokens": (reply.get("usage") or {}).get("completion_tokens", 0)}
        raise AssertionError


def ask(text: str, tokens: int = 700, thinking: bool = False, **more: Any) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": text}], "max_tokens": tokens,
            "temperature": 0, "enable_thinking": thinking, **more}


# --- maths ------------------------------------------------------------------

def last_number(text: str) -> float | None:
    found = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text.replace("$", ""))
    return float(found[-1].replace(",", "")) if found else None


def maths(rng: random.Random, count: int) -> list[Question]:
    def shop() -> tuple[str, int]:
        boxes, each, price, broken, rent = (rng.randint(*r) for r in
                                            ((12, 48), (14, 36), (3, 19), (11, 97), (120, 900)))
        return (f"A shop receives {boxes} boxes with {each} lamps each. {broken} lamps arrive broken and "
                f"cannot be sold. The others sell for {price} dollars each, and the shop pays {rent} "
                "dollars in rent. How many dollars are left after rent?",
                (boxes * each - broken) * price - rent)

    def trains() -> tuple[str, int]:
        a, b, hours, gap = rng.randint(41, 97), rng.randint(43, 118), rng.randint(3, 9), rng.randint(13, 88)
        return (f"Two trains start {(a + b) * hours + gap} km apart and drive towards each other, one at "
                f"{a} km/h and the other at {b} km/h. How many km apart are they after {hours} hours?", gap)

    def series() -> tuple[str, int]:
        first, step, terms, minus = rng.randint(3, 40), rng.randint(3, 17), rng.randint(12, 40), rng.randint(9, 99)
        return (f"A worker lays {first} tiles on day 1 and every day lays {step} more than the day before. "
                f"After {terms} days, {minus} of all the laid tiles are removed. How many tiles remain?",
                terms * (2 * first + (terms - 1) * step) // 2 - minus)

    def remainder() -> tuple[str, int]:
        a, b, c, m = rng.randint(213, 987), rng.randint(27, 98), rng.randint(105, 999), rng.randint(17, 61)
        return f"What is the remainder when {a} * {b} + {c} is divided by {m}?", (a * b + c) % m

    out: list[Question] = []
    for index in range(count):
        text, answer = (shop, trains, series, remainder)[index % 4]()
        out.append((f"maths-{index}", ask(text + " Work it out step by step and end with the number alone "
                                          "on the last line."),
                    lambda r, answer=answer: last_number(r["text"]) == answer))  # type: ignore[misc]
    return out


# --- code -------------------------------------------------------------------

_MODULES = {"math", "re", "itertools", "collections", "functools", "heapq", "bisect", "string", "typing",
            "fractions", "decimal", "statistics", "copy", "__future__", "dataclasses"}
_FORBIDDEN = {"open", "exec", "eval", "compile", "input", "globals", "locals", "vars", "getattr", "setattr",
              "delattr", "breakpoint", "memoryview", "help", "exit", "quit"}

# Runs before the answer: its modules load, then the process may no longer open
# files, start programs or use the network. A hook cannot be taken off again.
_LOCK = f"""
import sys, traceback, {", ".join(sorted(_MODULES - {"__future__"}))}
def _lock():
    banned = ("open", "os.", "subprocess.", "socket.", "shutil.", "ctypes.", "winreg.", "_winapi.", "import")
    def hook(event, _):
        if event.startswith(banned): raise PermissionError(event)
    sys.addaudithook(hook)
source, tests = sys.stdin.read().split("\\0")
_lock()
del _lock, sys, traceback
space = {{"__name__": "answer"}}
exec(source, space)
exec(tests, space)
print("every test passed")
"""

PROBLEMS: list[tuple[str, str]] = [
    ("Write `merge(ranges)`: given a list of [start, end] integer pairs in any order, return the sorted list of "
     "merged pairs. Pairs that touch, such as [1, 2] and [2, 5], merge.",
     "assert [list(x) for x in merge([[5,7],[1,2],[2,4],[6,9]])]==[[1,4],[5,9]]\nassert list(merge([]))==[]\n"
     "assert [list(x) for x in merge([[1,10],[2,3]])]==[[1,10]]"),
    ("Write `roman(n)`: the Roman numeral of an integer from 1 to 3999.",
     "assert [roman(n) for n in (4,9,40,1994,3999)]==['IV','IX','XL','MCMXCIV','MMMCMXCIX']"),
    ("Write `evaluate(text)`: the value of an arithmetic expression with integers, + - * /, unary minus, spaces "
     "and parentheses. Use true division. Do not use eval.",
     "assert abs(evaluate('2*(3+4)-10/4')-11.5)<1e-9\nassert evaluate('-(2-5)*3')==9\n"
     "assert abs(evaluate(' 8/2/2 ')-2)<1e-9"),
    ("Write `lcs(a, b)`: the length of the longest common subsequence of two strings.",
     "assert lcs('AGGTAB','GXTXAYB')==4\nassert lcs('','x')==0\nassert lcs('abcde','ace')==3"),
    ("Write `shortest(grid)`: the fewest steps (up, down, left, right) from the top left to the bottom right cell "
     "of a list of equal-length strings, where '#' is a wall and '.' is free, or -1 if there is no way.",
     "assert shortest(['..#','#..','...'])==4\nassert shortest(['.#','#.'])==-1\nassert shortest(['.'])==0"),
    ("Write `balanced(text)`: True if every (, [ and { in the text is closed by the right bracket in the right "
     "order, ignoring every other character, else False.",
     "assert balanced('a(b[c]{d})')\nassert not balanced('(]')\nassert not balanced('((')\nassert balanced('')"),
    ("Write `spiral(matrix)`: the items of a rectangular list of lists in clockwise spiral order from the top left.",
     "assert list(spiral([[1,2,3],[4,5,6],[7,8,9]]))==[1,2,3,6,9,8,7,4,5]\n"
     "assert list(spiral([[1,2],[3,4],[5,6]]))==[1,2,4,6,5,3]\nassert list(spiral([[7]]))==[7]"),
    ("Write `encode(text)` and `decode(text)`: run-length coding, so that encode('aaab') is '3a1b' and decode "
     "undoes it. The text holds letters only.",
     "assert encode('aaab')=='3a1b'\nassert decode(encode('zzzzzzzzzzzzyx'))=='zzzzzzzzzzzzyx'\nassert encode('')==''"),
    ("Write `topological(edges, n)`: an order of the nodes 0 to n-1 in which a comes before b for every edge "
     "(a, b), or None if there is a cycle.",
     "o=list(topological([(0,1),(1,3),(2,3)],4))\nassert sorted(o)==[0,1,2,3] and o.index(0)<o.index(1)<o.index(3) "
     "and o.index(2)<o.index(3)\nassert topological([(0,1),(1,0)],2) is None"),
    ("Write `change(coins, total)`: the fewest coins that add up to total, each coin value usable any number of "
     "times, or -1 if it cannot be done.",
     "assert change([1,5,11],15)==3\nassert change([2],3)==-1\nassert change([4],0)==0"),
    ("Write `words(text, k)`: the k most frequent words of a text, lowercased, words being runs of letters, the "
     "most frequent first and ties in alphabetical order.",
     "assert list(words('The cat. the dog, a cat!',2))==['cat','the']\nassert list(words('b a',5))==['a','b']"),
    ("Write `queens(n)`: the number of ways to place n queens on an n by n board so that none attacks another.",
     "assert [queens(n) for n in (1,4,6,8)]==[1,2,4,92]"),
]


def harmless(source: str) -> bool:
    """Plain computation only: no files, no other modules, no way around the rules."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(name.name.split(".")[0] not in _MODULES for name in node.names):
                return False
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in _MODULES:
                return False
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                return False
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN or (node.id.startswith("__") and node.id != "__name__"):
                return False
    return True


def passes(reply: str, tests: str) -> bool:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reply, re.S)
    source = "\n\n".join(blocks) if blocks else reply
    if not harmless(source):
        return False
    with tempfile.TemporaryDirectory(prefix="flyweight-code-") as place:
        try:
            done = subprocess.run([sys.executable, "-I", "-c", _LOCK], input=source + "\0" + tests, cwd=place,
                                  capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10)
        except subprocess.TimeoutExpired:
            return False
    return done.returncode == 0 and done.stdout.rstrip().endswith("every test passed")


def code(_rng: random.Random, count: int) -> list[Question]:
    return [(f"code-{index}", ask(text + " Answer with one Python code block and no example calls.", 1500),
             lambda r, tests=tests: passes(r["text"], tests))  # type: ignore[misc]
            for index, (text, tests) in enumerate(PROBLEMS[:count])]


# --- rules ------------------------------------------------------------------

_TOPICS = ["keeping bees", "repairing a bicycle", "how tides work", "baking bread", "learning chess",
           "saving energy at home", "how vaccines work", "planting tomatoes", "the history of paper",
           "sleeping better", "how bridges stand", "taking good photos"]


def rules(rng: random.Random, count: int) -> list[Question]:
    out: list[Question] = []
    for index in range(count):
        topic, n = _TOPICS[index % len(_TOPICS)], rng.randint(4, 7)
        word = rng.choice(["amber", "willow", "copper", "harbor"])
        style = index % 4
        if style == 0:
            text = (f"List exactly {n} facts about {topic}. Put each on its own line starting with '* ', use no "
                    f"other lines, and end the last line with the word {word}.")

            def check(r: dict[str, Any], n: int = n, word: str = word) -> bool:
                lines = [x for x in r["text"].strip().split("\n") if x.strip()]
                return (len(lines) == n and all(x.startswith("* ") for x in lines)
                        and lines[-1].rstrip(" .!*").lower().endswith(word))
        elif style == 1:
            keys = rng.sample(["title", "summary", "level", "minutes", "tags", "author"], 4)
            text = (f"Describe an article about {topic} as one JSON object with exactly the keys "
                    f"{', '.join(keys)}, in that order. Reply with the JSON only, without a code block.")

            def check(r: dict[str, Any], keys: list[str] = keys) -> bool:  # type: ignore[misc]
                try:
                    value = json.loads(r["text"])
                except ValueError:
                    return False
                return isinstance(value, dict) and list(value) == keys
        elif style == 2:
            text = (f"Explain {topic} in exactly {n} sentences without using any digit or comma, all in lower "
                    "case.")

            def check(r: dict[str, Any], n: int = n) -> bool:  # type: ignore[misc]
                t = r["text"].strip()
                return (t == t.lower() and not re.search(r"[\d,]", t)
                        and len([s for s in re.split(r"[.!?]+(?:\s+|$)", t) if s.strip()]) == n)
        else:
            text = (f"Write a table in Markdown about {topic} with exactly 3 columns and {n} rows below the "
                    "header, and nothing else.")

            def check(r: dict[str, Any], n: int = n) -> bool:  # type: ignore[misc]
                lines = [x.strip() for x in r["text"].strip().split("\n") if x.strip()]
                return len(lines) == n + 2 and all(
                    x.startswith("|") and x.endswith("|") and x.count("|") == 4 for x in lines)
        out.append((f"rules-{index}", ask(text, 600), check))
    return out


# --- tools ------------------------------------------------------------------

def _tool(name: str, about: str, required: list[str], **fields: str) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": about, "parameters": {
        "type": "object", "required": required,
        "properties": {field: {"type": kind} for field, kind in fields.items()}}}}


TOOLS = [
    _tool("read_file", "Read part of a file", ["path"], path="string", first_line="integer", last_line="integer"),
    _tool("search", "Search the project for text", ["text"], text="string", folder="string"),
    _tool("replace", "Replace text in a file", ["path", "old", "new"], path="string", old="string", new="string"),
    _tool("run", "Run a shell command", ["command"], command="string", timeout_seconds="integer"),
]


def tools(rng: random.Random, count: int) -> list[Question]:
    out: list[Question] = []
    for index in range(count):
        path = f"src/{rng.choice(['core', 'api', 'ui'])}/{rng.choice(['loader', 'router', 'cache'])}_{rng.randint(2, 99)}.py"
        a = rng.randint(10, 400)
        b, seconds = a + rng.randint(5, 80), rng.choice([30, 45, 90])
        name = f"handle_{rng.choice(['request', 'token', 'upload'])}_{rng.randint(2, 99)}"
        text, tool, wanted = [
            (f"Show me lines {a} to {b} of {path}.", "read_file", {"path": path, "first_line": a, "last_line": b}),
            (f"Where in the folder src/api is {name} used?", "search", {"text": name, "folder": "src/api"}),
            (f"I have {path} open and it calls `{name}(x)` once. Without reading it again, replace exactly that "
             f"call with `{name}_v2(x, limit={a})`.", "replace",
             {"path": path, "old": f"{name}(x)", "new": f"{name}_v2(x, limit={a})"}),
            (f"Run `pytest -q tests/test_{name}.py -k \"not slow\"` and give up after {seconds} seconds.", "run",
             {"command": f"pytest -q tests/test_{name}.py -k \"not slow\"", "timeout_seconds": seconds}),
        ][index % 4]

        def check(r: dict[str, Any], tool: str = tool, wanted: dict[str, Any] = wanted) -> bool:
            if len(r["calls"]) != 1:
                return False
            call = r["calls"][0]["function"]
            try:
                given = json.loads(call["arguments"])
            except ValueError:
                return False
            if isinstance(given.get("folder"), str):
                given["folder"] = given["folder"].rstrip("/")
            return bool(call["name"] == tool and given == wanted)

        request = ask(text, 500, tools=TOOLS)
        request["messages"].insert(0, {"role": "system", "content": "You are a coding assistant. Use one tool call."})
        out.append((f"tools-{index}", request, check))
    return out


# --- session ----------------------------------------------------------------

_PLACES = ["Arden", "Belmont", "Corvo", "Dunmore", "Elsing", "Farrow", "Galway", "Hestia", "Ivory", "Juno"]
_THINGS = ["pump", "valve", "sensor", "motor", "filter", "relay", "panel", "boiler", "crane", "beacon"]


def _notes(rng: random.Random, number: int, size: int) -> tuple[str, dict[tuple[str, str], int]]:
    """A page of similar notes, so that finding the right one takes reading."""
    facts: dict[tuple[str, str], int] = {}
    lines = [f"Maintenance report {number}"]
    for index in range(size):
        place, thing = rng.choice(_PLACES), rng.choice(_THINGS)
        value = rng.randint(1000, 9999)
        facts[place, thing] = value
        lines.append(f"{index + 1}. {rng.choice(['Checked', 'Replaced', 'Tested', 'Cleaned'])} the {thing} at "
                     f"{place} station; its serial number in report {number} is {value}, and the next visit is in "
                     f"{rng.randint(2, 30)} days unless the {rng.choice(_THINGS)} fails first.")
    return "\n".join(lines), facts


def session(server: Server, rng: random.Random, turns: int, size: int
            ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Each turn adds a report and asks about an earlier one; the replies stay in
    the conversation. Returns the marks and the conversation."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": "You are a careful engineer. When asked for a "
                                       "serial number, answer with the number only."}]
    seen: list[dict[tuple[str, str], int]] = []
    out = []
    for turn in range(turns):
        page, facts = _notes(rng, turn + 1, size)
        seen.append(facts)
        about = rng.randrange(len(seen))
        (place, thing), value = rng.choice(sorted(seen[about].items()))
        messages.append({"role": "user", "content": f"{page}\n\nWhat is the serial number of the {thing} at {place} "
                         f"station in report {about + 1}? If it is listed there more than once, give the last."})
        reply = server.ask({"messages": messages, "max_tokens": 40, "temperature": 0, "enable_thinking": False})
        messages.append({"role": "assistant", "content": reply["text"]})
        out.append({"id": f"session-{turn}", "kind": "session", "right": last_number(reply["text"]) == value,
                    "tokens": reply["tokens"], "reply": reply["text"], "wanted": value})
    return out, messages


# --- thinking ---------------------------------------------------------------

def loops(thinking: str, window: int = 60, different: float = 0.75) -> bool:
    """A stretch of short lines said over and over ("Go.", "Writing it now.").

    Set on 28 recorded loops and 76 other long replies of Qwen4-35B-A3B: it
    finds all 28 and one of the others. Compressing the text tells them apart
    no better than chance, as the lines vary a little. Code is left out: a
    second draft of a function repeats most lines of the first.
    """
    thinking = re.sub(r"```.*?(?:```|\Z)", "", thinking, flags=re.S)
    lines = [x for x in (re.sub(r"[^\w ]", "", x.lower()).strip() for x in thinking.split("\n")) if x]
    return any(len(set(lines[end - window:end])) <= different * window for end in range(window, len(lines) + 1))


THOUGHTS = [
    "Plan a rate limiter for a web server used by thousands of clients. Compare a token bucket with a sliding "
    "window, think through races between threads, then write the class you would ship.",
    "Five friends finish a race. Ana is not first. Ben is right before Cleo. Dan is before Ana but after Cleo. Eva "
    "is not last and not first. Work out the order and prove that it is the only one.",
    "Design a small file format for storing large tables of numbers so that one column can be read without the "
    "others. Weigh three layouts, then specify the best one byte by byte.",
    "A program that copies files sometimes leaves an empty file after a power cut. Reason about every point where "
    "that can happen on Windows and Linux, then write a copy function that never does.",
    "Find the smallest positive integer that has exactly 24 divisors and is divisible by 7. Check your answer.",
    "Write a scheduler for elevators in a 40-floor building with four cars. Think through rush hours, fairness and "
    "failures, then give the algorithm in Python.",
]


def thinking(before: list[dict[str, Any]], count: int, seed: int, tokens: int) -> list[Question]:
    out: list[Question] = []
    for index in range(count):
        request = ask(THOUGHTS[index % len(THOUGHTS)], tokens, True)
        request["messages"] = before + request["messages"]
        request.update(temperature=0.6, top_p=0.95, top_k=20, seed=seed + index)
        out.append((f"thinking-{index}", request, lambda r: not loops(r["thinking"] + "\n" + r["text"])))
    return out


# --- running and comparing --------------------------------------------------

def run(args: argparse.Namespace) -> None:
    server, results = Server(args.url, args.timeout), []
    kinds = args.only.split(",") if args.only else ["maths", "code", "rules", "tools", "session", "thinking"]
    started = time.time()
    conversation: list[dict[str, Any]] = []
    for kind in kinds:
        rng = random.Random(f"{kind}-{args.seed}")
        if kind == "session":
            marks, conversation = session(server, rng, args.turns, args.page)
            results += marks
        else:
            questions = {
                "maths": lambda rng=rng: maths(rng, args.count), "code": lambda rng=rng: code(rng, args.count),
                "rules": lambda rng=rng: rules(rng, args.count), "tools": lambda rng=rng: tools(rng, args.count),
                "thinking": lambda: thinking(conversation, args.thoughts, args.seed, args.thought_tokens),
            }[kind]()
            for name, request, check in questions:
                reply = server.ask(request)
                results.append({"id": name, "kind": kind, "right": bool(check(reply)), "tokens": reply["tokens"],
                                "reply": reply["text"], "thinking": reply["thinking"], "calls": reply["calls"]})
        mine = [r for r in results if r["kind"] == kind]
        print(f"  {kind}: {sum(r['right'] for r in mine)} of {len(mine)} right, "
              f"{sum(r['tokens'] for r in mine)} tokens, {time.time() - started:.0f} s so far", flush=True)
    settings = {k: v for k, v in vars(args).items() if k not in ("out", "url", "command", "timeout")}
    Path(args.out).write_text(json.dumps({"settings": settings, "results": results}, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    wrong = [r["id"] for r in results if not r["right"]]
    print(f"{len(results) - len(wrong)} of {len(results)} right" + (f"; wrong: {', '.join(wrong)}" if wrong else ""))


def chance(only_a: int, only_b: int) -> float:
    """How often two equal models would differ at least this unevenly (sign test)."""
    n = only_a + only_b
    if not n:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n)


def compare(args: argparse.Namespace) -> None:
    a, b = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (args.a, args.b))
    if a["settings"] != b["settings"]:
        raise SystemExit("the two runs asked different questions")
    right_a, right_b = ({r["id"]: r for r in x["results"]} for x in (a, b))
    print(f"{'kind':10}{'A right':>9}{'B right':>9}{'only A':>8}{'only B':>8}  verdict")
    for kind in [*dict.fromkeys(r["kind"] for r in a["results"]), "all"]:
        ids = [i for i, r in right_a.items() if kind in (r["kind"], "all")]
        only_a = sum(right_a[i]["right"] and not right_b[i]["right"] for i in ids)
        only_b = sum(right_b[i]["right"] and not right_a[i]["right"] for i in ids)
        p = chance(only_a, only_b)
        verdict = ("no measurable difference" if p > 0.05 else
                   f"{'A' if only_a > only_b else 'B'} is better (chance alone: {p:.1%})")
        print(f"{kind:10}{sum(right_a[i]['right'] for i in ids):6}/{len(ids):<3}"
              f"{sum(right_b[i]['right'] for i in ids):5}/{len(ids):<3}{only_a:7}{only_b:8}  {verdict}")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run")
    one.add_argument("out")
    one.add_argument("--url", default="http://127.0.0.1:8080")
    one.add_argument("--seed", type=int, default=1)
    one.add_argument("--only", help="kinds to ask, separated by commas")
    one.add_argument("--count", type=int, default=12, help="questions of each short kind")
    one.add_argument("--turns", type=int, default=16, help="turns of the growing conversation")
    one.add_argument("--page", type=int, default=60, help="notes added each turn, about 45 tokens each")
    one.add_argument("--thoughts", type=int, default=6)
    one.add_argument("--thought-tokens", type=int, default=6000)
    one.add_argument("--timeout", type=float, default=600)
    two = commands.add_parser("compare")
    two.add_argument("a")
    two.add_argument("b")
    args = parser.parse_args()
    (run if args.command == "run" else compare)(args)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
