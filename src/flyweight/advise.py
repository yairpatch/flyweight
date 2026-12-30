"""`flyweight tune --advise`: what each setting gains here, and what it costs.

`tune` looks for one fastest setup. This looks at the settings one by one,
for the kind of work the model is used for, and says for each what it gains
on this computer and what is given up for it, so that a person can choose.

Settings come in two kinds. Free ones do the same arithmetic in another order
or place (drafts that are checked, threads, how weights are carried), so
answers are as exact as before; the best of them are adopted along the way.
The others round more, skip parts of the model, remember less or think less.
They are measured one at a time next to the adopted setup and never adopted:
the report says what they gain and what they cost. One of these that is
already on is measured by turning it off.

Everything is reported as events while it happens, so stopping early still
leaves an answer. The rest of the work, real servers timed over HTTP, is
tune's.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
import urllib.error
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import models, sysmon
from .tune import Bench, Features, Measurement, Server, _average, features_from, filler

Emit = Callable[[dict[str, Any]], None]

NORMAL_CONTEXT = 32768
LITTLE_THINKING = 1024
THINKING_CAP = 4096
BATTERY = "battery"


@dataclass(frozen=True)
class Use:
    """A kind of work: how long its prompts are, and what matters in it."""
    prompt_tokens: int
    read_weight: float
    question: str


USES = {
    "chat": Use(600, 0.2, "Now explain to a curious friend how a sailboat can move against the wind."),
    "code": Use(12000, 0.3, "Now write a new Python module that parses cron expressions and gives "
                            "the next run time, with type hints and tests."),
    "documents": Use(24000, 0.7, "Now write a detailed summary of the text above, then list what it "
                                 "leaves out."),
}

HARD_QUESTION = ("A farmer has 120 meters of fence and a straight river. She wants two equal "
                 "rectangular fields side by side along the river, with no fence on the river "
                 "side. What sizes give the most area, and why? Check the answer another way.")


@dataclass
class Choice:
    """One value of a setting, in the words people see."""
    name: str
    line: str
    cost: str
    changes: dict[str, Any]


@dataclass
class Lever:
    """A setting: the values to try, or for one that costs something, the one value."""
    id: str
    free: bool
    choices: list[Choice]
    group: str = ""                 # of one group, only one can be on
    on: bool = False                # already set in the given settings
    restore: dict[str, Any] = field(default_factory=dict)   # what turns it off


def changed(values: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    """`values` with `changes`; a change to None takes the option away."""
    out = {**values, **changes}
    return {k: v for k, v in out.items() if v is not None}


def _words(count: int) -> str:
    return f"{count} word" if count == 1 else f"{count} words"


def levers_for(model: str, base: dict[str, Any], features: Features, own_guesser: bool,
               context: int, thorough: bool, reading: bool = False) -> list[Lever]:
    """The settings worth looking at for this model, computer and setup.

    In the order of how much they usually bring; a quick search leaves out
    those that rarely do, and `reading` is for work that is mostly prompts.
    """
    levers: list[Lever] = []
    gpu, moe = features.gpu, features.moe
    path = Path(model)

    # -- free ------------------------------------------------------------------
    now = int(base.get("mtp_drafts") or 0)
    files: list[Path | None] = []
    given = base.get("mtp_model")
    if given:
        files.append(Path(str(given)))
    elif own_guesser:
        files.append(None)
    if gpu and path.is_file():
        for found in models.guessers(path)[:2 if thorough else 1]:
            if not any(f is not None and f.name == found.name for f in files):
                files.append(found)
    guesses = []
    for index, file in enumerate(files):
        counts = [7, 1] if index == 0 or not thorough else [7]
        if thorough and index == 0:
            counts = [7, 5, 3, 1]
        for count in counts:
            same_file = file is None or (given and Path(str(given)) == file)
            if count == now and same_file:
                continue
            cost = "It helps less with stories than with code."
            if file is not None:
                try:
                    cost = f"{file.stat().st_size / 1e9:.1f} GB of memory for {file.name}. " + cost
                except OSError:
                    continue
            else:
                cost = "A little graphics card memory. " + cost
            guesses.append(Choice(
                f"Guess ahead (MTP), {_words(count)}",
                "Drafts the next words and checks them all in one go.", cost,
                {"mtp_drafts": count, "mtp_model": None if file is None else str(file)}))
    if now:
        guesses.append(Choice("Stop guessing ahead (MTP)",
                              "Here the guesses take more time than they save.", "Nothing.",
                              {"mtp_drafts": None}))
    if guesses:
        levers.append(Lever("guess", True, guesses, restore={
            "mtp_drafts": base.get("mtp_drafts"), "mtp_model": given}))
    if not gpu or (moe and thorough):
        counts = sorted({max(1, features.cpus * 3 // 4), max(1, features.cpus // 2)}, reverse=True)
        current = int(base.get("cpu_threads") or 0)
        tried = [n for n in (counts if thorough else counts[-1:]) if n != current]
        if tried:
            levers.append(Lever("threads", True, [Choice(
                f"Use {n} processor threads", "Fewer of them get in each other's way less.",
                "Nothing.", {"cpu_threads": n}) for n in tried],
                restore={"cpu_threads": base.get("cpu_threads")}))
    if moe and gpu and thorough:
        ways = {"direct": Choice(
            "Load experts straight from memory", "Skips a copy on the way to the graphics card.",
            "The model's memory stays reserved, so other apps can run short.",
            {"expert_paging": "direct"}),
            "staged": Choice(
            "Load experts through a buffer", "Collects them before they go to the graphics card.",
            "Nothing.", {"expert_paging": "staged"})}
        levers.append(Lever("paging", True, [c for k, c in ways.items()
                                             if k != base.get("expert_paging")],
                            restore={"expert_paging": base.get("expert_paging")}))

    # -- at a cost --------------------------------------------------------------
    def costly(id: str, choice: Choice, on: bool, group: str = "") -> None:
        off = {key: None for key in choice.changes}
        restore = off if on else {key: base.get(key) for key in choice.changes}
        levers.append(Lever(id, False, [choice], group, on, restore))

    if gpu and moe:
        skip = base.get("route_tail_skip")
        costly("skip", Choice(
            "Skip the least important experts", "Leaves out parts of the model that are not on the card.",
            "Exactness. This is the most likely one to cause wrong answers.",
            {"route_tail_skip": skip or 7}), bool(skip))
        prior = base.get("route_prior")
        costly("prior", Choice(
            "Prefer experts already on the card", "Picks one that is ready when it fits almost as well.",
            "Exactness. Now and then it picks a worse word.",
            {"route_prior": prior or 0.75}), bool(prior))
    if gpu:
        kinds = {str(base[k]) for k in ("kv_dtype", "cache_type_k", "cache_type_v") if base.get(k)}
        packs = [("half", "q8_0", "A little exactness. Answers can be worded slightly differently."),
                 ("a quarter of", "turbo4", "Some exactness. Slips are more likely in long chats.")]
        for size, dtype, cost in packs:
            on = kinds == {dtype}
            # A cache packed some other way was chosen on purpose.
            if on or ((not kinds or kinds == {"f16"} or kinds < {"q8_0", "turbo4"})
                      and (dtype == "q8_0" or thorough)):
                costly(f"pack-{dtype}", Choice(
                    f"Pack the conversation to {size} its size",
                    "Leaves more of the graphics card for the model.", cost,
                    {"kv_dtype": dtype, "cache_type_k": None, "cache_type_v": None}), on, "pack")
    if gpu and context > NORMAL_CONTEXT:
        pages = context * 10 // 6700
        costly("short", Choice(
            f"Remember 50 pages instead of {round(pages, -1) if pages > 100 else pages}",
            "A shorter memory leaves more room for the model.",
            f"Long chats. It forgets the start of a conversation {context / NORMAL_CONTEXT:.0f} "
            "times sooner.", {"context_window": NORMAL_CONTEXT}), False)
        levers[-1].restore = {"context_window": context}
    if gpu and moe and (thorough or reading or base.get("hybrid_prefill") == "split"):
        costly("split", Choice(
            "Read prompts on the graphics card too", "The card and the processor share the work.",
            "A little exactness. The card rounds more than the processor does.",
            {"hybrid_prefill": "split"}), base.get("hybrid_prefill") == "split", "read")
        if thorough:
            costly("routed", Choice(
                "Read long prompts on the graphics card", "Sends experts through the card in batches.",
                "A little exactness, and memory that other apps cannot use.",
                {"routed_moe": True}), bool(base.get("routed_moe")), "read")
    if gpu and features.dense_bf16 and (thorough or base.get("dense_requant") == "q8"):
        costly("requant", Choice(
            "Pack the model's largest numbers", "Turns its 16-bit parts into 8-bit ones.",
            "A little exactness everywhere.", {"dense_requant": "q8"}),
            base.get("dense_requant") == "q8")
    return levers


class Disturbed(Exception):
    """The computer is no longer as fast as when the search started; says why."""


def surroundings() -> set[str]:
    """What else decides the speed: programs on the graphics card, and running on battery."""
    return sysmon.gpu_programs() | ({BATTERY} if sysmon.on_mains() is False else set())


def _difference(before: set[str], after: set[str]) -> str:
    if (BATTERY in before) != (BATTERY in after):
        return "The computer was " + ("unplugged" if BATTERY in after else "plugged in")
    started = after - before
    return " and ".join(sorted(started or before - after)) + \
        (" started" if started else " stopped") + " using the graphics card"


class UseBench(Bench):
    """Bench with prompts like the ones a kind of work has."""

    def __init__(self, use: Use, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.use, self.question = use, use.question
        self.run, self.texts = uuid.uuid4().hex, 0
        self.source = self._own_code() if use is USES["code"] else ""

    @staticmethod
    def _own_code() -> str:
        """This package's own Python; a frozen build has none on disk."""
        try:
            files = sorted(Path(__file__).parent.glob("*.py"))
            return "\n".join(f.read_text(encoding="utf-8") for f in files[:12])
        except OSError:
            return ""

    def measure(self, values: dict[str, Any], label: str) -> Measurement:
        # How well guesses do depends on the words, so every setup gets the
        # same texts. A state saved on disk would then be found again.
        self.texts = 0
        if values.get("cache_dir"):
            self.run = uuid.uuid4().hex
        return super().measure(values, label)

    def text(self, tokens: int) -> str:
        # The nonce comes first, so that no text is read from an earlier one's state.
        self.texts += 1
        nonce = f"{self.run}-{self.texts}"
        length = int(tokens * self.chars_per_token)
        if len(self.source) < length:
            return filler(tokens, self.chars_per_token, nonce)
        return f"[{nonce}]\n{self.source[:length]}"

    def fit_prompt(self, warm: Measurement, seconds: float) -> None:
        """A prompt of the use's length, or what this computer reads in `seconds`."""
        room = min(self.context, NORMAL_CONTEXT) - self.decode_tokens - 512
        self.prompt_tokens = max(256, min(self.use.prompt_tokens, room,
                                          int(warm.prefill_tps * seconds)))

    def think(self, values: dict[str, Any]) -> dict[str, Any] | None:
        """How long the model thinks about a hard question; None if it does not."""
        server = Server(self.build_argv(values), self.api_key, self.load_timeout)
        try:
            server.wait_ready()
            server.stream(filler(256, self.chars_per_token), 16, timeout=600)
            thought, total, tokens = server.time_thinking(HARD_QUESTION, THINKING_CAP, timeout=900)
        except (RuntimeError, OSError, urllib.error.URLError, ValueError):
            return None
        finally:
            server.stop()
        if thought <= 0 or total <= 0 or not tokens:
            return None
        thinking = round(tokens * min(1.0, thought / total))
        return {"thinking": thinking, "answer": tokens - thinking, "cut": tokens >= THINKING_CAP}


def _why_not(error: str) -> str:
    lowered = error.lower()
    if "timed out" in lowered or "took longer" in lowered:
        return "It is much slower with this."
    if any(w in lowered for w in ("memory", "does not fit", "requires", "cannot hold")):
        return "It does not fit on this computer."
    return "It did not start with this: " + error[:160]


def advise(bench: UseBench, base: dict[str, Any], *, model: str, own_guesser: bool | None,
           thorough: bool, time_limit: float, emit: Emit, min_gain: float = 0.04,
           around: Callable[[], set[str]] = surroundings,
           clock: Callable[[], float] = time.monotonic) -> None:
    """Measure and report; see the module docstring for the order and why."""
    started = clock()
    stopped = "done"
    try:
        stopped = _advise(bench, base, model=model, own_guesser=own_guesser, thorough=thorough,
                          time_limit=time_limit, emit=emit, min_gain=min_gain, clock=clock,
                          around=around)
    except Disturbed as other:
        # Numbers from before and after it cannot be compared, so this is the end.
        emit({"event": "result", "text": "Interrupted", "good": "no"})
        emit({"event": "disturbed", "why": str(other)})
        stopped = "disturbed"
    if stopped:
        emit({"event": "end", "stopped": stopped, "seconds": round(clock() - started)})


def _advise(bench: UseBench, base: dict[str, Any], *, model: str, own_guesser: bool | None,
            thorough: bool, time_limit: float, emit: Emit, min_gain: float,
            clock: Callable[[], float], around: Callable[[], set[str]]) -> str:
    """advise() without its end: why it stopped, or "" when the model did not start."""
    started = clock()
    durations: list[float] = []
    ahead = 0  # measurements still planned, for the time left
    others = around()

    def left() -> float:
        typical = statistics.median(durations) if durations else 20.0
        return max(0.0, min(ahead * typical, time_limit - (clock() - started)))

    def late(runs: int = 1) -> bool:
        typical = statistics.median(durations) if durations else 0.0
        return clock() - started + typical * runs > time_limit

    def timed(values: dict[str, Any], name: str, text: str) -> Measurement:
        nonlocal ahead
        emit({"event": "step", "name": name, "text": text, "left": round(left())})
        t0 = clock()
        m = bench.measure(values, name)
        # No server of ours runs here, so whatever holds the card is another program's.
        now_around = around()
        if now_around != others:
            raise Disturbed(_difference(others, now_around))
        durations.append(clock() - t0)
        ahead = max(0, ahead - 1)
        return m

    def ratios(new: Measurement, old: Measurement) -> tuple[float, float]:
        return (new.decode_tps / max(old.decode_tps, 1e-9),
                new.prefill_tps / max(old.prefill_tps, 1e-9))

    def worth(reply: float, read: float) -> float:
        weight = bench.use.read_weight
        return max(reply, 1e-9) ** (1 - weight) * max(read, 1e-9) ** weight

    def helps(reply: float, read: float) -> bool:
        """A gain people would notice, that is not paid for with the other half."""
        return max(reply, read) >= 1 + min_gain and worth(reply, read) >= 1 + min_gain / 2

    def result(text: str, good: str = "no") -> None:
        emit({"event": "result", "text": text, "good": good})

    def say(reply: float, read: float) -> str:
        parts = []
        if abs(reply - 1) >= min_gain:
            parts.append(f"{(reply - 1) * 100:+.0f}%")
        if abs(read - 1) >= 2 * min_gain:
            parts.append(f"reads {abs(read - 1) * 100:.0f}% {'faster' if read > 1 else 'slower'}")
        return ", ".join(parts) or "No gain"

    # The first load reads the model from disk and is slower for it.
    warm = timed(base, "Reading the model from disk", "This run does not count")
    if not warm.ok:
        result("Did not start")
        emit({"event": "failed", "error": _why_not(warm.error)})
        return ""
    result("Ready")
    bench.fit_prompt(warm, 20 if thorough else 10)
    now = timed(base, "Your settings now", "The speed to beat")
    if not now.ok:
        result("Did not start")
        emit({"event": "failed", "error": _why_not(now.error)})
        return ""
    # Something that takes four times as long is not worth waiting for.
    bench.limit = max(30.0, 4 * (now.ttft + bench.decode_tokens / max(now.decode_tps, 1e-9)))
    execution = now.health.get("execution", {}) if now.health else {}
    features = features_from(now.health, model, os.cpu_count() or 1, str(base.get("backend", "auto")))
    if own_guesser is None:
        own_guesser = bool(execution.get("mtp_available")) and not base.get("mtp_model")
    result(f"{now.decode_tps * 0.75:.0f} words a second")
    emit({"event": "baseline", "reply": now.decode_tps, "read": now.prefill_tps,
          "prompt_tokens": bench.prompt_tokens, "context": bench.context})
    levers = levers_for(model, base, features, own_guesser, bench.context, thorough,
                         bench.use is USES["documents"])
    ahead = sum(len(v.choices) for v in levers) + 3

    best, best_m = dict(base), now

    def tested(changes: dict[str, Any] | None, m: Measurement, again: bool = False) -> None:
        name = "the best so far" if changes is None else _flags(changes)
        emit({"event": "row", **_row(name + (" (again)" if again else ""), m)})

    slowed = False

    def repeated(items: list[tuple[str, dict[str, Any], Measurement, bool]],
                 ) -> list[tuple[Measurement, float, float]]:
        """Load the best so far and its rivals again: one lucky run must not decide.

        Each item is a name, its changes, its first measurement, and whether
        the changes turn something off, which is then credited with what is
        lost. A gain counts as the smaller of the average and the repeat
        alone, because the first run was picked for being fast.
        """
        nonlocal slowed
        old = timed(best, "The best so far", "Checking the gains again")
        result("Measured" if old.ok else "Did not run")
        tested(None, old, True)
        slowed = slowed or (old.ok and old.decode_tps < 0.85 * best_m.decode_tps)
        out = []
        for name, change, first, off in items:
            new = timed(changed(best, change), name, "Checking the gain again")
            tested(change, new, True)
            if not (new.ok and old.ok):
                out.append((first, 0.0, 0.0))
                result("Did not run")
                continue
            pairs = [(new, old), (_average(first, new), _average(best_m, old))]
            gains = [ratios(b, a) if off else ratios(a, b) for a, b in pairs]
            reply, read = min(gains, key=lambda g: worth(*g))
            result(say(reply, read), "yes" if helps(reply, read) else "no")
            out.append((_average(first, new), reply, read))
        return out

    tested({}, now)
    stopped = "done"
    for lever in (v for v in levers if v.free):
        hopeful: list[tuple[float, Choice, Measurement]] = []
        misses: list[dict[str, Any]] = []
        for choice in lever.choices:
            if late():
                stopped = "time"
                misses.append({"name": choice.name, "why": "Not tried. The time was up."})
                continue
            m = timed(changed(best, choice.changes), choice.name, choice.line)
            tested(choice.changes, m)
            if not m.ok:
                result("Did not run")
                misses.append({"name": choice.name, "why": _why_not(m.error)})
                continue
            gain = ratios(m, best_m)
            value = worth(*gain)
            result(say(*gain), "yes" if helps(*gain) else "no")
            if not helps(*gain):
                misses.append({"name": choice.name, "why": "Slower than what you have." if value <= 1 - min_gain
                               else "No gain beyond normal ups and downs."})
            else:
                hopeful.append((value, choice, m))
        if hopeful:
            hopeful.sort(key=lambda h: h[0], reverse=True)
            # Too close to call after one run each: the two best are both repeated.
            close = [h for h in hopeful[:2] if h[0] >= hopeful[0][0] * 0.9]
            again = repeated([(c.name, c.changes, m, False) for _, c, m in close])
            at = max(range(len(close)), key=lambda i: worth(*again[i][1:]))
            choice, (new, reply, read) = close[at][1], again[at]
            misses += [{"name": c.name, "why": f"Slower than {choice.name}."}
                       for _, c, _ in hopeful if c is not choice]
            if helps(reply, read):
                best, best_m = changed(best, choice.changes), new
                emit({"event": "lever", "id": lever.id, "group": "", "free": True, "on": True,
                      "name": choice.name, "line": choice.line, "cost": choice.cost,
                      "changes": choice.changes, "restore": lever.restore,
                      "reply": reply, "read": read})
            else:
                misses.append({"name": choice.name, "why": "Faster once, but not when tested again."})
        for miss in misses:
            emit({"event": "useless", **miss})

    if not late(2) and base.get("reasoning_effort") != "none" and not base.get("thinking_budget"):
        emit({"event": "step", "name": "A hard question", "text": "How long it thinks before it answers",
              "left": round(left())})
        t0 = clock()
        thinking = bench.think(best)
        durations.append(clock() - t0)
        ahead = max(0, ahead - 1)
        if thinking is None:
            result("It answers without thinking")
        else:
            seconds = (thinking["thinking"] + thinking["answer"]) / max(best_m.decode_tps, 1e-9)
            result(("More than " if thinking["cut"] else "") + f"{seconds:.0f} seconds")
            emit({"event": "thinking", **thinking})
            name = f"Stop thinking after {LITTLE_THINKING * 3 // 4 // 50 * 50} words"
            if thinking["thinking"] > LITTLE_THINKING * 1.25:
                emit({"event": "lever", "id": "think", "group": "", "free": False, "on": False,
                      "name": name, "line": "The words do not come faster, but the answer starts sooner.",
                      "cost": "Care. It gets more math and hard code wrong.",
                      "changes": {"thinking_budget": LITTLE_THINKING}, "restore": {"thinking_budget": None},
                      "reply": 1.0, "read": 1.0, "limit": LITTLE_THINKING})
            else:
                emit({"event": "useless", "name": name, "why": "It does not think for that long."})

    # -- at a cost: each next to the best free setup, and the gains once more at the end
    seen: list[tuple[Lever, Measurement, float]] = []
    hopeful_ones: list[Lever] = []
    for lever in (v for v in levers if not v.free):
        choice = lever.choices[0]
        if late(2 + len(hopeful_ones)):
            stopped = "time"
            emit({"event": "useless", "name": choice.name, "why": "Not tried. The time was up."})
            continue
        # One that is on already is measured by what the setup does without it.
        changes = lever.restore if lever.on else choice.changes
        m = timed(changed(best, changes), ("Without: " if lever.on else "") + choice.name, choice.line)
        tested(changes, m)
        if not m.ok:
            result("Did not run")
            seen.append((lever, m, 0.0))
            continue
        gain = ratios(best_m, m) if lever.on else ratios(m, best_m)
        value = worth(*gain)
        result(say(*gain), "maybe" if helps(*gain) else "no")
        seen.append((lever, m, value))
        if helps(*gain):
            hopeful_ones.append(lever)
    gains: dict[str, tuple[float, float]] = {}
    if hopeful_ones or any(m.ok and value < 0.9 for _, m, value in seen):
        rivals = [(v, m) for v, m, _ in seen if v in hopeful_ones]
        for (lever, _), (_, reply, read) in zip(rivals, repeated(
                [(v.choices[0].name, v.restore if v.on else v.choices[0].changes, m, v.on)
                 for v, m in rivals]), strict=True):
            gains[lever.id] = (reply, read)
    if slowed:
        emit({"event": "slowed"})
    for lever, m, value in seen:
        choice = lever.choices[0]
        reply, read = gains.get(lever.id, (1.0, 1.0))
        if not lever.on and not helps(reply, read):
            emit({"event": "useless", "name": choice.name, "why":
                  _why_not(m.error) if not m.ok
                  else "Faster once, but not when tested again." if lever.id in gains
                  else "Slower than without it." if value <= 1 - min_gain and not slowed
                  else "No gain beyond normal ups and downs."})
            continue
        emit({"event": "lever", "id": lever.id, "group": lever.group, "free": False, "on": lever.on,
              "name": choice.name, "line": choice.line, "cost": choice.cost,
              "changes": choice.changes, "restore": lever.restore,
              "reply": reply or 1.0, "read": read or 1.0})
    return stopped


def check(bench: UseBench, values: dict[str, Any], *, emit: Emit, seconds: float = 45.0) -> bool:
    """Measure one setup, and give it a long prompt to see that it still fits."""
    emit({"event": "step", "name": "Your choice", "text": "Timing everything together", "left": 60})
    around = surroundings()
    m = bench.measure(values, "your choice")
    around |= surroundings()  # it may be gone again by the end
    if not m.ok:
        emit({"event": "checked", "ok": False, "error": _why_not(m.error)})
        return False
    emit({"event": "step", "name": "A long conversation", "text": "Making sure it still fits",
          "left": round(seconds)})
    most = int(m.prefill_tps * seconds)
    held, error = bench.holds_context(values, max(most, 1024))
    emit({"event": "checked", "ok": held, "busy": bool(around | surroundings()),
          "reply": m.decode_tps, "read": m.prefill_tps,
          "error": "" if held else _why_not(error)})
    return held


def _flags(changes: dict[str, Any]) -> str:
    if not changes:
        return "your settings"
    from .engine_options import options_of, schema

    options = options_of(schema("serve"))
    parts = []
    for dest, value in changes.items():
        flag = options.get(dest, {}).get("flag") or "--" + dest.replace("_", "-")
        if value is None:
            continue
        if value is True:
            parts.append(flag)
        else:
            parts.append(f"{flag} {Path(str(value)).name if dest == 'mtp_model' else value}")
    return " ".join(parts) or "without " + " ".join(
        options.get(d, {}).get("flag") or d for d in changes)


def _row(flags: str, m: Measurement) -> dict[str, Any]:
    return {"flags": flags, "ok": m.ok, "prompt": round(m.prefill_tps, 1),
            "decode": round(m.decode_tps, 1), "error": m.error}


def format_advice(events: list[dict[str, Any]]) -> str:
    """The report for a terminal."""
    failed = next((e for e in events if e["event"] == "failed"), None)
    if failed:
        return "The model did not start: " + failed["error"]
    checked = next((e for e in events if e["event"] == "checked"), None)
    if checked:
        return (f"It works: {checked['reply']:.1f} tok/s, prompts at {checked['read']:,.0f} tok/s."
                if checked["ok"] else "It does not work: " + checked["error"])
    base = next(e for e in events if e["event"] == "baseline")
    lines = [f"Your settings: {base['reply']:.1f} tok/s, prompts at {base['read']:,.0f} tok/s"]
    for free, title in ((True, "Nothing to give up"), (False, "Faster, but it costs you something")):
        levers = [e for e in events if e["event"] == "lever" and e["free"] is free]
        if levers:
            lines += ["", title]
        for e in levers:
            gain = f"replies {(e['reply'] - 1) * 100:+.0f}%, prompts {(e['read'] - 1) * 100:+.0f}%"
            if "limit" in e:
                gain = "answers start sooner"
            lines += [f"  {e['name']}{' (on now)' if e['on'] and not free else ''}: {gain}",
                      f"    {_flags(e['changes'])}",
                      f"    {'Costs' if free else 'You give up'}: {e['cost']}"]
    disturbed = next((e for e in events if e["event"] == "disturbed"), None)
    if disturbed:
        lines += ["", f"{disturbed['why']}, so the rest was not tested."]
    if any(e["event"] == "slowed" for e in events):
        lines += ["", "The computer got slower during the test, so the numbers are less certain."]
    useless = [e for e in events if e["event"] == "useless"]
    if useless:
        lines += ["", "Did not help"] + [f"  {e['name']}: {e['why']}" for e in useless]
    return "\n".join(lines)


def main(args: Any, base: dict[str, Any], build_argv: Callable[[dict[str, Any]], list[str]],
         api_key: str | None) -> int:
    events: list[dict[str, Any]] = []

    def emit(event: dict[str, Any]) -> None:
        events.append(event)
        if args.json:
            print("[tune] " + json.dumps(event), file=sys.stderr, flush=True)
        elif event["event"] == "step":
            print(f"[tune] {event['name']}: {event['text']}", file=sys.stderr, flush=True)
        elif event["event"] == "result":
            print(f"[tune]   {event['text']}", file=sys.stderr, flush=True)

    thorough = args.time_limit > 10
    use = USES[args.advise or "chat"]
    context = int(args.context_window)
    room = max(64, min(context, NORMAL_CONTEXT) - 512)
    decode = min(512 if thorough else 384, room // 2)
    prompt = min(args.prompt_tokens or min(use.prompt_tokens, 2048), max(64, room - decode))
    bench = UseBench(use, str(args.model), context, prompt, decode, 2, args.load_timeout,
                     build_argv, api_key, lambda line: None)
    try:
        if args.check:
            ok = check(bench, base, emit=emit)
        else:
            advise(bench, base, model=str(args.model), own_guesser=None, thorough=thorough,
                   time_limit=args.time_limit * 60, emit=emit)
            ok = not any(e["event"] == "failed" for e in events)
    except KeyboardInterrupt:
        print("[tune] stopped", file=sys.stderr, flush=True)
        return 130
    print(json.dumps(events) if args.json else format_advice(events))
    # The app reads the outcome from the events; a refusal is an answer too.
    return 0 if ok or args.json else 1
