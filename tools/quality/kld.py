#!/usr/bin/env python3
"""How far a model file, run by this engine, has moved from the original model.

A reference file holds conversations the full-precision model wrote and, for
every word of its replies, the likeliest words with their probabilities. This
tool makes flyweight read the same conversations through the path that writes
replies and compares, word by word:

  * KLD: how far the probabilities moved (0: not at all);
  * same top word: how often both models would pick the same word;
  * perplexity ratio: how much less likely the original's words became.

The model loads exactly as `flyweight serve` loads it, with the same flags:

    python tools/quality/kld.py run a.npz --ref REF.safetensors -- MODEL.gguf --context 34000
    python tools/quality/kld.py show a.npz
    python tools/quality/kld.py compare a.npz b.npz

To judge an engine feature, run the same file with it on and off and compare:
the same words are scored in both, so small differences show. Words within a
conversation are not independent, so error bars resample whole conversations.

References in this format, for several models:
https://huggingface.co/datasets/jesdga/basalt-quality-v2 (`*_assistant` files).
The measures are those of Basalt's quality suite (github.com/jesdga95/basalt,
MIT), so results on the same reference can be set side by side.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np

ASSISTANT = 1  # the role of the words the model itself wrote
NO_WORD = 0xFFFFFFFF
_TYPES = {"I64": np.int64, "I32": np.int32, "U8": np.uint8, "F32": np.float32}


class Reference:
    """A basalt-quality-v2 reference file, mapped rather than loaded."""

    def __init__(self, path: str | Path):
        with open(path, "rb") as file:
            size = struct.unpack("<Q", file.read(8))[0]
            if size > 100 << 20:
                raise ValueError(f"{path} is not a safetensors file")
            header = json.loads(file.read(size))
        self.meta: dict[str, str] = header.pop("__metadata__", {})
        arrays = {}
        for name, entry in header.items():
            begin, end = entry["data_offsets"]
            dtype = np.dtype(_TYPES[entry["dtype"]])
            arrays[name] = np.memmap(path, dtype, "r", 8 + size + begin,
                                     ((end - begin) // dtype.itemsize,))
        self.tokens, self.roles = arrays["tokens"], arrays["roles"]
        self.conversations, self.rows = arrays["conv_off"], arrays["row_off"]
        self.top_ids, self.top_logprobs = arrays["topk_ids"], arrays["topk_lp"]
        self.leftover = arrays["leftover"]
        self.names = json.loads(self.meta["ids"]) if "ids" in self.meta else [
            f"conversation-{index}" for index in range(len(self))]

    def __len__(self) -> int:
        return len(self.conversations) - 1

    def kind(self, conversation: int) -> str:
        return self.names[conversation].split("-")[0]

    def length(self, conversation: int) -> int:
        return int(self.conversations[conversation + 1] - self.conversations[conversation])

    def replies(self, conversation: int) -> Iterator[tuple[int, int]]:
        """The [first, end) of every reply, counted from the conversation's start."""
        begin, end = self.conversations[conversation:conversation + 2]
        ours = np.asarray(self.roles[begin:end]) == ASSISTANT
        edges = np.flatnonzero(np.diff(np.concatenate([[False], ours, [False]])))
        yield from ((int(a), int(b)) for a, b in edges.reshape(-1, 2))

    def words(self, row: int) -> tuple[np.ndarray, np.ndarray, float]:
        """Row i is what follows token i: its likeliest words and the rest's share."""
        begin, end = self.rows[row:row + 2]
        return (np.asarray(self.top_ids[begin:end]), np.asarray(self.top_logprobs[begin:end]),
                float(self.leftover[row]))


def choose(reference: Reference, which: str) -> list[int]:
    """quick: every 20th conversation under 5,000 tokens. standard: those and
    the long ones (8,000 tokens and up, also a set of their own), where trouble
    with long prompts shows. full: all."""
    everything = range(len(reference))
    if which == "full":
        return list(everything)
    return [c for c in everything
            if (which != "long" and c % 20 == 0 and reference.length(c) < 5000)
            or (which != "quick" and reference.kind(c) == "long")]


def compare_rows(reference: Reference, rows: np.ndarray, logprobs: np.ndarray,
                 best: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """KLD, same top word, and the loss in the next word's log-probability (not a
    number where the reference did not keep that word) for each row."""
    kld, same = np.zeros(len(rows)), np.zeros(len(rows), bool)
    loss = np.full(len(rows), np.nan)
    for index, row in enumerate(rows):
        ids, theirs, rest = reference.words(int(row))
        ours = logprobs[index, :len(ids)].astype(np.float64)
        theirs = theirs.astype(np.float64)
        kld[index] = np.sum(np.exp(theirs) * (theirs - ours))
        if rest > 0:
            kld[index] += rest * np.log(rest / max(1.0 - np.exp(ours).sum(), 1e-12))
        same[index] = ids[0] == best[index]
        hit = np.flatnonzero(ids == reference.tokens[row + 1])
        if len(hit):
            loss[index] = theirs[hit[0]] - ours[hit[0]]
    return kld, same, loss


def score(runtime: Any, reference: Reference, conversations: list[int], window: int,
          whole: bool, log=print) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {
        name: [] for name in ("conversation", "row", "kld", "same", "loss", "slip")}
    started, done, wanted = time.time(), 0, sum(reference.length(c) for c in conversations)
    for conversation in conversations:
        begin = int(reference.conversations[conversation])
        text = np.asarray(reference.tokens[begin:reference.conversations[conversation + 1]])
        runtime.reset()
        for first, end in reference.replies(conversation):
            if whole:  # read again from the start, not on from the last turn
                runtime.reset()
            rows = np.arange(begin + first - 1, begin + end - 1)
            widths = reference.rows[rows + 1] - reference.rows[rows]
            if not widths.all():
                raise ValueError(f"{reference.names[conversation]}: a reply without scores")
            ids = np.full((len(rows), int(widths.max())), NO_WORD, np.uint32)
            for index, row in enumerate(rows):
                ids[index, :widths[index]] = reference.words(int(row))[0]
            got = runtime.score(text[:end], first, window=window, ids=ids)
            kld, same, loss = compare_rows(reference, rows, got["logprobs"], got["best"])
            for name, value in (("conversation", np.full(len(rows), conversation)),
                                ("row", rows), ("kld", kld), ("same", same), ("loss", loss),
                                ("slip", got["best"] != got["picked"])):
                parts[name].append(value)
        done += len(text)
        log(f"  {reference.names[conversation]}: {len(text)} tokens; {done / wanted:.0%} "
            f"after {time.time() - started:.0f} s", flush=True)
    return {name: np.concatenate(value) for name, value in parts.items()}


def spread(values: np.ndarray, conversations: np.ndarray, draws: int = 2000) -> tuple[float, float]:
    """The mean over words and its standard error, resampling conversations."""
    _, member = np.unique(conversations, return_inverse=True)
    totals, counts = np.bincount(member, values), np.bincount(member).astype(float)
    mean = totals.sum() / counts.sum()
    if len(counts) < 2:
        return float(mean), float("nan")
    pick = np.random.default_rng(0).integers(0, len(counts), (draws, len(counts)))
    return float(mean), float((totals[pick].sum(1) / counts[pick].sum(1)).std(ddof=1))


def load(path: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as file:
        data = {name: file[name] for name in file.files}
    return data, json.loads(str(data.pop("about")))


def groups(data: dict[str, np.ndarray], about: dict[str, Any]) -> list[tuple[str, np.ndarray]]:
    kinds = np.array([about["kinds"][str(c)] for c in data["conversation"]])
    return [(kind, kinds == kind) for kind in dict.fromkeys(kinds)] + [
        ("all", np.ones(len(kinds), bool))]


def show(path: str) -> None:
    data, about = load(path)
    print(f"{about['model']} on flyweight {about['version']}, against {about['reference']}")
    if about["switches"]:
        print("  with " + " ".join(f"{k}={v}" for k, v in about["switches"].items()))
    print(f"{'kind':14}{'words':>8}{'KLD':>20}{'same top word':>20}{'perplexity':>12}")
    for kind, mask in groups(data, about):
        owner = data["conversation"][mask]
        kld, kld_error = spread(data["kld"][mask], owner)
        same, same_error = spread(data["same"][mask] * 100.0, owner)
        kept = ~np.isnan(data["loss"][mask])
        ratio = np.exp(data["loss"][mask][kept].mean()) if kept.any() else float("nan")
        print(f"{kind:14}{mask.sum():8}{kld:11.4f} ± {kld_error:.4f}"
              f"{same:12.2f} ± {same_error:.2f}%{ratio:11.4f}x")
    slips = int(data["slip"].sum())
    print("the engine always picked its own best word" if not slips else
          f"WRONG PICKS: {slips} of {len(data['slip'])} words were not the engine's own best")


def compare(first: str, second: str) -> None:
    (a, about_a), (b, about_b) = load(first), load(second)
    if about_a["reference"] != about_b["reference"]:
        raise SystemExit("the two runs used different references")
    common, at_a, at_b = np.intersect1d(a["row"], b["row"], return_indices=True)
    if not len(common):
        raise SystemExit("the two runs scored no word in common")
    if len(common) < max(len(a["row"]), len(b["row"])):
        print(f"comparing the {len(common)} words both runs scored")
    a, b = ({k: v[at] for k, v in d.items()} for d, at in ((a, at_a), (b, at_b)))
    print(f"A: {Path(first).name}   B: {Path(second).name}")
    print(f"{'kind':14}{'KLD A':>9}{'KLD B':>9}{'B - A':>20}{'same word, B - A':>22}  verdict")
    for kind, mask in groups(a, about_a):
        owner = a["conversation"][mask]
        change, error = spread(b["kld"][mask] - a["kld"][mask], owner)
        same, same_error = spread((b["same"][mask] * 100.0) - a["same"][mask] * 100.0, owner)
        if len(np.unique(owner)) < 5:
            verdict = "too few conversations to say"
        elif abs(change) <= 2 * error or not change:
            verdict = "no measurable difference"
        else:
            verdict = "B is worse" if change > 0 else "B is better"
        print(f"{kind:14}{a['kld'][mask].mean():9.4f}{b['kld'][mask].mean():9.4f}"
              f"{change:+12.5f} ± {error:.5f}{same:+13.2f} ± {same_error:.2f} pts  {verdict}")


def open_runtime(flags: list[str]) -> tuple[Any, Any]:
    """The service `flyweight serve FLAGS` would start, without its web server."""
    from flyweight import cli

    opened: list[Any] = []
    cli._serve_http = lambda _args, service: opened.append(service) or 0  # type: ignore[assignment]
    code = cli.main(["serve", *flags])
    if code or not opened:
        raise SystemExit("the model did not load")
    runtime = getattr(opened[0], "v2_runtime", None)
    if not hasattr(runtime, "score"):
        raise SystemExit("scoring supports the models of the Qwen runtime only so far")
    return opened[0], runtime


def run(args: argparse.Namespace, flags: list[str]) -> None:
    from flyweight import cli

    # Which experts sit on the card changes the rounding, so a run must not
    # start from what earlier sessions happened to use.
    os.environ.setdefault("FLYWEIGHT_EXPERT_PROFILE", "0")
    reference = Reference(args.ref)
    conversations = choose(reference, args.slice)
    service, runtime = open_runtime(flags)
    try:
        started = time.time()
        data = score(runtime, reference, conversations, args.window, args.whole)
    finally:
        service.close()
    about = {
        "model": Path(flags[0]).name, "version": cli._version(),
        "reference": f"{reference.meta.get('model', '?')} "
                     f"{reference.meta.get('model_index_sha256', '')[:12]}",
        "flags": [Path(flag).name if os.sep in flag else flag for flag in flags[1:]],
        "switches": {k: v for k, v in sorted(os.environ.items())
                     if k.startswith("FLYWEIGHT_") and k != "FLYWEIGHT_EXPERT_PROFILE"
                     and "KEY" not in k and "TOKEN" not in k},
        "window": args.window, "slice": args.slice, "whole": args.whole,
        "seconds": round(time.time() - started),
        "kinds": {str(c): reference.kind(c) for c in conversations},
    }
    np.savez_compressed(args.out, about=json.dumps(about), **data)  # type: ignore[arg-type]
    show(args.out)


def main() -> None:
    arguments, flags = sys.argv[1:], []
    if "--" in arguments:
        cut = arguments.index("--")
        arguments, flags = arguments[:cut], arguments[cut + 1:]
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run", help="score a model: run OUT.npz --ref REF -- MODEL [serve flags]")
    one.add_argument("out")
    one.add_argument("--ref", required=True)
    one.add_argument("--slice", choices=("quick", "long", "standard", "full"), default="standard")
    one.add_argument("--window", type=int, default=1,
                     help="words per pass: 1, or up to --mtp-drafts + 1 to test the drafted path")
    one.add_argument("--whole", action="store_true",
                     help="read each turn's prompt from the start instead of building on the last turn")
    commands.add_parser("show").add_argument("run")
    two = commands.add_parser("compare")
    two.add_argument("a")
    two.add_argument("b")
    args = parser.parse_args(arguments)
    if args.command == "run":
        if not flags:
            parser.error("name the model after --")
        if not args.out.endswith(".npz"):
            parser.error("the output file must end in .npz")
        run(args, flags)
    elif args.command == "show":
        show(args.run)
    else:
        compare(args.a, args.b)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
