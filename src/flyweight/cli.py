from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import sysconfig
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from .server import serve as serve_http
from .tune import KNOB_NAMES as TUNE_SETTINGS
from .v2 import (
    AUTO_PROMPT_CACHE_MIB as _AUTO_PROMPT_CACHE_MIB, V2Error, V2Model, V2QwenRuntime,
)


EXPERT_MODE_CHOICES = (
    "cpu", "auto", "resident", "hybrid", "gpu",
    "legacy-paging", "legacy-hybrid",
)
KV_TYPES = ("auto", "f32", "f16", "bf16", "q8_0", "turbo3", "turbo4")
AUTO_PROMPT_CACHE_MIB = _AUTO_PROMPT_CACHE_MIB
# Offered when a safetensors checkpoint is opened, smallest first. GGUF models
# carry their own quantization and are never asked about.
QUANT_CHOICES = ("ask", "IQ2_XS", "Q2_K", "IQ3_XXS", "Q3_K", "IQ4_XS", "Q4_K",
                 "Q5_K", "Q6_K",
                 "Q8_0", "F32")
# What the loader packs when nothing says otherwise, and so what the prompt
# offers as its default.
DEFAULT_QUANT = "Q6_K"


def _version() -> str:
    """The installed version, or a placeholder when running from a checkout."""
    from importlib.metadata import PackageNotFoundError, version

    # The distribution is published as flyweight-llm; a checkout installed
    # before the rename still answers to the bare name.
    for distribution in ("flyweight-llm", "flyweight"):
        try:
            return version(distribution)
        except PackageNotFoundError:
            continue
    return "unknown"


def _select_backend(args: argparse.Namespace) -> str:
    """Settle the GPU backends against CPU before anything allocates.

    Every command that builds a runtime calls this: allocations belong to
    whichever backend was active when they were made, so it has to happen
    before the model is opened rather than wherever the flag is read.
    """
    selected = V2Model.select_backend(getattr(args, "backend", "auto"))
    if selected == "cpu":
        print(
            "[flyweight] running on the CPU backend; decode will be far slower "
            "than a GPU",
            file=sys.stderr,
        )
    return selected


def _steady_state_counters(start, end):
    if start is None:
        return None
    fields = (
        "decode_calls", "decode_nanoseconds", "route_wait_nanoseconds",
        "expert_page_nanoseconds", "tail_wait_nanoseconds",
        "expert_compute_nanoseconds", "expert_cache_hits",
        "expert_cache_misses", "expert_cache_evictions",
    )
    # Opt-in probe (FLYWEIGHT_ROUTE_RECURRENCE); absent from older runtimes and
    # all-zero when it is off, so it is reported only once it has samples.
    recurrence_fields = (
        "route_recurrence_observations", "route_recurrence_prev_hits",
        "route_recurrence_window_hits", "route_recurrence_layer_samples",
        "route_recurrence_window_experts", "route_recurrence_resident",
        "route_recurrence_miss_in_window", "route_recurrence_miss_cold",
    )
    delta = {field: end[field] - start[field] for field in fields}
    recurrence = {
        field: end.get(field, 0) - start.get(field, 0)
        for field in recurrence_fields
    }
    calls = delta["decode_calls"] or 1
    lookups = delta["expert_cache_hits"] + delta["expert_cache_misses"]
    routes = recurrence["route_recurrence_observations"]
    summary = {
        "decode_calls": delta["decode_calls"],
        "route_wait_ns_per_token": delta["route_wait_nanoseconds"] / calls,
        "expert_page_ns_per_token": delta["expert_page_nanoseconds"] / calls,
        "tail_wait_ns_per_token": delta["tail_wait_nanoseconds"] / calls,
        "expert_compute_ns_per_token": delta["expert_compute_nanoseconds"] / calls,
        "decode_ns_per_token": delta["decode_nanoseconds"] / calls,
        "expert_cache_hits": delta["expert_cache_hits"],
        "expert_cache_misses": delta["expert_cache_misses"],
        "expert_cache_evictions": delta["expert_cache_evictions"],
        "expert_cache_hit_rate": delta["expert_cache_hits"] / (lookups or 1),
    }
    if routes:
        summary.update({
            "route_recurrence_observations": routes,
            "route_recurrence_prev_rate":
                recurrence["route_recurrence_prev_hits"] / routes,
            "route_recurrence_window_rate":
                recurrence["route_recurrence_window_hits"] / routes,
            "route_recurrence_window_experts_per_layer":
                recurrence["route_recurrence_window_experts"] /
                (recurrence["route_recurrence_layer_samples"] or 1),
            "route_recurrence_resident_rate":
                recurrence["route_recurrence_resident"] / routes,
            "route_recurrence_miss_in_window_rate":
                recurrence["route_recurrence_miss_in_window"] / routes,
            "route_recurrence_miss_cold_rate":
                recurrence["route_recurrence_miss_cold"] / routes,
        })
    return summary


def _benchmark_native_prefill(runtime, prompt_tokens: list[int]) -> tuple[int, float]:
    first_tokens: list[int] = []
    started = time.perf_counter()
    runtime.generate(prompt_tokens, 1, first_tokens.append)
    elapsed = time.perf_counter() - started
    if len(first_tokens) != 1:
        raise RuntimeError("native prefill did not produce exactly one token")
    return first_tokens[0], elapsed


def _drop_file_cache(path: Path) -> None:
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        raise RuntimeError("--cold-cache requires POSIX_FADV_DONTNEED support")
    descriptor = os.open(path, os.O_RDONLY)
    try:
        # The hasattr above is the guard; mypy does not narrow module
        # attributes through it, and on a Windows runner the os stub has
        # neither name.
        os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)  # type: ignore[attr-defined]
    finally:
        os.close(descriptor)


def _prefill_cache_seed(value: str) -> int | str:
    normalized = value.lower()
    if normalized in {"auto", "off"}:
        return normalized
    try:
        count = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "expected auto, off, or an integer within [0, 256]"
        ) from error
    if not 0 <= count <= 256:
        raise argparse.ArgumentTypeError(
            "expected auto, off, or an integer within [0, 256]"
        )
    return count


def _gpu_layers(value: str) -> int | str | None:
    # None is auto-fit. Any count at or past the model's dense blocks keeps
    # them all on the GPU, so `all` (and llama.cpp's habitual 999) need no
    # knowledge of the model here.
    # Accepts an integer count (e.g. 10), ranges (e.g. 1-10), specific layers
    # (e.g. 1,3,8,10), or mixed selections (e.g. 1-5,8,10-12).
    normalized = value.strip().lower()
    if normalized == "auto":
        return None
    if normalized == "all":
        return 1 << 30
    if "," in value or "-" in value:
        for part in value.split(","):
            p = part.strip()
            if not p:
                raise argparse.ArgumentTypeError(
                    "expected auto, all, a non-negative integer count, or a layer selection like '1-10', '1,3,8,10', or '1-5,8,10-12'"
                )
            if "-" in p:
                range_parts = p.split("-")
                if len(range_parts) != 2:
                    raise argparse.ArgumentTypeError(f"invalid layer range: {p!r}")
                try:
                    start = int(range_parts[0].strip())
                    end = int(range_parts[1].strip())
                except ValueError as error:
                    raise argparse.ArgumentTypeError(
                        f"invalid layer range indices in {p!r}"
                    ) from error
                if start < 0 or end < 0 or start > end:
                    raise argparse.ArgumentTypeError(
                        f"invalid layer range {start}-{end}: indices must be non-negative and start <= end"
                    )
            else:
                try:
                    idx = int(p)
                except ValueError as error:
                    raise argparse.ArgumentTypeError(
                        f"invalid layer index in {p!r}"
                    ) from error
                if idx < 0:
                    raise argparse.ArgumentTypeError(
                        f"invalid layer index {idx}: must be non-negative"
                    )
        return value.strip()
    try:
        count = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "expected auto, all, a non-negative integer count, or a layer selection like '1-10', '1,3,8,10', or '1-5,8,10-12'"
        ) from error
    if count < 0:
        raise argparse.ArgumentTypeError(
            "expected auto, all, a non-negative integer count, or a layer selection like '1-10', '1,3,8,10', or '1-5,8,10-12'"
        )
    return count


def _prompt_cache_budget(value: str) -> int:
    normalized = value.lower()
    if normalized == "auto":
        return AUTO_PROMPT_CACHE_MIB
    if normalized == "off":
        return 0
    try:
        budget = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "expected auto, off, or a non-negative MiB budget"
        ) from error
    if not 0 <= budget < AUTO_PROMPT_CACHE_MIB:
        raise argparse.ArgumentTypeError(
            "expected auto, off, or a non-negative MiB budget"
        )
    return budget


class _HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Keeps hand-written epilogs intact and states each default exactly once.

    argparse's own ``ArgumentDefaultsHelpFormatter`` appends a default to every
    option including the ones whose help already gives theirs, which reads as a
    stutter, and it reflows the epilog, which is where the examples live.
    """

    def __init__(self, prog: str) -> None:
        # The flags here are long; at the default help position most of them
        # push their description onto a line of its own.
        super().__init__(prog, max_help_position=34)

    def _fill_text(self, text: str, width: int, indent: str) -> str:
        # Raw layout is wanted for the blocks that were laid out by hand -- the
        # worked examples in an epilog -- and not for a group's one-line
        # description, which raw formatting would run off the terminal.
        if "\n" in text.strip():
            return super()._fill_text(text, width, indent)
        return argparse.HelpFormatter._fill_text(self, text, width, indent)

    def _get_help_string(self, action: argparse.Action) -> str:
        help_text = action.help or ""
        default = action.default
        if not help_text or "default" in help_text or not action.option_strings:
            return help_text
        # `is` rather than `in`: 0 == False, and a zero default is meaningful
        # here -- it is how "automatic" is spelled for most of the budgets.
        if default is None or default is False or default is argparse.SUPPRESS:
            return help_text
        return f"{help_text} (default: %(default)s)"


def _add_model_argument(parser: argparse.ArgumentParser) -> argparse._ArgumentGroup:
    """The model every command takes, and how it is read.

    Returns the group so a command can keep the checkpoint options together
    with the path they apply to.
    """
    group = parser.add_argument_group("model")
    group.add_argument(
        "model", type=Path, metavar="MODEL",
        help="a .gguf file, or a directory holding a safetensors checkpoint "
             "(quantized on first open, then cached)",
    )
    group.add_argument(
        "--quant", choices=QUANT_CHOICES, default=None, metavar="FORMAT",
        help="quantization for a safetensors checkpoint, one of "
             + ", ".join(QUANT_CHOICES)
             + "; 'ask' prompts and is what a terminal gets, otherwise "
             + f"{DEFAULT_QUANT}. A .gguf carries its own and ignores this",
    )
    group.add_argument(
        "--imatrix", type=Path, default=None, metavar="PATH",
        help="importance matrix (llama.cpp imatrix.dat) that weights IQ "
             "packing; an imatrix.dat beside the checkpoint is used "
             "automatically, and 'off' disables that",
    )
    return group


def _add_backend_option(group: argparse._ArgumentGroup) -> None:
    """Whether a GPU is used at all -- separate from --device, which picks one."""
    group.add_argument(
        "--backend", choices=("auto", "cuda", "rocm", "cpu"), default="auto",
        help="where the runtime executes; auto uses CUDA, then ROCm (AMD "
             "RDNA GPUs), when a driver is present and falls back to the CPU "
             "backend otherwise",
    )
    group.add_argument(
        "--device", type=int, default=0, metavar="N",
        help="GPU device index to run on",
    )


def _format_bytes(count: int) -> str:
    value = float(count)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{value:,.1f} {unit}" if unit != "B" else f"{value:,.0f} B"
        value /= 1024.0
    raise AssertionError("unreachable")


def _quant_menu(options: list[dict[str, object]], default: str) -> str:
    """The menu text. Separate from the asking so it can be tested as a value."""
    lines = []
    for index, option in enumerate(options, start=1):
        name = str(option["name"])
        # An option this checkpoint cannot use keeps its number, so the numbering
        # does not depend on the model and a habit does not misfire.
        if str(option.get("unavailable", "")):
            lines.append(f"  {index}) {name:<7} {'--':>11}"
                         f"   unavailable: {option['unavailable']}")
            continue
        cached = int(option["cache_bytes"]) > 0
        note = ("cached, opens immediately" if cached
                else f"packs on first open, writes {_format_bytes(int(option['arena_bytes']))}")
        mark = "  [default]" if name == default else ""
        lines.append(
            f"  {index}) {name:<7} {_format_bytes(int(option['arena_bytes'])):>11}"
            f"   {note}{mark}"
        )
    return "\n".join(lines)


def _quant_from_answer(
    answer: str, options: list[dict[str, object]], default: str
) -> str | None:
    """A menu answer resolved to a quantization name, or None if it is not one.

    Accepts the number, the name in any case, and the name with the underscore
    left out -- "q4k" is what a hurried typist writes.
    """
    text = answer.strip()
    if not text:
        return default
    # An unavailable option is not an answer: picking it would only fail at
    # load, and the menu already says why.
    names = [str(option["name"]) for option in options
             if not str(option.get("unavailable", ""))]
    numbered = [str(option["name"]) for option in options]
    if text.isdigit():
        index = int(text)
        chosen = numbered[index - 1] if 1 <= index <= len(numbered) else None
        return chosen if chosen in names else None
    folded = text.upper().replace("_", "").replace("-", "")
    for name in names:
        if folded == name.upper().replace("_", ""):
            return name
    return None


def _unavailable_reason(text: str, options: list[dict[str, object]]) -> str:
    """Why `text` named an option that cannot be chosen, or empty."""
    text = text.strip()
    selected: dict[str, object] | None = None
    if text.isdigit():
        index = int(text)
        if 1 <= index <= len(options):
            selected = options[index - 1]
    else:
        folded = text.upper().replace("_", "").replace("-", "")
        for option in options:
            if folded == str(option["name"]).upper().replace("_", ""):
                selected = option
                break
    if selected is None:
        return ""
    reason = str(selected.get("unavailable", ""))
    return f"{selected['name']} is unavailable here: {reason}" if reason else ""


def _resolve_quant(args: argparse.Namespace) -> None:
    """Settle the quantization before anything opens the model.

    The loader reads FLYWEIGHT_HF_QUANT, so a choice made here is published as
    that variable -- which also means an explicitly exported one wins over the
    prompt, since the caller has already answered the question.

    Prompting is for a person at a terminal. A pipe, a service manager or CI
    gets the loader's default, which is what it got before this existed.
    """
    # Published the same way the quantization is: the loader reads the
    # variable, and an explicitly exported one wins over the flag.
    imatrix = getattr(args, "imatrix", None)
    if imatrix is not None and "FLYWEIGHT_HF_IMATRIX" not in os.environ:
        os.environ["FLYWEIGHT_HF_IMATRIX"] = str(imatrix)

    requested = getattr(args, "quant", None)
    if requested and requested != "ask":
        os.environ["FLYWEIGHT_HF_QUANT"] = requested
        return
    if requested is None:
        if os.environ.get("FLYWEIGHT_HF_QUANT"):
            return
        if not (sys.stdin.isatty() and sys.stderr.isatty()):
            return
    model = getattr(args, "model", None)
    if model is None or not Path(model).is_dir():
        return

    from .v2 import V2Error

    try:
        options = V2Model.hf_quant_options(model)
    except (V2Error, OSError):
        # Not a checkpoint this runtime can describe -- a GGUF, an unsupported
        # architecture, an unreadable directory. Whatever it is, the load path
        # reports it far better than a menu could, so leave it to fail there.
        return
    if not options:
        return

    print(f"\n{Path(model).name} is a safetensors checkpoint. "
          "Choose how to quantize it:", file=sys.stderr)
    print(_quant_menu(options, DEFAULT_QUANT), file=sys.stderr)
    for _ in range(3):
        try:
            # The question goes to stderr rather than through input()'s own
            # prompt, which writes to stdout -- `inspect` prints JSON there.
            print(f"quantization [{DEFAULT_QUANT}]: ", end="", flush=True,
                  file=sys.stderr)
            answer = input()
        except EOFError:
            # stdin closed under us. Answering for the caller is better than
            # failing here; the loader's own default is the answer.
            print(file=sys.stderr)
            break
        except KeyboardInterrupt:
            # Interrupting a question means stop, not "pick the default".
            print(file=sys.stderr)
            raise SystemExit(130)
        chosen = _quant_from_answer(answer, options, DEFAULT_QUANT)
        if chosen:
            os.environ["FLYWEIGHT_HF_QUANT"] = chosen
            return
        # Picking an unavailable option deserves its reason, not the generic
        # rejection: "not one of the options" against a menu that plainly
        # shows the number reads as a broken prompt.
        unavailable = _unavailable_reason(answer, options)
        if unavailable:
            print(unavailable, file=sys.stderr)
            continue
        print(f"not one of the options; enter 1-{len(options)} or a name",
              file=sys.stderr)
    print(f"using {DEFAULT_QUANT}", file=sys.stderr)
    os.environ["FLYWEIGHT_HF_QUANT"] = DEFAULT_QUANT


def _add_runtime_options(
    parser: argparse.ArgumentParser, *, serving: bool,
    cache_default: int = 0, omit: tuple[str, ...] = (),
) -> None:
    """The knobs shared by every command that builds a native runtime.

    Split by how often a flag is reached for rather than by what it touches:
    the first group is what a deployment sets when the automatic choice is
    wrong for its machine, the second is paging and prefix-reuse policy that
    exists mostly for measurement. Nothing here is hidden -- a flag the caller
    cannot see is a flag they cannot use, and these are exactly the ones the
    README recommends when a model does not fit in VRAM.

    `omit` names flags a command overrides for itself, so it does not offer a
    setting it is going to ignore.
    """
    placement = parser.add_argument_group(
        "hardware and placement",
        "Where the weights and caches live. Chosen automatically from the "
        "model and the GPU; set these to override that choice.",
    )
    tuning = parser.add_argument_group(
        "advanced tuning",
        "Paging, prefetch and prefix-reuse policy. The defaults are the "
        "measured best on the models this runtime ships for.",
    )

    def add(group: argparse._ArgumentGroup, *flags: str, **kwargs: object) -> None:
        if flags[0] in omit:
            return
        group.add_argument(*flags, **kwargs)  # type: ignore[arg-type]

    add(
        placement, "--expert-mode", "--moe-device", dest="expert_mode",
        choices=EXPERT_MODE_CHOICES, default="auto",
        help="where mixture-of-experts weights run: cpu keeps every routed "
             "expert on the host, auto holds a stable hot set on the GPU, "
             "resident requires all of them to fit in VRAM. The rest are "
             "compatibility spellings of the old paging policies",
    )
    add(
        placement, "--gpu-cache-mib", type=int, default=0, metavar="MIB",
        help="VRAM budget for the routed-expert cache; 0 fits it to free "
             "memory at load, which is what makes placement vary run to run",
    )
    add(
        placement, "--n-gpu-layers", "-ngl", "--gpu-layers", dest="gpu_layers",
        type=_gpu_layers, default=None, metavar="N",
        help="layers kept on the GPU, the rest on the CPU (llama.cpp's -ngl; "
             "attention and KV stay on the GPU either way). Accepts a count (e.g. 10), "
             "a range (e.g. 1-10), specific layers (e.g. 1,3,8,10), or a mix "
             "(e.g. 1-5,8,10-12). Dense models: blocks whose feed-forward stays on "
             "the GPU. MoE models: pinned whole expert layers on GPU, the rest on "
             "CPU; an N that does not fit whole (or all) takes the hot-expert "
             "cache over every layer instead. auto fits to free VRAM; all keeps "
             "as much on the GPU as fits",
    )
    add(
        placement, "--cpu-threads", type=int, default=0, metavar="N",
        help="worker threads for CPU expert execution; 0 picks from the host",
    )
    add(
        placement, "--parallel", type=int, default=1, dest="parallel_sequences",
        metavar="N",
        help="independent sequence slots, each with its own KV and recurrent "
             "state; more slots isolate concurrent conversations and cost VRAM",
    )
    add(
        placement, "--scratch-context", type=int, default=0, metavar="TOKENS",
        help="context for the sequence slots past the first; every slot "
             "reserves its whole context up front, so sizing the side slots "
             "for side traffic (titles, summaries, short subagent calls) "
             "hands the difference to the expert cache. Prompts too long for "
             "a scratch slot are never routed to one. Needs --parallel 2+",
    )
    add(
        placement, "--cache", "--prompt-cache-mib", dest="prompt_cache_mib",
        type=_prompt_cache_budget, default=cache_default,
        metavar="{auto,off,MIB}",
        help="host RAM budget for displaced conversations, restored by longest "
             "matching prefix: auto (an eighth of free RAM, capped at 8 GiB), "
             "off, or a MiB figure"
             # The budget is carried as a MiB count, so the automatic setting
             # would otherwise print as its sentinel.
             + (" (default: auto)" if cache_default else " (default: off)"),
    )
    # Only the server keeps a prompt cache by default, and only it has a
    # shutdown to save at.
    if cache_default:
        add(
            placement, "--cache-dir", dest="prompt_cache_dir", default=None,
            metavar="DIR",
            help="keep the prompt cache on disk here across restarts: written "
                 "at shutdown, read back at startup within the --cache budget. "
                 "Each model and configuration gets its own subdirectory, and "
                 "entries saved under different settings are never restored",
        )
    add(
        placement, "--kv-dtype", "--kv-cache-type", dest="kv_dtype",
        choices=KV_TYPES, default=None,
        help="KV cache precision shorthand (e.g. q8_0, turbo4, f16). "
             "Sets both the key and value cache.",
    )
    add(
        placement, "--cache-type-k", choices=KV_TYPES, default="f16",
        help="KV cache key precision; q8_0 roughly halves KV memory and auto "
             "grades it per layer. A quantized cache is never selected on your "
             "behalf, so this stays f16 until it is set",
    )
    add(
        placement, "--cache-type-v", choices=KV_TYPES, default="f16",
        help="KV cache value precision, as --cache-type-k",
    )
    add(
        placement, "--dense-requant", choices=("auto", "q8", "off"),
        default="off",
        help="whether BF16 dense weights are repacked to Q8_0 for the GPU; "
             "auto decides from VRAM pressure, off keeps checkpoint precision",
    )
    add(
        placement, "--mtp-drafts", type=int, default=0, metavar="N",
        help="speculative decode: tokens drafted per verified step, up to 8; "
             "0 disables it",
    )
    add(
        placement, "--mtp-model", type=Path, metavar="PATH",
        help="optional MTP-only GGUF overlay; when omitted, the draft head "
             "embedded in the target model is used",
    )
    add(
        placement, "--loops", type=int, default=0, metavar="N",
        help="Dory 2.0 only: how many times its recurrent layers run per token, "
             "1 to 4. More loops answer better and cost more time and KV "
             "memory; NVIDIA suggests 2 for everyday use (default 0: the "
             "checkpoint's own count)",
    )
    add(
        placement, "--ple", type=Path, metavar="PATH",
        help="read a Qwen4 model's n-gram (PLE / Engram) table from this "
             "file instead of the model's own last shard: a table-only GGUF, "
             "or the shard of another quant of the same model that holds it",
    )
    add(
        placement, "--mmproj", type=Path, metavar="PATH",
        help="vision tower (llama.cpp mmproj-*.gguf, qwen3vl_merger projector) "
             "for image input on Qwen 3.5-family and Qwen3.8-Flash-Next "
             "checkpoints; for a Mistral 5 GGUF, Mistral's own checkpoint "
             "folder, whose tower it reads",
    )
    add(
        placement, "--image-max-tokens", type=int, default=1024, metavar="N",
        help="largest merged-token budget an image is resized to (each token "
             "covers a 32x32 pixel block, 28x28 on Mistral 5; default 1024; "
             "Mistral 5 reserves its tower's GPU memory for it at load, 0 "
             "leaves the tower out)",
    )
    add(
        placement, "--image-urls", choices=("public", "allow", "deny"), default="public",
        help="which http(s) URLs an image part may name for the server to "
             "fetch: those on public addresses, any (your own network "
             "included), or none; data: URLs are always accepted",
    )
    add(
        placement, "--image-model", type=Path, metavar="DIR",
        help="image generation: a Z-Image-Turbo or Qwen-Image-2.1 diffusers "
             "snapshot directory (text_encoder/, transformer/, vae/), served at "
             "/v1/images/generations beside the chat model",
    )
    add(
        placement, "--image-transformer", type=Path, default=None, metavar="PATH",
        help="path to a DiT transformer weights file (.gguf) or directory to use "
             "with --image-model, overriding transformer/",
    )
    add(
        placement, "--image-max-size", type=int, default=0, metavar="N",
        help="largest image side a request may ask the image model for "
             "(default 0: the model's own, 1024 for Z-Image and 2048 for "
             "Qwen-Image-2.1). The workspace starts sized for 1024 and grows "
             "when a request needs more; a request the card cannot fit fails "
             "on its own",
    )
    add(
        placement, "--image-reserve", action="store_true",
        help="allocate the image model's workspace for --image-max-size at "
             "startup instead of growing it on demand, so a large render "
             "cannot lose the memory to the chat model later",
    )
    add(
        placement, "--image-weights", choices=("auto", "device", "host"), default="auto",
        help="where the image model's weights live: on the GPU, pinned in host "
             "memory and streamed a layer at a time (leaves the card to the "
             "chat model, costs a few seconds per image), or auto: host when "
             "they would take more than half the card",
    )
    add(
        placement, "--image-precision", choices=("fast", "balanced", "exact"), default="balanced",
        help="fast: Q8 activations on int8 tensor cores; balanced: bf16 "
             "activations over the Q8_0 weights on bf16 tensor cores (the "
             "reference's own numerics); exact: f32 activations everywhere "
             "but the stored weights, several times slower",
    )

    add(
        tuning, "--hybrid-prefill", choices=("split", "cpu"), default=None,
        help="during prompt processing, whether routed experts split across "
             "the resident GPU set and the host, or all run on the host "
             "(default: cpu under --expert-mode auto, split otherwise)",
    )
    add(
        tuning, "--expert-residency", choices=("mutable", "immutable"),
        default=None,
        help="whether the GPU hot set may move during decode; immutable "
             "freezes it per request, which makes placement reproducible "
             "(default: mutable -- a frozen set leaves decode stuck with "
             "whatever the prompt put there, and nearly every lookup misses)",
    )
    add(
        tuning, "--expert-paging", choices=("auto", "staged", "direct"),
        default="auto",
        help="how experts reach the GPU: staged copies through a pinned "
             "buffer, direct DMAs from registered (locked) host memory. auto "
             "picks direct only when RAM holds the whole model with room to "
             "spare and uploads are on the critical path: streamed GPU "
             "experts, or MTP/lookup drafting. Direct locks the pages, so on a "
             "box where the experts nearly fill RAM, long prompts can push the "
             "rest into swap",
    )
    add(
        tuning, "--route-prior", type=float, default=None, metavar="X",
        help="APPROXIMATE (changes outputs): pick each token's experts on "
             "router logit + X for experts already in the GPU cache, so more "
             "routes hit it; the weights stay the router's own. Hybrid "
             "Flash-Next: 0.75 gives ~+15%% decode for ~1 pt of top-1 "
             "agreement, 1.5 ~+30%% for ~4 pts (off by default)",
    )
    add(
        tuning, "--route-tail-skip", type=int, default=None, metavar="RANK",
        help="APPROXIMATE (changes outputs): drop a routed expert that misses "
             "the GPU cache when it sits at rank >= RANK of the top-k, "
             "instead of computing it on the CPU; the other weights are not "
             "renormalized. Hybrid Flash-Next: 7 gives ~+25%% decode for "
             "~1.7 pts of top-1 agreement (off by default)",
    )
    add(
        tuning, "--routed-moe", action="store_true", default=None,
        help="run prompt processing's routed experts through the block-table "
             "MMQ kernels, which is several times faster than the host expert "
             "phase on checkpoints whose experts do not fit in VRAM. Supplies "
             "the settings it depends on (direct expert paging, a prefill "
             "expert stream budget, a prefill cache seed, host-side prefill "
             "placement) unless you asked for something else, in which case it "
             "refuses to start rather than quietly not engaging",
    )
    add(
        tuning, "--prefill-cache-seed", type=_prefill_cache_seed, default=None,
        metavar="{auto,off,N}",
        help="hottest prompt-routed experts to pin per layer once the prompt "
             "is done, so decode does not fault them back in one at a time "
             "(default: auto, or off under a legacy paging mode)",
    )
    add(
        tuning, "--cpu-prefetch-mib", type=int, default=0, metavar="MIB",
        help="budget for warming host expert pages from the prompt's routing; "
             "0 disables it",
    )
    add(
        tuning, "--cpu-prefetch-auto", action="store_true",
        help="size that warmup from host memory instead, and skip it unless "
             "enough pages are actually cold",
    )
    add(
        tuning, "--next-layer-prefetch", type=int, default=0, metavar="N",
        help="experts to page-hint per layer from observed layer-to-layer "
             "routing, within [0, 64]; 0 disables the prediction",
    )
    add(
        tuning, "--swa-full", action="store_true",
        help="keep full-size KV for sliding-window layers, so any shared "
             "prefix can be reused rather than only a recent one",
    )
    if serving:
        add(
            tuning, "--prefill-checkpoint-interval", type=int, default=256,
            metavar="N",
            help="prompt position of the first mid-prefill snapshot; 0 keeps "
                 "end-of-prompt snapshots only",
        )
        add(
            tuning, "--prefill-checkpoint-slots", type=int, default=4,
            metavar="N",
            help="how many prefix-reuse snapshots are retained at once",
        )


_DESCRIPTION = """\
Native GGUF inference for Qwen, Laguna, Muse, DeepSeek-V4 and Gemma models.

Every command takes a MODEL: a .gguf file, or a directory holding a
safetensors checkpoint, which is quantized on first open and then cached.\
"""

_EPILOG = """\
examples:
  flyweight serve model.gguf
      serve the OpenAI and Anthropic APIs, plus a chat UI, on port 8000

  flyweight generate model.gguf --prompt "Explain MoE routing." --max-tokens 128
      one answer on stdout, no server

  flyweight benchmark model.gguf --prompt hi --chat
      prompt and steady-state decode speed as JSON

  flyweight inspect model.gguf
      metadata, config and tensor list as JSON

  flyweight app
      the desktop app: choose a model in a window and press Start

Run `flyweight COMMAND --help` for one command's full options; each groups
its flags by what they do. The older serve-v2 / generate-text-v2 /
benchmark-v2 / inspect-gguf / probe-native-v2 spellings are still accepted.\
"""


class _Parser(argparse.ArgumentParser):
    """A parser whose unknown-command error names only the real commands.

    argparse builds `invalid choice` out of every registered alias, so a typo
    was answered with fourteen names, ten of which are legacy spellings that
    the help does not mention and nobody should learn.
    """

    def _check_value(self, action: argparse.Action, value: object) -> None:
        if isinstance(action, argparse._SubParsersAction) and (
            value not in action.choices
        ):
            # The canonical name of each command, as set by `_add_command`.
            names = [str(entry.metavar) for entry in action._choices_actions]
            raise argparse.ArgumentError(
                action,
                f"invalid command {value!r}; choose from " + ", ".join(names),
            )
        super()._check_value(action, value)


def _add_command(
    commands: argparse._SubParsersAction, name: str, *,
    aliases: tuple[str, ...] = (), help: str, description: str = "",
    usage: str, epilog: str = "",
) -> argparse.ArgumentParser:
    """One subcommand, listed under its canonical name.

    `help` is the one-line entry in the command list, kept short enough to fit
    beside the name; `description` is what the command's own --help opens with.

    Legacy spellings stay accepted but do not appear beside the name they are
    aliases of: `probe (probe-native, probe-native-v2, probe-qwen-native-v2)`
    spent four times the width of the command on names nobody should type. The
    top-level epilog says they still work.
    """
    parser = commands.add_parser(
        name, aliases=aliases, help=help,
        description=description or help[0].upper() + help[1:] + ".",
        usage=f"flyweight {usage}", epilog=epilog,
        formatter_class=_HelpFormatter,
    )
    # argparse renders the aliases into the listing entry, and offers no
    # supported way to keep them out of it.
    commands._choices_actions[-1].metavar = name
    return parser


class _ExplicitContext(argparse.Action):
    """Store the context and remember that the caller typed it.

    A typed context is a decision; the default is a guess the runtime may
    shrink to what the card holds. The runtime is told which it got, so the
    number on the command line is honored rather than silently reduced.
    """

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace.context_explicit = True


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="flyweight",
        description=_DESCRIPTION,
        epilog=_EPILOG,
        formatter_class=_HelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"flyweight {_version()}",
    )
    # Listed in the order a new user meets them: serve is the product, the rest
    # support it. The metavar is spelled out because argparse would otherwise
    # print every alias of every command in the usage line.
    commands = parser.add_subparsers(
        dest="command", required=True, title="commands", metavar="COMMAND",
    )

    serve = _add_command(
        commands, "serve", aliases=("serve-v2",),
        help="serve the OpenAI/Anthropic APIs and chat UI",
        description="Serve a model over the OpenAI and Anthropic HTTP APIs, "
                    "with a chat UI at the same address.",
        usage="serve MODEL [--host ADDR] [--port PORT] [options]",
        epilog="""\
examples:
  flyweight serve model.gguf
      http://127.0.0.1:8000/ for the chat UI, /v1 for OpenAI clients and
      /v1/messages for Anthropic ones

  flyweight serve model.gguf --context 65536 --max-tokens 16384
      a longer context window, and longer answers within it

  flyweight serve model.gguf --parallel 2 --cache 4096
      two isolated conversation slots and 4 GiB of host prompt cache

  flyweight serve moe.gguf --expert-mode cpu --cpu-threads 12 \\
      --cache-type-k q8_0 --cache-type-v q8_0
      a mixture-of-experts checkpoint whose experts do not fit in VRAM

Sampling flags set the server-wide default for a setting. A request that
carries its own value still wins, and a flag left off leaves whatever the
checkpoint's generation_config.json says.\
""",
    )
    _add_model_argument(serve)
    endpoint = serve.add_argument_group("server")
    endpoint.add_argument(
        "--host", default="127.0.0.1", metavar="ADDR",
        help="address to bind; 0.0.0.0 exposes the server beyond this machine",
    )
    endpoint.add_argument(
        "--port", type=int, default=8000, metavar="PORT", help="port to bind",
    )
    endpoint.add_argument(
        "--model-name", metavar="NAME",
        help="name this model answers to in the API and in /v1/models "
             "(default: taken from the checkpoint)",
    )
    endpoint.add_argument(
        "--api-key", metavar="KEY",
        help="require this bearer token on every request; defaults to "
             "FLYWEIGHT_API_KEY, and no key means no authentication",
    )
    endpoint.add_argument(
        "--cors-origin", metavar="ORIGIN",
        help="let web pages from this origin use the server, such as "
             "https://app.example, or every page with '*'; without it, only "
             "the built-in UI, pages on this computer and desktop apps",
    )
    endpoint.add_argument(
        "--strict-model", action="store_true",
        help="reject a request naming a model other than the loaded one, "
             "instead of serving it anyway",
    )
    endpoint.add_argument(
        "--concurrency", "--max-concurrent-requests",
        dest="max_concurrent_requests", type=int, default=64, metavar="N",
        help="requests admitted to inference at once; the rest are refused "
             "with HTTP 429 and a Retry-After header",
    )
    endpoint.add_argument(
        "--max-connections", type=int, default=128, metavar="N",
        help="open HTTP connections accepted at once",
    )
    endpoint.add_argument(
        "--request-timeout-seconds", type=float, default=30.0, metavar="S",
        help="how long a client may take to send a request before its "
             "connection is dropped",
    )
    endpoint.add_argument(
        "--sse-keepalive-seconds", type=float, default=10.0, metavar="S",
        help="interval between keepalive comments on an idle stream",
    )

    serve.add_argument(
        "--quiet", "-q", action="store_true",
        help="print nothing but failures: no per-request statistics",
    )
    serve.add_argument(
        "--verbose", "-v", dest="verbose", action="store_true",
        help="add the HTTP access log and prefix-cache diagnostics",
    )

    limits = serve.add_argument_group(
        "generation defaults",
        "What a request gets when it does not say otherwise.",
    )
    limits.add_argument(
        "--context", "--context-window", dest="context_window", type=int,
        default=32768, metavar="N", action=_ExplicitContext,
        help="maximum prompt + output tokens per sequence (default 32768; a "
             "value you pass is honored as-is rather than shrunk to fit the GPU)",
    )
    limits.add_argument(
        "--max-tokens", "--max-new-tokens", dest="max_new_tokens", type=int,
        default=4096, metavar="N",
        help="generated tokens for a request that sets no max_tokens of its "
             "own; a request's own value is honored as-is, bounded only by "
             "the context window",
    )
    limits.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh"),
        default=None,
        help="thinking budget for checkpoints that grade it, clamped to the "
             "levels the checkpoint's own template names (Qwen3.5 and "
             "Flash-Next read low/medium/xhigh and default to xhigh, their "
             "maximum, so high is served as xhigh); none turns reasoning off "
             "for requests that ask for nothing, for clients that express "
             "'thinking off' by sending no field at all",
    )
    # One flag per setting in sampling.SERVER_SETTINGS so this list cannot fall
    # behind the sampler, giving request > flag > generation_config.json beside
    # the model > built-in.
    #
    # The penalties matter here because they are not a nicety on a low-bit
    # checkpoint -- they are what keeps it from looping, and they apply to
    # greedy decode, which is the default. A client that cannot send extra body
    # fields, and several coding harnesses cannot, has no other way to set them.
    from .sampling import SERVER_SETTINGS
    for setting in SERVER_SETTINGS:
        built_in = _sampling_defaults().get(setting.name)
        limits.add_argument(
            f"--{setting.name.replace('_', '-')}",
            type=setting.kind, default=None,
            metavar="N" if setting.kind is int else "X",
            help=setting.help
                 + (f" (default: {built_in})" if built_in is not None else ""),
        )
    limits.add_argument(
        "--max-tool-call-tokens", type=int, default=0, metavar="N",
        help="abandon a tool call that has run this long without closing; "
             "0 leaves it bounded only by --max-tokens, since a legitimate "
             "call can be as large as the file it writes",
    )
    limits.add_argument(
        "--thinking-budget", type=int, default=None, metavar="N",
        help="thinking-token cap for requests that enable thinking without "
             "naming a budget; the block is closed at the cap and the answer "
             "resumes. Left unset, the cap guards only /v1/messages (Claude "
             "Code sends a budget-less 'adaptive' on every request) at 2048 "
             "tokens, and OpenAI-endpoint clients think uncapped as they "
             "would against llama-server. A value set here applies to every "
             "endpoint; an explicit reasoning_budget_tokens overrides; 0 "
             "disables the cap everywhere",
    )
    limits.add_argument(
        "--freeze-total-tokens", action="store_true",
        help="pin the <total_tokens>N tokens left</total_tokens> counter "
             "Claude Code rewrites in the history on every request, so the "
             "prompt cache reuses the whole conversation instead of "
             "re-evaluating everything after the counter each turn; prefer "
             "--strip-total-tokens, which also covers a counter the client "
             "inserts rather than rewrites; /v1/messages only",
    )
    limits.add_argument(
        "--strip-total-tokens", action="store_true",
        help="delete those counters from the rendered history instead of "
             "pinning them, so a counter Claude Code inserts or moves "
             "mid-history cannot split the prompt either; supersedes "
             "--freeze-total-tokens when both are given; /v1/messages only",
    )
    _add_backend_option(
        serve.add_argument_group(
            "backend", "Which processor runs the model.",
        )
    )
    _add_runtime_options(
        serve, serving=True, cache_default=AUTO_PROMPT_CACHE_MIB,
    )

    generate = _add_command(
        commands, "generate", aliases=("generate-text-v2",),
        help="print one response and exit",
        description="Generate a single response locally and print it, with no "
                    "server and no conversation state.",
        usage="generate MODEL --prompt TEXT [options]",
        epilog="""\
examples:
  flyweight generate model.gguf --prompt "Explain sliding-window attention."

  flyweight generate model.gguf --prompt "Refactor this." \\
      --system "You are a terse code reviewer." --max-tokens 512

  flyweight generate model.gguf --prompt hi --temperature 0.7 --seed 7
      a sampled answer that repeats exactly on the same seed\
""",
    )
    _add_model_argument(generate)
    request = generate.add_argument_group("request")
    request.add_argument(
        "--prompt", required=True, metavar="TEXT",
        help="the user message, rendered through the model's chat template",
    )
    request.add_argument(
        "--system", metavar="TEXT", help="optional system message",
    )
    request.add_argument(
        "--max-tokens", "--max-new-tokens", dest="max_new_tokens", type=int,
        default=64, metavar="N", help="maximum generated tokens",
    )
    request.add_argument(
        "--context", "--context-window", dest="context_window", type=int,
        default=32768, metavar="N", action=_ExplicitContext,
        help="maximum prompt + output tokens (default 32768; honored as-is)",
    )
    request.add_argument(
        "--enable-thinking", action="store_true",
        help="let a thinking model reason before answering, where its template "
             "makes that optional",
    )
    sampling = generate.add_argument_group("sampling")
    # llama.cpp's defaults, the same ones `serve` falls back to.
    sampling.add_argument(
        "--temperature", type=float, default=0.8, metavar="X",
        help="sampling temperature; 0 is greedy",
    )
    sampling.add_argument(
        "--top-k", type=int, default=40, metavar="N",
        help="how many candidates the sampler considers",
    )
    sampling.add_argument(
        "--top-p", type=float, default=0.95, metavar="X",
        help="nucleus cut over those candidates, in (0, 1]",
    )
    sampling.add_argument(
        "--min-p", type=float, default=0.05, metavar="X",
        help="drop candidates below this fraction of the best one's "
             "probability, in [0, 1] (0 disables)",
    )
    sampling.add_argument(
        "--seed", type=int, metavar="N",
        help="fixed RNG seed, for a sample that reproduces",
    )
    _add_backend_option(
        generate.add_argument_group("backend", "Which processor runs the model.")
    )
    _add_runtime_options(generate, serving=True)

    benchmark = _add_command(
        commands, "benchmark", aliases=("benchmark-v2",),
        help="measure prompt and decode speed",
        description="Measure preparation, prompt and steady-state decode "
                    "speed, and print the report as JSON.",
        usage="benchmark MODEL [--prompt TEXT] [options]",
        epilog="""\
examples:
  flyweight benchmark model.gguf --prompt "Explain MoE routing." --chat
      the usual shape: a real chat-formatted prompt, default 128 decode tokens

  flyweight benchmark model.gguf --prompt hi --chat \\
      --context 32768 --warmup 10 --iterations 30

  flyweight benchmark model.gguf --tokens 1,2,3 --cold-cache
      raw token ids, with the file cache dropped first so the load is timed

The report separates preparation, prompt-plus-first-token, and steady decode,
and gives the first and last decode windows separately so a rate that decays
with context cannot hide inside one average.\
""",
    )
    _add_model_argument(benchmark)
    workload = benchmark.add_argument_group("workload")
    workload.add_argument(
        "--prompt", metavar="TEXT",
        help="prompt text; without it, --tokens is used",
    )
    workload.add_argument(
        "--chat", action="store_true",
        help="render --prompt through the model's chat template first, which "
             "is what a served request actually looks like",
    )
    workload.add_argument(
        "--tokens", default="0", metavar="IDS",
        help="comma-separated prompt token ids, used when --prompt is absent",
    )
    workload.add_argument(
        "--warmup", type=int, default=3, metavar="N",
        help="decode tokens generated before measurement starts",
    )
    workload.add_argument(
        "--iterations", type=int, default=128, metavar="N",
        help="measured decode tokens after warmup",
    )
    workload.add_argument(
        "--context", type=int, default=2048, metavar="N",
        help="context limit the runtime is built with; the prompt plus every "
             "generated token must fit",
    )
    workload.add_argument(
        "--cold-cache", action="store_true",
        help="drop the model file from the page cache first, so preparation "
             "includes reading it from disk",
    )
    benchmark_sampling = benchmark.add_argument_group("sampling")
    benchmark_sampling.add_argument(
        "--temperature", type=float, default=0.0, metavar="X",
        help="sampling temperature; 0 is greedy, which is what a speed "
             "measurement usually wants",
    )
    benchmark_sampling.add_argument(
        "--top-k", type=int, default=0, metavar="N",
        help="how many candidates the sampler considers; 0 keeps all of them",
    )
    benchmark_sampling.add_argument(
        "--top-p", type=float, default=0.0, metavar="X",
        help="nucleus cut over those candidates; 0 disables it",
    )
    benchmark_sampling.add_argument(
        "--expert-top-k", type=int, default=0, metavar="N",
        help="route at most this many experts per token; 0 uses the model's "
             "own count. Trades output quality for speed, so it measures a "
             "cheaper model than the one being served",
    )
    benchmark_sampling.add_argument(
        "--expert-top-p", type=float, default=0.0, metavar="X",
        help="keep routed experts up to this cumulative router probability; "
             "0 disables the cut",
    )
    _add_backend_option(
        benchmark.add_argument_group("backend", "Which processor runs the model.")
    )
    _add_runtime_options(benchmark, serving=False)

    inspect = _add_command(
        commands, "inspect", aliases=("inspect-gguf", "inspect-gguf-v2"),
        help="print model metadata as JSON",
        description="Print the model's file metadata, resolved config and "
                    "tensor list as JSON.",
        usage="inspect MODEL [options]",
        epilog="""\
examples:
  flyweight inspect model.gguf
  flyweight inspect model.gguf | jq .config.architecture

A safetensors checkpoint is packed before it can be described, so the first
inspect of one does the same work as the first serve of it.\
""",
    )
    _add_model_argument(inspect)

    plan = _add_command(
        commands, "plan",
        help="show where the model's weights and caches would go",
        description="Load the model with the given placement options, print "
                    "where its weights, KV cache and expert cache went on the "
                    "GPU and in RAM, and exit.",
        usage="plan MODEL [options]",
        epilog="""\
examples:
  flyweight plan model.gguf
  flyweight plan model.gguf --context 65536 --kv-dtype q8_0 -ngl 40
  flyweight plan model.gguf --json

Takes serve's placement options, so the report is what serve with the same
flags would get. It reads back what prepare allocated rather than predicting
it, which means it uploads the weights; a model that fails to fit fails here
the same way. serve and generate print the same report at startup.\
""",
    )
    _add_model_argument(plan)
    plan.add_argument(
        "--context", "--context-window", dest="context_window", type=int,
        default=32768, metavar="N", action=_ExplicitContext,
        help="context limit, as serve's (default 32768; a value you pass is "
             "honored as-is rather than shrunk to fit the GPU)",
    )
    plan.add_argument(
        "--json", action="store_true",
        help="print the plan's raw fields as JSON instead of the table",
    )
    _add_backend_option(
        plan.add_argument_group("backend", "Which processor runs the model.")
    )
    _add_runtime_options(plan, serving=False)

    tune = _add_command(
        commands, "tune",
        help="find the fastest serve settings for a model on this machine",
        description="Start real servers with different settings, time each "
                    "one over HTTP, and report the fastest setup that holds "
                    "the context you asked for.",
        usage="tune MODEL --context N [--goal GOAL] [--time-limit MIN] [options]",
        epilog="""\
examples:
  flyweight tune model.gguf --context 32768
      twenty minutes of searching for the best balance of prompt and
      generation speed at a 32K context
  flyweight tune moe.gguf --context 65536 --goal prefill --time-limit 40
  flyweight tune model.gguf --context 16384 --skip mtp --json
  flyweight tune model.gguf --context 65536 --advise code --time-limit 5
      what each setting gains for coding, and what it costs

Settings are tried one at a time from the ones given (any serve option may be
passed and is kept), most consequential first, and only those that apply to
this model and machine: expert placement, KV cache precision, MTP drafts,
dense requant, prefill paths, CPU threads, expert paging. A win is kept only
when it holds up measured again. Approximate routing options are never tried.
The best setup is loaded once more with a prompt that fills the context.
Stop any other server using the GPU first: it changes what fits.\
""",
    )
    _add_model_argument(tune)
    search = tune.add_argument_group("search")
    search.add_argument(
        "--context", "--context-window", dest="context_window", type=int,
        default=32768, metavar="N", action=_ExplicitContext,
        help="the context window the setup must hold (default 32768)",
    )
    search.add_argument(
        "--goal", choices=("balanced", "prefill", "decode"), default="balanced",
        help="what fastest means: prompt processing and generation equally, "
             "or mostly one of them",
    )
    search.add_argument(
        "--advise", choices=("chat", "code", "documents"), default=None,
        help="instead of one winner, say for each setting what it gains in "
             "this kind of work and what you give up for it",
    )
    search.add_argument(
        "--check", action="store_true",
        help="only time the given settings, and see that a long prompt fits",
    )
    search.add_argument(
        "--time-limit", type=float, default=20.0, metavar="MIN",
        help="minutes to search; it stops starting new setups after this",
    )
    search.add_argument(
        "--skip", action="append", metavar="SETTING",
        choices=TUNE_SETTINGS,
        help="a setting not to try (repeatable): " + ", ".join(TUNE_SETTINGS),
    )
    search.add_argument(
        "--prompt-tokens", type=int, default=0, metavar="N",
        help="benchmark prompt length (default: half the context, at most 4096)",
    )
    search.add_argument(
        "--decode-tokens", type=int, default=128, metavar="N",
        help="tokens generated per measurement",
    )
    search.add_argument(
        "--repeats", type=int, default=2, metavar="N",
        help="measured requests per setup, after one warm-up",
    )
    search.add_argument(
        "--min-gain", type=float, default=3.0, metavar="PERCENT",
        help="smallest improvement worth changing a setting for",
    )
    search.add_argument(
        "--load-timeout", type=float, default=900.0, metavar="SECONDS",
        help="give up on a setup that has not loaded after this long",
    )
    search.add_argument(
        "--no-verify", action="store_true",
        help="skip the final full-context check of the best setup",
    )
    search.add_argument(
        "--json", action="store_true", help="print the report as JSON",
    )
    _add_backend_option(
        tune.add_argument_group("backend", "Which processor runs the model.")
    )
    _add_runtime_options(tune, serving=True, cache_default=AUTO_PROMPT_CACHE_MIB)
    thinking = tune.add_argument_group("thinking", "As for serve; kept in every setup.")
    thinking.add_argument(
        "--reasoning-effort", choices=("none", "low", "medium", "high", "xhigh"), default=None,
        help="how much the model thinks; none also skips timing a hard question",
    )
    thinking.add_argument(
        "--thinking-budget", type=int, default=None, metavar="N",
        help="thinking-token cap",
    )

    imatrix = _add_command(
        commands, "imatrix",
        help="gather an importance matrix over calibration text",
        usage="imatrix MODEL --text FILE [options]",
        epilog="""\
examples:
  flyweight imatrix model.gguf --text calibration.txt --output imatrix.dat

  flyweight imatrix model.gguf --text calibration.txt --max-chunks 64
      a quicker, coarser matrix

The text is prefilled in chunks and activation energy is accumulated at every
projection's input. Routed experts are pinned to the CPU path for the run, and
drafting is off, so no layer goes uncounted -- --expert-mode and --mtp-drafts
are therefore not offered here. The output is llama.cpp's legacy .dat layout,
read by both this packer's --imatrix and llama-quantize.\
""",
    )
    _add_model_argument(imatrix)
    gather = imatrix.add_argument_group("gather")
    gather.add_argument(
        "--text", type=Path, required=True, metavar="FILE",
        help="calibration text; general prose plus some code is the usual mix",
    )
    gather.add_argument(
        "--output", type=Path, default=Path("imatrix.dat"), metavar="FILE",
        help="where to write the matrix",
    )
    gather.add_argument(
        "--chunk", type=int, default=512, metavar="N",
        help="tokens per prefill chunk; a trailing chunk under 32 tokens is "
             "dropped rather than skewing the channels it touches",
    )
    gather.add_argument(
        "--max-chunks", type=int, default=0, metavar="N",
        help="cap on chunks processed; 0 means the whole file",
    )
    gather.add_argument(
        "--context", type=int, default=2048, metavar="N",
        help="context limit the runtime is built with",
    )
    _add_backend_option(
        imatrix.add_argument_group("backend", "Which processor runs the model.")
    )
    _add_runtime_options(
        imatrix, serving=False,
        omit=("--expert-mode", "--mtp-drafts", "--mtp-model"),
    )

    probe = _add_command(
        commands, "probe",
        aliases=("probe-native", "probe-native-v2", "probe-qwen-native-v2"),
        help="run a few tokens and dump runtime counters",
        description="Run a few tokens through the runtime and dump what it "
                    "generated alongside its own counters.",
        usage="probe MODEL [options]",
        epilog="""\
examples:
  flyweight probe model.gguf --prompt hi --chat --generate-tokens 8
  flyweight probe model.gguf --token-id 151643

A debugging command: it prints the generated ids, their text, and the
runtime's own placement and cache counters, which is what tells you where the
experts actually ended up.\
""",
    )
    _add_model_argument(probe)
    probe_input = probe.add_argument_group("workload")
    probe_input.add_argument(
        "--prompt", metavar="TEXT",
        help="prompt text; without it, --token-id is used",
    )
    probe_input.add_argument(
        "--chat", action="store_true",
        help="render --prompt through the model's chat template first",
    )
    probe_input.add_argument(
        "--token-id", type=int, default=0, metavar="ID",
        help="single prompt token id, used when --prompt is absent",
    )
    probe_input.add_argument(
        "--generate-tokens", type=int, default=2, metavar="N",
        help="tokens to generate, stopping early at the model's end token",
    )
    probe_input.add_argument(
        "--context", type=int, default=2048, metavar="N",
        help="context limit the runtime is built with",
    )
    _add_backend_option(
        probe.add_argument_group("backend", "Which processor runs the model.")
    )
    _add_runtime_options(probe, serving=False)

    _add_command(
        commands, "doctor",
        help="check the install and say what to fix",
        description="Report whether this install can serve, and name the fix "
                    "for whatever cannot.",
        usage="doctor",
        epilog="""\
examples:
  flyweight doctor
      before the first serve, or when something failed to start

Checks the Python version, the native runtime library, the build toolchain
behind it, and the NVIDIA driver. Exits non-zero if anything that blocks
serving is missing; a missing driver is reported but does not fail the check,
because --backend cpu serves without one.\
""",
    )

    app = _add_command(
        commands, "app", aliases=("desktop",),
        help="open the desktop app: pick a model, press Start",
        description="Open Flyweight Desktop, a window that checks this "
                    "computer, serves the model you pick and shows the chat "
                    "-- no flags to learn. Linux and Windows.",
        usage="app [--window MODE] [--install-shortcut | --uninstall-shortcut]",
        epilog="""\
examples:
  flyweight app
      open the window

  flyweight app --install-shortcut
      add Flyweight to the applications menu (Start menu and desktop on
      Windows), so it opens without a terminal from then on\
""",
    )
    shortcut = app.add_mutually_exclusive_group()
    shortcut.add_argument(
        "--install-shortcut", action="store_true",
        help="add a menu entry that opens the app, then exit",
    )
    shortcut.add_argument(
        "--uninstall-shortcut", action="store_true",
        help="remove the menu entry again, then exit",
    )
    app.add_argument(
        "--window", choices=("auto", "webview", "app", "browser"), default="auto",
        help="how to show the app: auto tries pywebview, then an Edge/Chrome "
             "app window, then a browser tab",
    )

    audit = _add_command(
        commands, "transcript-audit",
        help="explain a coding harness's bad edits from a request dump",
        description="Audit a request dump for edits the model made without "
                    "the file's text in front of it.",
        usage="transcript-audit DIR [--verbose]",
        epilog="""\
examples:
  FLYWEIGHT_TRANSCRIPT_DUMP=/tmp/dump flyweight serve model.gguf
      record every request while a coding harness works

  flyweight transcript-audit /tmp/dump
      then say which side lost the file

Each edit is checked twice: was the text it replaces anywhere in the
transcript the client sent, and was it in the prompt the model was actually
given? Absent from both is the model editing blind, which no change here
fixes. Present in the transcript and missing from the prompt is this server's
bug, and the report names the request that dropped it.

FLYWEIGHT_TRANSCRIPT_PROMPT=0 records a digest instead of the prompt text, which
is much smaller but can only answer the first question.\
""",
    )
    audit.add_argument(
        "directory", type=Path, metavar="DIR",
        help="directory FLYWEIGHT_TRANSCRIPT_DUMP wrote to",
    )
    audit.add_argument(
        "--verbose", action="store_true",
        help="list every finding rather than the twenty most serious",
    )

    return parser


def _validate_runtime_args(args: argparse.Namespace) -> None:
    for name in ("gpu_cache_mib", "cpu_prefetch_mib", "cpu_threads", "prompt_cache_mib"):
        if getattr(args, name, 0) < 0:
            raise SystemExit(f"--{name.replace('_', '-')} must be non-negative")
    if getattr(args, "parallel_sequences", 1) < 1:
        raise SystemExit("--parallel must be at least 1")
    if getattr(args, "scratch_context", 0) < 0:
        raise SystemExit("--scratch-context must be non-negative")
    # The native side refuses these too, but a flag that silently did nothing
    # is exactly the failure mode --routed-moe was built to stop repeating.
    if getattr(args, "scratch_context", 0):
        if getattr(args, "parallel_sequences", 1) < 2:
            raise SystemExit(
                "--scratch-context needs --parallel 2 or more; with a single "
                "slot there are no side slots to shrink")
        if getattr(args, "mtp_drafts", 0):
            raise SystemExit(
                "--scratch-context is unavailable under MTP drafting, which "
                "runs a single slot")
        window = getattr(args, "context_window", 0)
        if window and args.scratch_context > window:
            raise SystemExit(
                "--scratch-context must not exceed --context-window")
    if getattr(args, "max_concurrent_requests", 1) < 1:
        raise SystemExit("--max-concurrent-requests must be at least 1")
    if getattr(args, "max_connections", 1) < 1:
        raise SystemExit("--max-connections must be at least 1")
    if getattr(args, "request_timeout_seconds", 1.0) <= 0:
        raise SystemExit("--request-timeout-seconds must be positive")
    if getattr(args, "sse_keepalive_seconds", 1.0) <= 0:
        raise SystemExit("--sse-keepalive-seconds must be positive")
    if getattr(args, "max_tool_call_tokens", 0) < 0:
        raise SystemExit("--max-tool-call-tokens must be non-negative")
    if (getattr(args, "thinking_budget", None) or 0) < 0:
        raise SystemExit("--thinking-budget must be non-negative")
    if args.cpu_prefetch_mib and args.cpu_prefetch_auto:
        raise SystemExit("use either --cpu-prefetch-mib or --cpu-prefetch-auto")
    if getattr(args, "loops", 0) < 0:
        raise SystemExit("--loops must be non-negative")
    if not 0 <= args.next_layer_prefetch <= 64:
        raise SystemExit("--next-layer-prefetch must be within [0, 64]")


def _mistral5_cache_types(args: argparse.Namespace, context: int) -> tuple[str, str]:
    from .v2 import mistral5_cache_types

    both = getattr(args, "kv_dtype", None)
    return mistral5_cache_types(
        both or getattr(args, "cache_type_k", None),
        both or getattr(args, "cache_type_v", None), context)


def _raon_cache_type(args: argparse.Namespace) -> str:
    from .v2 import raon_cache_type

    key = getattr(args, "kv_dtype", None) or getattr(args, "cache_type_k", "f16")
    value = getattr(args, "kv_dtype", None) or getattr(args, "cache_type_v", key)
    try:
        return raon_cache_type(key, value)
    except ValueError as error:
        raise SystemExit(str(error)) from None


def _runtime_options(args: argparse.Namespace) -> dict[str, object]:
    names = (
        "device", "expert_mode", "mtp_drafts", "cache_type_k", "cache_type_v",
        "prefill_checkpoint_interval", "prefill_checkpoint_slots",
        "parallel_sequences", "prompt_cache_mib", "swa_full", "scratch_context",
        "routed_moe", "prefill_cache_seed", "expert_paging", "cpu_prefetch_mib",
        "cpu_prefetch_auto", "next_layer_prefetch", "cpu_threads",
        "hybrid_prefill", "expert_residency", "expert_top_k", "expert_top_p",
        "dense_requant", "gpu_layers",
    )
    options = {name: getattr(args, name) for name in names if hasattr(args, name)}
    if getattr(args, "kv_dtype", None):
        options["cache_type_k"] = args.kv_dtype
        options["cache_type_v"] = args.kv_dtype
    options["gpu_cache_bytes"] = args.gpu_cache_mib * 1024**2
    return options


def _prompt_tokens(model: V2Model, args: argparse.Namespace) -> list[int]:
    if args.prompt is None:
        # `benchmark` takes a list of ids and `probe` takes one; both had read
        # the list, which left probe's --token-id inert -- it always probed 0.
        if not hasattr(args, "tokens"):
            return [int(getattr(args, "token_id", 0))]
        return [int(value) for value in args.tokens.split(",") if value.strip()]
    text = args.prompt
    if getattr(args, "chat", False):
        from .v2_server import NativeV2Tokenizer
        text = NativeV2Tokenizer(model).format_messages(
            [{"role": "user", "content": text}], enable_thinking=True,
        )
    return model.tokenize(text)


def _benchmark_native_generate(
    runtime: V2QwenRuntime, prompt: list[int], tokens: int,
) -> tuple[list[int], list[float], float]:
    """Time one complete generate call, retaining callback arrival times.

    MTP may commit several tokens in one verifier round, so timing repeated
    ``decode()`` calls bypasses the feature entirely. Callback intervals keep
    round boundaries visible without pretending each committed token was a
    separate native invocation.
    """
    generated: list[int] = []
    arrivals: list[float] = []
    started = time.perf_counter()

    def receive(token: int) -> None:
        generated.append(token)
        arrivals.append(time.perf_counter() - started)

    runtime.generate(prompt, tokens, receive)
    return generated, arrivals, time.perf_counter() - started


def _benchmark_bailing_generate(runtime, prompt, tokens, config):
    """Time the same eval/sample loop used by the Bailing HTTP generator."""
    generated: list[int] = []
    arrivals: list[float] = []
    started = time.perf_counter()
    step = prompt
    runtime.reset()
    if getattr(runtime, "drafts", False):
        runtime.eval_into(prompt)
        generated.append(runtime.sample(config))
        arrivals.append(time.perf_counter() - started)
        while len(generated) < tokens:
            found = runtime.advance(generated[-1], lambda: runtime.sample(config),
                                    room=tokens - len(generated))
            generated += found
            arrivals += [time.perf_counter() - started] * len(found)
        return generated, arrivals, time.perf_counter() - started
    for _ in range(tokens):
        runtime.eval_into(step)
        token = runtime.sample(config)
        generated.append(token)
        arrivals.append(time.perf_counter() - started)
        step = [token]
    return generated, arrivals, time.perf_counter() - started


def _plan(args: argparse.Namespace) -> int:
    from .placement import format_placement

    _validate_runtime_args(args)
    _select_backend(args)
    from .v2 import is_mistral5_folder, open_mistral5_vision

    mmproj = getattr(args, "mmproj", None)
    mistral5_vision = mmproj if is_mistral5_folder(mmproj) else None
    with V2Model(args.model, mtp_model=args.mtp_model,
                 mmproj=None if mistral5_vision is not None else mmproj,
                 ple=getattr(args, "ple", None)) as model:
        if str(model.config["architecture"]) == "raon1":
            from .v2 import RaonRuntime

            raon = RaonRuntime(
                model,
                capacity=args.context_window,
                expert_mode=getattr(args, "expert_mode", "auto"),
                gpu_layers=getattr(args, "gpu_layers", None),
                gpu_cache_mib=getattr(args, "gpu_cache_mib", 0),
                cache_type=_raon_cache_type(args),
            )
            try:
                placement = raon.placement
            finally:
                raon.close()
        elif str(model.config["architecture"]) == "bailingmoe3":
            # Its runtime does not report where it put things.
            raise SystemExit("flyweight plan does not support bailingmoe3 models yet")
        elif str(model.config["architecture"]) == "mistral5":
            from .placement import format_mistral5_placement
            from .v2 import Mistral5Runtime

            cache_type_k, cache_type_v = _mistral5_cache_types(args, args.context_window)
            image_tokens = max(0, int(getattr(args, "image_max_tokens", 1024)))
            has_vision, vision_source = (
                open_mistral5_vision(model, mistral5_vision) if image_tokens else (False, None))
            try:
                with Mistral5Runtime(
                    model, capacity=args.context_window,
                    slots=getattr(args, "parallel_sequences", 1),
                    device=getattr(args, "device", 0),
                    expert_cache_bytes=getattr(args, "gpu_cache_mib", 0) * 1024**2,
                    cache_type_k=cache_type_k, cache_type_v=cache_type_v,
                    image_max_tokens=image_tokens if has_vision else 0,
                    vision_model=vision_source,
                    draft=bool(args.mtp_model and args.mtp_drafts > 0),
                ) as mistral5:
                    stats, cache_types = mistral5.stats, mistral5.cache_types
            finally:
                if vision_source is not None:
                    vision_source.close()
            print(json.dumps({**stats, "cache_type_k": cache_types[0],
                              "cache_type_v": cache_types[1]}, indent=2) if args.json
                  else format_mistral5_placement(stats, cache_types))
            return 0
        elif str(model.config["architecture"]) == "dory2":
            from .placement import format_dory2_placement
            from .v2 import Dory2Runtime

            cache_type_k, cache_type_v = _mistral5_cache_types(args, args.context_window)
            with Dory2Runtime(
                model, capacity=args.context_window,
                slots=getattr(args, "parallel_sequences", 1),
                loops=getattr(args, "loops", 0), device=getattr(args, "device", 0),
                cache_type_k=cache_type_k, cache_type_v=cache_type_v,
            ) as dory2:
                stats, cache_types = dory2.stats, dory2.cache_types
            print(json.dumps({**stats, "cache_type_k": cache_types[0],
                              "cache_type_v": cache_types[1]}, indent=2) if args.json
                  else format_dory2_placement(stats, cache_types))
            return 0
        else:
            options = _runtime_options(args)
            options["context_limit"] = args.context_window
            options["context_explicit"] = getattr(args, "context_explicit", False)
            if model.vision:
                options["vision_max_tokens"] = getattr(args, "image_max_tokens", 1024)
            with model.native_runtime(**options) as runtime:
                runtime.prepare()
                placement = runtime.placement
    if args.json:
        print(json.dumps(placement, indent=2))
    else:
        print(format_placement(placement))
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    _validate_runtime_args(args)
    _select_backend(args)
    if args.iterations < 3 or args.warmup < 1 or args.context <= 0:
        raise SystemExit("benchmark requires warmup >= 1, iterations >= 3, and context > 0")
    if args.expert_top_k < 0 or not 0 <= args.expert_top_p <= 1:
        raise SystemExit("invalid expert routing limit")
    if args.temperature < 0 or args.top_k < 0 or not 0 <= args.top_p <= 1:
        raise SystemExit("invalid sampling options")
    if args.cold_cache:
        _drop_file_cache(args.model)
    with V2Model(args.model, mtp_model=args.mtp_model,
                     ple=getattr(args, "ple", None)) as model:
        prompt = _prompt_tokens(model, args)
        if not prompt:
            raise SystemExit("benchmark prompt must contain at least one token")
        if len(prompt) + args.warmup + args.iterations > args.context:
            raise SystemExit("benchmark exceeds --context")
        if str(model.config["architecture"]) == "bailingmoe3":
            from .v2 import BailingRuntime

            started = time.perf_counter()
            bailing = BailingRuntime(model, capacity=args.context)
            prepare_seconds = time.perf_counter() - started
            try:
                sampling = SimpleNamespace(
                    temperature=args.temperature, top_k=args.top_k,
                    top_p=args.top_p, seed=None,
                )
                all_generated, arrivals, total_seconds = _benchmark_bailing_generate(
                    bailing, prompt, 1 + args.warmup + args.iterations, sampling,
                )
            finally:
                bailing.close()
            info: dict[str, object] = {"expert_mode": "bailing-gpu-or-host"}
            request_counters = None
        elif str(model.config["architecture"]) == "mistral5":
            from .v2 import Mistral5Runtime

            cache_type_k, cache_type_v = _mistral5_cache_types(args, args.context)
            started = time.perf_counter()
            mistral5 = Mistral5Runtime(
                model, capacity=args.context, device=getattr(args, "device", 0),
                expert_cache_bytes=getattr(args, "gpu_cache_mib", 0) * 1024**2,
                cache_type_k=cache_type_k, cache_type_v=cache_type_v,
                draft=bool(args.mtp_model and args.mtp_drafts > 0),
            )
            prepare_seconds = time.perf_counter() - started
            try:
                sampling = SimpleNamespace(
                    temperature=args.temperature, top_k=args.top_k,
                    top_p=args.top_p, seed=None,
                )
                all_generated, arrivals, total_seconds = _benchmark_bailing_generate(
                    mistral5, prompt, 1 + args.warmup + args.iterations, sampling,
                )
                info = {
                    "expert_mode": "hybrid" if mistral5.uses_gpu else "cpu",
                    **mistral5.stats,
                }
            finally:
                mistral5.close()
            request_counters = None
        elif str(model.config["architecture"]) == "dory2":
            from .v2 import Dory2Runtime

            cache_type_k, cache_type_v = _mistral5_cache_types(args, args.context)
            started = time.perf_counter()
            dory2 = Dory2Runtime(
                model, capacity=args.context, loops=getattr(args, "loops", 0),
                device=getattr(args, "device", 0),
                cache_type_k=cache_type_k, cache_type_v=cache_type_v,
            )
            prepare_seconds = time.perf_counter() - started
            try:
                sampling = SimpleNamespace(
                    temperature=args.temperature, top_k=args.top_k,
                    top_p=args.top_p, seed=None,
                )
                all_generated, arrivals, total_seconds = _benchmark_bailing_generate(
                    dory2, prompt, 1 + args.warmup + args.iterations, sampling,
                )
                info = {"expert_mode": "gpu" if dory2.uses_gpu else "cpu", **dory2.stats}
            finally:
                dory2.close()
            request_counters = None
        elif str(model.config["architecture"]) == "raon1":
            from .v2 import RaonRuntime

            started = time.perf_counter()
            raon = RaonRuntime(
                model,
                capacity=args.context,
                expert_mode=getattr(args, "expert_mode", "auto"),
                gpu_layers=getattr(args, "gpu_layers", None),
                gpu_cache_mib=getattr(args, "gpu_cache_mib", 0),
                cache_type=_raon_cache_type(args),
            )
            prepare_seconds = time.perf_counter() - started
            uses_gpu = raon.uses_gpu
            placement = raon.placement
            try:
                sampling = SimpleNamespace(
                    temperature=args.temperature, top_k=args.top_k,
                    top_p=args.top_p, seed=None,
                )
                all_generated, arrivals, total_seconds = _benchmark_bailing_generate(
                    raon, prompt, 1 + args.warmup + args.iterations, sampling,
                )
            finally:
                raon.close()
            gpu_layers_count = placement.get("gpu_expert_layers", 0)
            expert_mode_label = (
                "hybrid" if placement.get("expert_mode") == 2
                else ("gpu" if placement.get("expert_mode") == 0 else "cpu")
            )
            info = {
                "expert_mode": expert_mode_label,
                "moe_device": "hybrid" if gpu_layers_count > 0 else "cpu",
                "head_device": "gpu" if uses_gpu else "cpu",
                "gpu_layers": gpu_layers_count,
            }
            request_counters = None
        else:
            options = _runtime_options(args)
            options["context_limit"] = args.context
            with model.native_runtime(**options) as runtime:
                started = time.perf_counter()
                runtime.prepare()
                prepare_seconds = time.perf_counter() - started
                request_start = runtime.info
                all_generated, arrivals, total_seconds = _benchmark_native_generate(
                    runtime, prompt, 1 + args.warmup + args.iterations,
                )
                info = runtime.info
            request_counters = _steady_state_counters(request_start, info)
        # Token zero is the pending result of prompt evaluation. Both paths
        # then warm and measure the same following output positions.
        generated = all_generated[1:]
        measured_start = arrivals[args.warmup]
        measured_total = arrivals[-1] - measured_start
        callback_intervals = [
            arrivals[index] - arrivals[index - 1]
            for index in range(args.warmup + 1, len(arrivals))
        ]
        # Short decode windows can materially overstate sustained server speed.
        # Expose the tail and latency distribution so decay is not hidden in a
        # single optimistic aggregate.
        sorted_intervals = sorted(callback_intervals)
        def percentile(fraction: float) -> float:
            return sorted_intervals[min(
                len(sorted_intervals) - 1,
                int((len(sorted_intervals) - 1) * fraction),
            )]
        window = min(32, max(1, len(callback_intervals) // 2))
        first_window = callback_intervals[:window]
        last_window = callback_intervals[-window:]
        mtp_suffix = "-mtp" if args.mtp_drafts else ""
        print(json.dumps({
            "execution": f"native-v2-{info['expert_mode']}{mtp_suffix}",
            "prepare_seconds": prepare_seconds,
            "prompt_tokens": len(prompt),
            "prompt_and_first_token_seconds": arrivals[0],
            "request_seconds": total_seconds,
            "decode_seconds": callback_intervals,
            "decode_median_seconds": statistics.median(callback_intervals),
            "decode_p90_seconds": percentile(0.90),
            "decode_p99_seconds": percentile(0.99),
            "decode_tokens_per_second": (
                args.iterations / measured_total if measured_total > 0 else 0.0
            ),
            "decode_first_window_tokens_per_second": (
                len(first_window) / sum(first_window) if sum(first_window) > 0 else 0.0
            ),
            "decode_last_window_tokens_per_second": (
                len(last_window) / sum(last_window) if sum(last_window) > 0 else 0.0
            ),
            "generated_tokens": generated,
            "generated_text": model.decode_tokens(generated),
            "request_counters": request_counters,
            "runtime": info,
        }, indent=2))
    return 0


# Knobs for Qwen-specific placement, paging, or drafting. DeepSeek-V4 has its
# own CPU/hybrid placement. MLA cache type and the expert-cache budget are
# honoured separately; these are reported rather than accepted and ignored.
_DEEPSEEK4_UNSUPPORTED = (
    "expert_mode", "hybrid_prefill",
    "expert_residency", "dense_requant", "gpu_layers",
    "prompt_cache_mib", "prompt_cache_dir", "swa_full",
    "routed_moe", "prefill_cache_seed", "expert_paging", "cpu_prefetch_mib",
    "cpu_prefetch_auto", "next_layer_prefetch", "cpu_threads",
    "prefill_checkpoint_interval", "prefill_checkpoint_slots",
)


def _stop_tokens(model: V2Model) -> set[int]:
    """The ids that end a turn, as the runtime's raw generate loop will not.

    `V2QwenRuntime.generate` has no stop set of its own; without this a probe
    keeps decoding past the model's end token and prints an invented next turn.
    """
    config = model.config
    unset = 0xFFFFFFFF
    stops = set()
    for key in ("eos_token_id", "eot_token_id"):
        value = config.get(key)
        if isinstance(value, int) and value != unset:
            stops.add(value)
    return stops


def _architecture(model_path: Path, ple: Path | None = None) -> str | None:
    """The checkpoint's architecture, or None if it cannot be read.

    Used only to choose a service; a model that will not open is left to fail
    where it is loaded for real, which reports the reason.
    """
    # HF directories already expose their architecture in a tiny config file.
    # Opening V2Model here mapped/parsed the multi-gigabyte quantized arena and
    # the 12 MB tokenizer, only to close both and repeat the work in the service.
    if model_path.is_dir():
        try:
            # JSON is UTF-8; without saying so this decodes as cp1252 on
            # Windows and a checkpoint with any non-ASCII byte in its config
            # falls into the slow path below instead of being recognized.
            config = json.loads(
                (model_path / "config.json").read_text(encoding="utf-8")
            )
        except (OSError, UnicodeError, json.JSONDecodeError):
            from .models import is_mistral5_folder

            return "mistral5" if is_mistral5_folder(model_path) else None
        model_type = config.get("model_type")
        architectures = config.get("architectures") or ()
        if model_type in {"bailing_hybrid", "bailingmoe3", "bailing-hybrid"} or (
            "BailingMoeV3ForCausalLM" in architectures
        ):
            return "bailingmoe3"
        if model_type in {"raon1", "raon", "raon_mini", "raon1_mini"} or (
            "Raon1ForCausalLM" in architectures or "RaonForCausalLM" in architectures
        ):
            return "raon1"
        return model_type if isinstance(model_type, str) else None

    from .v2 import V2Error
    try:
        with V2Model(model_path, ple=ple) as model:
            return str(model.config["architecture"])
    except (V2Error, OSError, KeyError):
        return None


def _api_key(args: argparse.Namespace) -> str | None:
    """--api-key, else FLYWEIGHT_API_KEY. An empty flag is refused, not read as
    "no key": it is what `--api-key "$KEY"` gives when KEY was never set."""
    key = getattr(args, "api_key", None)
    if key is None:
        return os.environ.get("FLYWEIGHT_API_KEY") or None
    if not key.strip():
        raise ValueError("--api-key is empty")
    return key


def _deepseek4_service(args: argparse.Namespace, command: str):
    """Build the DeepSeek-V4 service, refusing options it cannot honour.

    The comparison is against this parser's own defaults, so a flag left alone
    passes and one the caller actually typed does not.
    """
    from .deepseek4_server import NativeDeepseek4InferenceService

    baseline = _parser().parse_args(
        [command, str(args.model)] + (["--prompt", ""] if command == "generate" else [])
    )
    requested = [
        name for name in _DEEPSEEK4_UNSUPPORTED
        if getattr(args, name, None) != getattr(baseline, name, None)
    ]
    if requested:
        raise SystemExit(
            "the DeepSeek-V4 runtime does not support "
            + ", ".join("--" + name.replace("_", "-") for name in sorted(requested))
            + " yet; it uses its dedicated CPU/hybrid runtime"
        )
    # The dense half goes to the GPU when there is one and nothing said
    # otherwise; the routed experts stay on the CPU whatever happens, because
    # they are 90 GiB against 12 of VRAM.
    backend = getattr(args, "backend", "auto")
    device = None
    if backend != "cpu":
        from .v2 import V2Model as _V2Model
        try:
            # The probe answers for the active backend, so settle it first.
            available = (_V2Model.select_backend(backend) != "cpu"
                         and bool(_V2Model.gpu_info()["available"]))
        except Exception:
            available = False
        if available:
            device = int(getattr(args, "device", 0) or 0)
        elif backend in ("cuda", "rocm"):
            raise SystemExit(f"no {'CUDA' if backend == 'cuda' else 'ROCm'} device is available")
    cache_type_k = args.cache_type_k
    cache_type_v = args.cache_type_v
    if getattr(args, "kv_dtype", None):
        cache_type_k = args.kv_dtype
        cache_type_v = args.kv_dtype
    return NativeDeepseek4InferenceService(
        args.model,
        dspark_model_path=getattr(args, "mtp_model", None),
        dspark_drafts=getattr(args, "mtp_drafts", 0),
        cache_type_k=cache_type_k,
        cache_type_v=cache_type_v,
        gpu_cache_mib=args.gpu_cache_mib,
        device=device,
        model_name=getattr(args, "model_name", None),
        context_window=args.context_window,
        max_new_tokens=args.max_new_tokens,
        parallel_sequences=args.parallel_sequences,
        api_key=_api_key(args),
        cors_origin=getattr(args, "cors_origin", None),
        image_urls=getattr(args, "image_urls", "public"),
        strict_model=getattr(args, "strict_model", False),
        max_concurrent_requests=getattr(args, "max_concurrent_requests", 64),
        request_timeout_seconds=getattr(args, "request_timeout_seconds", 30.0),
        sse_keepalive_seconds=getattr(args, "sse_keepalive_seconds", 10.0),
        max_tool_call_tokens=getattr(args, "max_tool_call_tokens", 0),
        default_thinking_budget=getattr(args, "thinking_budget", None),
    )


def _generate(args: argparse.Namespace) -> int:
    _validate_runtime_args(args)
    if _architecture(args.model, getattr(args, "ple", None)) == "deepseek4":
        service = _deepseek4_service(args, "generate")
    else:
        # `generate` accepted --backend and never acted on it: only `serve`
        # selected one, so --backend cpu ran on the GPU anyway.
        _select_backend(args)
        from .v2_server import NativeV2InferenceService
        service = NativeV2InferenceService(
            args.model,
            mtp_model_path=args.mtp_model,
            mmproj_path=getattr(args, "mmproj", None),
            ple_path=getattr(args, "ple", None),
            image_max_tokens=getattr(args, "image_max_tokens", 1024),
            image_urls=getattr(args, "image_urls", "public"),
            context_window=args.context_window,
            context_explicit=getattr(args, "context_explicit", False),
            max_new_tokens=args.max_new_tokens,
            gpu_cache_mib=args.gpu_cache_mib,
            device=args.device,
            loops=getattr(args, "loops", 0),
            # expert_top_k/top_p are benchmark-only knobs: they measure a
            # cheaper model than the one being served, so generate does not
            # take them. gpu_cache_bytes is spelled gpu_cache_mib above.
            **{key: value for key, value in _runtime_options(args).items()
               if key not in {"gpu_cache_bytes", "device", "expert_top_k", "expert_top_p"}},  # type: ignore[arg-type]
        )
    try:
        messages = []
        if args.system:
            messages.append({"role": "system", "content": args.system})
        messages.append({"role": "user", "content": args.prompt})
        response = service.chat_completion({
            "model": service.model_name,
            "messages": messages,
            "max_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "min_p": args.min_p,
            "seed": args.seed,
            "enable_thinking": args.enable_thinking,
        })
        print(response["choices"][0]["message"]["content"])
    finally:
        service.close()
    return 0


def _sampling_defaults() -> dict[str, float | int]:
    from .sampling import defaults
    return defaults()


def _sampling_overrides(args: argparse.Namespace) -> dict[str, float | int]:
    """The sampling flags the caller actually passed.

    Only the ones given: an absent flag must leave whatever the checkpoint's own
    generation_config.json says, rather than overwrite it with an argparse
    default that the caller never chose.
    """
    from .sampling import SERVER_SETTINGS, from_values
    given = {
        setting.name: getattr(args, setting.name)
        for setting in SERVER_SETTINGS
        if getattr(args, setting.name, None) is not None
    }
    # Check the ranges here rather than letting the service do it: the service
    # validates after building the runtime, so a typo would cost a full model
    # load before saying so.
    try:
        from_values(given)
    except (TypeError, ValueError) as error:
        raise SystemExit(f"invalid sampling default: {error}") from error
    return given


def _serve(args: argparse.Namespace) -> int:
    _validate_runtime_args(args)
    if _architecture(args.model, getattr(args, "ple", None)) == "deepseek4":
        return _serve_http(args, _deepseek4_service(args, "serve"))
    _select_backend(args)
    from .v2_server import NativeV2InferenceService

    cache_type_k = args.cache_type_k
    cache_type_v = args.cache_type_v
    if getattr(args, "kv_dtype", None):
        cache_type_k = args.kv_dtype
        cache_type_v = args.kv_dtype
    service = NativeV2InferenceService(
        args.model,
        mtp_model_path=args.mtp_model,
        mmproj_path=getattr(args, "mmproj", None),
        ple_path=getattr(args, "ple", None),
        image_max_tokens=getattr(args, "image_max_tokens", 1024),
        image_urls=getattr(args, "image_urls", "public"),
        image_model_path=getattr(args, "image_model", None),
        image_transformer_path=getattr(args, "image_transformer", None),
        image_max_size=getattr(args, "image_max_size", 0),
        image_weights=getattr(args, "image_weights", "auto"),
        image_precision=getattr(args, "image_precision", "balanced"),
        image_reserve=getattr(args, "image_reserve", False),
        model_name=args.model_name,
        device=args.device,
        context_window=args.context_window,
        context_explicit=getattr(args, "context_explicit", False),
        max_new_tokens=args.max_new_tokens,
        gpu_cache_mib=args.gpu_cache_mib,
        expert_mode=args.expert_mode,
        mtp_drafts=args.mtp_drafts,
        cache_type_k=cache_type_k,
        cache_type_v=cache_type_v,
        loops=getattr(args, "loops", 0),
        prefill_checkpoint_interval=args.prefill_checkpoint_interval,
        prefill_checkpoint_slots=args.prefill_checkpoint_slots,
        parallel_sequences=args.parallel_sequences,
        scratch_context=args.scratch_context,
        prompt_cache_mib=args.prompt_cache_mib,
        prompt_cache_dir=getattr(args, "prompt_cache_dir", None),
        swa_full=args.swa_full,
        prefill_cache_seed=args.prefill_cache_seed,
        routed_moe=args.routed_moe,
        expert_paging=args.expert_paging,
        cpu_prefetch_mib=args.cpu_prefetch_mib,
        cpu_prefetch_auto=args.cpu_prefetch_auto,
        next_layer_prefetch=args.next_layer_prefetch,
        cpu_threads=args.cpu_threads,
        hybrid_prefill=args.hybrid_prefill,
        expert_residency=args.expert_residency,
        dense_requant=args.dense_requant,
        gpu_layers=args.gpu_layers,
        api_key=_api_key(args),
        cors_origin=args.cors_origin,
        strict_model=args.strict_model,
        max_concurrent_requests=args.max_concurrent_requests,
        request_timeout_seconds=args.request_timeout_seconds,
        sse_keepalive_seconds=args.sse_keepalive_seconds,
        max_tool_call_tokens=args.max_tool_call_tokens,
        default_thinking_budget=getattr(args, "thinking_budget", None),
        reasoning_effort=getattr(args, "reasoning_effort", None),
        generation_defaults=_sampling_overrides(args),
    )
    return _serve_http(args, service)


def _serve_http(args: argparse.Namespace, service) -> int:
    import signal

    # systemd and docker stop a service with SIGTERM, whose default action
    # killed the process outright: in-flight connections were never aborted,
    # the engine's tasks never cancelled, the runtime never destroyed. Route
    # it through the same graceful path Ctrl-C takes. Only the main thread
    # may install handlers, and a library embedding this must keep its own.
    previous = None
    if threading.current_thread() is threading.main_thread():
        def terminate(signum, frame):  # noqa: ARG001 - signal handler shape
            raise KeyboardInterrupt
        try:
            previous = signal.signal(signal.SIGTERM, terminate)
        except (ValueError, OSError):  # not the main thread after all, or no SIGTERM
            previous = None
    # Every service class inherits the attribute from InferenceService; one
    # assignment here beats threading a keyword through their constructors.
    service.freeze_total_tokens = bool(getattr(args, "freeze_total_tokens", False))
    service.strip_total_tokens = bool(getattr(args, "strip_total_tokens", False))
    try:
        print(f"Serving {service.model_name} at http://{args.host}:{args.port}", file=sys.stderr)
        serve_http(
            service,
            host=args.host,
            port=args.port,
            max_connections=args.max_connections,
            quiet=getattr(args, "quiet", False),
            verbose=getattr(args, "verbose", False),
        )
    except KeyboardInterrupt:
        pass
    finally:
        service.close()
        if previous is not None:
            try:
                signal.signal(signal.SIGTERM, previous)
            except (ValueError, OSError):
                pass
    return 0


def _gather_imatrix(args: argparse.Namespace) -> int:
    """Prefill calibration text and write the accumulated importance matrix.

    The capture hooks cover the dense prefill path and the CPU expert path,
    so the run pins routed experts to the CPU and switches the streamed GPU
    expert GEMM off -- a matrix that silently missed every routed layer would
    be worse than an error. Decode contributes nothing: each chunk runs as
    prefill plus a single discarded token, which is also how llama.cpp
    gathers its matrices.
    """
    import struct

    _validate_runtime_args(args)
    _select_backend(args)
    os.environ["FLYWEIGHT_IMATRIX"] = "1"
    os.environ["FLYWEIGHT_PREFILL_EXPERT_STREAM_MIB"] = "0"
    args.expert_mode = "cpu"
    args.mtp_drafts = 0

    text = args.text.read_text(encoding="utf-8")
    if not text.strip():
        print("calibration text is empty", file=sys.stderr)
        return 2
    chunk = max(32, int(args.chunk))
    with V2Model(args.model, ple=getattr(args, "ple", None)) as model:
        tokens = model.tokenize(text, capacity=len(text.encode()) + 16)
        pieces = [tokens[i:i + chunk] for i in range(0, len(tokens), chunk)]
        # A short tail skews the statistics of every channel it touches
        # without adding coverage; llama.cpp drops it too.
        pieces = [piece for piece in pieces if len(piece) >= 32]
        if args.max_chunks:
            pieces = pieces[: args.max_chunks]
        if not pieces:
            print("calibration text is shorter than one chunk", file=sys.stderr)
            return 2
        options = _runtime_options(args)
        options["context_limit"] = max(args.context, chunk + 8)
        with model.native_runtime(**options) as runtime:
            runtime.prepare()
            for index, piece in enumerate(pieces):
                runtime.reset()
                runtime.generate(piece, 1, lambda _token: False)
                print(f"\r[imatrix] chunk {index + 1}/{len(pieces)}",
                      end="", file=sys.stderr, flush=True)
            print(file=sys.stderr)
            entries = runtime.imatrix_entries()

    if not entries:
        print("no activations were captured; is this a supported "
              "architecture for the native Qwen runtime?", file=sys.stderr)
        return 1
    # The legacy llama.cpp layout the packer's loader reads back: per entry a
    # name, a call count, and per-channel values. Values are means, so the
    # file does not depend on how much text was run beyond its distribution.
    blob = struct.pack("<i", len(entries))
    for name, sums, rows in entries:
        encoded = name.encode()
        mean = [value / max(1, rows) for value in sums]
        blob += struct.pack("<i", len(encoded)) + encoded
        blob += struct.pack("<ii", len(pieces), len(mean))
        blob += struct.pack(f"<{len(mean)}f", *mean)
    blob += struct.pack("<i", len(pieces))
    dataset = str(args.text).encode()
    blob += struct.pack("<i", len(dataset)) + dataset
    args.output.write_bytes(blob)
    total = sum(len(piece) for piece in pieces)
    print(f"wrote {args.output}: {len(entries)} tensors over {total} tokens "
          f"({len(pieces)} chunks)", file=sys.stderr)
    return 0


def _transcript_audit(args: argparse.Namespace) -> int:
    from . import transcript_audit

    if not args.directory.is_dir():
        print(f"{args.directory} is not a directory", file=sys.stderr)
        return 2
    records = transcript_audit.load(args.directory)
    if not records:
        print(f"no request dumps in {args.directory}", file=sys.stderr)
        return 2
    report = transcript_audit.audit(records)
    print(transcript_audit.format_report(report, verbose=args.verbose))
    # Non-zero when the server itself lost something, so this can gate a run.
    return 1 if report.by_verdict("runtime-dropped") else 0


def _console_script() -> Path | None:
    """The `flyweight` entry point pip wrote for this interpreter, if any.

    Both schemes are searched, and the user one is not a fallback. A Microsoft
    Store Python reports its scripts directory inside `C:\\Program
    Files\\WindowsApps`, which is read-only to everyone including pip, so every
    console script it installs goes to the `nt_user` scheme instead -- looking
    only at the default would report a perfectly installed command as missing.
    """
    name = "flyweight.exe" if os.name == "nt" else "flyweight"
    schemes = (None, sysconfig.get_preferred_scheme("user"))
    seen: list[Path] = []
    for scheme in schemes:
        directory = sysconfig.get_path("scripts") if scheme is None \
            else sysconfig.get_path("scripts", scheme)
        if not directory:
            continue
        candidate = Path(directory) / name
        if candidate in seen:
            continue
        seen.append(candidate)
        if candidate.is_file():
            return candidate
    return None


def _cuda_libraries_present() -> tuple[bool, bool]:
    """Whether the driver library and NVRTC each load, by the runtime's rules.

    Mirrors the search in gpu_driver.cpp: the driver under its one name, NVRTC
    under its versioned sonames and then inside the toolkit named by CUDA_PATH
    or CUDA_HOME. Runtime-only installs ship only the versioned soname, so the
    bare `libnvrtc.so` is tried last rather than first.
    """
    import ctypes

    def loads(path: str) -> bool:
        try:
            ctypes.CDLL(path)
            return True
        except OSError:
            return False

    roots = [value for name in ("CUDA_PATH", "CUDA_HOME")
             if (value := os.environ.get(name))]
    if sys.platform == "win32":
        driver = loads("nvcuda.dll")
        names = ["nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_112_0.dll",
                 "nvrtc64_111_0.dll", "nvrtc64_110_0.dll"]
        candidates = [str(Path(root) / "bin" / sub / name)
                      for root in roots for sub in ("x64", "") for name in names]
        candidates += names
    else:
        driver = loads("libcuda.so.1") or loads("libcuda.so")
        names = ["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11", "libnvrtc.so"]
        candidates = list(names)
        candidates += [str(Path(root) / "lib64" / name)
                       for root in roots for name in names]
    nvrtc = any(loads(candidate) for candidate in candidates)
    return driver, nvrtc


def _hip_libraries_present() -> tuple[bool, bool]:
    """Whether the HIP runtime and hipRTC each load, by gpu_driver.cpp's rules."""
    import ctypes

    def loads(name: str) -> bool:
        try:
            ctypes.CDLL(name)
            return True
        except OSError:
            return False

    root = Path(os.environ.get("ROCM_PATH") or "/opt/rocm") / "lib"
    hip = any(loads(name) for name in (
        "libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so",
        str(root / "libamdhip64.so")))
    hiprtc = any(loads(name) for name in (
        "libhiprtc.so.7", "libhiprtc.so.6", "libhiprtc.so",
        str(root / "libhiprtc.so")))
    return hip, hiprtc


def _amd_gpu_present() -> bool:
    """Whether the kernel sees an AMD GPU (PCI vendor 0x1002)."""
    for vendor in Path("/sys/class/drm").glob("card*/device/vendor"):
        try:
            if vendor.read_text().strip() == "0x1002":
                return True
        except OSError:
            continue
    return False


def _cuda_headers_dir() -> Path | None:
    """The include directory NVRTC will be handed, or None when there is none.

    The same places the runtime looks (v2_runtime.cpp): CUDA_PATH and CUDA_HOME
    first, then the usual toolkit roots. `cuda_fp16.h` is the witness because
    every kernel source starts by including it.
    """
    roots: list[Path] = []
    for name in ("CUDA_PATH", "CUDA_HOME"):
        value = os.environ.get(name)
        if value:
            roots.append(Path(value) / "include")
            roots.append(Path(value) / "targets" / "x86_64-linux" / "include")
    roots += [Path("/opt/cuda/include"), Path("/usr/local/cuda/include"),
              Path("/opt/cuda/targets/x86_64-linux/include"), Path("/usr/include")]
    for root in roots:
        if (root / "cuda_fp16.h").is_file():
            return root
    return None


def _image_support() -> str:
    """The versions that decode pictures here; raises when they cannot.

    A picture of each common format is written and read back: a frozen app can
    hold Pillow and still lack a format's compiled half.
    """
    import io

    import numpy
    import PIL
    from PIL import Image

    for name in ("PNG", "JPEG", "WEBP"):
        encoded = io.BytesIO()
        Image.new("RGB", (8, 8), (200, 30, 30)).save(encoded, name)
        encoded.seek(0)
        with Image.open(encoded) as picture:
            numpy.asarray(picture.convert("RGB"))
    return f"Pillow {PIL.__version__}, numpy {numpy.__version__}"


def _doctor() -> int:
    """Say what this install can do, and name the fix for what it cannot.

    Ordered the way the failures cascade: nothing else matters if the library
    is absent, and the toolchain only matters if it has to be built. Each line
    is a check, a verdict, and -- when it fails -- the one command that fixes
    it, because the whole point is not sending anyone to search.
    """
    from . import native_build

    failures = 0

    def report(name: str, ok: bool | None, detail: str, fix: str = "") -> None:
        nonlocal failures
        mark = {True: "ok  ", False: "FAIL", None: "warn"}[ok]
        print(f"[{mark}] {name}: {detail}")
        if fix:
            print(f"       -> {fix}")
        if ok is False:
            failures += 1

    report("python", sys.version_info >= (3, 11),
           platform.python_version(),
           "" if sys.version_info >= (3, 11) else "flyweight needs Python 3.11+")

    # The one declared dependency. Chat templates render through it, so a
    # broken or missing Jinja2 fails the first request rather than the install
    # -- and this report used to say "can serve" regardless.
    try:
        import jinja2

        report("jinja2", True, getattr(jinja2, "__version__", "present"))
    except Exception as error:  # noqa: BLE001 - reported, not handled
        report("jinja2", False, f"cannot import ({error})", "pip install jinja2")

    # Optional: text serves without it. The desktop app shipped without it once,
    # and every picture turned into a note telling the model so.
    try:
        report("image input", True, _image_support())
    except Exception as error:  # noqa: BLE001 - reported, not handled
        report("image input", None, f"pictures will be left out ({error})",
               "install the latest Flyweight Desktop" if getattr(sys, "frozen", False)
               else "pip install 'flyweight-llm[vision]'")

    source = native_build.source_root()

    # Which copy of the package is actually imported. Installing a built wheel
    # into the same environment as a checkout shadows it: `pytest` from the
    # repo then imports site-packages, every edit looks like it did nothing,
    # and nothing says so. The library check below still passes, because the
    # installed copy brings a library of its own.
    #
    # The checkout is found from the WORKING DIRECTORY, not from the package:
    # when the shadowing copy is the one running, it has no sources beside it
    # and would report itself healthy. Standing in a checkout and importing
    # something else is the whole signal.
    package = native_build.default_output().parent
    checkout = next(
        (
            parent
            for parent in (Path.cwd(), *Path.cwd().parents)
            if (parent / "native" / "CMakeLists.txt").is_file()
            and (parent / "src" / "flyweight").is_dir()
        ),
        None,
    )
    if checkout is not None and package != checkout / "src" / "flyweight":
        report("package", None, f"imported from {package}, not {checkout}",
               # The distribution is flyweight-llm, not the import name; telling
               # someone to uninstall `flyweight` just warns "not installed" and
               # leaves the shadowing copy in place.
               "an installed copy is shadowing the checkout you are standing "
               "in: pip uninstall flyweight-llm && pip install -e .")
    else:
        report("package", True, str(package))

    # An install that succeeded and a command that cannot be found are the same
    # event on Windows: pip puts `flyweight.exe` in the interpreter's Scripts
    # directory, and that directory is not on PATH for a Microsoft Store Python
    # (its per-user LocalCache one never is) or for any non-venv
    # `pip install --user`. pip warns and installs anyway, so the last thing the
    # installer prints is success and the first thing the shell says is "not
    # recognized". Reported as a warning, not a failure: `python -m flyweight`
    # is a complete answer and is how this check was reached.
    console = _console_script()
    found = shutil.which("flyweight")
    if found and console is not None and Path(found).resolve() == console.resolve():
        report("command", True, found)
    elif found:
        # A different one wins the PATH lookup; naming both is the only way to
        # explain why edits here do not change what `flyweight` does.
        report("command", None,
               f"`flyweight` resolves to {found}"
               + (f", not {console}" if console else ""),
               "an install from elsewhere shadows this one on PATH")
    elif console is not None:
        report("command", None, f"{console} exists but its directory is not on PATH",
               "run it as `python -m flyweight ...`, which needs no PATH entry, "
               f"or add {console.parent} to PATH")
    else:
        report("command", None, "no `flyweight` console script",
               "running from a checkout without an install; use "
               "`python -m flyweight ...`")

    library = None
    for suffix in (".so", ".dylib", ".dll"):
        candidate = native_build.default_output() / f"{native_build.LIBRARY_STEM}{suffix}"
        if candidate.is_file():
            library = candidate
            break

    library_ok = False
    if library is None:
        report("native runtime", False, "not built",
               "python -m flyweight.native_build" if source
               else "reinstall from a wheel that bundles the library, or from a clone")
    else:
        stamp = time.strftime("%Y-%m-%d %H:%M",
                              time.localtime(library.stat().st_mtime))
        try:
            # Loading is the only check that proves the ABI matches; a library
            # older than the Python side fails here with a named symbol.
            from .v2 import _library

            _library()
            library_ok = True
            report("native runtime", True, f"{library.name}, built {stamp}")
        except Exception as error:  # noqa: BLE001 - reported, not handled
            fix = "python -m flyweight.native_build --clean" if source else ""
            # Windows says only "or one of its dependencies", never which one.
            openmp = library.with_name(native_build.OPENMP_DLL)
            if os.name == "nt" and not openmp.is_file():
                fix = (f"{openmp.name} is missing beside it; "
                       + (fix or "reinstall flyweight-llm, or install the Visual C++ "
                                 "redistributable"))
            report("native runtime", False, f"{library} does not load: {error}", fix)

    if source is None:
        report("sources", None, "no checkout beside this install",
               "fine for a wheel; you cannot rebuild the runtime here")
    else:
        report("sources", True, str(source))
        cmake = shutil.which("cmake")
        if cmake:
            raw = subprocess.run([cmake, "--version"], capture_output=True,
                                 text=True, check=False).stdout.split()
            version = raw[2] if len(raw) > 2 else "?"
            parts = tuple(int(p) for p in re.findall(r"\d+", version)[:2] or [0])
            report("cmake", parts >= (3, 24), version,
                   "" if parts >= (3, 24) else "flyweight needs CMake 3.24+")
        else:
            report("cmake", False, "not on PATH", "install CMake 3.24+")
        if os.name == "nt":
            # NOT `which("cl")`. The build configures its own x64 toolchain from
            # vcvars64, so cl is not expected on PATH and never is in a plain
            # PowerShell -- this check used to fail on machines that build
            # perfectly, and sent them to install a compiler they already had.
            vcvars = native_build.find_msvc()
            if vcvars is not None:
                report("c++ compiler", True, f"MSVC at {vcvars.parents[3]}")
            elif shutil.which("cl"):
                report("c++ compiler", True, f"{shutil.which('cl')} (already on PATH)")
            else:
                report("c++ compiler", False, "no Visual Studio C++ tools",
                       native_build.MSVC_MISSING.replace("\n", "\n       "))
            # Not a failure, only the difference between a build that uses every
            # core and one that uses a single one.
            ninja = native_build.find_ninja()
            report("build tool", True if ninja else None,
                   str(ninja) if ninja else "NMake Makefiles (serial build)",
                   "" if ninja else "install Ninja for a parallel build: "
                                    "winget install Ninja-build.Ninja")
        else:
            compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
            report("c++ compiler", bool(compiler), compiler or "none found",
                   "" if compiler else "install a C++20 compiler (GCC 13+ or Clang 16+)")

    # Last, and never fatal: the CPU backend serves without a GPU, so a missing
    # driver is a smaller install, not a broken one. The probe goes through the
    # native library, so without one there is nothing to report but the failure
    # already printed above -- repeating it as a GPU fault reads as two
    # problems where there is one.
    if not library_ok:
        report("nvidia gpu", None, "not probed (needs the native runtime)")
    else:
        try:
            from .v2 import V2Model

            gpu = V2Model.gpu_info(0)
            if gpu.get("available"):
                free = int(gpu.get("free_memory", 0)) / (1024 ** 3)
                total = int(gpu.get("total_memory", 0)) / (1024 ** 3)
                report("nvidia gpu", True,
                       f"device 0, compute {gpu.get('compute_major')}."
                       f"{gpu.get('compute_minor')}, {free:.1f}/{total:.1f} GiB free")
                # The kernels are compiled at startup by NVRTC, which needs the
                # toolkit headers (cuda_fp16.h and CUB) even though the build
                # did not. A GPU that probes fine with no headers fails at the
                # first kernel, which is a worse place to learn about it.
                headers = _cuda_headers_dir()
                if headers:
                    report("cuda headers", True, str(headers))
                else:
                    report("cuda headers", None, "cuda_fp16.h not found",
                           "python -m flyweight.gpu_setup install (fetches the "
                           "headers and NVRTC, no toolkit needed), or install the "
                           "CUDA toolkit; until then serve with --backend cpu")
                # CUDA 13 NVRTC dropped compute capability below 7.5. Headers
                # can be present while the compiler still rejects sm_61, which
                # is a worse place to learn about it than this report.
                compute_major = int(gpu.get("compute_major") or 0)
                compute_minor = int(gpu.get("compute_minor") or 0)
                if compute_major:
                    from . import gpu_setup

                    roots: list[str | None] = []
                    toolkit = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
                    if toolkit:
                        roots.append(toolkit)
                    for major in gpu_setup.installed_majors():
                        roots.append(str(gpu_setup.cuda_dir(major)))
                    system = gpu_setup.system_toolkit_root()
                    if system is not None:
                        roots.append(str(system))
                    roots.append(None)
                    supported: bool | None = None
                    seen: set[str | None] = set()
                    for root in roots:
                        if root in seen:
                            continue
                        seen.add(root)
                        result = gpu_setup.nvrtc_supports_compute(
                            compute_major, compute_minor, root)
                        if result is True:
                            supported = True
                            break
                        if result is False:
                            supported = False
                    if supported is True:
                        report("nvrtc", True,
                               f"can compile for compute {compute_major}.{compute_minor}")
                    elif supported is False or gpu_setup.needs_cuda12():
                        report("nvrtc", False,
                               f"NVRTC cannot compile for compute "
                               f"{compute_major}.{compute_minor}",
                               "python -m flyweight.gpu_setup install (fetches a "
                               "compiler that targets this GPU), or serve with "
                               "--backend cpu")
            else:
                # The probe says only "no"; the two libraries it needs fail
                # for different reasons with different fixes, so look at each.
                driver, nvrtc = _cuda_libraries_present()
                if not driver:
                    report("nvidia gpu", None, "no NVIDIA driver library (libcuda)",
                           "serve with --backend cpu, or install an NVIDIA driver")
                elif not nvrtc:
                    report("nvidia gpu", None,
                           "driver found, but the NVRTC library is missing",
                           "python -m flyweight.gpu_setup install (fetches NVRTC "
                           "and the headers, no toolkit needed), install the CUDA "
                           "toolkit, or serve with --backend cpu")
                else:
                    # Both libraries load, so a driver IS installed; what failed
                    # is CUDA's own device enumeration (cuInit returning
                    # CUDA_ERROR_NO_DEVICE is common with a disabled/Optimus GPU
                    # or a session without GPU access). Telling someone to
                    # install a driver they already have sends them nowhere.
                    report("nvidia gpu", None,
                           "driver and NVRTC found, but CUDA sees no device",
                           "the driver is installed; check the GPU is enabled "
                           "and available to this session (a remote or virtual "
                           "session may not expose it), or serve with "
                           "--backend cpu")
        except Exception as error:  # noqa: BLE001 - no driver is not a failure
            report("nvidia gpu", None, f"unavailable ({error})",
                   "serve with --backend cpu, or install an NVIDIA driver")

    # AMD only where there is a reason to look -- ROCm installed or a Radeon
    # the kernel can see -- so an NVIDIA box does not grow a line of noise.
    if library_ok and sys.platform.startswith("linux"):
        hip, hiprtc = _hip_libraries_present()
        if hip or _amd_gpu_present():
            try:
                from .v2 import V2Model

                previous = V2Model.active_backend()
                V2Model.select_backend("rocm")
                try:
                    gpu = V2Model.gpu_info(0)
                finally:
                    V2Model.select_backend(previous)
                if gpu.get("available"):
                    free = int(gpu.get("free_memory", 0)) / (1024 ** 3)
                    total = int(gpu.get("total_memory", 0)) / (1024 ** 3)
                    report("amd gpu", True,
                           f"device 0, {gpu.get('arch')}, {free:.1f}/{total:.1f} "
                           "GiB free (--backend rocm)")
                elif gpu.get("platform") == "rocm":
                    report("amd gpu", None,
                           f"{gpu.get('arch')} runs {gpu.get('warp_size')}-lane "
                           "wavefronts; only RDNA (wave32) GPUs are supported")
                elif not hip:
                    report("amd gpu", None, "no HIP runtime (libamdhip64)",
                           "install ROCm's HIP runtime (Arch: pacman -S "
                           "hip-runtime-amd), or serve with another backend")
                elif not hiprtc:
                    report("amd gpu", None,
                           "HIP runtime found, but the hipRTC library is missing",
                           "install ROCm's hipRTC (it ships with the HIP runtime)")
                else:
                    report("amd gpu", None, "no usable device",
                           "add your user to the render group; an APU ROCm does "
                           "not list may need HSA_OVERRIDE_GFX_VERSION "
                           "(10.3.0 for RDNA2, 11.0.0 for RDNA3)")
            except Exception as error:  # noqa: BLE001 - no driver is not a failure
                report("amd gpu", None, f"unavailable ({error})")

    print()
    print("this install can serve" if not failures
          else f"{failures} blocking problem{'s' if failures > 1 else ''} above")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    """Run a command, reporting a runtime refusal as an error rather than a crash.

    Everything the native runtime declines -- a budget that cannot hold the
    request, an unsupported quantization, a checkpoint it will not load --
    arrives as V2Error carrying a message written to be read. Letting it
    propagate printed a ctypes traceback above that message, which reads as the
    tool falling over rather than as it telling you what to change.
    """
    try:
        return _run(argv)
    except V2Error as error:
        raise SystemExit(f"flyweight: {error}") from None


def _use_private_cuda() -> None:
    """Point the runtime at GPU support the desktop app installed, if any.

    Only when nothing names a toolkit already: a CUDA_PATH someone set is
    theirs, unless that toolkit cannot compile for this GPU and Flyweight has
    a private install that can. The runtime falls back to CUDA_PATH/lib64 for
    NVRTC, whose $ORIGIN runpath then finds its companion library, so the
    variables are enough even though the loader path is fixed by now.
    """
    try:
        from . import gpu_setup

        found = gpu_setup.engine_environment()
    except Exception:  # noqa: BLE001 - a missing driver is not this function's business
        return
    if not found:
        return
    current = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
    if current:
        try:
            if gpu_setup.toolkit_supports_gpus(current):
                return
        except Exception:  # noqa: BLE001 - keep the toolkit the user named
            return
    for name in ("CUDA_PATH", "CUDA_HOME"):
        if name in found:
            os.environ[name] = found[name]


def _run(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    _use_private_cuda()
    # The routing approximations are read once by the native runtime, from the
    # environment; an explicit flag wins over an inherited variable.
    if getattr(args, "route_prior", None) is not None:
        os.environ["FLYWEIGHT_ROUTE_PRIOR"] = repr(float(args.route_prior))
    if getattr(args, "route_tail_skip", None) is not None:
        os.environ["FLYWEIGHT_ROUTE_TAIL_SKIP"] = str(max(0, int(args.route_tail_skip)))
    if args.command == "doctor":
        return _doctor()
    if args.command in {"app", "desktop"}:
        from . import desktop

        if args.install_shortcut:
            return desktop.main(["--install-shortcut"])
        if args.uninstall_shortcut:
            return desktop.main(["--uninstall-shortcut"])
        flag = {"webview": ["--webview"], "app": ["--app-window"],
                "browser": ["--browser"]}.get(args.window, [])
        return desktop.main(flag)
    _resolve_quant(args)
    if args.command in {"inspect", "inspect-gguf-v2", "inspect-gguf"}:
        with V2Model(args.model, ple=getattr(args, "ple", None)) as model:
            print(json.dumps({"model": model.info, "config": model.config,
                              "tensors": list(model.tensors())}, indent=2))
        return 0
    if args.command == "plan":
        return _plan(args)
    if args.command == "tune":
        from . import tune

        _validate_runtime_args(args)
        return tune.main(args)
    if args.command in {"benchmark-v2", "benchmark"}:
        return _benchmark(args)
    if args.command in {"generate", "generate-text-v2"}:
        return _generate(args)
    if args.command in {"serve-v2", "serve"}:
        return _serve(args)
    if args.command == "imatrix":
        return _gather_imatrix(args)
    if args.command == "transcript-audit":
        return _transcript_audit(args)
    if args.command in {"probe", "probe-native-v2", "probe-qwen-native-v2", "probe-native"}:
        _validate_runtime_args(args)
        _select_backend(args)
        with V2Model(args.model, mtp_model=args.mtp_model,
                     ple=getattr(args, "ple", None)) as model:
            prompt = _prompt_tokens(model, args)
            options = _runtime_options(args)
            options["context_limit"] = args.context
            with model.native_runtime(**options) as runtime:
                runtime.prepare()
                output: list[int] = []
                stops = _stop_tokens(model)

                def collect(token: int) -> bool:
                    if token in stops:
                        return False
                    output.append(token)
                    return True

                runtime.generate(prompt, args.generate_tokens, collect)
                info = runtime.info
            print(json.dumps({"generated_tokens": output,
                              "generated_text": model.decode_tokens(output),
                              "runtime": info}, indent=2))
        return 0
    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
