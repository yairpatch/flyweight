"""Flyweight Desktop: a window that runs the engine for people who do not
want a terminal.

Everything the command line asks of a new user -- find the model file, know
which flags matter, notice that the port is taken, read a stack trace to learn
the CUDA toolkit is missing -- is done here with a file picker, a few plain
choices and a log that explains its own failures. The engine itself is the
same `flyweight serve`, run as a child process, so the window never holds the
GPU and a crash in the runtime cannot take the window down with it.

Linux and Windows are supported. The interface is a web page (desktop_ui/)
served on loopback and shown in a native window: pywebview when it is
installed (WebView2 on Windows), otherwise a Chromium-family browser in app
mode (Edge ships with every Windows; Chrome, Chromium, Brave or Edge on
Linux), otherwise an ordinary browser tab. Nothing beyond the standard
library is required.

    flyweight app                      open the window
    flyweight app --install-shortcut   add Flyweight to the applications menu
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import shlex
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Protocol

from . import app_update, engine_options, gpu_setup, models, sysmon

APP_NAME = "Flyweight"
DEFAULT_PORT = 8000
READY_TIMEOUT_SECONDS = 60 * 60  # a 200 GB MoE off a spinning disk is slow
_SPLIT_PART = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


# --------------------------------------------------------------------------
# Settings


# Profile keys that are the app's, not a serve flag's.
EXTRA_KEY = "_extra"            # free-text serve flags, appended as typed
AUTO_MMPROJ_KEY = "_auto_mmproj"  # use an mmproj found beside the model
_LEGACY = {"backend": "backend", "context": "context_window", "expert_mode": "expert_mode",
           "quant": "quant", "cpu_threads": "cpu_threads", "api_key": "api_key", "port": "port"}


def _scalar(value: object) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


@dataclass
class Settings:
    """What the window remembers between runs.

    Engine options live in `profiles`: one {dest: value} per model path,
    holding only what differs from the CLI's defaults, plus "" for models
    that have no profile of their own yet.
    """

    model: str = ""
    open_chat: bool = True
    recent_models: list[str] = field(default_factory=list)
    power_user: bool = False    # show every engine option, live numbers, tools and the log
    models_dir: str = ""        # where "Get a model" downloads to; "" = ~/Flyweight Models
    profiles: dict[str, dict[str, object]] = field(default_factory=dict)
    speeds: dict[str, float] = field(default_factory=dict)  # tokens/s seen here, by model path

    @classmethod
    def from_dict(cls, data: object) -> "Settings":
        """Read a saved file, keeping defaults for anything missing or wrong.

        A settings file that a newer or older version wrote, or one a person
        edited by hand, must never stop the window from opening. A file from
        before profiles had a handful of fixed fields; those become the
        default profile.
        """
        settings = cls()
        if not isinstance(data, dict):
            return settings
        for spec in fields(cls):
            if spec.name not in data:
                continue
            value = data[spec.name]
            default = getattr(settings, spec.name)
            if spec.name == "speeds":
                ok = isinstance(value, dict) and all(
                    isinstance(k, str) and isinstance(v, (int, float)) and v > 0
                    for k, v in value.items())
            elif isinstance(default, bool):
                ok = isinstance(value, bool)
            elif isinstance(default, list):
                ok = isinstance(value, list) and all(isinstance(v, str) for v in value)
            elif isinstance(default, dict):
                ok = isinstance(value, dict) and all(
                    isinstance(k, str) and isinstance(v, dict)
                    and all(isinstance(kk, str) and _scalar(vv) for kk, vv in v.items())
                    for k, v in value.items())
            else:
                ok = isinstance(value, str)
            if ok:
                setattr(settings, spec.name, value)
        if "profiles" not in data:
            legacy: dict[str, object] = {}
            for old, dest in _LEGACY.items():
                value = data.get(old)
                if _scalar(value) and value not in (None, "", 0) and not isinstance(value, bool):
                    legacy[dest] = value
            if data.get("share_on_network") is True:
                legacy["host"] = "0.0.0.0"
            if data.get("use_mmproj") is False:
                legacy[AUTO_MMPROJ_KEY] = False
            if isinstance(data.get("extra_args"), str) and data["extra_args"].strip():
                legacy[EXTRA_KEY] = data["extra_args"]
            if legacy:
                settings.profiles[""] = legacy
        if "power_user" not in data:
            # Someone who has changed engine options before keeps them in sight.
            settings.power_user = any(settings.profiles.values())
        return settings

    def profile(self, model: str | None = None) -> dict[str, object]:
        """The options for `model` (default: the selected one), as a copy."""
        key = self.model if model is None else model
        chosen = self.profiles.get(key)
        if chosen is None:
            chosen = self.profiles.get("", {})
        return dict(chosen)


def config_dir() -> Path:
    """Per-user settings directory: %APPDATA%\\flyweight or $XDG_CONFIG_HOME/flyweight."""
    if os.name == "nt":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "flyweight"


def load_settings(path: Path | None = None) -> Settings:
    path = path or config_dir() / "desktop.json"
    try:
        return Settings.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return Settings()


def save_settings(settings: Settings, path: Path | None = None) -> None:
    path = path or config_dir() / "desktop.json"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(asdict(settings), indent=2), encoding="utf-8")
        os.replace(temporary, path)
    except OSError:
        pass  # an unwritable home costs the memory, not the session


def remember_model(settings: Settings, model: str, keep: int = 8) -> None:
    recent = [m for m in settings.recent_models if m != model]
    settings.recent_models = [model, *recent][:keep]


# --------------------------------------------------------------------------
# Model checks


@dataclass
class ModelCheck:
    """What a chosen path is, and whether `serve` can take it."""

    ok: bool
    kind: str = ""          # "gguf" or "safetensors"
    path: str = ""          # what to pass to serve (may differ from the pick)
    message: str = ""
    mmproj: str = ""        # a vision projector found beside the model
    ple: str = ""           # the word table, when it is a file of its own beside the model


def _find_mmproj(directory: Path) -> str:
    try:
        candidates = sorted(p for p in directory.iterdir()
                            if p.is_file() and p.suffix.lower() == ".gguf"
                            and p.name.lower().startswith("mmproj"))
    except OSError:
        return ""
    return str(candidates[0]) if candidates else ""


_WORD_TABLE = b"per_layer_token_embd.weight"


def _find_word_table(model: Path) -> str:
    """The n-gram table of a Qwen4 model that came without it, from its folder.

    Publishers ship the table alone in the last shard, and again as a file of
    its own at several precisions, so a main file is often downloaded without
    one. A table counts when its name starts like the model's: the shard of
    another quantization will do, the one of another model will not.
    """
    if not models.header_names(model, b"qwen4exp.ple.layers"):
        return ""
    split = _SPLIT_PART.search(model.name)
    stem = model.name[:split.start()] if split else ""
    found = []
    try:
        files = [p for p in model.parent.iterdir() if p.suffix.lower() == ".gguf" and p.is_file()]
        for path in files:
            own = path == model or bool(split and path.name.startswith(stem + "-0"))
            base = re.sub(r"[-_.](ngram|engram|ple)$", "", models.model_stem(path.name), flags=re.IGNORECASE)
            if not own and not model.name.lower().startswith(base.lower()):
                continue
            # A table's own header is a few hundred bytes; a model's holds its vocabulary.
            if not models.header_names(path, _WORD_TABLE, 32 << 20 if own else 1 << 20):
                continue
            if own:
                return ""  # it has its table
            found.append((len(base), not _SPLIT_PART.search(path.name), path.stat().st_size, str(path)))
    except OSError:
        return ""
    return max(found)[-1] if found else ""


def check_model(raw: str) -> ModelCheck:
    """Turn whatever the user picked into a path `serve` will accept.

    The mistakes this catches are the ones people actually make: picking the
    vision projector instead of the model, picking part 2 of a split GGUF,
    picking the folder a single GGUF sits in, or a path that moved.
    """
    text = raw.strip().strip('"').strip("'")
    if not text:
        return ModelCheck(False, message="Choose a model file (.gguf) or a "
                                         "safetensors model folder.")
    path = Path(text).expanduser()
    if not path.exists():
        return ModelCheck(False, message=f"Nothing exists at {path}. "
                                         "Was it moved or renamed?")
    if path.is_dir():
        try:
            entries = list(path.iterdir())
        except OSError as error:
            return ModelCheck(False, message=f"Cannot read {path}: {error}")
        names = {p.name.lower() for p in entries}
        if "config.json" in names and any(n.endswith(".safetensors") for n in names):
            return ModelCheck(True, "safetensors", str(path),
                              "Safetensors model. It is converted on the first "
                              "start (this can take a while), then cached.",
                              _find_mmproj(path))
        if models.is_mistral5_folder(path):
            return ModelCheck(True, "safetensors", str(path),
                              "Mistral 5 model. It loads as published, with no "
                              "conversion.")
        ggufs = sorted(p for p in entries if p.is_file()
                       and p.suffix.lower() == ".gguf"
                       and not p.name.lower().startswith("mmproj"))
        firsts = [p for p in ggufs if not _SPLIT_PART.search(p.name)
                  or _SPLIT_PART.search(p.name).group(1) == "00001"]  # type: ignore[union-attr]
        if len(firsts) == 1:
            return check_model(str(firsts[0]))
        if firsts:
            return ModelCheck(False, message="This folder holds several models; "
                                             "choose the .gguf file you want.")
        return ModelCheck(False, message="This folder has no .gguf file and is "
                                         "not a safetensors model (config.json "
                                         "plus *.safetensors).")
    if path.suffix.lower() != ".gguf":
        if path.suffix.lower() == ".safetensors" or path.name.lower() == "config.json":
            return check_model(str(path.parent))
        return ModelCheck(False, message=f"{path.name} is not a model. Choose a "
                                         ".gguf file or a safetensors folder.")
    if path.name.lower().startswith("mmproj"):
        return ModelCheck(False, message=f"{path.name} is the image projector "
                                         "(mmproj), not the language model. "
                                         "Choose the main .gguf beside it; the "
                                         "projector is picked up automatically.")
    split = _SPLIT_PART.search(path.name)
    if split and split.group(1) != "00001":
        first = path.with_name(_SPLIT_PART.sub(f"-00001-of-{split.group(2)}.gguf", path.name))
        if first.exists():
            return ModelCheck(True, "gguf", str(first),
                              f"Split model: using the first part, {first.name}.",
                              _find_mmproj(path.parent), _find_word_table(first))
        return ModelCheck(False, message=f"{path.name} is part {int(split.group(1))} "
                                         "of a split model and part 1 is missing.")
    try:
        with path.open("rb") as handle:
            magic = handle.read(4)
    except OSError as error:
        return ModelCheck(False, message=f"Cannot read {path.name}: {error}")
    if magic != b"GGUF":
        return ModelCheck(False, message=f"{path.name} is not a valid GGUF file "
                                         "(an unfinished download?).")
    size = path.stat().st_size
    shown = f"{size / 2**30:.1f} GiB" if size >= 2**30 else f"{size / 2**20:.0f} MiB"
    return ModelCheck(True, "gguf", str(path), f"GGUF model, {shown}.",
                      _find_mmproj(path.parent), _find_word_table(path))


# --------------------------------------------------------------------------
# Running the engine


def port_is_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if os.name != "nt":
            # As the server binds: a port a stopped server left in TIME_WAIT
            # is free to it, and must not be reported busy. (On Windows the
            # option means "share a live port", so it is left off there.)
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError:
            return False
    return True


def pick_port(preferred: int, host: str = "127.0.0.1", attempts: int = 50) -> int:
    """The preferred port if free, else the next free one above it."""
    for port in range(preferred, min(preferred + attempts, 65536)):
        if port_is_free(port, host):
            return port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((host, 0))
        return probe.getsockname()[1]


def engine_command() -> list[str]:
    """How to run `flyweight <command>` from here.

    A frozen (PyInstaller) build is its own interpreter, so it re-enters
    itself with --engine. A pip install runs `-m flyweight` under the console
    interpreter: pythonw.exe has no console to inherit and is swapped for the
    python.exe beside it.
    """
    if getattr(sys, "frozen", False):
        return [sys.executable, "--engine"]
    interpreter = Path(sys.executable)
    if os.name == "nt" and interpreter.name.lower() == "pythonw.exe":
        console = interpreter.with_name("python.exe")
        if console.exists():
            interpreter = console
    return [str(interpreter), "-m", "flyweight"]


def command_arguments(command: str, values: dict[str, object], model: ModelCheck,
                      overrides: dict[str, object] | None = None) -> list[str]:
    """`command MODEL ...` for a profile: every option it sets that `command` has.

    One profile drives serve, the plan preview and the benchmark alike;
    options a command lacks are skipped. A safetensors folder always gets a
    --quant (the CLI's `ask` would wait on a terminal the app does not have),
    a projector found beside the model is used unless switched off, and so is
    the word table of a model that came without one.
    """
    merged: dict[str, object] = {k: v for k, v in values.items() if not k.startswith("_")}
    if model.kind == "safetensors" and not merged.get("quant"):
        merged["quant"] = "Q6_K"
    if model.mmproj and values.get(AUTO_MMPROJ_KEY, True) and not merged.get("mmproj"):
        merged["mmproj"] = model.mmproj
    if model.ple and not merged.get("ple"):
        merged["ple"] = model.ple
    merged.update(overrides or {})
    spec = _schema(command)
    if "mmproj" not in engine_options.options_of(spec):
        merged.pop("mmproj", None)
    args = engine_options.build_argv(command, merged, spec, positional={"model": model.path})
    extra = values.get(EXTRA_KEY)
    if command == "serve" and isinstance(extra, str) and extra.strip():
        args += shlex.split(extra, posix=os.name != "nt")
    return args


def serve_arguments(settings: Settings, model: ModelCheck, port: int) -> list[str]:
    """The `serve` arguments for the selected model's profile, on `port`."""
    return command_arguments("serve", settings.profile(model.path if model.path in
                                                       settings.profiles else None),
                             model, {"port": port})


_SCHEMAS: dict[str, dict[str, object]] = {}


def _schema(command: str) -> dict:
    if command not in _SCHEMAS:
        _SCHEMAS[command] = engine_options.schema(command)
    return _SCHEMAS[command]


def chat_url(port: int) -> str:
    return f"http://127.0.0.1:{port}/"


def lan_address() -> str | None:
    """This machine's address on the local network, for the share hint."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))  # TEST-NET; nothing is sent
            return probe.getsockname()[0]
        except OSError:
            return None


def server_answers(port: int, instance: str, timeout: float = 1.0) -> bool:
    """True once the engine started as `instance` answers on the port, 401
    included. Another program there does not know the name, and must not be
    taken for the engine: it would be sent the API key."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout) as answer:
            headers = answer.headers
    except urllib.error.HTTPError as error:
        headers = error.headers
    except (OSError, ValueError):
        return False
    return headers.get("X-Flyweight-Instance") == instance


def take_api_key(arguments: list[str]) -> tuple[list[str], str]:
    """The arguments without --api-key, and the key. It goes to the engine in
    its environment: every program on the computer can read a command line."""
    kept: list[str] = []
    key = os.environ.get("FLYWEIGHT_API_KEY", "")
    words = iter(arguments)
    for word in words:
        if word == "--api-key":
            key = next(words, "")
        elif word.startswith("--api-key="):
            key = word.partition("=")[2]
        else:
            kept.append(word)
    return kept, key.strip()


# Log text -> what to do about it. First match wins; the patterns are the
# runtime's and the OS's own wording, lowercased.
_HINTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("out of memory", "cuda_error_out_of_memory", "does not fit", "cannot hold",
      "hiperroroutofmemory", "not enough memory"),
     "The model does not fit in memory. Close other apps that use the "
     "graphics card, choose a lighter model, or let it remember less "
     "in Options."),
    (("address already in use", "only one usage of each socket address"),
     "The port is taken by another program. Choose a different port."),
    (("cuda_fp16.h", "nvrtc", "cuda headers", "cuda toolkit"),
     "The NVIDIA CUDA toolkit is missing or incomplete. Install it (see "
     "Options > Check my computer), or choose 'CPU only' as the device."),
    (("native library", "not built", "flyweight_native"),
     "The engine's native library is missing. Reinstall with "
     "'pip install --force-reinstall flyweight-llm'."),
    (("names ple layers but carries no",),
     "This model needs its word table, which is a separate file: the model's "
     "last part, or one with 'ngram' in its name. Download it from the same "
     "page into the model's folder and start again."),
    (("invalid gguf", "truncated", "unexpected end of file", "unexpected eof",
      "bad magic"),
     "The model file is damaged or incomplete. Download it again."),
    (("unsupported architecture", "unknown architecture", "not supported"),
     "This model's architecture is not supported by Flyweight. See the "
     "README for the supported families."),
    (("permission denied", "access is denied"),
     "Flyweight was not allowed to read a file. Check the model's permissions."),
    (("no module named",),
     "A Python package is missing. Reinstall with 'pip install flyweight-llm'."),
)


def last_error(log: str) -> str:
    """The engine's own last word: its `flyweight:` refusal, else the last
    line that names an error, else the last line."""
    lines = [line.strip() for line in log.splitlines() if line.strip()]
    for line in reversed(lines):
        if line.startswith("flyweight:"):
            return line[len("flyweight:"):].strip()
    for line in reversed(lines):
        if "error" in line.lower():
            return line
    return lines[-1] if lines else ""


def explain_failure(log: str) -> str:
    """One sentence saying what to do, for a log that ended in a failure."""
    lowered = log.lower()
    for needles, hint in _HINTS:
        if any(needle in lowered for needle in needles):
            return hint
    said = last_error(log)
    reason = f"It said: {said}. " if said else ""
    return (reason + "The check under Options > Check my computer may name a missing piece, "
            "and the log has the details.")


@dataclass
class DoctorLine:
    status: str   # "ok", "warn", "fail"
    name: str
    detail: str
    fix: str = ""


def parse_doctor(output: str) -> list[DoctorLine]:
    """Read `flyweight doctor`'s report: `[ok  ] name: detail` / `-> fix`."""
    lines: list[DoctorLine] = []
    for raw in output.splitlines():
        match = re.match(r"\[(ok|warn|FAIL)\s*\]\s*([^:]+):\s*(.*)", raw.strip())
        if match:
            lines.append(DoctorLine(match.group(1).lower(), match.group(2).strip(),
                                    match.group(3).strip()))
        elif raw.strip().startswith("->") and lines:
            lines[-1].fix = raw.strip()[2:].strip()
    return lines


def _child_environment() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _popen_flags() -> dict[str, object]:
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {"start_new_session": True}


class _Sink(Protocol):
    def put(self, item: tuple[str, object]) -> None: ...


class Engine:
    """One `flyweight` child process whose output arrives on a sink."""

    def __init__(self, arguments: list[str], output: _Sink, prefix: str = "",
                 env: dict[str, str] | None = None) -> None:
        self.command = engine_command() + arguments
        self.output = output
        self.prefix = prefix
        self.stopping = False
        self.was_ready = False
        self.process = subprocess.Popen(
            self.command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, env={**_child_environment(), **(env or {})},
            **_popen_flags(),  # type: ignore[arg-type]
        )
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        assert self.process.stdout is not None
        for raw in iter(self.process.stdout.readline, b""):
            self.output.put((self.prefix + "line",
                             raw.decode("utf-8", "replace").rstrip("\r\n")))
        self.output.put((self.prefix + "exit", self.process.wait()))

    def running(self) -> bool:
        return self.process.poll() is None

    def stop(self, grace: float = 10.0) -> None:
        """Ask nicely (SIGTERM shuts the server down cleanly), then insist."""
        self.stopping = True
        if not self.running():
            return
        try:
            self.process.terminate()
            self.process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5)
        except OSError:
            pass


# --------------------------------------------------------------------------
# Jobs: the engine's other commands, run from the app


GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
    17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
    23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 39: "MXFP4", 40: "NVFP4",
}


def summarize_inspect(data: dict) -> dict[str, object]:
    """The parts of `flyweight inspect` a person reads: shape, size, quantization."""
    raw_model, raw_config, raw_tensors = data.get("model"), data.get("config"), data.get("tensors")
    model: dict = raw_model if isinstance(raw_model, dict) else {}
    config: dict = raw_config if isinstance(raw_config, dict) else {}
    tensors: list = raw_tensors if isinstance(raw_tensors, list) else []
    params = 0
    by_type: dict[str, int] = {}
    for tensor in tensors:
        if not isinstance(tensor, dict):
            continue
        count = 1
        for dim in tensor.get("shape") or []:
            count *= int(dim)
        params += count
        name = GGML_TYPES.get(int(tensor.get("ggml_type", -1)), f"type {tensor.get('ggml_type')}")
        by_type[name] = by_type.get(name, 0) + int(tensor.get("size") or 0)
    total = sum(by_type.values()) or 1
    mix = sorted(({"type": k, "bytes": v, "share": v / total} for k, v in by_type.items()),
                 key=lambda e: -float(e["bytes"]))  # type: ignore[arg-type]
    keep = ("architecture", "hidden_size", "layer_count", "attention_heads",
            "attention_kv_heads", "context_length", "intermediate_size", "expert_count",
            "expert_used_count", "vocabulary_size", "sliding_window", "full_attention_interval",
            "draft_block_size")
    return {"name": model.get("name") or "", "architecture": model.get("architecture") or
            config.get("architecture") or "", "format": model.get("format") or "",
            "file_size": model.get("file_size"), "tensor_count": len(tensors),
            "parameters": params, "quant_mix": mix[:8],
            # Its own guesser: the block that drafts the next tokens.
            "guesser": any(re.search(r"\bnextn\b|\bmtp\b", str(t.get("name") or ""))
                           for t in tensors if isinstance(t, dict)),
            "config": {k: config.get(k) for k in keep if config.get(k) not in (None, 0, 0.0)}}


@dataclass
class Job:
    id: str
    command: str
    title: str
    argv: list[str]
    state: str = "running"          # running, done, failed, cancelled
    returncode: int | None = None
    stdout: str = ""
    log: list[str] = field(default_factory=list)
    result: object = None
    error: str = ""
    started: float = field(default_factory=time.time)
    ended: float = 0.0


class Jobs:
    """Runs `flyweight <command>` processes and keeps what they printed.

    stdout (a JSON report, a generated answer, a plan table) and stderr (the
    engine's progress) are read separately, so the result is never mixed
    with the log. One job per command at a time.
    """

    STDOUT_LIMIT = 16 << 20

    def __init__(self, on_finish=None) -> None:
        self.lock = threading.Lock()
        self.jobs: list[Job] = []
        self.processes: dict[str, subprocess.Popen] = {}
        self.on_finish = on_finish

    def run(self, command: str, argv: list[str], title: str,
            env: dict[str, str] | None = None) -> Job:
        with self.lock:
            busy = next((j for j in self.jobs if j.command == command and j.state == "running"), None)
            if busy:
                raise RuntimeError(f"a {command} is already running")
            job = Job(f"{command}-{int(time.time() * 1000)}", command, title, argv)
            self.jobs.append(job)
            del self.jobs[:-30]
        process = subprocess.Popen(
            engine_command() + argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, env={**_child_environment(), **(env or {})},
            **_popen_flags(),  # type: ignore[arg-type]
        )
        with self.lock:
            self.processes[job.id] = process
        threading.Thread(target=self._read_log, args=(job, process), daemon=True).start()
        threading.Thread(target=self._read_result, args=(job, process), daemon=True).start()
        return job

    def _read_log(self, job: Job, process: subprocess.Popen) -> None:
        assert process.stderr is not None
        for raw in iter(process.stderr.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            # A progress line rewrites itself with \r; keep its last state.
            line = line.split("\r")[-1]
            with self.lock:
                job.log.append(line)
                del job.log[:-2000]

    def _read_result(self, job: Job, process: subprocess.Popen) -> None:
        assert process.stdout is not None
        data = process.stdout.read(self.STDOUT_LIMIT)
        process.stdout.read()  # drain anything past the limit
        code = process.wait()
        text = data.decode("utf-8", "replace")
        with self.lock:
            job.stdout, job.returncode, job.ended = text, code, time.time()
            self.processes.pop(job.id, None)
            if job.state == "cancelled":
                return
            if code == 0:
                job.state = "done"
                job.result = _job_result(job.command, text)
            else:
                job.state = "failed"
                job.error = explain_failure("\n".join(job.log + [text]))
        if self.on_finish:
            self.on_finish(job)

    def cancel(self, job_id: str) -> None:
        with self.lock:
            process = self.processes.get(job_id)
            job = next((j for j in self.jobs if j.id == job_id), None)
            if job and job.state == "running":
                job.state = "cancelled"
        if process is not None:
            if os.name == "nt":
                # terminate() would leave a job's own children (the servers a
                # settings search starts) running and holding the GPU.
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)],
                               capture_output=True, **_popen_flags())  # type: ignore[arg-type]
            try:
                process.terminate()
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
            except OSError:
                pass

    def get(self, job_id: str) -> Job | None:
        with self.lock:
            return next((j for j in self.jobs if j.id == job_id), None)

    def snapshot(self) -> list[dict[str, object]]:
        with self.lock:
            return [{**asdict(job), "log": job.log[-400:],
                     "stdout": job.stdout[-200000:]} for job in self.jobs]

    def stop_all(self) -> None:
        for job_id in list(self.processes):
            self.cancel(job_id)


def _job_result(command: str, stdout: str) -> object:
    if command in ("inspect", "benchmark", "probe", "tune"):
        try:
            data = json.loads(stdout)
        except ValueError:
            return stdout
        return summarize_inspect(data) if command == "inspect" and isinstance(data, dict) else data
    return stdout


# --------------------------------------------------------------------------
# Shortcuts


def _launch_target() -> tuple[str, list[str]]:
    """Executable and arguments a menu entry should run (no console window)."""
    if os.environ.get("APPIMAGE"):
        # Inside an AppImage sys.executable is in a temporary mount; the
        # AppImage file itself is what stays.
        return os.environ["APPIMAGE"], []
    if getattr(sys, "frozen", False):
        return sys.executable, []
    interpreter = Path(sys.executable)
    if os.name == "nt":
        windowless = interpreter.with_name("pythonw.exe")
        if windowless.exists():
            interpreter = windowless
    return str(interpreter), ["-m", "flyweight", "app"]


def _icon_path() -> Path:
    return Path(__file__).resolve().parent / "ui" / "favicon.svg"


def linux_desktop_entry() -> str:
    target, arguments = _launch_target()
    exec_line = " ".join(shlex.quote(part) for part in [target, *arguments])
    return (
        "[Desktop Entry]\n"
        "Type=Application\n"
        f"Name={APP_NAME}\n"
        "GenericName=Local AI chat\n"
        "Comment=Run AI models on this computer\n"
        f"Exec={exec_line}\n"
        "Icon=flyweight\n"
        "Terminal=false\n"
        "Categories=Utility;Development;\n"
        "StartupWMClass=Flyweight\n"
    )


def _shortcut_paths() -> list[Path]:
    if os.name == "nt":
        appdata = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        start_menu = Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        return [start_menu / f"{APP_NAME}.lnk", Path.home() / "Desktop" / f"{APP_NAME}.lnk"]
    data = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return [Path(data) / "applications" / "flyweight.desktop"]


def install_shortcut() -> list[Path]:
    """Add Flyweight to the applications menu (and the Windows desktop)."""
    written: list[Path] = []
    if os.name == "nt":
        target, arguments = _launch_target()
        for path in _shortcut_paths():
            if not path.parent.is_dir():
                continue
            script = (
                "$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:FW_LINK);"
                "$s.TargetPath=$env:FW_TARGET;$s.Arguments=$env:FW_ARGS;"
                "$s.WorkingDirectory=$env:USERPROFILE;"
                "$s.Description='Run a local language model';$s.Save()"
            )
            env = dict(os.environ, FW_LINK=str(path), FW_TARGET=target,
                       FW_ARGS=subprocess.list2cmdline(arguments))
            subprocess.run(["powershell", "-NoProfile", "-NonInteractive",
                            "-Command", script], env=env, check=True,
                           capture_output=True, **_popen_flags())  # type: ignore[arg-type]
            written.append(path)
        return written
    path = _shortcut_paths()[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    # The icon is copied out of the package: an AppImage's own copy lives in
    # a mount that disappears when the app quits.
    icon = path.parent.parent / "icons" / "hicolor" / "scalable" / "apps" / "flyweight.svg"
    icon.parent.mkdir(parents=True, exist_ok=True)
    icon.write_bytes(_icon_path().read_bytes())
    path.write_text(linux_desktop_entry(), encoding="utf-8")
    path.chmod(0o755)
    written.append(path)
    return written


def refresh_appimage_entry() -> bool:
    """Running as an AppImage: keep a menu entry that opens this file.

    Downloaded AppImages are double-clicked from the Downloads folder and
    then never found again; the entry fixes that, and is rewritten if the
    file moved. Returns True when it wrote one.
    """
    if os.name == "nt" or not os.environ.get("APPIMAGE"):
        return False
    path = _shortcut_paths()[0]
    wanted = linux_desktop_entry()
    try:
        if path.read_text(encoding="utf-8") == wanted:
            return False
    except OSError:
        pass
    try:
        install_shortcut()
    except OSError:
        return False
    return True


def uninstall_shortcut() -> list[Path]:
    removed = []
    for path in _shortcut_paths():
        if path.exists():
            path.unlink()
            removed.append(path)
    return removed


# --------------------------------------------------------------------------
# The app: state, a local API, and a window that shows it


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    for distribution in ("flyweight-llm", "flyweight"):
        try:
            return version(distribution)
        except PackageNotFoundError:
            continue
    return "dev"


def _check_dict(check: ModelCheck) -> dict[str, object]:
    data: dict[str, object] = asdict(check)
    path = Path(check.path) if check.path else None
    data["name"] = path.name if path else ""
    data["folder"] = str(path.parent) if path else ""
    data["mmprojName"] = Path(check.mmproj).name if check.mmproj else ""
    return data


class Controller:
    """Everything the window shows, owned in one place and safe across threads.

    The page polls `snapshot()`; buttons call the verbs. The engine and the
    system check are child processes whose lines land here through `put`.
    """

    LOG_LIMIT = 4000

    def __init__(self, settings: Settings | None = None,
                 settings_path: Path | None = None) -> None:
        self.lock = threading.RLock()
        self.settings_path = settings_path
        self.settings = settings or load_settings(settings_path)
        self.status = "idle"            # idle, loading, running, stopping, failed
        self.engine: Engine | None = None
        self.port: int | None = None
        self.hint = ""
        self.started_at = 0.0
        self.ready_at = 0.0
        self.logs: list[tuple[int, str, str]] = []
        self.seq = 0
        self.engine_log: list[str] = []
        self.doctor_running = False
        self.doctor_raw: list[str] = []
        self.doctor: list[DoctorLine] = []
        self.doctor_ran = False
        self.frame_origin = ""          # the page's origin, allowed to frame the chat
        self.last_poll = 0.0
        self.quit_requested = threading.Event()
        self.first_run = not (settings_path or config_dir() / "desktop.json").exists()
        self.gpu: dict[str, object] | None = None    # gpu_setup.status(), cached
        self.gpu_installer = gpu_setup.Installer()
        self.updater = app_update.Updater()
        self.machine: models.Machine | None = None
        self.catalog: list[dict[str, object]] = []
        self.catalog_loading = False
        self.catalog_cache = (settings_path.parent if settings_path else config_dir()) \
            / "model-catalog.json"
        self.fetch_catalog = True
        self.notice = ""                 # a one-off message for the page to toast
        self.api_key = ""                # the running engine's, for the monitor's own calls
        self.requests: list[dict[str, object]] = []   # the engine's request table, parsed
        self.jobs = Jobs(self._job_finished)
        self.inspected: dict[str, tuple[float, object]] = {}
        self._library: tuple[float, list[dict[str, object]]] = (0.0, [])   # when to look again
        self._looking = threading.Lock()
        self._look_asked = 0
        self._local: tuple[float, list[dict[str, object]]] = (0.0, [])
        self.running_model = ""          # what the engine was started with
        self.running_choice = ""         # the same model as it was chosen: its options' key
        self.running_values: dict[str, object] = {}   # the options it was started with
        self.next_model = ""             # what replaces it once it has stopped
        self.start_when_done: set[str] = set()   # download jobs that end in a start
        self.downloads = models.Downloads(self.models_dir, self._download_done)

    # -- models ------------------------------------------------------------------

    def models_dir(self) -> Path:
        chosen = self.settings.models_dir.strip()
        return Path(chosen).expanduser() if chosen else models.default_models_dir()

    def refresh_catalog(self) -> None:
        """Measure this computer and look the catalog's files up (slow: network)."""
        with self.lock:
            if self.catalog_loading:
                return
            self.catalog_loading = True
        try:
            machine = models.machine(self.models_dir())
            entries = models.load_catalog(self.catalog_cache, fetch=self.fetch_catalog)
            resolved = [models.resolve_entry(entry, machine) for entry in entries]
            with self.lock:
                self.machine, self.catalog = machine, resolved
                self._local = (0.0, [])
        finally:
            with self.lock:
                self.catalog_loading = False

    def library(self) -> list[dict[str, object]]:
        """The models in the models folder, as of the last look.

        Never waits: that folder can be a whole Downloads folder, and the page
        shows nothing until its first snapshot. A new look runs beside it.
        """
        due, known = self._library
        if time.monotonic() >= due and self._looking.acquire(blocking=False):
            threading.Thread(target=self._look, daemon=True).start()
        return known

    def _look(self) -> None:
        """Read the models folder; the caller holds `_looking`."""
        try:
            while True:
                asked, started = self._look_asked, time.monotonic()
                found = models.library(self.models_dir())
                for model in found:
                    check_model(str(model["path"]))  # reads its header; remembered
                took = time.monotonic() - started
                self._library = (time.monotonic() + max(15.0, 30 * took), found)
                self._local = (0.0, [])
                if asked == self._look_asked:
                    return
        finally:
            self._looking.release()

    def _look_again(self) -> None:
        """The folder changed: read it now, also when a look is under way."""
        self._look_asked += 1
        self._library = (0.0, self._library[1])
        self._local = (0.0, [])
        self.library()

    def local_models(self) -> list[dict[str, object]]:
        """Every model on this computer the app knows of: downloads, the ones
        opened from other folders, and the selected one."""
        stamp, cached = self._local
        if time.monotonic() - stamp < 3:
            return cached
        with self.lock:
            paths = [str(m["path"]) for m in self.library()]
            paths += [p for p in (self.settings.model, *self.settings.recent_models) if p]
            speeds, catalog, machine = dict(self.settings.speeds), self.catalog, self.machine
        found: dict[str, dict[str, object]] = {}
        for raw in paths:
            check = check_model(raw)
            if not check.ok or check.path in found:
                continue
            described = models.describe_local(Path(check.path), catalog, machine,
                                              speeds.get(check.path))
            if described is not None:
                found[check.path] = described
        result = list(found.values())
        self._local = (time.monotonic(), result)
        return result

    def _record_speed(self, row: dict[str, object]) -> None:
        """Learn a model's real speed from the replies it writes here."""
        out, rate = row.get("out"), row.get("rate")
        if not isinstance(out, float) or not isinstance(rate, float) or out < 64 or rate <= 0:
            return  # too short to say anything
        before = self.settings.speeds.get(self.running_model)
        speed = rate if before is None else before * 0.7 + rate * 0.3
        self.settings.speeds[self.running_model] = round(speed, 1)
        save_settings(self.settings, self.settings_path)

    def _download_done(self, job: "models.Job") -> None:
        self._look_again()
        with self.lock:
            self.log(f"Downloaded {job.name}.", "ok")
            wanted = job.id in self.start_when_done
            self.start_when_done.discard(job.id)
            if self.engine is None:
                self.settings.model = job.result
                save_settings(self.settings, self.settings_path)
                self.notice = f"{job.name} is ready."
                if wanted:
                    result = self.start()
                    if not result["ok"]:
                        self.status, self.hint = "failed", str(result["error"])
            else:  # never cut off a chat that is going on
                self.notice = f"{job.name} is downloaded. Click the model's name to switch to it."

    def download(self, body: dict[str, object]) -> dict[str, object]:
        entry_id = body.get("id")
        if entry_id:
            with self.lock:
                entry = next((e for e in self.catalog if e.get("id") == entry_id), None)
            if not entry or not entry.get("available"):
                return {"ok": False, "error": "That model is not available right now."}
            repo, name, files = str(entry["repo"]), str(entry["name"]), entry["files"]
        else:
            repo, name, files = str(body.get("repo", "")), str(body.get("name", "")), body.get("files")
            if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or not isinstance(files, list) or not files:
                return {"ok": False, "error": "Nothing to download."}
        if not isinstance(files, list) or not all(isinstance(f, dict) for f in files):
            return {"ok": False, "error": "Nothing to download."}
        machine = self.machine or models.machine(self.models_dir())
        total = sum(int(f.get("size") or 0) for f in files)
        if machine.disk_free and total > machine.disk_free - 2**30:
            return {"ok": False, "error": f"Not enough disk space: this needs "
                                          f"{total / 2**30:.1f} GB in {self.models_dir()}."}
        try:
            with self.lock:  # so that its end cannot come before the note to start it
                job = self.downloads.add(repo, name or repo.split("/")[-1], files)  # type: ignore[arg-type]
                if body.get("start"):
                    self.start_when_done.add(job.id)
        except ValueError as error:
            return {"ok": False, "error": str(error)}
        self.log(f"Downloading {job.name} from Hugging Face ({total / 2**30:.1f} GB).", "note")
        return {"ok": True, "job": job.id}

    def use_model(self, path: str) -> dict[str, object]:
        with self.lock:
            if self.engine is not None:
                return {"ok": False, "error": "Stop the running model first."}
        self.update_settings({"model": path})
        return {"ok": True}

    def run_model(self, path: str) -> dict[str, object]:
        """Chat with this model: start it, first stopping another one."""
        check = check_model(path)
        if not check.ok:
            return {"ok": False, "error": check.message}
        with self.lock:
            if self.next_model:
                return {"ok": False, "error": "Already switching models."}
            if self.engine is None:
                self.update_settings({"model": check.path})
                return self.start()
            if self.running_model == check.path and self.status in ("loading", "running"):
                return {"ok": True}
            self.next_model = check.path
        threading.Thread(target=self._switch, args=(check.path,), daemon=True).start()
        return {"ok": True}

    def restart(self) -> dict[str, object]:
        """Start the running model again, with the options as they are now."""
        with self.lock:
            if self.next_model:
                return {"ok": False, "error": "Already restarting."}
            if self.engine is None:
                return self.start()
            path = self.running_choice
            self.next_model = self.running_model
        threading.Thread(target=self._switch, args=(path,), daemon=True).start()
        return {"ok": True}

    def pending_options(self) -> list[str]:
        """The options changed since the running model started."""
        if self.engine is None:
            return []
        now, then = self.settings.profile(self.running_choice), self.running_values
        return sorted(k for k in now.keys() | then.keys() if now.get(k) != then.get(k))

    def _switch(self, path: str) -> None:
        self.stop(wait=True)
        deadline = time.monotonic() + 15
        while self.engine is not None and time.monotonic() < deadline:
            time.sleep(0.05)  # its exit is reported by the thread reading its output
        with self.lock:
            self.next_model = ""
            self.update_settings({"model": path})
            result = self.start()
            if not result["ok"]:
                self.log(str(result["error"]), "error")
                if self.engine is None:
                    self.status, self.hint = "failed", str(result["error"])

    def delete_model(self, path: str) -> dict[str, object]:
        with self.lock:
            if self.engine is not None and self.settings.model == path:
                return {"ok": False, "error": "Stop the model before deleting it."}
        try:
            models.delete_model(self.models_dir(), path)
        except (OSError, ValueError) as error:
            return {"ok": False, "error": str(error)}
        self._library = (0.0, [m for m in self._library[1] if m["path"] != path])
        self._look_again()
        with self.lock:
            self.settings.speeds.pop(path, None)
            if self.settings.model == path:
                self.settings.model = ""
            self.settings.recent_models = [m for m in self.settings.recent_models if m != path]
            save_settings(self.settings, self.settings_path)
        return {"ok": True}

    # -- background facts ----------------------------------------------------

    def refresh_gpu(self) -> None:
        """Detect NVIDIA support (slow on Windows, so off the request path)."""
        try:
            found = gpu_setup.status_dict()
        except Exception as error:  # noqa: BLE001 - detection must never break the app
            found = {"state": "none", "title": "GPU check failed", "detail": str(error)}
        with self.lock:
            self.gpu = found

    def setup_gpu(self) -> dict[str, object]:
        with self.lock:
            gpu = self.gpu or {}
        if gpu.get("state") != "needs-setup":
            return {"ok": False, "error": "GPU setup is not needed here."}

        def done() -> None:
            self.refresh_gpu()
            snapshot = self.gpu_installer.snapshot()
            if snapshot["error"]:
                self.log(str(snapshot["error"]), "error")
            else:
                self.log("GPU support installed. New starts use the GPU.", "ok")
                self.doctor_ran = False  # the old report is stale now

        self.log(f"Setting up GPU support (CUDA {gpu.get('major')})…", "note")
        self.gpu_installer.start(int(gpu.get("major") or 12), done)  # type: ignore[call-overload]
        return {"ok": True}

    def install_update(self) -> dict[str, object]:
        """Hand over to the new version; the app quits if that worked."""
        result = self.updater.install()
        if result["ok"]:
            self.quit_requested.set()
        return result

    # -- log ---------------------------------------------------------------

    def log(self, text: str, kind: str = "") -> None:
        with self.lock:
            self.seq += 1
            self.logs.append((self.seq, text, kind))
            del self.logs[:-self.LOG_LIMIT]

    def put(self, item: tuple[str, object]) -> None:
        """Engine and doctor output (see Engine)."""
        kind, payload = item
        with self.lock:
            if kind == "line":
                text = str(payload)
                self.engine_log.append(text)
                del self.engine_log[:-400]
                row = sysmon.parse_request_row(text)
                if row is not None:
                    row["at"] = time.time()
                    self._record_speed(row)
                    self.requests.append(row)
                    del self.requests[:-500]
                lowered = text.lower()
                tag = "error" if ("error" in lowered or "traceback" in lowered
                                  or text.startswith("flyweight:")) else ""
                self.log(text, tag)
            elif kind == "exit":
                self._engine_exited(int(payload))  # type: ignore[call-overload]
            elif kind == "doctor-line":
                text = str(payload)
                self.doctor_raw.append(text)
                stripped = text.strip()
                tag = ("error" if stripped.startswith("[FAIL") else
                       "warn" if stripped.startswith("[warn") else
                       "ok" if stripped.startswith("[ok") else "")
                self.log(text, tag)
            elif kind == "doctor-exit":
                self.doctor = parse_doctor("\n".join(self.doctor_raw))
                if not self.doctor and self.doctor_raw:
                    # doctor itself crashed: show its last words as a failure
                    self.doctor = [DoctorLine("fail", "check", last_error(
                        "\n".join(self.doctor_raw)) or "the check could not run")]
                self.doctor_running = False
                self.doctor_ran = True

    def _engine_exited(self, code: int) -> None:
        engine = self.engine
        self.engine = None
        if code == 0 or (engine is not None and engine.stopping):
            self.status = "idle"
            self.hint = ""
            self.log("Stopped.", "note")
            return
        self.status = "failed"
        self.hint = explain_failure("\n".join(self.engine_log))
        self.log(f"Engine exited with code {code}. {self.hint}", "error")

    # -- settings ----------------------------------------------------------

    def update_settings(self, changes: dict[str, object]) -> None:
        with self.lock:
            merged = {**asdict(self.settings), **changes}
            merged["recent_models"] = self.settings.recent_models  # not the page's to set
            merged["speeds"] = self.settings.speeds
            self._local = (0.0, [])
            self.settings = Settings.from_dict(merged)
            save_settings(self.settings, self.settings_path)

    def forget_model(self, model: str) -> None:
        with self.lock:
            self.settings.recent_models = [m for m in self.settings.recent_models if m != model]
            if self.settings.model == model and self.engine is None:
                self.settings.model = ""
            self._local = (0.0, [])
            save_settings(self.settings, self.settings_path)

    # -- verbs -------------------------------------------------------------

    def start(self) -> dict[str, object]:
        with self.lock:
            if self.engine is not None:
                return {"ok": False, "error": "Already running."}
            if any(j["command"] == "tune" and j["state"] == "running" for j in self.jobs.snapshot()):
                return {"ok": False, "error": "A settings search is using the GPU. Wait for it "
                                              "to finish, or cancel it, then start."}
            check = check_model(self.settings.model)
            if not check.ok:
                return {"ok": False, "error": check.message}
            values = self.settings.profile()
            try:
                wanted = int(str(values.get("port") or DEFAULT_PORT))
                serve_arguments(self.settings, check, wanted)
            except ValueError as error:
                return {"ok": False, "error": f"A setting could not be used: {error}"}
            bind = str(values.get("host") or "127.0.0.1")
            port = pick_port(wanted, "0.0.0.0" if bind not in ("127.0.0.1", "localhost") else bind)
            if port != wanted:
                self.log(f"Port {wanted} is busy; using {port} instead.", "note")
            self.running_model, self.running_choice = check.path, self.settings.model
            self.running_values = values
            remember_model(self.settings, check.path)
            save_settings(self.settings, self.settings_path)
            arguments, self.api_key = take_api_key(serve_arguments(self.settings, check, port))
            self.requests = []
            shown = " ".join(shlex.quote(a) for a in arguments)
            self.log("", "")
            self.log(f"$ flyweight {shown}", "note")
            env = gpu_setup.engine_environment()
            if self.frame_origin:
                env["FLYWEIGHT_UI_FRAME_ANCESTOR"] = self.frame_origin
            # An empty value also overrides one inherited from this process.
            env["FLYWEIGHT_API_KEY"] = self.api_key
            instance = secrets.token_hex(16)
            env["FLYWEIGHT_INSTANCE_ID"] = instance
            self.engine_log = []
            try:
                self.engine = Engine(arguments, self, env=env)
            except OSError as error:
                self.status = "failed"
                self.hint = f"Could not start the engine: {error}"
                return {"ok": False, "error": self.hint}
            self.port = port
            self.status = "loading"
            self.hint = ""
            self.started_at = time.time()
            self.ready_at = 0.0
            engine = self.engine
        threading.Thread(target=self._wait_ready, args=(engine, port, instance), daemon=True).start()
        return {"ok": True}

    def _wait_ready(self, engine: Engine, port: int, instance: str) -> None:
        deadline = time.monotonic() + READY_TIMEOUT_SECONDS
        while engine.running() and time.monotonic() < deadline:
            if server_answers(port, instance):
                with self.lock:
                    if self.engine is engine:
                        engine.was_ready = True
                        self.status = "running"
                        self.ready_at = time.time()
                        self.log(f"Ready at {chat_url(port)} "
                                 f"(loaded in {self.ready_at - self.started_at:.0f} s)", "ok")
                return
            time.sleep(0.4)

    def stop(self, wait: bool = False) -> None:
        with self.lock:
            engine = self.engine
            if engine is None:
                return
            self.status = "stopping"
        if wait:
            engine.stop()
        else:
            threading.Thread(target=engine.stop, daemon=True).start()

    def run_doctor(self) -> None:
        with self.lock:
            if self.doctor_running:
                return
            self.doctor_running = True
            self.doctor_raw = []
            self.log("", "")
            self.log("Checking this computer…", "note")
            try:
                Engine(["doctor"], self, prefix="doctor-", env=gpu_setup.engine_environment())
            except OSError as error:
                self.doctor_running = False
                self.doctor = [DoctorLine("fail", "check", f"could not run: {error}")]
                self.doctor_ran = True

    # -- what the page sees --------------------------------------------------

    def snapshot(self, since: int = 0) -> dict[str, object]:
        with self.lock:
            self.last_poll = time.monotonic()
            check = check_model(self.settings.model) if self.settings.model else \
                ModelCheck(False, message="")
            lan = None
            if self.status == "running" and self.port and \
                    self.settings.profile().get("host") not in (None, "", "127.0.0.1", "localhost"):
                address = lan_address()
                lan = f"http://{address}:{self.port}/" if address else None
            now = time.time()
            return {
                "status": self.status,
                "hint": self.hint,
                "port": self.port,
                "chatUrl": chat_url(self.port) if self.port and self.status == "running" else None,
                "lanUrl": lan,
                "elapsed": (now - self.started_at) if self.status == "loading" else
                           (self.ready_at - self.started_at if self.ready_at else 0),
                "settings": asdict(self.settings),
                "model": _check_dict(check),
                "recent": [{"path": m, "name": Path(m).name, "folder": str(Path(m).parent),
                            "exists": Path(m).exists()} for m in self.settings.recent_models],
                "logs": [{"seq": n, "text": t, "kind": k} for n, t, k in self.logs if n > since],
                "lastSeq": self.seq,
                "lastLine": next((t for _, t, _k in reversed(self.logs) if t.strip()), ""),
                "doctor": {"running": self.doctor_running, "ran": self.doctor_ran,
                           "lines": [asdict(line) for line in self.doctor]},
                "version": _version(),
                "platform": sys.platform,
                "framed": bool(self.frame_origin),
                "profile": self.settings.profile(),
                "ownProfile": self.settings.model in self.settings.profiles,
                "engineKey": self.api_key if self.status in ("loading", "running") else "",
                "jobs": [{"id": j.id, "command": j.command, "title": j.title, "state": j.state}
                         for j in self.jobs.jobs[-10:]],
                "modelInfo": (self.inspected.get(check.path) or (0, None))[1] if check.ok else None,
                "gpu": self.gpu,
                "gpuSetup": self.gpu_installer.snapshot(),
                "update": self.updater.snapshot(),
                "driverUrl": gpu_setup.DRIVER_DOWNLOAD_URL,
                "notice": self._take_notice(),
                "runningModel": self.running_model if self.engine is not None else "",
                "nextModel": self.next_model,
                "pending": self.pending_options(),
                "models": {
                    "machine": asdict(self.machine) if self.machine else None,
                    "summary": self.machine.summary() if self.machine else "",
                    "catalog": self.catalog,
                    "loading": self.catalog_loading,
                    "downloads": self.downloads.snapshot(),
                    "library": self.library(),
                    "local": self.local_models(),
                    "dir": str(self.models_dir()),
                },
            }

    # -- profiles --------------------------------------------------------------

    def save_profile(self, model: str, values: dict[str, object]) -> dict[str, object]:
        """Replace a model's options (only non-defaults are kept)."""
        clean: dict[str, object] = {}
        options = engine_options.options_of(_schema("serve"))
        for key, value in values.items():
            if not isinstance(key, str) or not _scalar(value):
                continue
            if key in (EXTRA_KEY, AUTO_MMPROJ_KEY):
                clean[key] = value
                continue
            option = options.get(key)
            if option is None or option["positional"] or value is None or value == "":
                continue
            if engine_options._same(value, option["default"]):
                continue
            clean[key] = value
        with self.lock:
            self.settings.profiles[model] = clean
            save_settings(self.settings, self.settings_path)
        return {"ok": True, "profile": clean}

    def reset_profile(self, model: str) -> None:
        with self.lock:
            self.settings.profiles.pop(model, None)
            save_settings(self.settings, self.settings_path)

    def import_command(self, text: str) -> dict[str, object]:
        try:
            values = engine_options.parse_command_line("serve", text)
        except ValueError as error:
            return {"ok": False, "error": str(error)}
        model = values.pop("model", None)
        return {"ok": True, "values": values, "model": model}

    # -- jobs --------------------------------------------------------------------

    def run_job(self, command: str, values: dict[str, object],
                positional: dict[str, str] | None = None) -> dict[str, object]:
        if command not in engine_options.COMMANDS + ("inspect",) or command == "serve":
            return {"ok": False, "error": f"unknown command {command}"}
        env = gpu_setup.engine_environment()
        try:
            if command == "transcript-audit":
                argv = engine_options.build_argv(command, values, _schema(command), positional)
                title = "Transcript audit"
            else:
                path = (positional or {}).get("model") or self.settings.model
                check = check_model(path)
                if not check.ok:
                    return {"ok": False, "error": check.message}
                if command == "tune":
                    # Its servers need the GPU this app's engine is holding.
                    values = {**values, "json": True}
                    if self.engine is not None:
                        self.log("Stopping the model so the settings search has the GPU.", "note")
                        self.stop(wait=True)
                argv, key = take_api_key(command_arguments(command, values, check))
                env["FLYWEIGHT_API_KEY"] = key
                title = ("Settings search" if command == "tune" else command.capitalize()) + \
                    f" · {Path(check.path).name}"
            job = self.jobs.run(command, argv, title, env)
        except (ValueError, RuntimeError, OSError) as error:
            return {"ok": False, "error": str(error)}
        self.log(f"$ flyweight {' '.join(shlex.quote(a) for a in argv)}", "note")
        return {"ok": True, "job": job.id}

    def tune_ready(self) -> dict[str, object]:
        """What decides whether a settings search now would measure anything true."""
        programs = sysmon.gpu_programs()
        used = None
        if self.engine is not None:
            # The engine is on the list too; it stops before the search starts.
            programs = {p for p in programs if not p.lower().startswith(("python", "flyweight"))}
        elif cards := sysmon.gpus():
            used = int(float(cards[0].get("used") or 0))  # type: ignore[arg-type]
        check, profile = check_model(self.settings.model), self.settings.profile()
        guesser = file = ""
        if check.ok:
            path = Path(check.path)
            files = models.guessers(path)
            if profile.get("mtp_model"):
                guesser = "used"
            elif files:
                guesser, file = "found", files[0].name
            elif models.header_names(path, b".nextn."):
                guesser = "inside"
        return {"programs": sorted(programs), "used": used, "plugged": sysmon.on_mains(),
                "guesser": guesser, "file": file}

    def _job_finished(self, job: Job) -> None:
        if job.command == "inspect" and job.state == "done" and len(job.argv) > 1:
            path = job.argv[1]
            try:
                self.inspected[path] = (Path(path).stat().st_mtime, job.result)
            except OSError:
                pass
        level = "ok" if job.state == "done" else "error"
        self.log(f"{job.title}: {job.state}" + (f" — {job.error}" if job.error else ""), level)

    def inspect(self, path: str) -> dict[str, object]:
        """Model facts, from the cache when the file has not changed."""
        check = check_model(path)
        if not check.ok:
            return {"ok": False, "error": check.message}
        try:
            mtime = Path(check.path).stat().st_mtime
        except OSError as error:
            return {"ok": False, "error": str(error)}
        cached = self.inspected.get(check.path)
        if cached and cached[0] == mtime:
            return {"ok": True, "info": cached[1]}
        running = next((j for j in self.jobs.snapshot() if j["command"] == "inspect"
                        and j["state"] == "running"), None)
        if running is None:
            result = self.run_job("inspect", {}, {"model": check.path})
            if not result["ok"]:
                return result
        return {"ok": True, "info": None, "pending": True}

    # -- monitor -----------------------------------------------------------------

    def _engine_get(self, path: str) -> object:
        if not self.port or self.status != "running":
            return None
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}")
        if self.api_key:
            request.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with urllib.request.urlopen(request, timeout=2) as response:
                return json.load(response)
        except (OSError, ValueError):
            return None

    def monitor(self, since: float = 0.0) -> dict[str, object]:
        engine = self.engine
        pid = engine.process.pid if engine is not None and engine.running() else None
        with self.lock:
            requests = [r for r in self.requests if float(r["at"]) > since]  # type: ignore[arg-type]
        return {
            "system": sysmon.snapshot(pid),
            "health": self._engine_get("/health"),
            "props": self._engine_get("/props"),
            "slots": self._engine_get("/slots"),
            "requests": requests[-200:],
            "status": self.status,
            "startedAt": self.started_at,
            "readyAt": self.ready_at,
        }

    def _take_notice(self) -> str:
        notice, self.notice = self.notice, ""
        return notice

    def shutdown(self) -> None:
        self.jobs.stop_all()
        self.stop(wait=True)
        with self.lock:
            save_settings(self.settings, self.settings_path)


# -- native file dialogs ------------------------------------------------------

_WINDOWS_PICKER = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
[System.Windows.Forms.Application]::EnableVisualStyles()
# The dialog belongs to a real, shown, topmost window. Owned by a window that
# was never shown, it opened BEHIND the app (a background process may not
# take the foreground on Windows), which looked like nothing happening.
$owner = New-Object System.Windows.Forms.Form -Property @{
  TopMost = $true; ShowInTaskbar = $false; Opacity = 0
  FormBorderStyle = 'None'; StartPosition = 'CenterScreen'
}
$owner.Show()
$owner.Activate()
try {
  if ($env:FW_KIND -eq 'folder') {
    $d = New-Object System.Windows.Forms.FolderBrowserDialog
    $d.Description = 'Choose a safetensors model folder'
    $d.ShowNewFolderButton = $false
    if ($env:FW_START) { $d.SelectedPath = $env:FW_START }
    $answer = $d.ShowDialog($owner)
    if ($answer -eq 'OK') { [Console]::Out.Write($d.SelectedPath) }
  } else {
    $d = New-Object System.Windows.Forms.OpenFileDialog
    $d.Title = 'Choose a model'
    $d.Filter = 'GGUF models (*.gguf)|*.gguf|All files (*.*)|*.*'
    if ($env:FW_START) { $d.InitialDirectory = $env:FW_START }
    $answer = $d.ShowDialog($owner)
    if ($answer -eq 'OK') { [Console]::Out.Write($d.FileName) }
  }
} finally {
  $owner.Close()
}
"""


def _picker_commands(kind: str, start: str) -> list[tuple[list[str], dict[str, str]]]:
    """Dialog programs to try, best looking first."""
    import shutil

    folder = kind == "folder"
    commands: list[tuple[list[str], dict[str, str]]] = []
    if os.name == "nt":
        commands.append((["powershell", "-NoProfile", "-NonInteractive", "-STA",
                          "-Command", _WINDOWS_PICKER], {"FW_KIND": kind, "FW_START": start}))
    else:
        desktop_env = os.environ.get("XDG_CURRENT_DESKTOP", "").lower()
        zenity = shutil.which("zenity")
        kdialog = shutil.which("kdialog")
        zenity_cmd = [zenity, "--file-selection", "--title",
                      "Choose a model folder" if folder else "Choose a model"] if zenity else []
        if zenity_cmd:
            zenity_cmd += ["--directory"] if folder else \
                ["--file-filter=GGUF models | *.gguf", "--file-filter=All files | *"]
            if start:
                zenity_cmd += ["--filename", start.rstrip("/") + "/"]
        kdialog_cmd = ([kdialog, "--getexistingdirectory", start or str(Path.home())] if folder
                       else [kdialog, "--getopenfilename", start or str(Path.home()),
                             "GGUF models (*.gguf)"]) if kdialog else []
        ordered = [kdialog_cmd, zenity_cmd] if "kde" in desktop_env else [zenity_cmd, kdialog_cmd]
        commands += [(c, {}) for c in ordered if c]
    own = ([sys.executable, "--pick", kind] if getattr(sys, "frozen", False)
           else [sys.executable, "-m", "flyweight.desktop", "--pick", kind])
    commands.append((own, {"FW_START": start}))
    return commands


def _cancelled(command: list[str], result: subprocess.CompletedProcess) -> bool:
    """Did this helper run its dialog and the person close it?

    Each helper says "cancelled" its own way: PowerShell and Flyweight's own
    Tk dialog exit 0 with no answer, zenity and kdialog exit 1. Anything else,
    including those codes with an error on stderr (no display, a missing
    library, a script error), is a failure, and the next helper gets a turn.
    Reading every exit-1 as a cancel is what made "Choose file" silently do
    nothing when a helper could not run.
    """
    name = Path(command[0]).name.lower()
    errors = result.stderr.lower()
    if name.startswith(("zenity", "kdialog")):
        return result.returncode == 1 and not any(
            word in errors for word in ("cannot open display", "could not connect",
                                        "error", "failed", "not found",
                                        "symbol lookup", "cannot"))
    return result.returncode == 0 and not result.stdout.strip() and \
        "error" not in errors and "exception" not in errors


def pick_path(kind: str, start: str = "") -> str | None:
    """Show a native open dialog; the chosen path, None if cancelled.

    Raises LookupError, naming what went wrong, when no dialog program could
    run, so the page can say so instead of silently doing nothing.
    """
    failures: list[str] = []
    for command, extra in _picker_commands(kind, start):
        # Flyweight's own Tk dialog needs the bundle's libraries; the rest
        # are the computer's programs and need its own.
        base = os.environ if command[0] == sys.executable else models.system_environment()
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, stdin=subprocess.DEVNULL,
                env={**base, **extra}, timeout=3600,
                **_popen_flags(),  # type: ignore[arg-type]
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            failures.append(f"{Path(command[0]).name}: {error}")
            continue
        chosen = result.stdout.strip().splitlines()
        if result.returncode == 0 and chosen:
            return chosen[-1].strip()
        if _cancelled(command, result):
            return None
        detail = (result.stderr.strip().splitlines() or [f"exit code {result.returncode}"])[-1]
        failures.append(f"{Path(command[0]).name}: {detail}")
    raise LookupError("; ".join(failures) or "no file dialog is available")


def _tk_pick(kind: str) -> int:  # pragma: no cover - needs a display
    """`--pick file|folder`: the last-resort dialog, in its own process."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        return 2
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    start = os.environ.get("FW_START") or str(Path.home())
    if kind == "folder":
        path = filedialog.askdirectory(title="Choose a model folder", initialdir=start)
    else:
        path = filedialog.askopenfilename(
            title="Choose a model", initialdir=start,
            filetypes=[("GGUF models", "*.gguf"), ("All files", "*")])
    root.destroy()
    if path:
        print(path)
    return 0


# -- the local API --------------------------------------------------------------

UI_DIRECTORY = Path(__file__).resolve().parent / "desktop_ui"
_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml", ".png": "image/png", ".woff2": "font/woff2", ".woff": "font/woff",
    ".ttf": "font/ttf", ".json": "application/json", ".wasm": "application/wasm",
}
# The chat streams straight from the engine, which runs on its own loopback
# port, so connect-src names loopback; everything else stays same-origin.
_UI_CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
           "img-src 'self' data: blob: http://127.0.0.1:* http://localhost:*; "
           "font-src 'self' data:; worker-src 'self' blob:; "
           "connect-src 'self' http://127.0.0.1:* http://localhost:*; "
           "frame-src 'self' blob: data:; object-src 'none'; base-uri 'none'; "
           "frame-ancestors 'none'")
_PREVIEW_CSP = ("sandbox allow-scripts allow-modals; "
                "default-src 'unsafe-inline' 'unsafe-eval' data: blob: https: http:; "
                "frame-ancestors 'self'")
DESKTOP_PORT = 47821  # fixed, so the page's saved conversations survive restarts


def ui_file(path: str) -> Path | None:
    """A file of the built desktop page for a request path, or None."""
    relative = "desktop.html" if path in ("", "/", "/index.html") else path.lstrip("/")
    if not relative or "\\" in relative or any(p in ("", ".", "..") for p in relative.split("/")):
        return None
    candidate = UI_DIRECTORY / relative
    if candidate.suffix.lower() not in _CONTENT_TYPES:
        return None
    try:
        candidate.resolve().relative_to(UI_DIRECTORY.resolve())
    except (OSError, ValueError):
        return None
    return candidate if candidate.is_file() else None


def make_server(controller: Controller, token: str, picker=None, port: int = 0):
    """The page's backend, on a free loopback port.

    Every /api call carries the per-run token in a header. A custom header
    cannot be sent cross-origin without a CORS preflight this server never
    answers, so another web page open in the browser cannot drive it; the
    Host check closes DNS rebinding.
    """
    import hmac
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    picker = picker or pick_path

    class Handler(BaseHTTPRequestHandler):
        server_version = "FlyweightDesktop"

        def log_message(self, *_: object) -> None:
            pass

        def _host_ok(self) -> bool:
            host = self.headers.get("Host", "")
            port = self.server.server_address[1]  # type: ignore[index]
            return host in (f"127.0.0.1:{port}", f"localhost:{port}")

        def _send(self, status: int, body: bytes, content_type: str,
                  extra: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if "Cache-Control" not in (extra or {}):
                self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for key, value in (extra or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data: object) -> None:
            self._send(status, json.dumps(data).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_GET(self) -> None:
            if not self._host_ok():
                self._send(421, b"", "text/plain")
                return
            path, _, query = self.path.partition("?")
            asset = ui_file(path)
            if asset is not None:
                headers = {}
                if asset.suffix == ".html":
                    headers["Content-Security-Policy"] = (
                        _PREVIEW_CSP if asset.name == "preview.html" else _UI_CSP)
                if asset.parent.name == "assets":
                    headers["Cache-Control"] = "public, max-age=31536000, immutable"
                self._send(200, asset.read_bytes(), _CONTENT_TYPES[asset.suffix.lower()], headers)
                return
            if path == "/icon.svg":
                self._send(200, _icon_path().read_bytes(), "image/svg+xml")
                return
            if path == "/api/state" and self._authorized():
                since = 0
                for part in query.split("&"):
                    if part.startswith("since="):
                        try:
                            since = int(part[6:])
                        except ValueError:
                            pass
                self._json(200, controller.snapshot(since))
                return
            if path == "/api/schema" and self._authorized():
                self._json(200, {name: _schema(name) for name in engine_options.COMMANDS})
                return
            if path == "/api/jobs" and self._authorized():
                wanted = dict(p.split("=", 1) for p in query.split("&") if "=" in p).get("id")
                jobs = controller.jobs.snapshot()
                self._json(200, [j for j in jobs if not wanted or j["id"] == wanted])
                return
            if path == "/api/monitor" and self._authorized():
                after = 0.0
                for part in query.split("&"):
                    if part.startswith("since="):
                        try:
                            after = float(part[6:])
                        except ValueError:
                            pass
                self._json(200, controller.monitor(after))
                return
            if path.startswith("/api/"):
                return
            self._send(404, b"not found", "text/plain")

        def _authorized(self) -> bool:
            sent = self.headers.get("X-Flyweight-Token", "")
            if hmac.compare_digest(sent, token):
                return True
            self._json(403, {"error": "forbidden"})
            return False

        def _skip_body(self) -> None:
            """Read what a refused request still sends.

            Hanging up on it resets the connection, and Windows then drops the
            refusal before the client has read it.
            """
            with contextlib.suppress(OSError, ValueError):
                self.connection.settimeout(2)
                length = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(min(max(length, 0), 1 << 20))

        def _models(self, verb: str, body: dict) -> object:
            """The Get-a-model page's verbs."""
            if verb == "refresh":
                threading.Thread(target=controller.refresh_catalog, daemon=True).start()
                return {"ok": True}
            if verb == "download":
                return controller.download(body)
            if verb in ("pause", "resume", "cancel"):
                job = str(body.get("job", ""))
                {"pause": controller.downloads.pause, "resume": controller.downloads.resume,
                 "cancel": controller.downloads.remove}[verb](job)
                return {"ok": True}
            if verb == "search":
                query = str(body.get("query", "")).strip()
                if not query:
                    return {"ok": True, "results": []}
                try:
                    return {"ok": True, "results": models.search(query)}
                except models.HubError as error:
                    return {"ok": False, "error": str(error)}
            if verb == "repo":
                repo = str(body.get("repo", ""))
                if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
                    return {"ok": False, "error": "That is not a Hugging Face repository name."}
                machine = controller.machine or models.machine(controller.models_dir())
                try:
                    return {"ok": True, "repo": models.repo_details(repo, machine)}
                except models.HubError as error:
                    return {"ok": False, "error": f"{repo}: {error}"}
            if verb == "run":
                return controller.run_model(str(body.get("path", "")))
            if verb == "use":
                return controller.use_model(str(body.get("path", "")))
            if verb == "delete":
                return controller.delete_model(str(body.get("path", "")))
            if verb == "reveal":
                target = str(body.get("path") or "")
                if not target:  # the downloads folder itself, created on first use
                    controller.models_dir().mkdir(parents=True, exist_ok=True)
                    target = str(controller.models_dir())
                try:
                    models.reveal(target)
                except OSError as error:
                    return {"ok": False, "error": str(error)}
                return {"ok": True}
            if verb == "folder":
                try:
                    chosen = picker("folder", str(controller.models_dir()))
                except LookupError:
                    return {"ok": False, "error": "No folder dialog is available here."}
                if chosen:
                    controller.update_settings({"models_dir": chosen})
                    controller._look_again()
                return {"ok": True, "path": chosen}
            return {"ok": False, "error": "unknown"}

        def do_POST(self) -> None:
            if not self._host_ok():
                self._send(421, b"", "text/plain")
                self._skip_body()
                return
            if not self._authorized():
                self._skip_body()
                return
            length = min(int(self.headers.get("Content-Length") or 0), 1 << 20)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                body = {}
            if not isinstance(body, dict):
                body = {}
            path = self.path.partition("?")[0]
            if path == "/api/settings":
                controller.update_settings(body)
                self._json(200, controller.snapshot(controller.seq))
            elif path == "/api/forget":
                controller.forget_model(str(body.get("path", "")))
                self._json(200, {"ok": True})
            elif path == "/api/start":
                self._json(200, controller.start())
            elif path == "/api/restart":
                self._json(200, controller.restart())
            elif path == "/api/stop":
                controller.stop()
                self._json(200, {"ok": True})
            elif path == "/api/doctor":
                controller.run_doctor()
                self._json(200, {"ok": True})
            elif path == "/api/browse":
                kind = "folder" if body.get("kind") == "folder" else "file"
                current = controller.settings.model
                start = str(Path(current).parent) if current else ""
                try:
                    chosen = picker(kind, start)
                except LookupError as error:
                    controller.log(f"The file dialog could not open: {error}", "error")
                    self._json(200, {"ok": False, "error":
                                     "The file dialog could not open (details in "
                                     "the log). Put the model in the models "
                                     "folder instead and it appears by itself."})
                    return
                if chosen:
                    controller.update_settings({"model": chosen})
                self._json(200, {"ok": True, "path": chosen})
            elif path == "/api/open":
                url = str(body.get("url", ""))
                allowed = {gpu_setup.DRIVER_DOWNLOAD_URL, app_update.RELEASES_PAGE}
                if controller.updater.url:
                    allowed.add(controller.updater.url)
                if url in allowed or re.fullmatch(r"http://(127\.0\.0\.1|[0-9.]+):\d+/", url):
                    open_url(url)
                self._json(200, {"ok": True})
            elif path == "/api/update/download":
                self._json(200, controller.updater.download())
            elif path == "/api/update/install":
                self._json(200, controller.install_update())
            elif path == "/api/shortcut":
                try:
                    written = install_shortcut()
                    self._json(200, {"ok": True, "paths": [str(p) for p in written]})
                except (OSError, subprocess.CalledProcessError) as error:
                    self._json(200, {"ok": False, "error": str(error)})
            elif path == "/api/profile":
                model = str(body.get("model", controller.settings.model))
                values = body.get("values")
                if body.get("reset"):
                    controller.reset_profile(model)
                    self._json(200, {"ok": True})
                elif isinstance(values, dict):
                    self._json(200, controller.save_profile(model, values))
                else:
                    self._json(400, {"ok": False, "error": "values missing"})
            elif path == "/api/pick":
                # A path for an option (a draft model, an image model folder...),
                # with no side effect on the selected model.
                try:
                    chosen = picker("folder" if body.get("kind") == "folder" else "file",
                                    str(body.get("start") or ""))
                except LookupError as error:
                    controller.log(f"The file dialog could not open: {error}", "error")
                    self._json(200, {"ok": False, "error": "The file dialog could not open; "
                                                           "type the path instead."})
                    return
                self._json(200, {"ok": True, "path": chosen})
            elif path == "/api/import":
                self._json(200, controller.import_command(str(body.get("text", ""))))
            elif path == "/api/jobs/run":
                raw_values, raw_positional = body.get("values"), body.get("positional")
                job_values: dict = raw_values if isinstance(raw_values, dict) else {}
                job_positional: dict = raw_positional if isinstance(raw_positional, dict) else {}
                self._json(200, controller.run_job(
                    str(body.get("command", "")), job_values,
                    {str(k): str(v) for k, v in job_positional.items()}))
            elif path == "/api/tune/ready":
                self._json(200, controller.tune_ready())
            elif path == "/api/jobs/cancel":
                controller.jobs.cancel(str(body.get("id", "")))
                self._json(200, {"ok": True})
            elif path == "/api/inspect":
                self._json(200, controller.inspect(str(body.get("path") or controller.settings.model)))
            elif path.startswith("/api/models/"):
                self._json(200, self._models(path[len("/api/models/"):], body))
            elif path == "/api/gpu/setup":
                self._json(200, controller.setup_gpu())
            elif path == "/api/gpu/refresh":
                controller.refresh_gpu()
                self._json(200, {"ok": True})
            elif path == "/api/quit":
                self._json(200, {"ok": True})
                controller.quit_requested.set()
            else:
                self._json(404, {"error": "unknown"})

    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError:  # taken (a second copy of the app?): any free port still works
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    return server


# -- the window ---------------------------------------------------------------


def _app_browsers() -> list[str]:
    """Chromium-family browsers that can open a page as a bare app window."""
    import shutil

    found: list[str] = []
    if os.name == "nt":
        roots = [os.environ.get(name, "") for name in
                 ("ProgramFiles(x86)", "ProgramFiles", "LocalAppData")]
        relative = (r"Microsoft\Edge\Application\msedge.exe",
                    r"Google\Chrome\Application\chrome.exe",
                    r"BraveSoftware\Brave-Browser\Application\brave.exe")
        for rel in relative:
            for root in roots:
                candidate = Path(root) / rel if root else None
                if candidate and candidate.is_file():
                    found.append(str(candidate))
                    break
    else:
        for name in ("google-chrome", "google-chrome-stable", "chromium",
                     "chromium-browser", "microsoft-edge", "microsoft-edge-stable",
                     "brave-browser", "brave", "vivaldi"):
            path = shutil.which(name)
            if path:
                found.append(path)
    return found


def open_url(url: str) -> None:
    """Open a link in the default browser, started with the computer's own
    libraries rather than the app bundle's."""
    if getattr(sys, "frozen", False) and sys.platform.startswith("linux"):
        try:
            subprocess.Popen(["xdg-open", url], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, env=models.system_environment(),
                             start_new_session=True)
            return
        except OSError:
            pass
    webbrowser.open(url)


def _open_app_window(url: str, quit_requested: threading.Event,
                     ) -> bool:  # pragma: no cover - needs a display
    """Show the page in a browser app window and wait for it to close, or
    close it when the app is asked to quit."""
    for browser in _app_browsers():
        profile = config_dir() / "window"
        profile.mkdir(parents=True, exist_ok=True)
        command = [browser, f"--app={url}", f"--user-data-dir={profile}",
                   "--no-first-run", "--no-default-browser-check",
                   "--window-size=1200,820", "--class=Flyweight",
                   "--disable-features=Translate"]
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            command.append("--no-sandbox")  # Chromium refuses to run as root otherwise
        try:
            process = subprocess.Popen(command, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL,
                                       env=models.system_environment())
        except OSError:
            continue
        started = time.monotonic()
        while process.poll() is None:
            if quit_requested.wait(0.3):
                # The page closes its own window, which lets the browser save
                # what it holds. This is for one that did not.
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.terminate()
                return True
        code = process.returncode
        if code == 0 or time.monotonic() - started > 5:
            return True
    return False


def run_window(mode: str | None = None) -> int:  # pragma: no cover - needs a display
    """Serve the page and show it: pywebview, else a browser app window,
    else an ordinary browser tab kept alive by the page's polling."""

    mode = mode or os.environ.get("FLYWEIGHT_DESKTOP_WINDOW", "")
    controller = Controller()
    token = secrets.token_urlsafe(24)
    webview_window: list[object] = []

    def webview_picker(kind: str, start: str) -> str | None:
        import webview  # type: ignore[import-not-found]

        window = webview_window[0]
        dialog = webview.FOLDER_DIALOG if kind == "folder" else webview.OPEN_DIALOG
        kwargs = {} if kind == "folder" else {
            "file_types": ("GGUF models (*.gguf)", "All files (*.*)")}
        result = window.create_file_dialog(dialog, directory=start, **kwargs)  # type: ignore[attr-defined]
        return result[0] if result else None

    use_webview = False
    if mode in ("", "webview"):
        try:
            import webview  # type: ignore[import-not-found]  # noqa: F401
            use_webview = True
        except ImportError:
            use_webview = False

    server = make_server(controller, token, webview_picker if use_webview else None,
                         port=DESKTOP_PORT)
    port = server.server_address[1]
    controller.frame_origin = f"http://127.0.0.1:{port}"
    url = f"http://127.0.0.1:{port}/#t={token}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if refresh_appimage_entry():
        controller.log("Added Flyweight to your applications menu.", "note")
    threading.Thread(target=controller.refresh_gpu, daemon=True).start()
    threading.Thread(target=controller.refresh_catalog, daemon=True).start()
    threading.Thread(target=controller.updater.check, args=(_version(),), daemon=True).start()
    if controller.first_run:
        controller.run_doctor()

    try:
        if use_webview:
            import webview  # type: ignore[import-not-found]

            window = webview.create_window(f"{APP_NAME}", url, width=1200, height=820,
                                           min_size=(860, 600), background_color="#0f1115")
            webview_window.append(window)

            def close_on_quit() -> None:
                controller.quit_requested.wait()
                window.destroy()

            threading.Thread(target=close_on_quit, daemon=True).start()
            # Not private: the chat keeps its conversations in the page's storage.
            storage = config_dir() / "webview"
            storage.mkdir(parents=True, exist_ok=True)
            webview.start(private_mode=False, storage_path=str(storage))
        elif mode != "browser" and _open_app_window(url, controller.quit_requested):
            pass
        else:
            open_url(url)
            print(f"{APP_NAME} is open in your browser: {url}\n"
                  "Close the tab or press Ctrl-C here to quit.", file=sys.stderr)
            # The page polls every second (once a minute when hidden). No
            # poll for three minutes means the tab is gone.
            opened = time.monotonic()
            while not controller.quit_requested.wait(2):
                # Never connected (no browser came up), or stopped polling.
                since = controller.last_poll or opened
                if time.monotonic() - since > (180 if controller.last_poll else 120):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        controller.shutdown()
        server.shutdown()
        server.server_close()
        controller.updater.relaunch()
    return 0


# --------------------------------------------------------------------------
# Entry points


def _reattach_windows_streams() -> None:  # pragma: no cover - Windows, frozen
    """A windowed (no-console) build starts with sys.stdout None even when its
    parent handed it pipes. Rebuild the streams from the inherited handles so
    the engine's output reaches the window's log."""
    if os.name != "nt" or (sys.stdout is not None and sys.stderr is not None):
        return
    try:
        import ctypes
        import msvcrt
        for number, name in ((-11, "stdout"), (-12, "stderr")):
            if getattr(sys, name) is not None:
                continue
            handle = ctypes.windll.kernel32.GetStdHandle(number)  # type: ignore[attr-defined]
            if handle in (0, -1, None):
                continue
            descriptor = msvcrt.open_osfhandle(handle, os.O_WRONLY)  # type: ignore[attr-defined]
            setattr(sys, name, open(descriptor, "w", buffering=1,
                                    encoding="utf-8", errors="replace"))
    except Exception:  # noqa: BLE001 - without streams the engine still serves
        pass


def main(argv: list[str] | None = None) -> int:
    """`flyweight-desktop` and the frozen app. `--engine ARGS` runs the CLI."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--engine"]:
        _reattach_windows_streams()
        from .cli import main as cli_main
        return cli_main(argv[1:])
    if "--install-shortcut" in argv:
        for path in install_shortcut():
            print(f"added {path}")
        return 0
    if argv[:1] == ["--pick"]:
        return _tk_pick(argv[1] if len(argv) > 1 else "file")
    if "--uninstall-shortcut" in argv:
        for path in uninstall_shortcut():
            print(f"removed {path}")
        return 0
    mode = None
    for flag in ("--webview", "--app-window", "--browser"):
        if flag in argv:
            mode = {"--webview": "webview", "--app-window": "app", "--browser": "browser"}[flag]
    return run_window(mode)


if __name__ == "__main__":
    raise SystemExit(main())
