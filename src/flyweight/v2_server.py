from __future__ import annotations

import codecs
import dataclasses
import datetime
import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
import sys
import threading
import time
from collections import OrderedDict, deque
from pathlib import Path
from queue import Empty, Full, Queue
from typing import Any, Iterator, Mapping, Sequence, cast, overload

from jinja2 import Template, Undefined, nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

from .generation import GenerationResult, GenerationStep
from .sampling import (
    SERVER_SETTINGS,
    SamplingConfig,
    coerce as sampling_coerce,
    from_values as sampling_from_values,
)
from .server import (
    InferenceService,
    REASONING_EFFORTS,
    log_notice,
    MISTRAL_THINK_CLOSE,
    MISTRAL_THINK_OPEN,
    THINKING_CLOSE_TAGS,
    THINKING_OPEN_TAGS,
    _parse_tool_calls,
    _split_reasoning_content,
)
from . import mistral5_chat
from .images import ImageGenerator
from .vision import (
    IMAGE_PAD_TOKEN, IMAGE_PLACEHOLDER, IMAGE_URL_POLICIES, MISTRAL5_IMAGE_MEAN, MISTRAL5_IMAGE_STD, MISTRAL5_IMAGE_TOKENS,
    ImageError, ImageInput,
    ImagePreprocessor, Mistral5ImagePreprocessor, mistral5_image_tokens,
    PreparedImage, expand_image_pads, image_token_offsets,
)
from .v2 import (
    PromptImage,
    AUTO_PROMPT_CACHE_MIB,
    TASK_EVENT_DONE,
    TASK_EVENT_ERROR,
    TASK_EVENT_PREFILL,
    TASK_EVENT_TOKEN,
    V2Error,
    is_mistral5_folder,
    open_mistral5_vision,
    BailingRuntime,
    RaonRuntime,
    Inkling2Runtime,
    Mistral5Runtime,
    Dory2Runtime,
    mistral5_cache_types,
    raon_cache_type,
    V2Model,
    V2QwenRuntime,
)

# What a direct caller gets when it passes no sampling config: greedy decode,
# so a continuation served from a warm slot can be compared token-for-token
# with a cold run. The HTTP layer always passes an explicit config built from
# the request and the server defaults, so this never shapes a served answer.
_GREEDY = SamplingConfig(temperature=0.0, top_k=1, top_p=1.0, min_p=0.0)



class _GenerationExtension(Extension):
    """Render Hugging Face's generation block without token-span tracking."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.CallBlock(self.call_method("_render"), [], [], body).set_lineno(
            lineno
        )

    def _render(self, caller):
        return caller()


# llama.cpp's names for the sampling settings a model file may carry.
_GGUF_SAMPLING = {
    "general.sampling.temp": "temperature",
    "general.sampling.top_k": "top_k",
    "general.sampling.top_p": "top_p",
    "general.sampling.min_p": "min_p",
    "general.sampling.penalty_repeat": "repetition_penalty",
    "general.sampling.penalty_last_n": "penalty_window",
}
# GGUF's scalar value types, as struct formats.
_GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
                 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _gguf_sampling(path: Path) -> dict[str, int | float]:
    """The sampling settings the model's makers wrote into its GGUF.

    They sit in the general block, ahead of the tokenizer, so reading stops
    there. A file that cannot be read this way is the loader's to report: here
    it only means there are no settings.
    """
    found: dict[str, int | float] = {}
    try:
        with path.open("rb") as handle:
            def take(count: int) -> bytes:
                data = handle.read(count)
                if len(data) != count:
                    raise ValueError("the file ends early")
                return data

            def text() -> str:
                size = struct.unpack("<Q", take(8))[0]
                if size > 1 << 24:
                    raise ValueError("a string is too long")
                return take(size).decode("utf-8", "replace")

            if take(4) != b"GGUF":
                return {}
            entries = struct.unpack("<IQQ", take(20))[2]
            for _ in range(entries):
                key = text()
                if key.startswith("tokenizer."):
                    break
                kind = struct.unpack("<I", take(4))[0]
                if kind == 8:
                    text()
                elif kind == 9:
                    inner, count = struct.unpack("<IQ", take(12))
                    if inner == 8:
                        for _ in range(count):
                            text()
                    else:
                        handle.seek(count * struct.calcsize(_GGUF_SCALARS[inner]), 1)
                else:
                    form = _GGUF_SCALARS[kind]
                    value = struct.unpack(form, take(struct.calcsize(form)))[0]
                    if key in _GGUF_SAMPLING:
                        # The file holds 32-bit floats: 0.95 comes back as 0.9499999...
                        found[_GGUF_SAMPLING[key]] = (
                            round(value, 6) if isinstance(value, float) else value)
    except (OSError, ValueError, KeyError, struct.error):
        return {}
    # llama.cpp counts a negative window as the whole context.
    if found.get("penalty_window", 0) < 0:
        del found["penalty_window"]
    defaults: dict[str, int | float] = {}
    for setting in SERVER_SETTINGS:
        value = sampling_coerce(setting, found.get(setting.name))
        if value is None:
            continue
        try:
            sampling_from_values({setting.name: value})
        except (TypeError, ValueError):
            continue
        defaults[setting.name] = value
    return defaults


def _without_builtin_min_p(defaults: dict[str, int | float]) -> dict[str, int | float]:
    """Turn min_p off when the model brings its own cuts and names none.

    Makers list the cuts they want, and one they leave out is off: Qwen's card
    says min_p 0.0 in words, and its files only leave the setting out.
    """
    if any(name in defaults for name in ("temperature", "top_k", "top_p")):
        defaults.setdefault("min_p", 0.0)
    return defaults


def _generation_config_for_model(
    model_path: Path | str,
) -> tuple[dict[str, int | float], str]:
    """The sampling defaults the model came with, and where they were found:
    a Hugging Face generation config beside it, else the GGUF's own settings.

    The two stem-specific names avoid ambiguity in directories containing more
    than one model. The conventional directory-level name supports GGUF files
    kept inside an exported Hugging Face model directory.
    """
    path = Path(model_path)
    candidates = (() if not path.is_dir() else (path / "generation_config.json",)) + (
        path.with_name(path.name + ".generation_config.json"),
        path.with_suffix(".generation_config.json"),
        path.parent / "generation_config.json",
    )
    config_path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if config_path is None:
        own = {} if path.is_dir() else _gguf_sampling(path)
        return (_without_builtin_min_p(own), "model file") if own else ({}, "engine")
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"unable to read generation config {config_path}: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError(f"generation config {config_path} must contain a JSON object")

    # Every server-settable sampling setting, not the three this used to read:
    # a checkpoint that ships a `repetition_penalty` in its generation config --
    # which is a standard Hugging Face field -- was having it silently ignored.
    defaults: dict[str, int | float] = {}
    for setting in SERVER_SETTINGS:
        value = sampling_coerce(setting, raw.get(setting.name))
        if value is not None:
            defaults[setting.name] = value
    max_new_tokens = raw.get("max_new_tokens")
    if isinstance(max_new_tokens, int) and not isinstance(max_new_tokens, bool):
        defaults["max_new_tokens"] = max_new_tokens
    # Hugging Face spells "greedy" as do_sample=false rather than temperature 0,
    # and it wins over any temperature in the same file.
    if raw.get("do_sample") is False:
        defaults["temperature"] = 0.0
    return _without_builtin_min_p(defaults), str(config_path)


class _TokenSnapshot(Sequence[int]):
    """Constant-time, immutable-length view of an append-only token buffer."""

    __slots__ = ("_tokens", "_length")

    def __init__(self, tokens: list[int], length: int):
        self._tokens = tokens
        self._length = length

    def __len__(self) -> int:
        return self._length

    @overload
    def __getitem__(self, index: int) -> int: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[int]: ...

    def __getitem__(self, index: int | slice) -> int | Sequence[int]:
        if isinstance(index, slice):
            return self._tokens[: self._length][index]
        normalized = index + self._length if index < 0 else index
        if normalized < 0 or normalized >= self._length:
            raise IndexError(index)
        return self._tokens[normalized]


class _NativeEngine:
    """Drives the native cooperative engine from one thread and fans per-task
    events out to per-request queues, so concurrent HTTP requests interleave
    (a short request no longer waits behind a long prefill) while all CUDA work
    stays on a single thread."""

    _MAX_ACTIVE_TASKS = 64
    _MAX_BUFFERED_EVENTS = 256
    _SHUTDOWN_TIMEOUT_SECONDS = 30.0

    def __init__(self, runtime: V2QwenRuntime):
        self.runtime = runtime
        self._lock = threading.Lock()
        self._queues: dict[int, Queue[tuple[str, object]]] = {}
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._closing = False

    def submit(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        stop_tokens: tuple[int, ...],
        sampling: SamplingConfig | None = None,
        tools: list[dict[str, object]] | None = None,
        response_format: dict[str, object] | None = None,
        forbid_tool_calls: bool = False,
        images: Sequence[PromptImage] | None = None,
        anchor: int = 0,
    ) -> tuple[int, Queue[tuple[str, object]]]:
        task_queue: Queue[tuple[str, object]] = Queue(
            maxsize=self._MAX_BUFFERED_EVENTS
        )
        sampling_config = sampling or _GREEDY
        # Only a prompt with pictures, or one with a known opening, names the
        # argument, so a runtime without those entry points keeps working.
        optional: dict[str, Any] = {}
        if images:
            optional["images"] = list(images)
        if anchor:
            optional["anchor"] = anchor
        with self._lock:
            if self._closing:
                raise RuntimeError("native v2 engine is shutting down")
            if len(self._queues) >= self._MAX_ACTIVE_TASKS:
                raise RuntimeError("native v2 engine queue is full; retry later")
            task_id = self.runtime.task_submit(
                prompt_ids,
                max_new_tokens,
                stop_tokens,
                temperature=sampling_config.temperature,
                top_k=sampling_config.top_k,
                top_p=sampling_config.top_p,
                min_p=sampling_config.min_p,
                repetition_penalty=sampling_config.repetition_penalty,
                presence_penalty=sampling_config.presence_penalty,
                frequency_penalty=sampling_config.frequency_penalty,
                penalty_window=sampling_config.penalty_window,
                seed=sampling_config.seed,
                tools=tools,
                response_format=response_format,
                forbid_tool_calls=forbid_tool_calls,
                **optional,
            )
            self._queues[task_id] = task_queue
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._run, name="flyweight-engine", daemon=True
                )
                self._thread.start()
        self._wake.set()
        return task_id, task_queue

    @staticmethod
    def _replace_with_error(
        task_queue: Queue[tuple[str, object]], message: str
    ) -> None:
        """Bound memory while guaranteeing a terminal event remains readable."""
        while True:
            try:
                task_queue.get_nowait()
            except Empty:
                break
        task_queue.put_nowait(("error", message))

    def cancel(self, task_id: int) -> None:
        try:
            self.runtime.task_cancel(task_id)
        except V2Error:
            pass  # runtime may already be closed; the task queue is dropped below

    def _task_error(self, task_id: int) -> str:
        """The native reason a task failed, with the fixed sentence as fallback."""
        detail = ""
        reader = getattr(self.runtime, "task_error", None)
        if callable(reader):
            try:
                detail = str(reader(task_id))
            except Exception:  # noqa: BLE001 - the event already says it failed
                detail = ""
        return (
            f"native v2 engine task failed: {detail}"
            if detail
            else "native v2 engine task failed"
        )

    def _fail_all(self, message: str) -> None:
        """Fail every waiting request and cancel its native task.

        Dropping only the Python queues left the native tasks alive: if the
        failure was transient, the next submit woke the loop and the orphans
        resumed decoding to max_tokens with no consumer, holding their slots.
        """
        with self._lock:
            queues, self._queues = self._queues, {}
        for task_id, task_queue in queues.items():
            self.cancel(task_id)
            self._replace_with_error(task_queue, message)

    def _run(self) -> None:
        while True:
            with self._lock:
                if self._closing:
                    return
                idle = not self._queues
                if idle:
                    # Clear while holding the same lock used by submit/close:
                    # otherwise a wake arriving between the idle check and
                    # clear can be lost, leaving shutdown stuck in wait().
                    self._wake.clear()
            if idle:
                # Nothing to run: do the work admission would otherwise pay for
                # in front of the next prompt (spilling displaced slots to the
                # host prompt cache -- 77 ms of TTFT on the 27B). A request
                # arriving mid-copy waits no longer than it used to.
                try:
                    self.runtime.engine_idle_maintenance()
                except Exception:  # housekeeping must never fail a server
                    pass
                self._wake.wait()
                continue
            try:
                events = self.runtime.engine_step()
            except OSError as error:
                # Windows SEH exceptions (e.g. C++ exceptions escaping
                # ctypes) surface as OSError with a Windows error code.
                # These indicate a bug in the native code (an unhandled
                # C++ exception or memory corruption).  Surface the
                # Windows error text so it is diagnosable.
                self._fail_all(f"native engine failure: {error}")
                continue
            except Exception as error:
                # Engine-level failure: fail every waiting request, not just one.
                self._fail_all(f"native engine failure: {error}")
                continue
            if not events:
                # Tasks exist but none progressed (e.g. waiting for a busy
                # slot); avoid a hot spin.
                threading.Event().wait(0.002)
                continue
            for task_id, token, kind in events:
                with self._lock:
                    task_queue = self._queues.get(task_id)
                if task_queue is None:
                    continue
                try:
                    if kind == TASK_EVENT_TOKEN:
                        task_queue.put_nowait(("token", token))
                    elif kind == TASK_EVENT_PREFILL:
                        task_queue.put_nowait(("prefill", token))
                    elif kind == TASK_EVENT_DONE:
                        task_queue.put_nowait(("done", None))
                        with self._lock:
                            self._queues.pop(task_id, None)
                    elif kind == TASK_EVENT_ERROR:
                        task_queue.put_nowait(("error", self._task_error(task_id)))
                        with self._lock:
                            self._queues.pop(task_id, None)
                except Full:
                    self.cancel(task_id)
                    with self._lock:
                        self._queues.pop(task_id, None)
                    self._replace_with_error(
                        task_queue,
                        "native v2 client output queue overflow; request cancelled",
                    )

    def forget(self, task_id: int) -> None:
        with self._lock:
            self._queues.pop(task_id, None)

    def task_is_live(self, task_id: int) -> bool:
        """Whether `task_id` can still produce events.

        A request waiting for a free KV slot is live and merely silent, which
        looking at its queue cannot distinguish from a terminal event that was
        never delivered -- both are "nothing arrived". The difference is here: a
        task the engine still holds, on a thread still running, gets scheduled
        eventually. Anything else never will, and a consumer blocked on it would
        wait forever.
        """
        with self._lock:
            if task_id not in self._queues:
                return False
            thread = self._thread
        return thread is not None and thread.is_alive()

    def active_task_count(self) -> int:
        with self._lock:
            return len(self._queues)

    def close(self) -> None:
        """Cancel active requests and stop touching the runtime before teardown."""
        with self._lock:
            if self._closing:
                queues = {}
            else:
                self._closing = True
                queues, self._queues = self._queues, {}
            thread = self._thread
        for task_id, task_queue in queues.items():
            try:
                self.runtime.task_cancel(task_id)
            except V2Error:
                pass
            self._replace_with_error(
                task_queue, "native v2 engine is shutting down"
            )
        self._wake.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=self._SHUTDOWN_TIMEOUT_SECONDS)
            if thread.is_alive():
                raise RuntimeError(
                    "native v2 engine did not stop within 30 seconds; "
                    "runtime teardown was aborted to avoid a use-after-free"
                )


def _check_content(role: str, content: str, index: int) -> None:
    """The empty-turn rule every renderer below shares.

    An assistant turn may carry no text, and so may a tool result: a
    generation the user cancelled, one the token ceiling cut mid-tool-call,
    a turn of pure reasoning the client stripped before replaying it, a tool
    that printed nothing. The protocol layer preserves all of those on
    purpose (`server._chat_messages`) precisely so a conversation can be
    replayed -- and then this renderer refused them, so the 400 landed one
    layer further down as "unable to tokenize the formatted prompt". Every
    later request in that conversation failed the same way, because the
    offending turn is history: the client re-sends it forever and cannot
    edit it. Rendering an empty turn is harmless -- a role header with no
    body, which is what the turn was.

    An empty user, system or developer turn stays refused: nothing
    legitimately produces one, so it is a client bug worth reporting rather
    than absorbing. The index and role travel with the message because the
    caller sees this through a wrapper that says only that tokenization
    failed, and "some message was empty" is not a diagnosis.
    """
    if content.strip() or role in ("assistant", "tool"):
        return
    raise ValueError(
        f"chat message content must not be empty: messages[{index}] "
        f"has role {role!r}"
    )


class NativeV2Tokenizer:
    """Chat formatting and tokenizer facade backed directly by GGUF metadata."""

    def __init__(self, model: V2Model, *, image_max_tokens: int = 1024):
        self.model = model
        self.architecture = str(model.info["architecture"])
        # The vision tower, when the model has one attached: images in a
        # request are decoded to its geometry and take the placeholder's
        # place in the prompt as a run of pad tokens.
        try:
            self.vision = model.vision
        except (AttributeError, V2Error):
            self.vision = None
        self.image_max_tokens = int(image_max_tokens)
        self.images: ImagePreprocessor | None = (
            ImagePreprocessor(model, max_tokens=self.image_max_tokens)
            if self.vision else None
        )
        self.image_pad_id: int | None = None
        if self.vision:
            try:
                self.image_pad_id = model.token_id(IMAGE_PAD_TOKEN)
            except (V2Error, KeyError):
                self.vision = None
                self.images = None
        if self.vision and importlib.util.find_spec("PIL") is None:
            # Without Pillow every picture degrades to a note in the prompt,
            # and the model answers as if it had looked anyway. Say so at
            # startup, not only per request where nobody reads it.
            _warn_once("a vision tower is attached but Pillow is not installed, so "
                       "images cannot be decoded and will be omitted; "
                       "pip install 'flyweight-llm[vision]'")
        self.chat_template = getattr(model, "chat_template", None)
        self.chat_template_source = "gguf" if self.chat_template else "fallback"
        self._compiled_chat_template: Template | None = None
        # What this checkpoint's template does with the thinking variables,
        # discovered on first use. See _accepted_reasoning_efforts and
        # _template_honors_preserve_thinking.
        self._accepted_efforts: tuple[str, ...] | None = None
        self._efforts_probed = False
        self._template_preserves = False
        self._preserve_probed = False
        # Mistral 5's pictures: the tower lives in its runtime, which says
        # whether it has one (attach_mistral5_vision).
        self._mistral5_image_ids: tuple[int, int, int] | None = None
        if self.architecture == "mistral5":
            # Formatted here rather than by a template, so there is none to ask.
            self._accepted_efforts = ("low", "high", "xhigh")
            self._efforts_probed = True
        eos: list[int] = []
        # The GGUF's own terminator ids first. eot ends a chat turn where eos
        # ends generation, and a model that closes its turn with a dedicated
        # end-of-turn token (Laguna's </assistant>) never emits eos mid-chat,
        # so leaving eot out lets generation run straight into the next turn.
        try:
            config = dict(getattr(model, "config", None) or {})
        except (V2Error, KeyError, TypeError):
            config = {}
        for field in ("eos_token_id", "eot_token_id"):
            value = config.get(field)
            if value is not None and value != 0xFFFFFFFF:
                eos.append(int(value))
        # Names still cover checkpoints whose metadata omits the ids. `</s>`
        # ends generation in llama.cpp whatever the metadata says (Nemotron H's
        # vocabulary keeps it at 2 beside its <|im_end|> eos).
        for text in (
            "<|im_end|>",
            "<|ifm|im_end|>",
            "<|endoftext|>",
            "<turn|>",
            "<eos>",
            "</s>",
        ):
            try:
                eos.append(model.token_id(text))
            except (V2Error, KeyError):
                pass
        self.eos_token_ids = tuple(dict.fromkeys(eos))
        self._token_byte_cache: dict[int, bytes] = {}
        bos = config.get("bos_token_id")
        self._bos_token_id = (
            int(bos) if bos is not None and bos != 0xFFFFFFFF else None
        )
        self._template_tokens = {
            "bos_token": self._configured_token(config, "bos_token_id"),
            "eos_token": self._configured_token(config, "eos_token_id"),
        }
        if self.chat_template:
            # Plain Undefined, as transformers' apply_chat_template renders:
            # templates are written and tested against that, and read
            # optional keys with a bare `spec.properties` that a strict
            # undefined turns into an error. K2-Horizon's schema walker does
            # exactly that on every leaf property and could not render a tool
            # section at all under StrictUndefined.
            environment = ImmutableSandboxedEnvironment(
                trim_blocks=True,
                lstrip_blocks=True,
                undefined=Undefined,
                extensions=[_GenerationExtension],
            )
            environment.globals["raise_exception"] = self._raise_template_exception
            environment.globals["strftime_now"] = (
                lambda pattern: datetime.datetime.now().strftime(pattern)
            )
            environment.filters["tojson"] = self._to_json
            # DeepSeek-V4's template re-renders a tool call the API handed back
            # as a JSON string, so it needs the inverse of ``tojson``. Without
            # it the filter is undefined and a second tool-using turn fails to
            # render at all.
            environment.filters["from_json"] = json.loads
            self._compiled_chat_template = environment.from_string(self.chat_template)

    def _configured_token(self, config: Mapping[str, object], field: str) -> str:
        token_id = config.get(field)
        if token_id is None or token_id == 0xFFFFFFFF:
            return ""
        try:
            return self.model.token_text(int(token_id))
        except (V2Error, KeyError, ValueError):
            return ""

    @staticmethod
    def _raise_template_exception(message: object) -> None:
        raise ValueError(str(message))

    def _accepted_reasoning_efforts(self) -> tuple[str, ...] | None:
        """The effort levels this checkpoint's template renders, or None.

        Templates disagree about the vocabulary. Qwen3.5 reads low / medium /
        xhigh and folds high into xhigh itself, so passing the whole ladder
        through was harmless; Qwen3.8-Flash-Next reads the same three and calls
        raise_exception on anything else. Forwarding the "high" that every
        OpenAI-shaped client sends therefore failed the render -- and the
        render happens during generation, below the handlers that turn a bad
        parameter into a 400, so the request died instead of being answered at
        the nearest level the checkpoint knows.

        Rather than carry a table of checkpoint vocabularies that the next one
        invalidates, ask the template: render a one-turn conversation at each
        level once, and keep the levels that survive. Four renders of two
        messages, on the first request that names an effort.

        None means "no opinion": no jinja template, a template that took every
        level, or one that rendered at none of them -- which says nothing about
        the effort variable and everything about the probe conversation. All
        three leave the requested level exactly as it arrived.
        """
        # Read through getattr for the same reason the template itself is: a
        # tokenizer built by __new__ (the formatter tests) has no __init__ state.
        if getattr(self, "_efforts_probed", False):
            return self._accepted_efforts
        template = getattr(self, "_compiled_chat_template", None)
        accepted: list[str] = []
        if template is not None:
            probe = [{"role": "user", "content": "hi", "tool_calls": [],
                      "reasoning_content": "", "tools": []}]
            for effort in REASONING_EFFORTS:
                try:
                    template.render(
                        messages=probe,
                        add_generation_prompt=True,
                        reasoning_effort=effort,
                        reasoning_strength="high",
                        tools=None,
                        documents=None,
                        **getattr(self, "_template_tokens", {}),
                    )
                except Exception:  # noqa: BLE001 - any failure means "not this one"
                    continue
                accepted.append(effort)
        decided = (
            None if not accepted or len(accepted) == len(REASONING_EFFORTS)
            else tuple(accepted)
        )
        # The result lands before the flag that publishes it. Requests arrive on
        # a thread each, and the reverse order lets a second thread read "already
        # probed, no opinion" while the first is still rendering -- which costs
        # that request its clamp. The probe is pure, so the worst a racing
        # thread can do now is repeat it.
        self._accepted_efforts = decided
        self._efforts_probed = True
        return decided

    @property
    def reasoning_efforts(self) -> tuple[str, ...] | None:
        """The levels a client should offer, or None when nothing narrows them.

        The clamp below keeps a request working whatever it asks for, but a UI
        that offers both "high" and "xhigh" against a checkpoint that reads
        only one of them is presenting two controls for one behaviour. This is
        how /props tells it which ones are real.
        """
        return self._accepted_reasoning_efforts()

    def _template_honors_preserve_thinking(self) -> bool:
        """Whether the template drops replayed reasoning on its own when asked.

        Asked the same way as the effort vocabulary, and for the same reason:
        the answer is a property of the checkpoint's template, and guessing it
        was wrong. Render a two-round conversation whose assistant turns carry
        reasoning, once with the flag true and once false, and see whether the
        second keeps fewer of the blocks than the first.

        Counting the marker rather than comparing the two renders keeps a
        template that stamps a clock (`strftime_now`) from reading as a
        difference. False -- the template ignores the flag, or could not render
        the probe -- means a `false` still has to be enforced by withholding the
        text, which is where this started.
        """
        if getattr(self, "_preserve_probed", False):
            return self._template_preserves
        template = getattr(self, "_compiled_chat_template", None)
        honors = False
        if template is not None:
            marker = "ZZPROBEREASONINGZZ"
            probe = [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "b", "reasoning_content": marker},
                {"role": "user", "content": "c"},
                {"role": "assistant", "content": "d", "reasoning_content": marker},
            ]
            rendered = []
            for preserve in (True, False):
                try:
                    rendered.append(template.render(
                        messages=[
                            {**message, "tool_calls": [], "tools": [],
                             "reasoning_content": message.get("reasoning_content", "")}
                            for message in probe
                        ],
                        add_generation_prompt=True,
                        preserve_thinking=preserve,
                        reasoning_strength="high",
                        tools=None,
                        documents=None,
                        **getattr(self, "_template_tokens", {}),
                    ))
                except Exception:  # noqa: BLE001 - unrenderable means "cannot tell"
                    rendered = []
                    break
            if rendered:
                kept, dropped = (text.count(marker) for text in rendered)
                honors = kept > 0 and dropped < kept
        self._template_preserves = honors
        self._preserve_probed = True
        return honors

    def _supported_reasoning_effort(self, effort: str) -> str:
        """`effort` itself, or the nearest level this checkpoint accepts."""
        accepted = self._accepted_reasoning_efforts()
        if accepted is None or effort in accepted:
            return effort
        if effort not in REASONING_EFFORTS:
            return effort
        wanted = REASONING_EFFORTS.index(effort)
        # Nearest on the ladder, the stronger level winning a tie: a level the
        # template does not name is one the checkpoint does not distinguish, and
        # answering "high" with "medium" is a quieter wrong answer than
        # answering it with "xhigh".
        nearest = min(
            accepted,
            key=lambda level: (
                abs(REASONING_EFFORTS.index(level) - wanted),
                -REASONING_EFFORTS.index(level),
            ),
        )
        _warn_once(
            f"this checkpoint's chat template does not accept reasoning effort "
            f"'{effort}' (it reads {', '.join(accepted)}); rendering at "
            f"'{nearest}'"
        )
        return nearest

    @staticmethod
    def _to_json(
        value: object, indent: int | None = None, ensure_ascii: bool = False,
        separators: tuple[str, str] | None = None, sort_keys: bool = False,
        **_ignored: object,
    ) -> str:
        """``tojson`` with the signature and defaults template authors target.

        This mirrors the filter transformers installs for
        `apply_chat_template`, which is what a checkpoint's template is written
        and tested against -- keywords included, since BailingMoE3 renders a
        non-string tool argument with ``tojson(ensure_ascii=False)`` and a
        filter that refused the keyword failed the whole render.

        The separators matter as much as the keywords: this used to force the
        compact form, so a tool schema reached the model as
        `{"name":"write_file"}` where every other runtime -- and the training
        data -- has `{"name": "write_file"}`. Unknown keywords are swallowed;
        a rendered prompt is worth more than a formatting argument.
        """
        return json.dumps(
            value, ensure_ascii=ensure_ascii, indent=indent,
            separators=separators, sort_keys=sort_keys,
        )

    @property
    def turn_separator(self) -> str:
        """Markup that closes an unterminated assistant turn before the next one.

        Used when resuming a cached conversation whose last generation stopped
        short of an EOS token, so the reused prefix stays well formed.
        """
        if self.architecture == "inkling2":
            # The embedded template closes each message (including an assistant
            # one) with <|end_message|> and runs the next role token straight on.
            return "<|end_message|>"
        if self.architecture == "mistral5":
            return "</s>"
        if self.architecture == "laguna":
            return "</assistant>\n"
        if self.architecture == "deepseek4":
            # The template closes every turn -- assistant included -- with the
            # end-of-sentence token; there is no separate end-of-turn markup.
            return "<｜end▁of▁sentence｜>"
        if self.architecture == "muse-glimmer":
            # An assistant turn is one or more messages; <|eom|> only ends a
            # message and generation runs on past it, so the token that closes
            # the turn is <|eot|>.
            return "<|eot|>"
        if self.architecture == "bailingmoe3":
            # Every turn ends with <|role_end|>, which is one special token and
            # also this checkpoint's EOS. The ChatML default below is not merely
            # the wrong markup here -- it is not markup at all: <|im_end|>
            # tokenizes as five ORDINARY text tokens, so a resumed conversation
            # carried that literal string in its middle. Which is every turn of
            # an agentic loop, because a turn that ends in a tool call is
            # cancelled rather than finished on EOS, and the model answered the
            # nonsense by repeating itself.
            return "<|role_end|>"
        return "<|im_end|>\n"

    @property
    def finished_turn_separator(self) -> str:
        """What follows a turn the model closed with a terminator of its own.

        Qwen-style templates put the next turn on its own line; DeepSeek-V4
        runs the next role token straight on from end-of-sentence, and a
        newline there is markup no training example contains.
        """
        # Muse Glimmer runs <|start|> straight on from <|eot|> the same way
        # DeepSeek-V4 does; a newline there is markup the template never emits.
        # BailingMoE3 is the same: its template emits <role>HUMAN</role>
        # immediately after <|role_end|>, with nothing between them.
        return "" if self.architecture in (
            "deepseek4", "muse-glimmer", "bailingmoe3", "inkling2", "mistral5"
        ) else "\n"

    @property
    def bos_token_id(self) -> int | None:
        """The id the template emits at the very start of a conversation.

        Needed when a cached prefix is extended: the suffix is rendered as a
        fresh conversation, so its leading BOS has to be dropped rather than
        planted in the middle of the sequence.
        """
        return self._bos_token_id

    def encode(self, text: str) -> list[int]:
        return self.model.tokenize(text)

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        values = (
            [token for token in token_ids if token not in self.eos_token_ids]
            if skip_special_tokens
            else token_ids
        )
        return self.model.decode_tokens(values)

    def token_bytes(self, token_id: int) -> bytes:
        """Raw bytes of one token, for incremental (streaming) UTF-8 decoding."""
        cached = self._token_byte_cache.get(token_id)
        if cached is None:
            cached = self.model.decode_token_bytes([token_id])
            self._token_byte_cache[token_id] = cached
        return cached

    def format_messages(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        preserve_thinking: bool | None = None,
    ) -> str:
        """Render the prompt. None leaves the checkpoint's own thinking default.

        `preserve_thinking` decides whether an assistant turn's replayed
        chain-of-thought reaches the prompt; None leaves that to the
        architecture's own convention (see keeps_replayed_reasoning). It is
        only a full override for the formatters written here. On the jinja path
        a false is handed to a template that acts on it, and enforced by
        withholding the text only from one that does not -- the checkpoint's own
        rule is finer than "drop all of it" (Flash-Next keeps the current tool
        loop's reasoning and drops what the conversation has moved past), and
        overriding it cost the model the thinking behind the call it was about
        to read a result for. A true remains advisory in the other direction: it
        cannot make a template that strips history reasoning keep it.

        `reasoning_effort` is the same idea one level down, for a checkpoint
        that grades its reasoning rather than switching it. Qwen3.5 reads
        low / medium / xhigh and *defaults to xhigh*, which is its maximum:
        leaving the variable unset asks a 27B to "think carefully through the
        task, validate key assumptions, consider plausible alternatives" before
        answering anything at all. Measured on Qwen3.8-27B at Q2_K, that is 500
        tokens and a hit output cap for "explain in a short paragraph", against
        291 at medium. None still means the checkpoint's own default, because
        quietly asking a model for less reasoning than it was tuned for is the
        mirror of the enable_thinking mistake described above.

        A template that reasons by default -- BailingMoE3 is one -- turns it off
        only when `enable_thinking` is defined and false. Passing false on every
        request that simply never mentioned thinking therefore overrode the
        checkpoint's choice: it rendered `<think></think>` where llama.cpp
        renders `<think>`, telling a model trained to reason first not to.
        """
        if not messages:
            raise ValueError("messages must not be empty")
        if self.architecture == "mistral5":
            return "".join(text for text, _ in self._mistral5_spans(
                messages, enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                preserve_thinking=preserve_thinking))
        compiled_template = getattr(self, "_compiled_chat_template", None)
        if compiled_template is not None:
            # Withholding the text is the only way to enforce a `false` on a
            # template that always replays reasoning -- but on one that reads
            # the flag itself it destroys what that flag was asking for.
            # Flash-Next keeps the reasoning of the tool loop the model is still
            # inside and drops only what the conversation has moved past;
            # blanking every message left the turn whose reasoning the model is
            # about to act on carrying `<think>\n\n</think>` instead, which is
            # the marker for "this turn did not think".
            withhold_reasoning = (
                preserve_thinking is False
                and not self._template_honors_preserve_thinking()
            )
            normalized: list[dict[str, object]] = []
            for index, message in enumerate(messages):
                role = message["role"]
                content = message["content"] or ""
                if role not in ("system", "developer", "user", "assistant", "tool"):
                    raise ValueError(f"unsupported chat role: {role}")
                _check_content(role, content, index)
                # Some tokenizer.chat_template variants access tool_calls
                # unconditionally instead of guarding it with ``is defined``,
                # so the key is always present. It carries real calls only for
                # the architectures whose template renders them itself; for the
                # rest the compatibility layer has already put that history in
                # content, and an empty collection preserves it.
                # An explicit false is enforced here only for a template that
                # ignores it (see withhold_reasoning above). The reverse never
                # works -- passing the flag cannot make a template that strips
                # reasoning keep it -- so `preserve_thinking` stays advisory in
                # that direction, and is passed as a template variable either
                # way for a template that reads one.
                reasoning = message.get("reasoning_content", "")
                normalized.append(
                    {
                        "role": role,
                        "content": content,
                        "tool_calls": message.get("tool_calls", []),
                        "reasoning_content": "" if withhold_reasoning else reasoning,
                        "tools": message.get("tools", []),
                    }
                )
            thinking_variables: dict[str, object] = (
                {} if enable_thinking is None
                else {"enable_thinking": enable_thinking}
            )
            if reasoning_effort:
                thinking_variables["reasoning_effort"] = (
                    self._supported_reasoning_effort(reasoning_effort)
                )
            if preserve_thinking is not None:
                thinking_variables["preserve_thinking"] = preserve_thinking
            variables: dict[str, object] = dict(
                messages=normalized,
                add_generation_prompt=True,
                **thinking_variables,
                # Muse Glimmer's template ignores enable_thinking and reads a
                # `reasoning_strength` of its own (low / medium / high / xhigh),
                # defaulting to 'high'. The model has no setting that stops it
                # reasoning, so the flag cannot mean off; it means "think
                # harder". Leaving it unset therefore has to keep the model's
                # own default rather than quietly asking for less, because
                # enable_thinking is false on every request that never mentions
                # it. Templates that do not use the variable ignore it.
                reasoning_strength="xhigh" if enable_thinking else "high",
                # The schemas the caller declared, for a template that renders
                # its own tool section. The compatibility layer attaches them to
                # the first message for exactly this hand-off; a template that
                # does not use the variable ignores it, and one that does now
                # instructs the model in the format it was trained on rather
                # than the generic prompt this server would otherwise inject.
                tools=next(
                    (message["tools"] for message in normalized
                     if message.get("tools")),
                    None,
                ),
                documents=None,
                **self._template_tokens,
            )
            try:
                return compiled_template.render(**variables)
            except Exception:  # noqa: BLE001 - retried once, then re-raised
                if "reasoning_effort" not in variables:
                    raise
                # The probe cleared this level on a bare conversation, so the
                # template is refusing it for something else this request
                # carries. An answer at the checkpoint's own default beats a
                # failed generation: this runs below the handlers that turn a
                # bad parameter into a 400, so the alternative is a 500 on a
                # request whose only fault is an effort the client had no way
                # to know was unavailable.
                _warn_once(
                    "this checkpoint's chat template refused reasoning effort "
                    f"'{variables['reasoning_effort']}' on this conversation; "
                    "rendering at its default"
                )
                del variables["reasoning_effort"]
                return compiled_template.render(**variables)
        if self.architecture == "gemma4":
            return self._format_gemma4(messages, enable_thinking=bool(enable_thinking))
        if self.architecture == "laguna":
            return self._format_laguna(messages, enable_thinking=bool(enable_thinking))
        if self.architecture == "deepseek4":
            return self._format_deepseek4(
                messages, enable_thinking=bool(enable_thinking),
                preserve_thinking=preserve_thinking)
        sections: list[str] = []
        last_user = max(
            (index for index, message in enumerate(messages)
             if message["role"] == "user"),
            default=-1,
        )
        for index, message in enumerate(messages):
            role = message["role"]
            content = (message["content"] or "").strip()
            if role not in ("system", "developer", "user", "assistant", "tool"):
                raise ValueError(f"unsupported chat role: {role}")
            _check_content(role, content, index)
            if role == "assistant" and not content.startswith("<think>"):
                reasoning = str(message.get("reasoning_content", "") or "").strip()
                if reasoning and keeps_replayed_reasoning(
                    preserve_thinking, enable_thinking, index, last_user
                ):
                    content = f"<think>\n{reasoning}\n</think>\n\n{content}"
                else:
                    # A history turn's block is CLOSED whatever this request
                    # asked for: enable_thinking governs the turn about to be
                    # generated, and opening one here left an unterminated
                    # <think> in the middle of the conversation, which no
                    # training example contains.
                    content = f"<think>\n\n</think>\n\n{content}"
            sections.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        sections.append("<|im_start|>assistant\n")
        sections.append("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n")
        return "".join(sections)

    @staticmethod
    def _format_gemma4(
        messages: Sequence[Mapping[str, str]], *, enable_thinking: bool
    ) -> str:
        """Render the text-only subset of Gemma 4's GGUF chat template."""
        sections = ["<bos>"]
        start = 0
        if enable_thinking or messages[0]["role"] in ("system", "developer"):
            sections.append("<|turn>system\n")
            if enable_thinking:
                sections.append("<|think|>\n")
            if messages[0]["role"] in ("system", "developer"):
                content = (messages[0]["content"] or "").strip()
                _check_content(messages[0]["role"], content, 0)
                sections.append(content)
                start = 1
            sections.append("<turn|>\n")
        for index, message in enumerate(messages[start:], start):
            role = message["role"]
            if role not in ("user", "assistant"):
                raise ValueError(
                    "Gemma 4 text chat currently supports system, developer, user, and assistant messages"
                )
            content = (message["content"] or "").strip()
            _check_content(role, content, index)
            rendered_role = "model" if role == "assistant" else role
            sections.append(f"<|turn>{rendered_role}\n{content}<turn|>\n")
        sections.append("<|turn>model\n")
        if not enable_thinking:
            sections.append("<|channel>thought\n<channel|>")
        return "".join(sections)

    @staticmethod
    def _format_deepseek4(
        messages: Sequence[Mapping[str, Any]], *, enable_thinking: bool,
        preserve_thinking: bool | None = None,
    ) -> str:
        """Render the text-only core of DeepSeek-V4's GGUF chat template.

        System messages are concatenated at the head with no markup of their
        own; user, developer and tool turns all render into a user block; and
        the assistant role token is emitted as a *transition* on the preceding
        user-side turn rather than by the assistant turn itself, so an assistant
        message that follows anything else carries no role token at all.

        Checked against the checkpoint's own template over every role sequence
        up to length four, with and without thinking.
        """
        sections = ["<｜begin▁of▁sentence｜>"]
        sections.append("\n\n".join(
            message["content"].strip() for message in messages
            if message["role"] == "system"
        ))
        opening = "<think>" if enable_thinking else "</think>"
        user_side = ("user", "developer", "tool")
        last_user = max(
            (
                index for index, message in enumerate(messages)
                if message["role"] in user_side
            ),
            default=-1,
        )
        # Thinking mode drops the developer turns the conversation has moved
        # past -- there is no tool schema in this fallback, which is the other
        # thing that would keep them.
        dropped = {
            index for index, message in enumerate(messages)
            if message["role"] == "developer" and enable_thinking and index < last_user
        }
        # A tool result belongs to the user turn it answers, and consecutive
        # user turns join rather than repeating the role token.
        in_user = False
        for index, message in enumerate(messages):
            role = message["role"]
            if role == "system" or index in dropped:
                continue
            content = (message["content"] or "").strip()
            tool_calls = message.get("tool_calls", [])
            _check_content(role, content, index)
            if role in ("user", "tool"):
                sections.append("\n\n" if in_user else "<｜User｜>")
                in_user = True
                sections.append(
                    f"<tool_result>{content}</tool_result>" if role == "tool"
                    else content
                )
            elif role == "developer":
                in_user = False
                sections.append(f"<｜User｜>{content}")
            elif role == "assistant":
                in_user = False
                predecessor = index - 1
                while predecessor in dropped:
                    predecessor -= 1
                follows_user = (
                    predecessor >= 0 and messages[predecessor]["role"] in user_side
                )
                # Reasoning survives only on a turn the conversation has not
                # moved past, unless the caller overrode it. A turn of ours
                # carries reasoning only when a client replayed it, so a kept
                # empty one is an empty block and a dropped one leaves just the
                # closing tag.
                keeps_reasoning = keeps_replayed_reasoning(
                    preserve_thinking, enable_thinking, index, last_user)
                reasoning = str(message.get("reasoning_content", "") or "")
                if follows_user:
                    sections.append("<｜Assistant｜>")
                    sections.append(
                        f"<think>{reasoning}</think>" if keeps_reasoning else "</think>"
                    )
                elif keeps_reasoning:
                    sections.append(f"{reasoning}</think>")
                sections.append(content)
                if tool_calls:
                    sections.append("\n\n<｜DSML｜tool_calls>\n")
                    for call in tool_calls:
                        function = call["function"]
                        arguments = function.get("arguments", {})
                        if isinstance(arguments, str):
                            arguments = json.loads(arguments)
                        sections.append(f'<｜DSML｜invoke name="{function["name"]}">\n')
                        for key, value in arguments.items():
                            string = isinstance(value, str)
                            rendered = value if string else json.dumps(
                                value, ensure_ascii=False, separators=(",", ":")
                            )
                            sections.append(
                                f'<｜DSML｜parameter name="{key}" '
                                f'string="{str(string).lower()}">{rendered}'
                                f'</｜DSML｜parameter>\n'
                            )
                        sections.append("</｜DSML｜invoke>\n")
                    sections.append("</｜DSML｜tool_calls>")
                sections.append("<｜end▁of▁sentence｜>")
            else:
                raise ValueError(f"unsupported chat role: {role}")
        sections.append(f"<｜Assistant｜>{opening}")
        return "".join(sections)

    _LAGUNA_SYSTEM = (
        "You are a helpful, conversationally-fluent assistant made by Poolside. "
        "You are here to be helpful to users through natural language conversations."
    )

    @classmethod
    def _format_laguna(
        cls, messages: Sequence[Mapping[str, str]], *, enable_thinking: bool
    ) -> str:
        """Render the text-only subset of Laguna's GGUF chat template.

        The template opens with the EOS token, emits a ``<system>`` block when
        there is a system message or thinking is on, and wraps each turn in role
        tags. An assistant turn always carries a ``<think>`` block, empty when
        thinking is off, because the model is trained to expect it.
        """
        sections = ["〈|EOS|〉"]
        system = cls._LAGUNA_SYSTEM
        start = 0
        if messages[0]["role"] in ("system", "developer"):
            system = (messages[0]["content"] or "").strip()
            start = 1
        if system or enable_thinking:
            sections.append(f"<system>{system}</system>\n")
        for index, message in enumerate(messages[start:], start):
            role = message["role"]
            if role not in ("user", "assistant"):
                raise ValueError(
                    "Laguna text chat currently supports system, developer, "
                    "user, and assistant messages"
                )
            content = (message["content"] or "").strip()
            _check_content(role, content, index)
            if role == "user":
                sections.append(f"<user>{content}</user>\n")
            else:
                sections.append(f"<assistant><think></think>{content}</assistant>\n")
        sections.append("<assistant>")
        sections.append("<think>" if enable_thinking else "<think></think>")
        return "".join(sections)

    def _mistral5_spans(
        self, messages: Sequence[Mapping[str, Any]], *,
        reasoning_effort: str | None, **options: Any,
    ) -> list[mistral5_chat.Span]:
        for index, message in enumerate(messages):
            _check_content(message["role"], message["content"] or "", index)
        return mistral5_chat.spans(
            messages,
            reasoning_effort=(
                self._supported_reasoning_effort(reasoning_effort)
                if reasoning_effort else None),
            **options)

    def encode_continuation(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        preserve_thinking: bool | None = None,
    ) -> list[int]:
        """Tokens of messages that follow a conversation already encoded.

        Most formats render a turn the same wherever it stands. Mistral's puts
        the settings and the tools in the first user turn only.
        """
        return self.encode_messages(
            messages, enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking, continuation=True)

    def encode_messages(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        preserve_thinking: bool | None = None,
        continuation: bool = False,
    ) -> list[int]:
        prepared = self.prepare_images(messages)
        if prepared:
            messages = _messages_with_failed_images_noted(messages, prepared)
        if self.architecture == "mistral5":
            # Each picture's tokens stand where its placeholder sat in the text.
            usable = [image for image in prepared if isinstance(image, PreparedImage)]
            pictures = iter(usable)
            tokens = []
            for text, markup in self._mistral5_spans(
                messages, enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                preserve_thinking=preserve_thinking, continuation=continuation,
            ):
                if markup:
                    tokens.append(self.model.token_id(text))
                    continue
                # Without pictures the placeholder is someone's text.
                pieces = text.split(IMAGE_PLACEHOLDER) if usable else [text]
                for index, piece in enumerate(pieces):
                    if index:
                        picture = next(pictures, None)
                        if picture is None or self._mistral5_image_ids is None:
                            raise ImageError("prompt has more image placeholders than images")
                        tokens += mistral5_image_tokens(
                            picture.grid_w, picture.grid_h, self._mistral5_image_ids)
                    if piece:
                        tokens += self.model.tokenize_data(piece)
            if next(pictures, None) is not None:
                raise ImageError("prompt has fewer image placeholders than images")
            return tokens
        tokens = self.encode(
            self.format_messages(
                cast(Sequence[Mapping[str, str]], messages),
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                preserve_thinking=preserve_thinking)
        )
        usable = [image for image in prepared if isinstance(image, PreparedImage)]
        if usable:
            assert self.image_pad_id is not None
            tokens = expand_image_pads(
                tokens, self.image_pad_id, [image.tokens for image in usable])
        return tokens

    def prepare_images(
        self, messages: Sequence[Mapping[str, object]]
    ) -> list[PreparedImage | str]:
        """Every image the conversation carries, in prompt order: resized to
        the tower's geometry, or the reason it could not be (no tower
        attached, undecodable bytes). A failed picture degrades to a visible
        note in the prompt rather than failing the request: it sits in the
        client's history and would come back with every retry."""
        inputs = _message_images(messages)
        if not inputs:
            return []
        if self.images is None:
            _warn_once("images were sent but no vision tower is attached; "
                       "start the server with --mmproj to use them")
            return ["no vision tower attached (--mmproj)"] * len(inputs)
        out: list[PreparedImage | str] = []
        for image in inputs:
            try:
                out.append(self.images.prepare(image))
            except ImageError as error:
                out.append(str(error))
        return out

    def prompt_images(
        self, messages: Sequence[Mapping[str, object]], prompt_ids: Sequence[int]
    ) -> list[PromptImage]:
        """The runtime's view of the conversation's images: pixels plus where
        each one's pad run starts in the expanded prompt."""
        prepared = [image for image in self.prepare_images(messages)
                    if isinstance(image, PreparedImage)]
        if not prepared:
            return []
        if self._mistral5_image_ids is not None:
            return self._mistral5_prompt_images(prepared, prompt_ids)
        assert self.image_pad_id is not None
        offsets = image_token_offsets(
            prompt_ids, self.image_pad_id, [image.tokens for image in prepared])
        return [
            PromptImage(image.pixels, image.width, image.height, offset,
                        image.tokens, image.hash)
            for image, offset in zip(prepared, offsets)
        ]


    def attach_mistral5_vision(self, max_tokens: int) -> None:
        """Take pictures for Mistral 5, whose runtime has a tower sized for
        ``max_tokens`` tokens a picture."""
        self._mistral5_image_ids = tuple(
            self.model.token_id(text) for text in MISTRAL5_IMAGE_TOKENS)  # type: ignore[assignment]
        self.images = Mistral5ImagePreprocessor(max_tokens=max_tokens)  # type: ignore[assignment]
        self.image_max_tokens = int(max_tokens)
        self.vision = {
            "tower": "mistral5", "patch_size": 14, "spatial_merge_size": 2,
            "max_image_size": 1540,
            "image_mean": list(MISTRAL5_IMAGE_MEAN), "image_std": list(MISTRAL5_IMAGE_STD),
        }
        if importlib.util.find_spec("PIL") is None or importlib.util.find_spec("numpy") is None:
            _warn_once("Mistral 5's vision tower is loaded but Pillow or numpy is missing, "
                       "so images will be omitted; pip install 'flyweight-llm[vision]'")

    def _mistral5_prompt_images(
        self, prepared: Sequence[PreparedImage], prompt_ids: Sequence[int]
    ) -> list[PromptImage]:
        """Each picture's first [IMG] in the prompt; its layout must follow."""
        assert self._mistral5_image_ids is not None
        first = self._mistral5_image_ids[0]
        out: list[PromptImage] = []
        cursor = 0
        ids = list(prompt_ids)
        for image in prepared:
            layout = mistral5_image_tokens(image.grid_w, image.grid_h, self._mistral5_image_ids)
            try:
                offset = ids.index(first, cursor)
            except ValueError:
                raise ImageError("expanded prompt lost an image") from None
            if ids[offset : offset + len(layout)] != layout:
                raise ImageError("an image's tokens do not match its size")
            out.append(PromptImage(image.pixels, image.width, image.height, offset,
                                   image.tokens, image.hash))
            cursor = offset + len(layout)
        return out


def _merge_generation_defaults(
    file_defaults: Mapping[str, float | int],
    source: str,
    overrides: Mapping[str, float | int] | None,
) -> tuple[dict[str, float | int], str]:
    """Server flags over a generation_config.json next to the checkpoint.

    A flag the operator passed wins: the file describes what the model shipped
    with, the flag is what this server was told to do. An absent flag must not
    overwrite the file with an argparse default nobody chose, which is why the
    caller passes only the values it was actually given.

    The source string records both, so /health cannot report a value as coming
    from a file that never set it.
    """
    merged = dict(file_defaults)
    given = {
        key: value
        for key, value in (overrides or {}).items()
        if value is not None
    }
    if not given:
        return merged, source
    merged.update(given)
    return merged, f"{source}+flags({','.join(sorted(given))})"


def _declared_value_type(properties: object, key: str) -> str:
    """`array` or `object` when the schema says so, else `string`.

    A union (`anyOf`, or a list of types) only counts when every branch agrees:
    a parameter that may be either an array or a string is legitimately either,
    and constraining it to JSON would make the string form unsamplable.
    """
    if not isinstance(properties, Mapping):
        return "string"
    schema = properties.get(key)
    if not isinstance(schema, Mapping):
        return "string"
    declared = schema.get("type")
    if isinstance(declared, str):
        return declared if declared in ("array", "object") else "string"
    if isinstance(declared, list):
        named = {item for item in declared if isinstance(item, str)}
        if named in ({"array"}, {"object"}):
            return next(iter(named))
    return "string"


def _tool_grammar_specification(
    declarations: Sequence[Mapping[str, object]] | None,
) -> list[dict[str, object]]:
    """What the sampler needs out of the caller's tool schemas: each tool's
    name, and which of its parameters are required.

    Only names and requiredness, because that is the whole of what the
    constraint enforces -- a call may not close while a required parameter is
    unwritten. Types and descriptions belong to the prompt, not the sampler.

    A schema without a `required` list constrains nothing, which is correct:
    JSON Schema says every property is optional unless listed, so a tool that
    declares none has no call this could reject.
    """
    if not isinstance(declarations, Sequence) or isinstance(declarations, str):
        return []
    specification: list[dict[str, object]] = []
    for declaration in declarations:
        if not isinstance(declaration, Mapping):
            continue
        function = declaration.get("function")
        source = function if isinstance(function, Mapping) else declaration
        name = source.get("name")
        if not isinstance(name, str) or not name:
            continue
        schema = source.get("parameters")
        if not isinstance(schema, Mapping):
            schema = source.get("input_schema")
        properties = schema.get("properties") if isinstance(schema, Mapping) else None
        required = schema.get("required") if isinstance(schema, Mapping) else None
        required_names = {
            value for value in (required or []) if isinstance(value, str)
        }
        parameters = [
            {
                "name": key,
                "required": key in required_names,
                # Only array and object matter to the sampler. Those are the
                # values the server reconstructs by parsing the parameter text
                # as JSON, so a value that is not JSON reaches the client as a
                # string and fails its schema. Scalars are already text.
                "type": _declared_value_type(properties, key),
            }
            for key in (properties or {})
            if isinstance(key, str)
        ]
        specification.append({"name": name, "parameters": parameters})
    return specification


# (role, visible content, replayed reasoning) per turn.
ChatKey = tuple[tuple[str, ...], ...]
# What a matched prefix carries: its prompt and generated ids, the raw text, and
# the three render settings it was produced under, all of which have to agree
# before it is a prefix of THIS conversation rather than a similar one.
ChatRecord = tuple[
    tuple[int, ...], tuple[int, ...], str, bool | None, str | None, bool | None
]


def _chat_key(messages: Sequence[Mapping[str, object]]) -> ChatKey:
    """The continuation cache's key: role, visible content, replayed reasoning.

    Index 0 and 1 stay role and content, which the prefix matcher indexes
    positionally.
    """
    return tuple(_message_key(message) for message in messages)


def _message_key(message: Mapping[str, object]) -> tuple[str, ...]:
    key = (
        str(message["role"]),
        str(message["content"]).strip(),
        str(message.get("reasoning_content", "") or "").strip(),
    )
    # Structured fields the template renders from outside `content`: the tool
    # declarations a native-tool architecture carries on the first message,
    # and an assistant turn's structured tool calls. Without them two prompts
    # that differ only in their tool set matched, and the model kept seeing
    # the schemas of the old one. Appended only when present, so a plain
    # conversation keeps the three-field key callers build by hand.
    digest = _structured_digest(message)
    return key + (digest,) if digest else key


def _structured_digest(message: Mapping[str, object]) -> str:
    parts: list[object] = [
        message.get("tools"), message.get("tool_calls"), message.get("tool_call_id")]
    # Two turns rendering the same placeholder text differ when the picture
    # behind it differs, so the images' digests are part of the key too.
    images = message.get("images")
    if isinstance(images, (list, tuple)) and images:
        parts.append([getattr(image, "digest", str(image)) for image in images])
    if not any(part for part in parts):
        return ""
    return json.dumps(parts, sort_keys=True, default=str)


_WARNED: set[str] = set()


def _warn_once(message: str) -> None:
    if message not in _WARNED:
        _WARNED.add(message)
        print(f"[flyweight] {message}", file=sys.stderr)


def _messages_with_failed_images_noted(
    messages: Sequence[Mapping[str, object]],
    prepared: Sequence[PreparedImage | str],
) -> list[Mapping[str, object]]:
    """The messages with each failed picture's placeholder replaced by a
    note carrying the reason, so the prompt says what the model cannot see
    and the pad expansion only meets pictures that were prepared."""
    if all(isinstance(image, PreparedImage) for image in prepared):
        return list(messages)
    cursor = 0
    out: list[Mapping[str, object]] = []
    for message in messages:
        images = message.get("images") if isinstance(message, Mapping) else None
        if not images:
            out.append(message)
            continue
        content = str(message.get("content") or "")
        pieces = content.split(IMAGE_PLACEHOLDER)
        rebuilt = pieces[0]
        kept: list[ImageInput] = []
        for piece, image in zip(pieces[1:], images):
            outcome = prepared[cursor] if cursor < len(prepared) else "image missing"
            cursor += 1
            if isinstance(outcome, PreparedImage):
                rebuilt += IMAGE_PLACEHOLDER
                kept.append(image)
            else:
                rebuilt += f"[image omitted: {outcome}]"
            rebuilt += piece
        copy = dict(message)
        copy["content"] = rebuilt
        if kept:
            copy["images"] = kept
        else:
            copy.pop("images", None)
        out.append(copy)
    return out


def _int_list(value: object) -> list[int]:
    """A runtime info field that should be a token list, as ints; else empty."""
    if isinstance(value, (list, tuple)):
        return [int(t) for t in value]
    return []


def _message_images(messages: Sequence[Mapping[str, object]]) -> list[ImageInput]:
    """The images every message carries, in prompt order."""
    out: list[ImageInput] = []
    for message in messages:
        images = message.get("images") if isinstance(message, Mapping) else None
        if isinstance(images, (list, tuple)):
            out.extend(image for image in images if isinstance(image, ImageInput))
    return out


def _optional_thinking(options: Mapping[str, object]) -> bool | None:
    """`enable_thinking` as the caller left it, preserving "unstated"."""
    value = options.get("enable_thinking")
    return None if value is None else bool(value)


def _optional_preserve(options: Mapping[str, object]) -> bool | None:
    """`preserve_thinking` as the caller left it, preserving "unstated"."""
    value = options.get("preserve_thinking")
    return None if value is None else bool(value)


def keeps_replayed_reasoning(
    preserve_thinking: bool | None,
    enable_thinking: bool | None,
    index: int,
    last_user: int,
) -> bool:
    """Whether an assistant turn's replayed chain-of-thought reaches the prompt.

    The default is the convention every reasoning checkpoint is trained on:
    keep the reasoning of turns AFTER the last user message -- the tool-call
    loop the model is still inside, where its own thought is what justifies the
    call it is about to see the result of -- and drop everything older, which
    is what stops a long agentic session re-reading every thought it ever had.

    `preserve_thinking` overrides that in either direction and is only ever set
    when a client asked for it explicitly.
    """
    if preserve_thinking is not None:
        return preserve_thinking
    return bool(enable_thinking) and index > last_user


# Qwen's own budget-exhaustion wrap-up, from their thinking-budget reference
# implementation. A model conditions better on a sentence that says time is
# up than on a bare closing tag dropped mid-thought, and the phrase is short
# enough that even a 512-token budget barely notices it.
THINKING_BUDGET_CLOSE = (
    "\n\nConsidering the limited time by the user, I have to give the "
    "solution based on the thinking directly now.\n</think>\n\n"
)


# What closes a thought that has stalled (see _StallGuard): it points at the
# step the model has already settled on, not at a lack of time.
THINKING_STALL_CLOSE = (
    "\n\nI have decided on the next step and keep repeating myself. "
    "I will take that step now.\n</think>\n\n"
)


class _StallGuard:
    """Notices a thought that announces its next step without ever taking it.

    A model that meets a question it cannot settle may write "OK, making the
    call now", then "Actually, let me reconsider", a hundred times over, until
    the reply runs out. The wording varies, so counting repeated text misses
    it; what gives it away is the announcements. Set on recorded agent sessions
    of Qwen4-35B-A3B: it stops 93 of 94 stalled thoughts and none of 778 good
    ones over 4,000 characters. Those think in English, and so does the list.

    Lines inside a code fence are drafts, not announcements.
    """

    WINDOW = 80
    LIMIT = 13
    _ANNOUNCES = re.compile(
        r"\b(?:making|issuing|outputting|producing|executing) "
        r"(?:the |it\b|them\b|now\b|both\b|tool|edit)"
        r"|^(?:ok|okay)?\W*(?:go|writing|producing|executing|issuing|outputting|doing it"
        r"|let me (?:write|do it|produce|make|just|output|issue))\b.{0,60}$"
        r"|\bhere goes\b|\bno more delib|\bthe call:", re.IGNORECASE)

    def __init__(self) -> None:
        self._line = ""
        self._fenced = False
        self._recent: deque[bool] = deque(maxlen=self.WINDOW)

    def feed(self, delta: str) -> bool:
        """Take the thought's next text; True once it has stalled."""
        if "\n" not in delta:
            self._line += delta
            return False
        *done, self._line = (self._line + delta).split("\n")
        for line in done:
            line = line.strip()
            if line.startswith("```"):
                self._fenced = not self._fenced
            elif line and not self._fenced:
                self._recent.append(self._ANNOUNCES.search(line) is not None)
        return sum(self._recent) >= self.LIMIT


class _ThinkingBudget:
    """Token meter over a stream's thinking block, for a hard budget.

    `reasoning_effort` asks a checkpoint to think less and the checkpoint is
    free to overrun; this is the enforcement the request names in tokens.
    The block boundaries are tracked textually because the markers are the
    one signal every <think>-family architecture shares, with a rolling
    window so a marker split across tokens is still seen. spend() is called
    once per sampled token and answers whether the budget just ran out, at
    which point the caller forces the block closed. The meter stays armed
    after a forced close: a checkpoint that immediately reopens a block is
    closed again on its first counted token rather than granted a second
    budget.
    """

    _OPEN = "<think>"
    _CLOSE = "</think>"
    _OPEN_TAGS: tuple[str, ...] = THINKING_OPEN_TAGS
    _CLOSE_TAGS: tuple[str, ...] = THINKING_CLOSE_TAGS

    def __init__(self, budget: int, thinking_open: bool, open_tag: str | None = None,
                 architecture: str | None = None):
        if architecture == "mistral5":
            self._OPEN_TAGS = (MISTRAL_THINK_OPEN,)
            self._CLOSE_TAGS = (MISTRAL_THINK_CLOSE,)
        self.budget = budget
        self.inside = thinking_open
        self.spent = 0
        self._window = ""
        # Which tag opened the block that is currently live. K2-Horizon has
        # three (<ifm|think>, _fast, _faster) and the generation prompt picks
        # one from reasoning_effort, so a forced close has to write the
        # matching closer -- not a fixed one, which leaves the block open as
        # far as the model is concerned and re-renders under a different tag
        # on the next turn.
        self.open_tag = open_tag if thinking_open else None

    def close(self) -> None:
        """Record that the caller forced the block shut."""
        self.inside = False
        self.open_tag = None
        self._window = ""

    def spend(self, delta: str) -> bool:
        self._window += delta
        if not self.inside:
            matched_open = None
            for open_tag in self._OPEN_TAGS:
                if open_tag in self._window:
                    matched_open = open_tag
                    break
            if matched_open is None:
                max_open_len = max(len(t) for t in self._OPEN_TAGS)
                self._window = self._window[-(max_open_len - 1):]
                return False
            self.inside = True
            self.open_tag = matched_open
            self._window = self._window.split(matched_open, 1)[1]
        matched_close = None
        for close_tag in self._CLOSE_TAGS:
            if close_tag in self._window:
                matched_close = close_tag
                break
        if matched_close is not None:
            self.inside = False
            self.open_tag = None
            self._window = self._window.split(matched_close, 1)[1]
            max_open_len = max(len(t) for t in self._OPEN_TAGS)
            self._window = self._window[-(max_open_len - 1):]
            return False
        max_close_len = max(len(t) for t in self._CLOSE_TAGS)
        self._window = self._window[-(max_close_len - 1):]
        # Undecodable and partial-UTF-8 tokens carry an empty delta but were
        # sampled all the same; the budget counts tokens, not characters.
        self.spent += 1
        return self.spent >= self.budget


class ChatGenerator:
    """Chat formatting, continuation reuse and streaming over a task engine.

    Everything here depends on the engine only through ``submit``/``cancel``/
    ``forget`` and the events they produce, so an architecture whose state does
    not fit the Qwen engine's one-KV-pair-per-layer slots can bring its own
    scheduler and keep the whole server surface -- templates, tool calls,
    continuation reuse, incremental UTF-8 decoding -- unchanged.
    """

    # Honors the `stop_thinking` stream option (see InferenceService.
    # stop_thinking); the server advertises the capability from this.
    supports_stop_thinking = True

    def __init__(self, model: V2Model, engine, tokenizer: NativeV2Tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.engine = engine
        self._chat_lock = threading.Lock()
        self._chat_messages: ChatKey | None = None
        self._chat_prompt_ids: tuple[int, ...] = ()
        self._chat_generated_ids: tuple[int, ...] = ()
        self._chat_text = ""
        self._chat_thinking: bool | None = False
        self._chat_effort: str | None = None
        self._chat_preserve: bool | None = None
        # Exact generated token IDs must survive unrelated concurrent requests.
        # A single "last chat" record let short agent/title/tool side-calls
        # overwrite the main conversation and forced its next turn to re-tokenize
        # (usually diverging at structured tool markup). Keep a small LRU keyed
        # by the request history instead.
        self._chat_continuations: OrderedDict[ChatKey, ChatRecord] = OrderedDict()
        self._chat_continuation_capacity = 32
        self._forced_close_ids: dict[str, list[int]] | None = None
        self._turn_separator_ids: tuple[int, ...] | None = None

    # How long a request may hear nothing before its scheduling is checked on.
    # Generous: it costs one wakeup per request per interval and only ever
    # decides whether to keep waiting, so the only thing a shorter value buys
    # is noticing a dead engine sooner.
    _STALL_POLL_SECONDS = 5.0

    def prefix_cache_stats(self) -> dict[str, int]:
        """Reuse counters for ``/health``; shape is the engine's business."""
        raise NotImplementedError

    def _task_is_live(self, task_id: int) -> bool:
        """Defer to the engine, and assume live for one that cannot say.

        An engine is free to bring its own scheduler; one that does not report
        liveness gets the old behaviour of waiting indefinitely rather than a
        spurious failure.
        """
        reporter = getattr(self.engine, "task_is_live", None)
        return True if not callable(reporter) else bool(reporter(task_id))

    def _report_waiting(self, prompt_tokens: int) -> None:
        """Say why a request that was accepted is producing nothing.

        Queueing for a slot is invisible from the client: it holds a 200 and an
        SSE stream carrying keepalives, so a request stuck behind a long
        generation looks identical to one that is thinking. Naming it in the log
        is what turns "the runtime hung" into "raise --parallel".
        """
        counter = getattr(self.engine, "active_task_count", None)
        active = counter() if callable(counter) else 0
        if active <= 1:
            return
        log_notice(
            f"queued behind {active - 1} request(s): {prompt_tokens} prompt "
            f"tokens waiting for a KV slot (--parallel overlaps them)"
        )

    def close(self) -> None:
        self.engine.close()

    def generate_messages(
        self, messages: Sequence[Mapping[str, str]], **options: object
    ) -> GenerationResult:
        final: GenerationStep | None = None
        for step in self.stream_messages(messages, **options):
            if step.finished:
                final = step
        if final is None:
            raise RuntimeError("native v2 generation ended without a final result")
        return GenerationResult(
            tuple(final.prompt_ids),
            tuple(final.generated_ids),
            final.text,
            final.stopped_on_eos,
            final.state_tokens,
        )

    def _opening_anchor(
        self, messages: Sequence[Mapping[str, object]], prompt_ids: Sequence[int]
    ) -> int:
        """Where the conversation's shared opening ends in `prompt_ids`, or 0.

        The opening is a leading system or developer message, with the tool
        declarations a template renders into it: what a new session or a
        subagent under the same agent sends again verbatim. The runtime pins
        its first prefill checkpoint there, because on a recurrent model a
        later prompt can only reuse up to a checkpoint -- the 256-token pin
        otherwise, or the nearest spread one. It ends at the first turn
        terminator, matched in token space rather than by rendering the
        template a second time; a miss costs only where that checkpoint sits.
        """
        first = messages[0] if messages else None
        if not isinstance(first, Mapping) or first.get("role") not in (
            "system", "developer"
        ):
            return 0
        separator = self._turn_separator_ids
        if separator is None:
            text = getattr(self.tokenizer, "turn_separator", "")
            separator = tuple(self.tokenizer.encode(text)) if text else ()
            self._turn_separator_ids = separator
        if not separator:
            return 0
        ids = list(prompt_ids)
        start = 0
        while True:
            try:
                index = ids.index(separator[0], start)
            except ValueError:
                return 0
            end = index + len(separator)
            if tuple(ids[index:end]) == separator:
                return end if end < len(ids) else 0
            start = index + 1

    def prepare_messages(
        self, messages: Sequence[Mapping[str, str]], **options: object
    ) -> list[int]:
        # Tri-state, not a bool. `None` means the request never mentioned
        # thinking, and only the checkpoint's template can answer that: Qwen3.5
        # reasons by default and renders `<think>` to start the turn inside a
        # reasoning block, while an explicit false renders `<think></think>`
        # and tells a model trained to reason first not to. Coercing None to
        # False here silently did the latter on every request -- 20 prompt
        # tokens where the checkpoint's own default is 60 -- and took the
        # reasoning-effort instruction with it, since the template only grades
        # reasoning it is doing.
        thinking = _optional_thinking(options)
        preserve = _optional_preserve(options)
        effort = options.get("reasoning_effort")
        # Replayed reasoning is part of the KEY, not just of the render. It
        # changes the prompt whenever the architecture keeps it, so a reduction
        # to (role, content) would match a turn rendered from a different
        # chain-of-thought and reuse its tokens -- the same trap the docstring
        # of _continued_chat_prompt records for tool schemas.
        normalized = _chat_key(messages)
        with self._chat_lock:
            return self._continued_chat_prompt(
                normalized, thinking, messages,
                reasoning_effort=effort if isinstance(effort, str) else None,
                preserve_thinking=preserve)

    def stream_messages(
        self, messages: Sequence[Mapping[str, str]], **options: object
    ) -> Iterator[GenerationStep]:
        thinking = _optional_thinking(options)
        effort = options.get("reasoning_effort")
        # Where the schemas are depends on the architecture: the templates that
        # render their own tool section get them attached to the first message,
        # and everything else has them rendered into the tool prompt, with the
        # declarations passed alongside. The sampler wants them either way.
        if "tool_grammar" not in options:
            declared = options.get("tools")
            if not isinstance(declared, Sequence) or isinstance(declared, str):
                declared = next(
                    (message["tools"] for message in messages
                     if isinstance(message, Mapping) and message.get("tools")),
                    None,
                )
            options["tool_grammar"] = _tool_grammar_specification(
                declared
                if isinstance(declared, Sequence) and not isinstance(declared, str)
                else None
            )
        normalized = _chat_key(messages)
        prepared = options.get("prepared_prompt_ids")
        prompt_ids = (
            [int(token) for token in prepared]
            if isinstance(prepared, Sequence)
            else self.prepare_messages(
                messages, enable_thinking=thinking, reasoning_effort=effort,
                preserve_thinking=_optional_preserve(options))
        )
        prompt_images = getattr(self.tokenizer, "prompt_images", None)
        if callable(prompt_images) and _message_images(messages):
            options["images"] = prompt_images(messages, prompt_ids)
        options["anchor"] = self._opening_anchor(messages, prompt_ids)
        final: GenerationStep | None = None
        for step in self._stream(prompt_ids, **options):
            if step.finished:
                final = step
            yield step
        if final is not None:
            # Concurrent conversations race for this continuation state; last
            # writer wins and the losers simply fall back to snapshot reuse.
            with self._chat_lock:
                self._chat_messages = normalized
                self._chat_prompt_ids = tuple(prompt_ids)
                self._chat_generated_ids = tuple(final.generated_ids)
                self._chat_text = final.text
                self._chat_thinking = thinking
                self._chat_effort = effort if isinstance(effort, str) else None
                self._chat_preserve = _optional_preserve(options)
                self._chat_continuations[normalized] = (
                    tuple(prompt_ids),
                    tuple(final.generated_ids),
                    final.text,
                    thinking,
                    self._chat_effort,
                    self._chat_preserve,
                )
                self._chat_continuations.move_to_end(normalized)
                while (
                    len(self._chat_continuations)
                    > self._chat_continuation_capacity
                ):
                    self._chat_continuations.popitem(last=False)

    def _continued_chat_prompt(
        self, messages: ChatKey, thinking: bool | None,
        full: Sequence[Mapping[str, object]] | None = None,
        *, reasoning_effort: str | None = None,
        preserve_thinking: bool | None = None,
    ) -> list[int]:
        """Prompt ids for `messages`, reusing a cached prefix where one fits.

        `messages` is the (role, content, reasoning) reduction the continuation
        cache is keyed and matched on; `full` is what actually gets rendered. The two are
        separate because a message carries more than role and content -- the
        tool schemas and the structured tool calls a native template renders
        itself -- and reducing before rendering silently dropped them, so a
        tool-capable model was prompted as though no tools existed.
        """
        rendered = list(full) if full is not None else [
            {"role": role, "content": content, "reasoning_content": reasoning}
            for role, content, reasoning, *_ in messages
        ]
        candidates = list(self._chat_continuations.items())
        if self._chat_messages is not None:
            candidates.append(
                (
                    self._chat_messages,
                    (
                        self._chat_prompt_ids,
                        self._chat_generated_ids,
                        self._chat_text,
                        self._chat_thinking,
                        self._chat_effort,
                        self._chat_preserve,
                    ),
                )
            )
        # Prefer the longest matching history. A shorter conversation can be a
        # literal prefix of a later turn but cannot reuse as much live state.
        candidates.sort(key=lambda item: len(item[0]), reverse=True)
        for previous, record in candidates:
            (prompt_ids, generated_ids, raw_text, record_thinking, record_effort,
             record_preserve) = record
            if not (
                thinking == record_thinking
                # A prefix rendered at another effort opens with a different
                # system prompt, so it is not a prefix of this conversation.
                and reasoning_effort == record_effort
                # ...and one rendered while replaying a different amount of the
                # conversation's own reasoning is a different prefix too.
                and preserve_thinking == record_preserve
                and len(messages) > len(previous) + 1
                and messages[: len(previous)] == previous
                and messages[len(previous)][0] == "assistant"
                and self._assistant_continues_previous(
                    messages[len(previous)][1], raw_text,
                    rendered[len(previous)].get("tool_calls"),
                    rendered[0].get("tools"),
                )
            ):
                continue
            remaining = messages[len(previous) + 1 :]
            if remaining:
                generated = list(generated_ids)
                ended = bool(
                    generated and generated[-1] in self.tokenizer.eos_token_ids
                )
                separator = (
                    getattr(self.tokenizer, "finished_turn_separator", "\n")
                    if ended
                    else self.tokenizer.turn_separator
                )
                suffix_messages = rendered[len(previous) + 1:]
                suffix = getattr(
                    self.tokenizer, "encode_continuation",
                    self.tokenizer.encode_messages,
                )(
                    suffix_messages, enable_thinking=thinking,
                    reasoning_effort=reasoning_effort,
                    preserve_thinking=preserve_thinking,
                )
                # The suffix is rendered as though it were a whole
                # conversation, so a template that opens with BOS emits one
                # here too. Kept, it would sit in the middle of the sequence,
                # which no training example contains.
                bos = getattr(self.tokenizer, "bos_token_id", None)
                if (
                    bos is not None
                    and suffix[:1] == [bos]
                    and list(prompt_ids[:1]) == [bos]
                ):
                    suffix = suffix[1:]
                return (
                    list(prompt_ids)
                    + generated
                    + self.tokenizer.encode(separator)
                    + suffix
                )
        return self.tokenizer.encode_messages(
            rendered, enable_thinking=thinking, reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking)

    def _assistant_continues_previous(
        self, candidate: str, raw_text: str | None = None,
        tool_calls: object = None, tools: object = None,
    ) -> bool:
        """Recognize the API's structured round-trip of our last tool call.

        OpenAI/Anthropic clients receive a native ``<tool_call>`` block as
        structured JSON, then send it back on the next turn.  Rendering that
        JSON reconstructs equivalent markup, but UUIDs, JSON whitespace and
        hidden reasoning text need not be byte-identical.  Requiring exact text
        discarded the generated token IDs and forced a near-full conversation
        prefill.  Compare parsed calls instead; plain assistant text remains an
        exact-match check so edited/regenerated replies never reuse stale state.

        Where the prompt format takes tool calls as structure, the client's
        come in ``tool_calls`` and ``candidate`` is the text beside them.
        """
        raw = (self._chat_text if raw_text is None else raw_text).strip()
        if candidate == raw:
            return True
        # The client replays what it was served, and the response path splits
        # the leading reasoning out of `content` (_split_reasoning_content)
        # while `raw` still carries it -- so a thinking model's every plain
        # answer failed this check and the turn re-rendered cold. Compare
        # against the same visible reading the client received.
        visible = _split_reasoning_content(raw)[0].strip()
        if candidate == visible and not tool_calls:
            return True
        # With the declarations, so the arguments are typed the way they were
        # when the client was sent them.
        raw_content, raw_calls = _parse_tool_calls(
            visible, tools=tools if isinstance(tools, (list, tuple)) else ())
        if isinstance(tool_calls, (list, tuple)) and tool_calls:
            candidate_content: str | None = candidate
            candidate_calls = [dict(call) for call in tool_calls]
        else:
            candidate_content, candidate_calls = _parse_tool_calls(candidate)
        if not raw_calls or not candidate_calls or len(raw_calls) != len(candidate_calls):
            return False
        # A client may omit reasoning that preceded a structured tool call.
        # If it keeps visible content, require that content to remain exact.
        if candidate_content and candidate_content != raw_content:
            return False

        def signature(call: Mapping[str, object]) -> tuple[str, object]:
            function = call["function"]
            assert isinstance(function, Mapping)
            name = function["name"]
            arguments = function["arguments"]
            assert isinstance(name, str)
            return name, (
                json.loads(arguments) if isinstance(arguments, str) else arguments)

        return [signature(call) for call in candidate_calls] == [
            signature(call) for call in raw_calls
        ]

    def generate_text(self, prompt: str, **options: object) -> GenerationResult:
        self._chat_messages = None
        return self._generate(self.tokenizer.encode(prompt), **options)

    def stream_text(self, prompt: str, **options: object) -> Iterator[GenerationStep]:
        self._chat_messages = None
        return self._stream(self.tokenizer.encode(prompt), **options)

    def _generate(self, prompt_ids: list[int], **options: object) -> GenerationResult:
        final: GenerationStep | None = None
        for step in self._stream(prompt_ids, **options):
            if step.finished:
                final = step
        if final is None:
            raise RuntimeError("native v2 generation ended without a final result")
        return GenerationResult(
            tuple(final.prompt_ids),
            tuple(final.generated_ids),
            final.text,
            final.stopped_on_eos,
            final.state_tokens,
        )

    def _thinking_close_ids(self, open_tag: str | None = None,
                            stalled: bool = False) -> list[int]:
        """The tokens that close a thinking block the caller is cutting short.

        Keyed on the tag that opened it: closing `<ifm|think_faster>` with
        `</ifm|think>` leaves the block unterminated for the model (which
        keeps reasoning, and repeats itself) and makes the next turn's
        template re-render the reply under a different tag -- which diverges
        from the cached prefix and costs the whole prompt.
        """
        if getattr(self.tokenizer, "architecture", None) == "k2-horizon":
            tag = open_tag if open_tag in THINKING_OPEN_TAGS else "<ifm|think>"
            closer = "</" + tag[1:]
            close_text = (
                "\n\nConsidering the limited time by the user, I have to give the "
                "solution based on the thinking directly now.\n" + closer + "\n\n"
            )
        elif getattr(self.tokenizer, "architecture", None) == "mistral5":
            close_text = THINKING_BUDGET_CLOSE.replace(
                "</think>\n\n", MISTRAL_THINK_CLOSE)
        else:
            close_text = THINKING_STALL_CLOSE if stalled else THINKING_BUDGET_CLOSE
        cached = self._forced_close_ids
        if not isinstance(cached, dict):
            cached = {}
            self._forced_close_ids = cached
        if close_text not in cached:
            cached[close_text] = [
                int(token) for token in self.tokenizer.encode(close_text)
            ]
        return cached[close_text]

    def _prompt_thinking_tag(self, prompt_ids: Sequence[int]) -> str | None:
        """The open thinking tag the rendered prompt ends on, if any."""
        try:
            tail = self.tokenizer.decode(
                list(prompt_ids[-16:]), skip_special_tokens=False
            )
        except Exception:
            return None
        tail = tail.rstrip()
        for tag in THINKING_OPEN_TAGS:
            if tail.endswith(tag):
                return tag
        return None

    def _prompt_opens_thinking(self, prompt_ids: Sequence[int]) -> bool:
        """Whether the rendered prompt leaves the turn inside a think block."""
        return self._prompt_thinking_tag(prompt_ids) is not None

    def _stream(
        self, prompt_ids: list[int], **options: object
    ) -> Iterator[GenerationStep]:
        max_new_tokens = int(options.get("max_new_tokens", 8))
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        sampling = options.get("sampling")
        sampling_config = (
            sampling if isinstance(sampling, SamplingConfig) else _GREEDY
        )
        progress = options.get("progress")
        progress_callback = progress if callable(progress) else None
        anchor_option = options.get("anchor")
        anchor = anchor_option if isinstance(anchor_option, int) else 0
        if not prompt_ids:
            raise ValueError("formatted prompt produced no token IDs")
        generated: list[int] = []
        text_parts: list[str] = []
        prompt_snapshot = tuple(prompt_ids)
        stopped = False
        # Streamed tokens are decoded through an INCREMENTAL UTF-8 decoder: a
        # BPE token often carries only part of a multi-byte character, and
        # decoding token-by-token turned those halves into U+FFFD - corrupted
        # text that then flowed into tool calls and files written on disk.
        # The incremental decoder buffers partial sequences across tokens and
        # only emits complete characters.
        utf8 = codecs.getincrementaldecoder("utf-8")("replace")
        # The cooperative engine interleaves this task with any other in-flight
        # requests (each on its own KV slot); EOS is detected natively via the
        # stop-token list so no token is decoded past it.
        tool_grammar = options.get("tool_grammar")
        response_format = options.get("response_format")
        # The response constraint reads Qwen-family thinking markup. Muse
        # Glimmer frames its reasoning with channel tags instead, which the
        # grammar would reject on the first token -- disarming itself and
        # logging failure counters for a request that was never constrainable.
        if getattr(self.tokenizer, "architecture", None) == "muse-glimmer":
            response_format = None
        # A hard thinking budget, enforced here because only this loop can
        # cancel the task and force the block closed. Muse Glimmer is out for
        # the same reason as above: no <think> markers to meter.
        budget = options.get("reasoning_budget_tokens")
        # A client's "answer now": an Event the server sets while the block is
        # open. It rides the same forced-close path as the budget, so the
        # meter is armed (with no limit) whenever there is an interrupt to
        # honor, purely to know whether the block is open.
        interrupt = options.get("stop_thinking")
        if not isinstance(interrupt, threading.Event):
            interrupt = None
        meter: _ThinkingBudget | None = None
        metered = getattr(self.tokenizer, "architecture", None) != "muse-glimmer"
        budget_tokens = (
            budget
            if isinstance(budget, int) and not isinstance(budget, bool) and budget > 0
            else None
        )
        guarded = metered and os.environ.get("FLYWEIGHT_THINKING_LOOP_GUARD", "1") != "0"
        guard = _StallGuard() if guarded else None
        if metered and (budget_tokens is not None or interrupt is not None or guarded):
            opens = options.get("thinking_open")
            prompt_tag = self._prompt_thinking_tag(prompt_ids)
            meter = _ThinkingBudget(
                budget_tokens if budget_tokens is not None else sys.maxsize,
                (prompt_tag is not None) if opens is None else bool(opens),
                prompt_tag,
                getattr(self.tokenizer, "architecture", None),
            )
        task_id, queue = self.engine.submit(
            prompt_ids,
            max_new_tokens,
            self.tokenizer.eos_token_ids,
            sampling_config,
            tools=tool_grammar if isinstance(tool_grammar, list) else None,
            response_format=(
                dict(response_format)
                if isinstance(response_format, Mapping)
                else None
            ),
            # No tools on this request means no parser for tool markup either:
            # the sampler refuses to open a <tool_call>, so a model steeped in
            # a tool-heavy transcript cannot leak one into plain text (an
            # opencode compaction stored exactly that as its summary).
            forbid_tool_calls=not tool_grammar,
            **({"images": options["images"]} if options.get("images") else {}),
            **({"anchor": anchor} if anchor else {}),
        )
        try:
            prefill_complete = False
            waiting_reported = False
            while True:
                try:
                    kind, value = queue.get(timeout=self._STALL_POLL_SECONDS)
                except Empty:
                    # Silence is normal: with fewer KV slots than concurrent
                    # requests, a task sits in the engine's pending phase
                    # producing nothing until a slot frees. Silence from a task
                    # the engine no longer holds is not -- that is a terminal
                    # event that never arrived, and an untimed get() would wait
                    # on it forever while the SSE layer kept the client in a
                    # "working" state with no output and no error.
                    if not self._task_is_live(task_id):
                        raise RuntimeError(
                            "the native engine stopped scheduling this request"
                        )
                    if not waiting_reported and not generated:
                        waiting_reported = True
                        self._report_waiting(len(prompt_ids))
                    continue
                if kind == "done":
                    break
                if kind == "error":
                    raise RuntimeError(str(value))
                if kind == "prefill":
                    processed = min(int(value), len(prompt_ids))
                    if progress_callback is not None:
                        progress_callback(processed, len(prompt_ids))
                    prefill_complete = processed >= len(prompt_ids)
                    continue
                token = int(value)
                # Compatibility fallback for a runtime which predates native
                # prefill events: complete the old one-shot callback here.
                if progress_callback is not None and not prefill_complete:
                    progress_callback(0, len(prompt_ids))
                    progress_callback(len(prompt_ids), len(prompt_ids))
                    prefill_complete = True
                generated.append(token)
                stopped = token in self.tokenizer.eos_token_ids
                try:
                    delta = (
                        "" if stopped
                        else utf8.decode(self.tokenizer.token_bytes(token))
                    )
                except Exception:
                    # A single undecodable token must never abort the whole
                    # stream; keep the previously decoded text and continue.
                    delta = ""
                text_parts.append(delta)
                yield GenerationStep(
                    token,
                    delta,
                    prompt_snapshot,
                    _TokenSnapshot(generated, len(generated)),
                    "",
                    stopped,
                    False,
                    len(prompt_ids) + len(generated),
                )
                if stopped:
                    continue
                exhausted = meter is not None and meter.spend(delta)
                stalled = (
                    guard is not None and meter is not None and meter.inside
                    and guard.feed(delta)
                )
                interrupted = (
                    meter is not None
                    and meter.inside
                    and interrupt is not None
                    and interrupt.is_set()
                )
                if meter is not None and (exhausted or interrupted or stalled):
                    # The budget is spent (or the client asked for the answer)
                    # with the block still open: force it closed and resume
                    # the answer on a fresh task whose prompt is everything
                    # decoded so far plus the close. The engine treats that
                    # prompt like any other, so a prefix cache absorbs the
                    # restage where one exists. Named in the log because from
                    # outside, a capped think and a hung one look identical
                    # until the answer arrives.
                    if interrupted and interrupt is not None:
                        # One interrupt closes one block; a checkpoint that
                        # reopens thinking afterwards gets to finish it.
                        interrupt.clear()
                        log_notice("thinking interrupted; closing the block")
                    elif stalled:
                        log_notice(
                            f"thinking stalled after {len(generated)} tokens (the next "
                            "step was announced again and again); closing the block"
                        )
                    else:
                        log_notice(
                            f"thinking budget of {meter.budget} tokens spent; "
                            "closing the block"
                        )
                    self.engine.cancel(task_id)
                    self.engine.forget(task_id)
                    open_tag = meter.open_tag
                    meter.close()
                    guard = _StallGuard() if guarded else None
                    for forced in self._thinking_close_ids(
                            open_tag, stalled and not exhausted and not interrupted):
                        generated.append(forced)
                        try:
                            forced_delta = utf8.decode(
                                self.tokenizer.token_bytes(forced)
                            )
                        except Exception:
                            forced_delta = ""
                        text_parts.append(forced_delta)
                        yield GenerationStep(
                            forced,
                            forced_delta,
                            prompt_snapshot,
                            _TokenSnapshot(generated, len(generated)),
                            "",
                            False,
                            False,
                            len(prompt_ids) + len(generated),
                        )
                    remaining = max_new_tokens - len(generated)
                    if remaining <= 0:
                        break
                    if isinstance(response_format, Mapping):
                        # The old task's constraint tracked its own text; the
                        # new one starts after a close the prompt now carries.
                        response_format = {
                            **response_format, "thinking_open": False
                        }
                    task_id, queue = self.engine.submit(
                        list(prompt_snapshot) + generated,
                        remaining,
                        self.tokenizer.eos_token_ids,
                        sampling_config,
                        tools=(
                            tool_grammar
                            if isinstance(tool_grammar, list)
                            else None
                        ),
                        response_format=(
                            dict(response_format)
                            if isinstance(response_format, Mapping)
                            else None
                        ),
                        forbid_tool_calls=not tool_grammar,
                        **({"anchor": anchor} if anchor else {}),
                    )
            # Flush any dangling partial UTF-8 sequence (a truncated character
            # at the very end of generation becomes a single visible U+FFFD).
            tail = utf8.decode(b"", True)
            text_parts.append(tail)
            yield GenerationStep(
                None,
                tail,
                prompt_snapshot,
                tuple(generated),
                "".join(text_parts),
                stopped,
                True,
                len(prompt_ids) + len(generated),
            )
        except BaseException:
            # Every abnormal exit -- the consumer closing the generator, a
            # progress callback raising, a decode error -- must stop the native
            # task, or it decodes to max_tokens with nobody reading and holds
            # its KV slot the whole way.
            self.engine.cancel(task_id)
            raise
        finally:
            self.engine.forget(task_id)


class NativeV2Generator(ChatGenerator):
    """Streaming generator backed by the cooperative native Qwen engine."""

    def __init__(
        self, model: V2Model, runtime: V2QwenRuntime, tokenizer: NativeV2Tokenizer
    ):
        super().__init__(model, _NativeEngine(runtime), tokenizer)
        self.runtime = runtime

    def prefix_cache_stats(self) -> dict[str, int]:
        info = self.runtime.info
        capacity = int(getattr(self.runtime, "parallel_sequences", 1))
        live_entries = 1 if info["position"] else 0
        ram_entries = int(info.get("prompt_cache_entries", 0))
        return {
            "entries": live_entries + ram_entries,
            "capacity": capacity,
            "ram_entries": ram_entries,
            "ram_bytes": int(info.get("prompt_cache_used_bytes", 0)),
            "hits": int(info["prefix_cache_hits"]),
            "misses": int(info["prefix_cache_misses"]),
            "evictions": 0,
            "reused_tokens": int(info["prefix_cache_reused_tokens"]),
            "last_prompt_tokens": int(
                info.get("prefix_cache_last_prompt_tokens", 0)
            ),
            "last_reused_tokens": int(
                info.get("prefix_cache_last_reused_tokens", 0)
            ),
            "last_lcp_live": int(info.get("prefix_cache_last_lcp_live", 0)),
            "last_lcp_snapshot": int(
                info.get("prefix_cache_last_lcp_snapshot", 0)
            ),
            "last_slot": int(info.get("prefix_cache_last_slot", 0)),
            # What the slots reserve against what they were ever asked to hold.
            # Slots are sized for the full context at load, so on a small card
            # the difference is expert cache that decode would rather have --
            # see plans/paged-kv-cache.md. Samples of zero means no request has
            # finished yet, not that occupancy was zero.
            "kv_reserved_bytes": int(info.get("kv_reserved_bytes", 0)),
            "kv_peak_live_bytes": int(info.get("kv_peak_live_bytes", 0)),
            "kv_peak_tokens": int(info.get("kv_peak_tokens", 0)),
            "kv_peak_tokens_max": int(info.get("kv_peak_tokens_max", 0)),
            "kv_occupancy_samples": int(info.get("kv_occupancy_samples", 0)),
            # Prompts that shared a live conversation's opening without
            # continuing it, and were given their own slot seeded from it.
            "donations": int(info.get("prefix_donations", 0)),
            "donated_tokens": int(info.get("prefix_donated_tokens", 0)),
        }

    def prefix_diagnostics(self) -> dict[str, object] | None:
        """Where the last admitted prompt split from its slot's history.

        Decoded from the token snippets the runtime captures at admission,
        so the prefill log can show WHAT the client rewrote rather than only
        how much the rewrite cost. None until a prompt has been admitted.
        Special tokens are kept: a divergence at a turn boundary IS the
        interesting case, and hiding <|im_end|> would hide it.
        """
        info = self.runtime.info
        prompt_tokens = int(info.get("prefix_cache_last_prompt_tokens", 0))
        if not prompt_tokens:
            return None
        old_count = int(info.get("prefix_cache_last_old_count", 0))
        new_count = int(info.get("prefix_cache_last_new_count", 0))
        old_ids = _int_list(info.get("prefix_cache_last_old_tokens"))
        new_ids = _int_list(info.get("prefix_cache_last_new_tokens"))
        return {
            "slot": int(info.get("prefix_cache_last_slot", 0)),
            "cached_tokens": int(info.get("prefix_cache_last_cached_tokens", 0)),
            "prompt_tokens": prompt_tokens,
            "reused_tokens": int(info.get("prefix_cache_last_reused_tokens", 0)),
            "divergence": int(info.get("prefix_cache_last_lcp_live", 0)),
            "old_text": self.tokenizer.decode(
                old_ids[:old_count], skip_special_tokens=False
            ),
            "new_text": self.tokenizer.decode(
                new_ids[:new_count], skip_special_tokens=False
            ),
        }


@dataclasses.dataclass
class _BailingActive:
    """One generation in flight, and everything a step of it needs.

    Mutable and held by the engine thread alone: `pending` is the token the
    next step feeds its slot, which is the prompt's last token to begin with
    and the previous sample after that.
    """

    task_id: int
    slot: int
    pending: int
    stops: set
    sampling: object
    remaining: int
    generated: list[int] = dataclasses.field(default_factory=list)


class BailingEngine:
    """Engine adapter for the BailingMoE3 host/GPU runtime.

    Presents the same submit/cancel/forget/close surface as `_NativeEngine` so
    `ChatGenerator` needs no changes, but it is deliberately much simpler: the
    bailing runtime owns ONE sequence of caches, so tasks run strictly one at a
    time rather than being interleaved across slots. Concurrent requests queue.
    """

    _MAX_ACTIVE_TASKS = 32
    _MAX_BUFFERED_EVENTS = 256
    # Host budget for put-aside sequences when the caller does not say. A
    # snapshot costs the tokens it holds (~12 KB/token on Ling-3.0-tiny), so
    # this is a few long conversations or many short ones, and re-prefilling
    # one of them costs seconds.
    _DEFAULT_SNAPSHOT_BUDGET_BYTES = 512 * 1024**2
    # A prefill this long is worth a snapshot of its own. Saving costs one copy
    # of the live cache; re-running the prompt costs seconds, so the ratio only
    # goes wrong for prompts that were cheap to begin with.
    _SNAPSHOT_PREFILL_THRESHOLD = 256

    def __init__(
        self,
        runtime: "BailingRuntime | RaonRuntime | Inkling2Runtime | Mistral5Runtime | Dory2Runtime",
        snapshot_budget_bytes: int | None = None,
    ):
        self.runtime = runtime
        self._snapshot_budget = (
            self._DEFAULT_SNAPSHOT_BUDGET_BYTES
            if snapshot_budget_bytes is None
            else max(0, snapshot_budget_bytes)
        )
        self._lock = threading.Lock()
        self._queues: dict[int, Queue[tuple[str, object]]] = {}
        # (task, prompt, budget, stops, sampling, cache keys, pictures)
        self._pending: list[tuple[int, list[int], int, tuple[int, ...], object,
                                  list[int], tuple[PromptImage, ...]]] = []
        self._cancelled: set[int] = set()
        self._next_id = 1
        self._closing = False
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        # One live sequence per slot, and the exact tokens each holds.
        # Ordinary conversation continuation extends one of them exactly.
        self._slot_count = max(1, int(getattr(runtime, "slot_count", 1) or 1))
        self._slot_tokens: list[list[int]] = [[] for _ in range(self._slot_count)]
        self._slot_initialized = [False] * self._slot_count
        self._free_slots = list(range(self._slot_count))
        # task_id -> the in-flight generation state a step advances.
        self._active: dict[int, _BailingActive] = {}
        # Sequences that are not live, kept so they need not be re-prefilled.
        #
        # A coding harness does not send one conversation: a short side-call
        # (title, summary, a second agent) lands between two turns of the main
        # one, and with a single set of caches that side-call left nothing of
        # the main conversation behind -- every turn paid a full prefill of a
        # prompt the runtime had already seen. Snapshots are also what makes a
        # prompt that is a strict PREFIX of the live sequence reusable, which is
        # every regenerate and every client that does not send our reply back:
        # the recurrent KDA state cannot be rewound, only restored.
        self._snapshots: OrderedDict[tuple[int, ...], bytes] = OrderedDict()
        self._snapshot_bytes = 0
        self.reused_tokens = 0
        self.prefilled_tokens = 0

    def submit(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        stop_tokens: tuple[int, ...],
        sampling: SamplingConfig | None = None,
        tools: list[dict[str, object]] | None = None,
        response_format: dict[str, object] | None = None,
        forbid_tool_calls: bool = False,
        images: Sequence[PromptImage] | None = None,
        anchor: int = 0,
    ) -> tuple[int, Queue[tuple[str, object]]]:
        # As in the DeepSeek-V4 engine: BailingMoE3 runs its own runtime, whose
        # sampler has no constrained decoding -- the markup ban included -- so
        # its tool calls and a JSON response format stay with the tolerant
        # parser and the prompt. The arguments are accepted so the shared
        # streaming path has one calling convention. So is `anchor`, the
        # opening a system prompt gives the native engine for its first
        # prefill checkpoint: this engine snapshots whole prompts instead.
        # `images` reach a runtime with a vision tower (Mistral 5's); the
        # others take no pictures and the request is refused before here.
        del tools, response_format, forbid_tool_calls, anchor
        pictures = tuple(images or ()) if hasattr(self.runtime, "encode_image") else ()
        keys = _image_keys(prompt_ids, pictures)
        task_queue: Queue[tuple[str, object]] = Queue(maxsize=self._MAX_BUFFERED_EVENTS)
        with self._lock:
            if self._closing:
                raise RuntimeError("bailing engine is shutting down")
            if len(self._queues) >= self._MAX_ACTIVE_TASKS:
                raise RuntimeError("bailing engine queue is full; retry later")
            task_id = self._next_id
            self._next_id += 1
            self._queues[task_id] = task_queue
            self._pending.append(
                (task_id, list(prompt_ids), max_new_tokens, stop_tokens,
                 sampling or _GREEDY, keys, pictures)
            )
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._run, name="flyweight-bailing-engine", daemon=True
                )
                self._thread.start()
        self._wake.set()
        return task_id, task_queue

    def cancel(self, task_id: int) -> None:
        with self._lock:
            self._cancelled.add(task_id)

    def forget(self, task_id: int) -> None:
        with self._lock:
            self._queues.pop(task_id, None)
            self._cancelled.discard(task_id)

    def task_is_live(self, task_id: int) -> bool:
        with self._lock:
            if task_id not in self._queues:
                return False
            thread = self._thread
        return thread is not None and thread.is_alive()

    def active_task_count(self) -> int:
        with self._lock:
            return len(self._queues)

    def close(self) -> None:
        # Drain what is queued and what is running, and tell each consumer.
        # Left in place, pending tasks could never be admitted (the loop
        # refuses while closing) yet kept the loop from exiting, so the join
        # below waited out its 30 s and every waiting request hung forever.
        with self._lock:
            self._closing = True
            pending, self._pending = self._pending, []
            active, self._active = self._active, {}
            orphaned = [self._queues.get(task[0]) for task in pending]
            orphaned += [self._queues.get(task_id) for task_id in active]
        for task_queue in orphaned:
            if task_queue is None:
                continue
            try:
                task_queue.put_nowait(("error", "bailing engine is shutting down"))
            except Exception:  # noqa: BLE001 - a full queue still holds an event
                pass
        self._wake.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=30.0)

    def _emit(self, task_id: int, event: tuple[str, object]) -> bool:
        """False when the consumer has gone away or the task was cancelled."""
        with self._lock:
            task_queue = self._queues.get(task_id)
            cancelled = task_id in self._cancelled or self._closing
        if task_queue is None or cancelled:
            return False
        try:
            task_queue.put_nowait(event)
        except Exception:
            return False
        return True

    def _run(self) -> None:
        """Admit what fits, then advance every live generation one token.

        One task used to run start to finish before the next was looked at, so
        a request arriving behind a long generation waited out all of it. With
        a slot each they interleave: a 4000-token answer no longer holds up
        the 50-token one behind it.

        Prefill is still done at admission, in one call, so a very long prompt
        does hold the others for its duration -- a far smaller window than a
        whole generation, and chunking it is the next step if it bites.
        """
        while True:
            with self._lock:
                if self._closing:
                    return
                idle = not self._pending and not self._active
            if idle:
                self._wake.wait(timeout=0.05)
                self._wake.clear()
                continue
            self._admit_pending()
            if not self._step_active():
                # Nothing advanced: everything is either finished or waiting
                # for a slot that has not freed yet.
                self._wake.wait(timeout=0.002)
                self._wake.clear()

    def _admit_pending(self) -> None:
        while True:
            with self._lock:
                if not self._pending or not self._free_slots or self._closing:
                    return
                task = self._pending.pop(0)
                slot = self._take_slot(task[5])
            task_id, prompt_ids, max_new_tokens, stop_tokens, sampling, keys, pictures = task
            try:
                active = self._prefill(task_id, slot, prompt_ids,
                                       max_new_tokens, stop_tokens, sampling,
                                       keys=keys, pictures=pictures)
            except Exception as error:  # keep the worker alive across failures
                self._forget_slot(slot)
                self._emit(task_id, ("error", str(error)))
                continue
            if active is None:
                self._release_slot(slot)
                continue
            with self._lock:
                self._active[task_id] = active

    def _take_slot(self, prompt_ids: list[int]) -> int:
        """The free slot that already holds the most of this prompt.

        Affinity, not round-robin: a conversation's next turn extends the
        sequence its own slot is still holding, and handing it a different
        slot would throw that away and re-prefill from a snapshot at best.
        Called with the lock held.
        """
        best, best_live = self._free_slots[0], -1
        for slot in self._free_slots:
            live = len(self._slot_tokens[slot])
            if not self._slot_initialized[slot]:
                live = 0
            elif live >= len(prompt_ids) or prompt_ids[:live] != self._slot_tokens[slot]:
                live = 0  # not a prefix of this prompt: no affinity at all
            if live > best_live:
                best, best_live = slot, live
        self._free_slots.remove(best)
        return best

    def _release_slot(self, slot: int) -> None:
        with self._lock:
            if slot not in self._free_slots:
                self._free_slots.append(slot)

    def _forget_slot(self, slot: int) -> None:
        """Give up on what a slot holds, and hand it back.

        Evaluation advances the runtime's position token by token while the
        token list is only extended once a call returns, so a throw partway
        through a prompt leaves the two disagreeing -- and a snapshot taken
        from that state would be handed back later as a valid prefix it is
        not. Existing snapshots are unaffected: restoring one sets the
        position itself.
        """
        with self._lock:
            self._slot_initialized[slot] = False
            self._slot_tokens[slot].clear()
            if slot not in self._free_slots:
                self._free_slots.append(slot)

    def _step_active(self) -> bool:
        """Advance every live generation by one token. False if none moved."""
        with self._lock:
            active = list(self._active.values())
        moved = False
        for task in active:
            try:
                finished = self._step(task)
            except Exception as error:
                self._forget_slot(task.slot)
                with self._lock:
                    self._active.pop(task.task_id, None)
                self._emit(task.task_id, ("error", str(error)))
                continue
            moved = True
            if finished:
                self._release_slot(task.slot)
                with self._lock:
                    self._active.pop(task.task_id, None)
        return moved

    def _step(self, task: "_BailingActive") -> bool:
        """One token for one slot, or two where the runtime's guess held. True
        when the generation is over.

        The eval and the sample are one step on purpose. The runtime keeps a
        single logits buffer that the last evaluation filled, whichever slot
        it belonged to, so sampling a slot that another slot has evaluated
        since would read the wrong sequence's logits -- and produce fluent,
        confidently wrong text rather than an error.
        """
        if isinstance(self.runtime, Mistral5Runtime) and self.runtime.drafts:
            tokens = self.runtime.advance(
                task.pending, lambda: self._choose(task), slot=task.slot,
                room=task.remaining, avoid=task.stops)
        else:
            self.runtime.eval_into([task.pending], slot=task.slot)
            tokens = [self._choose(task)]
        # Before anyone hears of them: the slot holds all but the last.
        self._slot_tokens[task.slot].extend([task.pending, *tokens[:-1]])
        return any(self._deliver(task, token) for token in tokens)

    def _choose(self, task: "_BailingActive") -> int:
        try:
            token = self.runtime.sample(task.sampling, generated=task.generated)
        except TypeError:
            token = self.runtime.sample(task.sampling)
        task.generated.append(token)
        return token

    def _deliver(self, task: "_BailingActive", token: int) -> bool:
        """Hand one token on. True when the generation is over."""
        if not self._emit(task.task_id, ("token", token)):
            return True
        task.remaining -= 1
        if token in task.stops:
            # A stop token ends the turn and is not part of what comes back,
            # so it is never evaluated -- as before slots existed.
            self._emit(task.task_id, ("done", None))
            return True
        if task.remaining <= 0:
            # Out of budget, but the reply is what the next turn will send
            # back, so leave the slot holding all of it rather than one token
            # short. Without this every continuation re-evaluates the last
            # token it already had.
            self.runtime.eval_into([token], slot=task.slot)
            self._slot_tokens[task.slot].append(token)
            self._emit(task.task_id, ("done", None))
            return True
        task.pending = token
        return False

    def cache_stats(self) -> dict[str, int]:
        """Sequences put aside, and how much prefill they have saved.

        Counted in tokens rather than the Qwen runtime's block hits/misses:
        this cache holds whole sequences, so "how much prefill did it save" is
        the only number here that means anything.
        """
        with self._lock:
            return {
                "capacity": len(self._snapshots) + 1,
                "used": self._snapshot_bytes,
                "hits": self.reused_tokens,
                "misses": self.prefilled_tokens,
            }

    def _drop_snapshot(self, key: tuple[int, ...]) -> None:
        self._snapshot_bytes -= len(self._snapshots.pop(key))

    def _remember_live_sequence(self, slot: int,
                                protect: tuple[int, ...] | None = None) -> None:
        """Put a slot's live sequence aside so it need not be prefilled again.

        `protect` is a snapshot the caller is about to restore from. Two turns
        of one conversation are nearly the same size, so storing the second can
        push the store over budget -- and the LRU end is the older snapshot,
        which is exactly the one being restored. Evicting it turned a hit into a
        full prefill of a prompt the cache was holding.
        """
        if not self._slot_initialized[slot] or not self._slot_tokens[slot]:
            return
        if self._snapshot_budget <= 0:  # --cache off
            return
        key = tuple(self._slot_tokens[slot])
        if key in self._snapshots:
            self._snapshots.move_to_end(key)
            return
        snapshot = self.runtime.save_state(slot=slot)
        self._snapshots[key] = snapshot
        self._snapshot_bytes += len(snapshot)
        for candidate in list(self._snapshots):
            if self._snapshot_bytes <= self._snapshot_budget:
                break
            if candidate == protect or candidate == key:
                continue
            self._drop_snapshot(candidate)
        # Nothing else was expendable: the sequence just stored is the one to
        # give up, not the one about to be used.
        if self._snapshot_bytes > self._snapshot_budget:
            self._drop_snapshot(key)

    def _restore_longest_prefix(self, slot: int, prompt_ids: list[int]) -> int:
        """Put one slot on the longest known prefix of this prompt.

        Returns how many of the prompt's tokens the caches already hold. At
        least one token is always left to evaluate: the sampler reads the logits
        of the last token evaluated, and a fully restored prompt would sample
        from whatever the previous sequence left in the buffer.
        """
        limit = len(prompt_ids) - 1
        live = len(self._slot_tokens[slot])
        if (
            self._slot_initialized[slot]
            and live <= limit
            and prompt_ids[:live] == self._slot_tokens[slot]
        ):
            self.reused_tokens += live
            return live
        # Choose the restore target BEFORE putting the live sequence aside, so
        # that storing the live one cannot evict the target.
        best: tuple[int, ...] | None = None
        for candidate in self._snapshots:
            length = len(candidate)
            if length > limit or (best is not None and length <= len(best)):
                continue
            if prompt_ids[:length] == list(candidate):
                best = candidate
        # Switching away from this slot's live sequence: keep it before it is
        # lost. Only this slot's is at risk; the others are untouched.
        self._remember_live_sequence(slot, protect=best)
        if best is not None:
            self.runtime.load_state(self._snapshots[best], slot=slot)
            self._snapshots.move_to_end(best)
            self._slot_tokens[slot] = list(best)
            self._slot_initialized[slot] = True
            self.reused_tokens += len(best)
            return len(best)
        self.runtime.reset(slot=slot)
        self._slot_tokens[slot].clear()
        self._slot_initialized[slot] = True
        return 0

    def _prefill_progress(self, task_id: int, processed: int, total: int) -> bool:
        """Report a prompt's progress; False abandons it.

        A full event queue is not a cancellation -- progress is the one event
        stream that may be dropped, since the next one supersedes it -- so only
        a cancelled or closing task stops the prompt.
        """
        with self._lock:
            if task_id in self._cancelled or self._closing:
                return False
            task_queue = self._queues.get(task_id)
            if task_queue is None:
                return False
        try:
            task_queue.put_nowait(("prefill", processed))
        except Full:
            pass
        return True

    def _prefill(self, task_id, slot, prompt_ids, max_new_tokens, stop_tokens,
                 sampling, *, keys=None, pictures=()) -> "_BailingActive | None":
        """Put a slot on this prompt. None when there is nothing to generate.

        Everything but the prompt's final token is evaluated here; that last
        token is left for the first step, which is what keeps every sample
        immediately behind its own slot's evaluation.

        `keys` is the prompt as the caches know it: a picture's tokens are
        the same id whatever it shows, so they are keyed by its content.
        """
        if not prompt_ids:
            self._emit(task_id, ("done", None))
            return None
        if keys is None:
            keys = list(prompt_ids)
        cached = self._restore_longest_prefix(slot, keys)
        # Make reuse and long prefills visible to the HTTP progress logger. The
        # runtime reports per tile while the prompt runs, so a long one shows
        # movement instead of one line minutes later, and a request whose client
        # has gone is dropped mid-prompt rather than run to completion.
        self._emit(task_id, ("prefill", cached))
        suffix = prompt_ids[cached:]
        if suffix:
            self.prefilled_tokens += len(suffix)
            self.runtime.set_progress(
                lambda processed, total: self._prefill_progress(
                    task_id, cached + processed, len(prompt_ids)
                )
            )
            # The prompt is evaluated in two steps so its snapshot can be taken
            # one token short of the end. A snapshot AT the end is unusable --
            # restoring it would leave nothing to evaluate and the sampler would
            # read the logits of whatever ran before -- so the same prompt
            # arriving again would have to be re-run in full. One token short
            # serves the repeat and every continuation equally.
            #
            # Worth a copy only when the prefill was long enough to dwarf it;
            # this is what a re-send, a retry after a cancel and a regenerate
            # land on, none of which carry our reply.
            try:
                head = suffix[:-1]
                if head:
                    embedded = self._picture_rows(pictures, cached, cached + len(head))
                    if embedded is None:
                        self.runtime.eval_into(head, slot=slot)
                    else:
                        # Only Mistral 5 has a tower, so only it gets here.
                        cast("Mistral5Runtime", self.runtime).eval_into(
                            head, slot=slot, embedded=embedded)
                    self._slot_tokens[slot].extend(keys[cached : cached + len(head)])
                    if len(head) >= self._SNAPSHOT_PREFILL_THRESHOLD:
                        self._remember_live_sequence(slot)
            finally:
                self.runtime.set_progress(None)
        self._emit(task_id, ("prefill", len(prompt_ids)))
        if max_new_tokens <= 0:
            self._emit(task_id, ("done", None))
            return None
        # The prompt's last token is the first step's input, so the sample that
        # follows it reads this slot's own logits.
        return _BailingActive(
            task_id=task_id, slot=slot, pending=prompt_ids[-1],
            stops=set(stop_tokens), sampling=sampling,
            remaining=max_new_tokens,
        )


    def _picture_rows(self, pictures: Sequence[PromptImage], start: int,
                      end: int) -> "tuple[list[int], Any] | None":
        """The tower's rows for the picture tokens in prompt[start:end], as
        eval's `embedded` (positions relative to `start`); None without any."""
        if not pictures:
            return None
        import numpy as np

        positions: list[int] = []
        rows: list[Any] = []
        for picture in pictures:
            spots = _image_positions(picture)
            if spots[-1] < start or spots[0] >= end:
                continue
            pixels = np.frombuffer(picture.pixels, dtype="<f4")
            encoded = cast("Mistral5Runtime", self.runtime).encode_image(
                pixels, picture.height, picture.width)
            for row, spot in enumerate(spots):
                if start <= spot < end:
                    positions.append(spot - start)
                    rows.append(encoded[row])
        if not positions:
            return None
        return positions, np.ascontiguousarray(np.stack(rows), dtype=np.float32)


def _image_positions(picture: PromptImage) -> list[int]:
    """Where a Mistral 5 picture's tower rows go: its [IMG] tokens, a row of
    grid columns at a time, each row followed by one break token."""
    columns = picture.width // 28
    rows = picture.height // 28
    return [picture.token_offset + r * (columns + 1) + c
            for r in range(rows) for c in range(columns)]


def _image_keys(prompt_ids: Sequence[int],
                pictures: Sequence[PromptImage]) -> list[int]:
    """The prompt as the prefix caches compare it: each picture token is
    replaced by a negative value from the picture's content and its place in
    it, which no token id can equal, so two pictures never share a prefix."""
    keys = list(prompt_ids)
    for picture in pictures:
        for index, spot in enumerate(_image_positions(picture)):
            if 0 <= spot < len(keys):
                mixed = (picture.hash ^ (index * 0x9E3779B97F4A7C15)) & ((1 << 62) - 1)
                keys[spot] = -1 - mixed
    return keys


class BailingGenerator(ChatGenerator):
    """Streaming generator backed by the BailingMoE3 runtime."""

    def __init__(self, model: V2Model, runtime: "BailingRuntime",
                 tokenizer: NativeV2Tokenizer,
                 snapshot_budget_bytes: int | None = None):
        super().__init__(model, BailingEngine(runtime, snapshot_budget_bytes),
                         tokenizer)
        self.runtime = runtime

    def prefix_cache_stats(self) -> dict[str, int]:
        return self.engine.cache_stats()


class RaonGenerator(ChatGenerator):
    """Streaming generator backed by the Raon-1 runtime."""

    def __init__(self, model: V2Model, runtime: "RaonRuntime",
                 tokenizer: NativeV2Tokenizer,
                 snapshot_budget_bytes: int | None = None):
        super().__init__(model, BailingEngine(runtime, snapshot_budget_bytes),
                         tokenizer)
        self.runtime = runtime

    def prefix_cache_stats(self) -> dict[str, int]:
        return self.engine.cache_stats()


class Mistral5Generator(ChatGenerator):
    """Streaming generator backed by the Mistral 5 runtime."""

    def __init__(self, model: V2Model, runtime: "Mistral5Runtime",
                 tokenizer: NativeV2Tokenizer,
                 snapshot_budget_bytes: int | None = None):
        super().__init__(model, BailingEngine(runtime, snapshot_budget_bytes),
                         tokenizer)
        self.runtime = runtime

    def prefix_cache_stats(self) -> dict[str, int]:
        return self.engine.cache_stats()


class Dory2Generator(ChatGenerator):
    """Streaming generator backed by the Dory 2.0 runtime."""

    def __init__(self, model: V2Model, runtime: "Dory2Runtime",
                 tokenizer: NativeV2Tokenizer,
                 snapshot_budget_bytes: int | None = None):
        super().__init__(model, BailingEngine(runtime, snapshot_budget_bytes),
                         tokenizer)
        self.runtime = runtime

    def prefix_cache_stats(self) -> dict[str, int]:
        return self.engine.cache_stats()


class Inkling2Generator(ChatGenerator):
    """Streaming generator backed by the Inkling 2 runtime."""

    def __init__(self, model: V2Model, runtime: "Inkling2Runtime",
                 tokenizer: NativeV2Tokenizer,
                 snapshot_budget_bytes: int | None = None):
        super().__init__(model, BailingEngine(runtime, snapshot_budget_bytes),
                         tokenizer)
        self.runtime = runtime

    def prefix_cache_stats(self) -> dict[str, int]:
        return self.engine.cache_stats()


def _report_placement(runtime: V2QwenRuntime | RaonRuntime) -> None:
    # A report, never a reason to fail a load that already succeeded.
    from .placement import format_placement
    try:
        text = format_placement(runtime.placement)
    except Exception as error:  # noqa: BLE001
        text = f"unavailable ({error})"
    print("[flyweight] placement\n" + text, file=sys.stderr)


# How many configurations of one model keep a saved prompt cache. Each is a
# directory of up to the --cache budget, and the fingerprint changes with every
# rebuild of the native library, so without a bound a development checkout
# leaves a few GiB behind per build.
_PROMPT_CACHE_CONFIGURATIONS = 3


def _prune_prompt_caches(directory: Path) -> None:
    """Keep the most recently saved configurations of this model, drop the rest."""
    try:
        os.utime(directory)
    except OSError:
        return
    stem, _, _ = directory.name.rpartition("-")
    pattern = re.compile(re.escape(stem) + r"-[0-9a-f]{16}")
    siblings = sorted(
        (path for path in directory.parent.iterdir()
         if path.is_dir() and pattern.fullmatch(path.name)),
        key=lambda path: path.stat().st_mtime_ns,
        reverse=True,
    )
    for stale in siblings[_PROMPT_CACHE_CONFIGURATIONS:]:
        if stale != directory:
            shutil.rmtree(stale, ignore_errors=True)


class NativeV2InferenceService(InferenceService):
    def __init__(
        self,
        model_path: Path | str,
        *,
        mtp_model_path: Path | str | None = None,
        mmproj_path: Path | str | None = None,
        ple_path: Path | str | None = None,
        image_max_tokens: int = 1024,
        image_urls: str = "public",
        image_model_path: Path | str | None = None,
        image_transformer_path: Path | str | None = None,
        image_max_size: int = 0,
        image_weights: str = "auto",
        image_precision: str = "balanced",
        image_reserve: bool = False,
        model_name: str | None = None,
        device: int = 0,
        context_window: int = 32768,
        # Whether context_window was chosen rather than defaulted; see the
        # runtime option of the same name.
        context_explicit: bool = False,
        max_new_tokens: int = 4096,
        gpu_cache_mib: int = 0,  # 0 = auto-fit the GPU expert cache to free VRAM
        expert_mode: str | None = None,
        moe_device: str | None = None,
        mtp_drafts: int = 0,
        cache_type_k: str = "f16",
        cache_type_v: str = "f16",
        loops: int = 0,  # Dory 2.0 only; 0 = the checkpoint's own count
        prefill_checkpoint_interval: int = 256,
        prefill_checkpoint_slots: int = 4,
        parallel_sequences: int = 1,
        scratch_context: int = 0,
        prompt_cache_mib: int = 0,
        prompt_cache_dir: str | Path | None = None,
        swa_full: bool = False,
        prefill_cache_seed: int | str | None = None,
        routed_moe: bool = False,
        expert_paging: str = "auto",
        cpu_prefetch_mib: int = 0,
        cpu_prefetch_auto: bool = False,
        next_layer_prefetch: int = 0,
        cpu_threads: int = 0,
        hybrid_prefill: str = "split",
        expert_residency: str | None = None,
        dense_requant: str = "off",
        gpu_layers: int | str | Sequence[int] | set[int] | None = None,
        api_key: str | None = None,
        cors_origin: str | None = None,
        strict_model: bool = False,
        max_concurrent_requests: int = 64,
        request_timeout_seconds: float = 30.0,
        sse_keepalive_seconds: float = 10.0,
        max_tool_call_tokens: int = 0,
        default_thinking_budget: int | None = None,
        reasoning_effort: str | None = None,
        generation_defaults: Mapping[str, float | int] | None = None,
    ):
        generation_defaults, generation_defaults_source = _merge_generation_defaults(
            *_generation_config_for_model(model_path), generation_defaults
        )
        # Mistral's checkpoint folder as --mmproj is Mistral 5's tower, which
        # its runtime loads; anything else is a llama.cpp projector.
        mistral5_vision = mmproj_path if is_mistral5_folder(mmproj_path) else None
        self.v2_model = V2Model(
            model_path, mtp_model=mtp_model_path,
            mmproj=None if mistral5_vision is not None else mmproj_path,
            ple=ple_path)
        self._vision_source: V2Model | None = None
        self.image_max_tokens = int(image_max_tokens)
        if image_urls not in IMAGE_URL_POLICIES:
            raise ValueError("image_urls must be one of " + ", ".join(IMAGE_URL_POLICIES))
        self.image_urls = image_urls
        # The image model loads before the chat runtime plans its memory, so
        # the expert cache auto-fit sees the VRAM the tower took.
        self.images: ImageGenerator | None = None
        if image_model_path is not None:
            try:
                self.images = ImageGenerator(
                    image_model_path,
                    transformer=image_transformer_path,
                    device=device,
                    max_width=int(image_max_size), max_height=int(image_max_size),
                    weights=image_weights, precision=image_precision, reserve=image_reserve,
                )
            except BaseException:
                self.v2_model.close()
                raise
        # BailingMoE3 runs on its own runtime rather than the Qwen one: 24 of
        # its 24 layers use attention the Qwen path does not implement. It is a
        # narrower runtime -- one sequence, no prefix cache, no expert paging --
        # so the options below that describe those features do not apply to it.
        self.architecture = str(self.v2_model.info["architecture"])
        self.bailing_runtime: BailingRuntime | None = None
        self.raon_runtime: RaonRuntime | None = None
        self.inkling2_runtime: Inkling2Runtime | None = None
        self.mistral5_runtime: Mistral5Runtime | None = None
        self.dory2_runtime: Dory2Runtime | None = None
        if loops and self.architecture != "dory2":
            self.v2_model.close()
            raise V2Error("--loops applies to Dory 2.0 models only")
        if mistral5_vision is not None and self.architecture != "mistral5":
            self.v2_model.close()
            raise V2Error("--mmproj: a Mistral checkpoint folder is a vision tower "
                          "for Mistral 5 models only")
        if self.architecture == "mistral5":
            # What Mistral publishes for these models; nothing beside the
            # checkpoint says so.
            generation_defaults = {
                "temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.005,
                **generation_defaults,
            }
            if generation_defaults_source == "engine":
                generation_defaults_source = "engine(mistral5-defaults)"
            ignored = [
                option for option, given in (
                    ("--expert-mode", (expert_mode or "auto") != "auto"),
                    ("--n-gpu-layers", gpu_layers is not None),
                    ("--cache-dir", prompt_cache_dir is not None),
                ) if given
            ]
            if ignored:
                log_notice(f"{', '.join(ignored)}: no effect on Mistral 5")
            if mtp_drafts > 0 and mtp_model_path is None:
                log_notice("--mtp-drafts: Mistral 5 needs its draft file as well (--mtp-model)")
            elif mtp_model_path is not None and mtp_drafts <= 0:
                log_notice("--mtp-model: not used without --mtp-drafts 1")
            cache_type_k, cache_type_v = mistral5_cache_types(
                cache_type_k, cache_type_v, context_window)
            try:
                self._init_mistral5(
                    model_name=model_name or Path(model_path).stem,
                    max_new_tokens=max_new_tokens,
                    context_window=context_window,
                    api_key=api_key,
                    cors_origin=cors_origin,
                    strict_model=strict_model,
                    max_concurrent_requests=max_concurrent_requests,
                    request_timeout_seconds=request_timeout_seconds,
                    sse_keepalive_seconds=sse_keepalive_seconds,
                    max_tool_call_tokens=max_tool_call_tokens,
                    generation_defaults=generation_defaults,
                    default_thinking_budget=default_thinking_budget,
                    reasoning_effort=reasoning_effort,
                    prompt_cache_mib=prompt_cache_mib,
                    parallel_sequences=parallel_sequences,
                    device=device,
                    gpu_cache_mib=gpu_cache_mib,
                    cache_type_k=cache_type_k,
                    cache_type_v=cache_type_v,
                    vision_path=mistral5_vision,
                    mtp_drafts=mtp_drafts if mtp_model_path is not None else 0,
                )
            except BaseException:
                if self.mistral5_runtime is not None:
                    self.mistral5_runtime.close()
                    self.mistral5_runtime = None
                if self._vision_source is not None:
                    self._vision_source.close()
                    self._vision_source = None
                self.v2_model.close()
                raise
            self.generation_defaults_source = generation_defaults_source
            self.gpu_cache_mib = gpu_cache_mib
            self.mtp_drafts = int(
                self.mistral5_runtime is not None and self.mistral5_runtime.drafts)
            return
        elif self.architecture == "dory2":
            # What NVIDIA recommends for it; the GGUF's sampling keys say the same.
            generation_defaults = {
                "temperature": 1.0, "top_p": 0.95, "top_k": 0, "min_p": 0.0,
                **generation_defaults,
            }
            if generation_defaults_source == "engine":
                generation_defaults_source = "engine(dory2-defaults)"
            ignored = [
                option for option, given in (
                    ("--expert-mode", (expert_mode or "auto") != "auto"),
                    ("--n-gpu-layers", gpu_layers is not None),
                    ("--gpu-cache-mib", gpu_cache_mib > 0),
                    ("--mtp-drafts", mtp_drafts > 0),
                    ("--cache-dir", prompt_cache_dir is not None),
                ) if given
            ]
            if ignored:
                log_notice(f"{', '.join(ignored)}: no effect on Dory 2.0")
            cache_type_k, cache_type_v = mistral5_cache_types(
                cache_type_k, cache_type_v, context_window)
            try:
                self._init_dory2(
                    model_name=model_name or Path(model_path).stem,
                    max_new_tokens=max_new_tokens,
                    context_window=context_window,
                    api_key=api_key,
                    cors_origin=cors_origin,
                    strict_model=strict_model,
                    max_concurrent_requests=max_concurrent_requests,
                    request_timeout_seconds=request_timeout_seconds,
                    sse_keepalive_seconds=sse_keepalive_seconds,
                    max_tool_call_tokens=max_tool_call_tokens,
                    generation_defaults=generation_defaults,
                    default_thinking_budget=default_thinking_budget,
                    reasoning_effort=reasoning_effort,
                    prompt_cache_mib=prompt_cache_mib,
                    parallel_sequences=parallel_sequences,
                    device=device,
                    cache_type_k=cache_type_k,
                    cache_type_v=cache_type_v,
                    loops=loops,
                )
            except BaseException:
                if self.dory2_runtime is not None:
                    self.dory2_runtime.close()
                    self.dory2_runtime = None
                self.v2_model.close()
                raise
            self.generation_defaults_source = generation_defaults_source
            self.gpu_cache_mib = 0
            self.mtp_drafts = 0
            return
        elif self.architecture == "bailingmoe3":
            try:
                self._init_bailing(
                    model_name=model_name or Path(model_path).stem,
                    max_new_tokens=max_new_tokens,
                    context_window=context_window,
                    api_key=api_key,
                    cors_origin=cors_origin,
                    strict_model=strict_model,
                    max_concurrent_requests=max_concurrent_requests,
                    request_timeout_seconds=request_timeout_seconds,
                    sse_keepalive_seconds=sse_keepalive_seconds,
                    max_tool_call_tokens=max_tool_call_tokens,
                    default_thinking_budget=default_thinking_budget,
                    reasoning_effort=reasoning_effort,
                    generation_defaults=generation_defaults,
                    prompt_cache_mib=prompt_cache_mib,
                    parallel_sequences=parallel_sequences,
                )
            except BaseException:
                runtime = getattr(self, "bailing_runtime", None)
                if runtime is not None:
                    runtime.close()
                    self.bailing_runtime = None
                self.v2_model.close()
                raise
            self.generation_defaults_source = generation_defaults_source
            self.gpu_cache_mib = gpu_cache_mib
            self.mtp_drafts = 0
            return
        elif self.architecture == "inkling2":
            try:
                self._init_inkling2(
                    model_name=model_name or Path(model_path).stem,
                    max_new_tokens=max_new_tokens,
                    context_window=context_window,
                    api_key=api_key,
                    cors_origin=cors_origin,
                    strict_model=strict_model,
                    max_concurrent_requests=max_concurrent_requests,
                    request_timeout_seconds=request_timeout_seconds,
                    sse_keepalive_seconds=sse_keepalive_seconds,
                    max_tool_call_tokens=max_tool_call_tokens,
                    generation_defaults=generation_defaults,
                    default_thinking_budget=default_thinking_budget,
                    reasoning_effort=reasoning_effort,
                    prompt_cache_mib=prompt_cache_mib,
                )
            except BaseException:
                runtime = getattr(self, "inkling2_runtime", None)
                if runtime is not None:
                    runtime.close()
                    self.inkling2_runtime = None
                self.v2_model.close()
                raise
            self.generation_defaults_source = generation_defaults_source
            self.gpu_cache_mib = gpu_cache_mib
            self.mtp_drafts = 0
            return
        elif self.architecture == "raon1":
            raon_defaults = {
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "presence_penalty": 1.5,
                "min_p": 0.0,
            }
            effective_defaults = dict(raon_defaults)
            effective_defaults.update(generation_defaults)
            generation_defaults = effective_defaults
            if generation_defaults_source == "engine":
                generation_defaults_source = "engine(raon-defaults)"
            try:
                self._init_raon(
                    model_name=model_name or Path(model_path).stem,
                    max_new_tokens=max_new_tokens,
                    context_window=context_window,
                    api_key=api_key,
                    cors_origin=cors_origin,
                    strict_model=strict_model,
                    max_concurrent_requests=max_concurrent_requests,
                    request_timeout_seconds=request_timeout_seconds,
                    sse_keepalive_seconds=sse_keepalive_seconds,
                    max_tool_call_tokens=max_tool_call_tokens,
                    default_thinking_budget=default_thinking_budget,
                    reasoning_effort=reasoning_effort,
                    generation_defaults=generation_defaults,
                    prompt_cache_mib=prompt_cache_mib,
                    parallel_sequences=parallel_sequences,
                    expert_mode=expert_mode,
                    moe_device=moe_device,
                    gpu_layers=gpu_layers,
                    gpu_cache_mib=gpu_cache_mib,
                    cache_type_k=cache_type_k,
                    cache_type_v=cache_type_v,
                )
            except BaseException:
                runtime = getattr(self, "raon_runtime", None)
                if runtime is not None:
                    runtime.close()
                    self.raon_runtime = None
                self.v2_model.close()
                raise
            self.generation_defaults_source = generation_defaults_source
            self.gpu_cache_mib = gpu_cache_mib
            self.mtp_drafts = 0
            return
        self.v2_runtime: V2QwenRuntime | None = None
        try:
            self.v2_runtime = self.v2_model.native_runtime(
                device=device,
                context_limit=context_window,
                context_explicit=context_explicit,
                gpu_cache_bytes=gpu_cache_mib * 1024**2,
                expert_mode=expert_mode,
                moe_device=moe_device,
                mtp_drafts=mtp_drafts,
                cache_type_k=cache_type_k,
                cache_type_v=cache_type_v,
                prefill_checkpoint_interval=prefill_checkpoint_interval,
                prefill_checkpoint_slots=prefill_checkpoint_slots,
                parallel_sequences=parallel_sequences,
                scratch_context=scratch_context,
                prompt_cache_mib=prompt_cache_mib,
                swa_full=swa_full,
                prefill_cache_seed=prefill_cache_seed,
                routed_moe=routed_moe,
                expert_paging=expert_paging,
                cpu_prefetch_mib=cpu_prefetch_mib,
                cpu_prefetch_auto=cpu_prefetch_auto,
                next_layer_prefetch=next_layer_prefetch,
                cpu_threads=cpu_threads,
                hybrid_prefill=hybrid_prefill,
                expert_residency=expert_residency,
                dense_requant=dense_requant,
                gpu_layers=gpu_layers,
                # Only with a tower attached: the reservation is real VRAM,
                # taken for the life of the process, and a text-only run
                # should not pay for an image it will never be sent.
                vision_max_tokens=(
                    self.image_max_tokens if self.v2_model.vision else 0
                ),
            )
            self.v2_runtime.prepare()
            remembered = self.v2_runtime.open_expert_profile(model_path)
            if remembered:
                print(f"[flyweight] expert cache: starts with the {remembered} experts "
                      "earlier replies used most (FLYWEIGHT_EXPERT_PROFILE=0 starts empty, "
                      "for repeatable replies)", file=sys.stderr)
        except Exception:
            if self.v2_runtime is not None:
                self.v2_runtime.close()
            self.v2_model.close()
            raise
        assert self.v2_runtime is not None
        _report_placement(self.v2_runtime)
        self._prompt_cache_dir = self._load_prompt_cache(
            prompt_cache_dir, model_path)
        try:
            tokenizer = NativeV2Tokenizer(
            self.v2_model, image_max_tokens=self.image_max_tokens)
        except BaseException:
            # A chat template that fails to parse, or an undecodable
            # tokenizer key, used to leave the prepared runtime (its GPU
            # arenas included) alive for the rest of the process.
            self.v2_runtime.close()
            self.v2_model.close()
            raise
        super().__init__(
            model_name or Path(model_path).stem,
            NativeV2Generator(self.v2_model, self.v2_runtime, tokenizer),
            max_new_tokens=max_new_tokens,
            context_window=context_window,
            api_key=api_key,
            cors_origin=cors_origin,
            strict_model=strict_model,
            max_concurrent_requests=max_concurrent_requests,
            request_timeout_seconds=request_timeout_seconds,
            sse_keepalive_seconds=sse_keepalive_seconds,
            max_tool_call_tokens=max_tool_call_tokens,
            default_thinking_budget=default_thinking_budget,
            reasoning_effort=reasoning_effort,
            generation_defaults=generation_defaults,
        )
        self.generation_defaults_source = generation_defaults_source
        runtime_info = self.v2_runtime.info
        self.requested_expert_mode = str(runtime_info["requested_expert_mode"])
        self.expert_mode = str(runtime_info["expert_mode"])
        self.expert_fallback_reason = str(
            runtime_info["expert_fallback_reason"]
        )
        # Compatibility attribute retained for callers that displayed the old
        # low-level device name.
        self.moe_device = self.expert_mode
        self.mtp_drafts = mtp_drafts
        self.gpu_cache_mib = gpu_cache_mib
        # The native cooperative engine interleaves concurrent requests itself
        # (per-slot KV, single CUDA thread), so the HTTP layer must not
        # serialize them.
        self._serialize_generation = False

    def _init_bailing(self, *, model_name, max_new_tokens, context_window, api_key,
                      cors_origin, strict_model, max_concurrent_requests,
                      request_timeout_seconds, sse_keepalive_seconds,
                      max_tool_call_tokens, generation_defaults,
                      default_thinking_budget=None,
                      reasoning_effort=None, prompt_cache_mib=0,
                      parallel_sequences=1) -> None:
        self.v2_runtime = None
        tokenizer = NativeV2Tokenizer(
            self.v2_model, image_max_tokens=self.image_max_tokens)
        # --parallel means the same thing here as on the Qwen runtime:
        # independent sequences that decode without waiting for each other.
        # A slot costs its caches alone, and the runtime refuses a count that
        # will not fit rather than allocating until it cannot.
        self.bailing_runtime = BailingRuntime(
            self.v2_model, capacity=context_window,
            slots=max(1, int(parallel_sequences or 1)),
        )
        # This runtime's prompt cache is the snapshot store: the same budget,
        # spent on put-aside sequences rather than the Qwen runtime's blocks.
        # `auto` is a sentinel the caller passes through, not a size.
        snapshot_budget = (
            None if prompt_cache_mib >= AUTO_PROMPT_CACHE_MIB
            else prompt_cache_mib * 1024**2
        )
        super().__init__(
            model_name,
            BailingGenerator(self.v2_model, self.bailing_runtime, tokenizer,
                             snapshot_budget),
            max_new_tokens=max_new_tokens,
            context_window=context_window,
            api_key=api_key,
            cors_origin=cors_origin,
            strict_model=strict_model,
            max_concurrent_requests=max_concurrent_requests,
            request_timeout_seconds=request_timeout_seconds,
            sse_keepalive_seconds=sse_keepalive_seconds,
            max_tool_call_tokens=max_tool_call_tokens,
            default_thinking_budget=default_thinking_budget,
            reasoning_effort=reasoning_effort,
            generation_defaults=generation_defaults,
        )
        self.requested_expert_mode = "n/a"
        self.expert_mode = "n/a"
        self.expert_fallback_reason = ""
        self.moe_device = "n/a"
        # One sequence of caches, so requests must not overlap.
        self._serialize_generation = True

    def _init_inkling2(self, *, model_name, max_new_tokens, context_window, api_key,
                       cors_origin, strict_model, max_concurrent_requests,
                       request_timeout_seconds, sse_keepalive_seconds,
                       max_tool_call_tokens, generation_defaults,
                       default_thinking_budget=None,
                       reasoning_effort=None, prompt_cache_mib=0) -> None:
        self.v2_runtime = None
        tokenizer = NativeV2Tokenizer(
            self.v2_model, image_max_tokens=self.image_max_tokens)
        self.inkling2_runtime = Inkling2Runtime(
            self.v2_model, capacity=context_window)
        snapshot_budget = (
            None if prompt_cache_mib >= AUTO_PROMPT_CACHE_MIB
            else prompt_cache_mib * 1024**2
        )
        super().__init__(
            model_name,
            Inkling2Generator(self.v2_model, self.inkling2_runtime, tokenizer,
                              snapshot_budget),
            max_new_tokens=max_new_tokens,
            context_window=context_window,
            api_key=api_key,
            cors_origin=cors_origin,
            strict_model=strict_model,
            max_concurrent_requests=max_concurrent_requests,
            request_timeout_seconds=request_timeout_seconds,
            sse_keepalive_seconds=sse_keepalive_seconds,
            max_tool_call_tokens=max_tool_call_tokens,
            default_thinking_budget=default_thinking_budget,
            reasoning_effort=reasoning_effort,
            generation_defaults=generation_defaults,
        )
        self.requested_expert_mode = "auto"
        self.expert_mode = "gpu" if self.inkling2_runtime.uses_gpu else "cpu"
        self.expert_fallback_reason = ""
        self.moe_device = "gpu" if self.inkling2_runtime.uses_gpu else "cpu"
        self._serialize_generation = True

    def _init_mistral5(self, *, model_name, max_new_tokens, context_window, api_key,
                       cors_origin, strict_model, max_concurrent_requests,
                       request_timeout_seconds, sse_keepalive_seconds,
                       max_tool_call_tokens, generation_defaults,
                       default_thinking_budget=None,
                       reasoning_effort=None, prompt_cache_mib=0,
                       parallel_sequences=1, device=0, gpu_cache_mib=0,
                       cache_type_k="f16", cache_type_v="f16",
                       vision_path=None, mtp_drafts=0) -> None:
        self.v2_runtime = None
        tokenizer = NativeV2Tokenizer(
            self.v2_model, image_max_tokens=self.image_max_tokens)
        # The tower is reserved at load for the image token cap; 0 leaves it out.
        has_vision, self._vision_source = (
            open_mistral5_vision(self.v2_model, vision_path)
            if self.image_max_tokens > 0 else (False, None))
        self.mistral5_runtime = Mistral5Runtime(
            self.v2_model, capacity=context_window,
            slots=max(1, int(parallel_sequences or 1)), device=device,
            expert_cache_bytes=gpu_cache_mib * 1024**2,
            cache_type_k=cache_type_k, cache_type_v=cache_type_v,
            image_max_tokens=self.image_max_tokens if has_vision else 0,
            vision_model=self._vision_source, draft=mtp_drafts > 0,
        )
        if self.mistral5_runtime.drafts:
            log_notice("mistral5: guesses one token ahead with the draft file")
        elif mtp_drafts > 0:
            log_notice("--mtp-drafts: Mistral 5 guesses only on the GPU, with its experts "
                       "looked up there (doorbell decode); drafting is off")
        image_tokens = int(self.mistral5_runtime.stats["image_max_tokens"])
        if image_tokens:
            tokenizer.attach_mistral5_vision(image_tokens)
            log_notice(f"mistral5: vision tower loaded ({image_tokens} tokens a picture, "
                       f"{self.mistral5_runtime.stats['vision_bytes'] / 2**20:.0f} MiB)")
        elif has_vision:
            log_notice("mistral5: the vision tower needs the GPU runtime; images are off")
        if {cache_type_k, cache_type_v} != {"f32"} and not self.mistral5_runtime.uses_gpu:
            log_notice("--cache-type-k/-v: no effect on the CPU, which keeps Mistral 5's "
                       "attention cache in f32")
        snapshot_budget = (
            None if prompt_cache_mib >= AUTO_PROMPT_CACHE_MIB
            else prompt_cache_mib * 1024**2
        )
        super().__init__(
            model_name,
            Mistral5Generator(self.v2_model, self.mistral5_runtime, tokenizer,
                              snapshot_budget),
            max_new_tokens=max_new_tokens,
            context_window=context_window,
            api_key=api_key,
            cors_origin=cors_origin,
            strict_model=strict_model,
            max_concurrent_requests=max_concurrent_requests,
            request_timeout_seconds=request_timeout_seconds,
            sse_keepalive_seconds=sse_keepalive_seconds,
            max_tool_call_tokens=max_tool_call_tokens,
            default_thinking_budget=default_thinking_budget,
            reasoning_effort=reasoning_effort,
            generation_defaults=generation_defaults,
        )
        # On a GPU the routed experts are cached there and the rest computed
        # on the host, which is the one placement this runtime has.
        self.requested_expert_mode = "auto"
        self.expert_mode = "hybrid" if self.mistral5_runtime.uses_gpu else "cpu"
        self.expert_fallback_reason = ""
        self.moe_device = self.expert_mode
        # The engine interleaves its slots on one thread.
        self._serialize_generation = self.mistral5_runtime.slot_count == 1

    def _init_dory2(self, *, model_name, max_new_tokens, context_window, api_key,
                    cors_origin, strict_model, max_concurrent_requests,
                    request_timeout_seconds, sse_keepalive_seconds,
                    max_tool_call_tokens, generation_defaults,
                    default_thinking_budget=None,
                    reasoning_effort=None, prompt_cache_mib=0,
                    parallel_sequences=1, device=0,
                    cache_type_k="f16", cache_type_v="f16", loops=0) -> None:
        self.v2_runtime = None
        tokenizer = NativeV2Tokenizer(
            self.v2_model, image_max_tokens=self.image_max_tokens)
        self.dory2_runtime = Dory2Runtime(
            self.v2_model, capacity=context_window,
            slots=max(1, int(parallel_sequences or 1)), loops=loops, device=device,
            cache_type_k=cache_type_k, cache_type_v=cache_type_v,
        )
        stats = self.dory2_runtime.stats
        log_notice(f"dory2: {stats['loops']} of up to {stats['max_loops']} loops (--loops)")
        snapshot_budget = (
            None if prompt_cache_mib >= AUTO_PROMPT_CACHE_MIB
            else prompt_cache_mib * 1024**2
        )
        super().__init__(
            model_name,
            Dory2Generator(self.v2_model, self.dory2_runtime, tokenizer,
                           snapshot_budget),
            max_new_tokens=max_new_tokens,
            context_window=context_window,
            api_key=api_key,
            cors_origin=cors_origin,
            strict_model=strict_model,
            max_concurrent_requests=max_concurrent_requests,
            request_timeout_seconds=request_timeout_seconds,
            sse_keepalive_seconds=sse_keepalive_seconds,
            max_tool_call_tokens=max_tool_call_tokens,
            default_thinking_budget=default_thinking_budget,
            reasoning_effort=reasoning_effort,
            generation_defaults=generation_defaults,
        )
        # There are no experts to place.
        self.requested_expert_mode = "n/a"
        self.expert_mode = "n/a"
        self.expert_fallback_reason = ""
        self.moe_device = "n/a"
        # The engine interleaves its slots on one thread.
        self._serialize_generation = self.dory2_runtime.slot_count == 1

    def _init_raon(self, *, model_name, max_new_tokens, context_window, api_key,
                   cors_origin, strict_model, max_concurrent_requests,
                   request_timeout_seconds, sse_keepalive_seconds,
                   max_tool_call_tokens, generation_defaults,
                   default_thinking_budget=None,
                   reasoning_effort=None, prompt_cache_mib=0,
                   parallel_sequences=1, expert_mode="auto",
                   moe_device=None, gpu_layers=None,
                   gpu_cache_mib=0, cache_type_k="f16",
                   cache_type_v="f16") -> None:
        self.v2_runtime = None
        tokenizer = NativeV2Tokenizer(
            self.v2_model, image_max_tokens=self.image_max_tokens)
        self.raon_runtime = RaonRuntime(
            self.v2_model, capacity=context_window,
            slots=max(1, int(parallel_sequences or 1)),
            expert_mode=expert_mode or "auto",
            gpu_layers=gpu_layers,
            gpu_cache_mib=gpu_cache_mib,
            cache_type=raon_cache_type(cache_type_k, cache_type_v),
        )
        snapshot_budget = (
            None if prompt_cache_mib >= AUTO_PROMPT_CACHE_MIB
            else prompt_cache_mib * 1024**2
        )
        super().__init__(
            model_name,
            RaonGenerator(self.v2_model, self.raon_runtime, tokenizer,
                          snapshot_budget),
            max_new_tokens=max_new_tokens,
            context_window=context_window,
            api_key=api_key,
            cors_origin=cors_origin,
            strict_model=strict_model,
            max_concurrent_requests=max_concurrent_requests,
            request_timeout_seconds=request_timeout_seconds,
            sse_keepalive_seconds=sse_keepalive_seconds,
            max_tool_call_tokens=max_tool_call_tokens,
            default_thinking_budget=default_thinking_budget,
            reasoning_effort=reasoning_effort,
            generation_defaults=generation_defaults,
        )
        _report_placement(self.raon_runtime)
        placement = self.raon_runtime.placement
        self.requested_expert_mode = expert_mode or "auto"
        if placement["expert_mode"] == 2:
            self.expert_mode = "hybrid"
        elif placement["expert_mode"] == 0:
            self.expert_mode = "gpu"
        else:
            self.expert_mode = "cpu"
        self.expert_fallback_reason = ""
        self.moe_device = self.expert_mode
        self.gpu_layers = placement["gpu_expert_layers"]
        self._serialize_generation = True

    def _load_prompt_cache(
        self, root: str | Path | None, model_path: str | Path
    ) -> Path | None:
        """Restore the prompt cache an earlier run saved; return where it lives.

        One directory per configuration, named by the model and a hash of the
        runtime's fingerprint, so runs that cannot share state never overwrite
        each other's files. A failure here costs the restored conversations,
        not the server, so it is reported and startup carries on.
        """
        runtime = self.v2_runtime
        if root is None or runtime is None:
            return None
        try:
            if not runtime.placement["prompt_cache_limit_bytes"]:
                log_notice("--cache-dir needs the prompt cache, which --cache off disabled")
                return None
            fingerprint = runtime.prompt_cache_fingerprint()
            digest = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:16]
            directory = Path(root).expanduser() / f"{Path(model_path).stem}-{digest}"
            started = time.perf_counter()
            entries, size = runtime.load_prompt_cache(directory, fingerprint)
        except (OSError, V2Error) as error:
            log_notice(f"prompt cache not restored: {error}")
            return None
        self._prompt_cache_fingerprint = fingerprint
        if entries:
            print(
                f"[flyweight] prompt cache: restored {entries} conversation(s), "
                f"{size / 1024**2:,.0f} MiB from {directory} "
                f"in {time.perf_counter() - started:.1f} s",
                file=sys.stderr,
            )
        return directory

    def _save_prompt_cache(self) -> None:
        directory = getattr(self, "_prompt_cache_dir", None)
        if directory is None or self.v2_runtime is None:
            return
        started = time.perf_counter()
        try:
            written = self.v2_runtime.save_prompt_cache(
                directory, self._prompt_cache_fingerprint)
        except (OSError, V2Error) as error:
            print(f"[flyweight] prompt cache not saved: {error}", file=sys.stderr)
            return
        if written:
            print(
                f"[flyweight] prompt cache: saved {written} conversation(s) to "
                f"{directory} in {time.perf_counter() - started:.1f} s",
                file=sys.stderr,
            )
        _prune_prompt_caches(directory)

    def _save_expert_profile(self) -> None:
        profile = getattr(self.v2_runtime, "expert_profile", None)
        if profile is None:
            return
        try:
            profile.save(self.v2_runtime)
        except Exception:  # noqa: BLE001 - never in the way of a shutdown
            pass

    def close(self) -> None:
        generator_close = getattr(self.generator, "close", None)
        if callable(generator_close):
            generator_close()
        # After the engine has stopped touching the runtime, before the
        # runtime goes: saving reads every slot's arena.
        self._save_prompt_cache()
        self._save_expert_profile()
        images = getattr(self, "images", None)
        if images is not None:
            images.close()
            self.images = None
        bailing = getattr(self, "bailing_runtime", None)
        if bailing is not None:
            bailing.close()
            self.bailing_runtime = None
        raon = getattr(self, "raon_runtime", None)
        if raon is not None:
            raon.close()
            self.raon_runtime = None
        inkling2 = getattr(self, "inkling2_runtime", None)
        if inkling2 is not None:
            inkling2.close()
            self.inkling2_runtime = None
        mistral5 = getattr(self, "mistral5_runtime", None)
        if mistral5 is not None:
            mistral5.close()
            self.mistral5_runtime = None
        dory2 = getattr(self, "dory2_runtime", None)
        if dory2 is not None:
            dory2.close()
            self.dory2_runtime = None
        if self.v2_runtime is not None:
            self.v2_runtime.close()
            self.v2_runtime = None
        # The tower's weights stream from it until the runtime is gone.
        vision_source = getattr(self, "_vision_source", None)
        if vision_source is not None:
            vision_source.close()
            self._vision_source = None
        self.v2_model.close()

    def health(self) -> dict[str, object]:
        # getattr rather than attribute access: tests construct this service
        # without running __init__, so the field may not exist.
        bailing = getattr(self, "bailing_runtime", None)
        if bailing is not None:
            value = super().health()
            value["execution"] = {
                "backend": "native-v2-bailingmoe3",
                "architecture": self.architecture,
                "device": "gpu" if bailing.uses_gpu else "cpu",
                "parallel_sequences": int(
                    getattr(bailing, "slot_count", 1)
                ),
            }
            return value
        raon = getattr(self, "raon_runtime", None)
        if raon is not None:
            value = super().health()
            value["execution"] = {
                "backend": "native-v2-raon1",
                "architecture": self.architecture,
                "device": "gpu" if raon.uses_gpu else "cpu",
                "expert_mode": self.expert_mode,
                "requested_expert_mode": self.requested_expert_mode,
                "moe_device": self.moe_device,
                "expert_fallback_reason": self.expert_fallback_reason,
                "gpu_layers": getattr(self, "gpu_layers", None),
                "parallel_sequences": int(
                    getattr(raon, "slot_count", 1)
                ),
            }
            return value
        inkling2 = getattr(self, "inkling2_runtime", None)
        if inkling2 is not None:
            value = super().health()
            value["execution"] = {
                "backend": "native-v2-inkling2",
                "architecture": self.architecture,
                "device": "gpu" if inkling2.uses_gpu else "cpu",
                "expert_mode": self.expert_mode,
                "requested_expert_mode": self.requested_expert_mode,
                "moe_device": self.moe_device,
                "expert_fallback_reason": self.expert_fallback_reason,
                "parallel_sequences": int(
                    getattr(inkling2, "slot_count", 1)
                ),
            }
            return value
        mistral5 = getattr(self, "mistral5_runtime", None)
        if mistral5 is not None:
            value = super().health()
            value["execution"] = {
                "backend": "native-v2-mistral5",
                "architecture": self.architecture,
                "device": "gpu" if mistral5.uses_gpu else "cpu",
                "expert_mode": self.expert_mode,
                "parallel_sequences": mistral5.slot_count,
                **mistral5.stats,
                "cache_type_k": mistral5.cache_types[0],
                "cache_type_v": mistral5.cache_types[1],
                # What the web UI reads to offer image attachments.
                "vision": self._vision_health(),
            }
            return value
        dory2 = getattr(self, "dory2_runtime", None)
        if dory2 is not None:
            value = super().health()
            value["execution"] = {
                "backend": "native-v2-dory2",
                "architecture": self.architecture,
                "device": "gpu" if dory2.uses_gpu else "cpu",
                "parallel_sequences": dory2.slot_count,
                **dory2.stats,
                "cache_type_k": dory2.cache_types[0],
                "cache_type_v": dory2.cache_types[1],
            }
            return value
        if self.v2_runtime is None:
            raise RuntimeError("native v2 service is closed")
        value = super().health()
        value["execution"] = {
            "backend": "native-v2-cpp-cuda",
            **self.v2_runtime.info,
            "expert_mode": self.expert_mode,
            "requested_expert_mode": self.requested_expert_mode,
            "expert_fallback_reason": self.expert_fallback_reason,
            "moe_device": self.moe_device,
            "mtp_drafts": self.mtp_drafts,
            "gpu_cache_mib": self.gpu_cache_mib,
            "vision": self._vision_health(),
            "images": self._images_health(),
        }
        return value

    def _images_health(self) -> dict[str, object] | None:
        images = getattr(self, "images", None)
        return images.describe() if images is not None else None

    def images_generations(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        images = getattr(self, "images", None)
        if images is None:
            return super().images_generations(payload)
        return images.generate(payload)

    def stream_images_generations(
        self, payload: Mapping[str, Any]
    ) -> Iterator[dict[str, Any] | str]:
        images = getattr(self, "images", None)
        if images is None:
            return super().stream_images_generations(payload)
        return images.stream(payload)

    def _vision_health(self) -> dict[str, object] | None:
        tokenizer = getattr(self.generator, "tokenizer", None)
        vision = getattr(tokenizer, "vision", None)
        if not vision:
            return None
        return {
            **vision,
            "image_max_tokens": getattr(tokenizer, "image_max_tokens", None),
            "remote_urls": self.image_urls != "deny",
        }

    def properties(self) -> dict[str, object]:
        value = super().properties()
        tokenizer = self.generator.tokenizer
        source = getattr(tokenizer, "chat_template_source", "fallback")
        architecture = getattr(tokenizer, "architecture", "unknown")
        value["chat_template"] = (
            "tokenizer.chat_template" if source == "gguf" else f"{architecture}-fallback"
        )
        value["chat_template_source"] = source
        value["generation_defaults_source"] = self.generation_defaults_source
        return value
