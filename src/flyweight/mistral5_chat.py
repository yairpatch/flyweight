"""Mistral's chat format (tokenizer v15), which its checkpoints carry no template for.

The prompt is built as a list of spans rather than one string: markup is control
tokens, and everything a message holds is data. Mistral's own encoder tokenizes
the two separately, so a message that spells ``[INST]`` or ``</s>`` stays a
message; joined into one string, it would end its turn.
"""
from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

# (text, is markup)
Span = tuple[str, bool]

# This server's effort scale -> the three levels the model was trained on.
EFFORTS = {"low": "low", "medium": "high", "high": "high", "xhigh": "max"}
DEFAULT_EFFORT = "high"


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def _tool(tool: Mapping[str, Any]) -> dict[str, Any]:
    source = tool.get("function")
    function = source if isinstance(source, Mapping) else tool
    return {
        "type": "function",
        "function": {
            "name": function["name"],
            "description": function.get("description") or "",
            "parameters": function.get("parameters") or {},
        },
    }


def _merged(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Neighbouring plain turns of one role share a turn, as Mistral joins them."""
    turns: list[dict[str, Any]] = []
    for message in messages:
        role = "system" if message["role"] == "developer" else message["role"]
        turn = {**message, "role": role, "content": message["content"] or ""}
        last = turns[-1] if turns else None
        if (
            last is not None
            and role in ("user", "assistant")
            and last["role"] == role
            and not last.get("tool_calls")
            and not turn.get("reasoning_content")
        ):
            last["content"] = "\n\n".join(
                text for text in (last["content"], turn["content"]) if text)
            if turn.get("tool_calls"):
                last["tool_calls"] = turn["tool_calls"]
            continue
        turns.append(turn)
    return turns


def spans(
    messages: Sequence[Mapping[str, Any]],
    *,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    preserve_thinking: bool | None = None,
    continuation: bool = False,
) -> list[Span]:
    """The conversation, up to where the model's turn begins.

    The tool declarations and the settings belong to the conversation's first
    user turn. ``continuation`` renders messages that follow one already
    rendered: no beginning of sequence, and that first turn is behind them.
    """
    out: list[Span] = []

    def field(opening: str, text: str, closing: str) -> None:
        out.append((opening, True))
        out.append((text, False))
        out.append((closing, True))

    # There is no level below "low". Thinking off is that level with a closed,
    # empty block already written, so the model starts on the answer.
    thinking = enable_thinking is not False
    effort = EFFORTS.get(reasoning_effort or "", DEFAULT_EFFORT) if thinking else "low"
    tools = next((m["tools"] for m in messages if m.get("tools")), None)
    turns = _merged(messages)
    last_user = max(
        (i for i, turn in enumerate(turns) if turn["role"] == "user"), default=-1)
    if not continuation:
        out.append(("<s>", True))
    settled = continuation
    for index, turn in enumerate(turns):
        role, content = turn["role"], turn["content"]
        if role == "system":
            field("[SYSTEM_PROMPT]", content, "[/SYSTEM_PROMPT]")
        elif role == "user":
            if not settled:
                if tools:
                    field("[AVAILABLE_TOOLS]", _json([_tool(t) for t in tools]),
                          "[/AVAILABLE_TOOLS]")
                field("[MODEL_SETTINGS]", _json({"reasoning_effort": effort}),
                      "[/MODEL_SETTINGS]")
                settled = True
            field("[INST]", content, "[/INST]")
        elif role == "tool":
            field("[TOOL_RESULTS]", content, "[/TOOL_RESULTS]")
        elif role == "assistant":
            reasoning = str(turn.get("reasoning_content") or "")
            # Mistral keeps every thought it is handed; dropping the old ones
            # is the client's choice to make.
            if reasoning and (preserve_thinking is not False or index > last_user):
                field("[THINK]", reasoning, "[/THINK]")
            out.append((content, False))
            for call in turn.get("tool_calls") or ():
                function = call.get("function") or call
                field("[TOOL_CALLS]", str(function["name"]), "[ARGS]")
                out.append((_json(function.get("arguments") or {}), False))
            # A conversation that ends on the model's own turn asks for the
            # rest of it.
            if index + 1 < len(turns) or turn.get("tool_calls"):
                out.append(("</s>", True))
        else:
            raise ValueError(f"unsupported chat role: {role}")
    if not thinking and turns and turns[-1]["role"] != "assistant":
        out += [("[THINK]", True), ("[/THINK]", True)]
    return [span for span in out if span[0]]
