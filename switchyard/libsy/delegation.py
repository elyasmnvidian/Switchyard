# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward the original conversation to a specialist with a fixed handoff."""

from collections.abc import Iterable, Mapping
from copy import deepcopy
from typing import Any

_REASONING_TYPES = {"reasoning", "thinking", "redacted_thinking", "reasoning_text"}
_HANDOFF = (
    "You are advising the lead on the user's latest request. Use the instructions, "
    "conversation and tool results above. You have no tools. Give the lead a concise "
    "answer in plain text and leave any actions to the lead."
)


def specialist_messages(
    history: Iterable[Mapping[str, Any]], *, focus: str | None = None
) -> list[dict[str, Any]]:
    """Copy the pre-routing history in its original Chat or Responses format."""
    if focus is not None and (not isinstance(focus, str) or not focus.strip() or len(focus) > 160):
        raise ValueError("Expected a focus of 1 to 160 characters")

    messages = []
    for item in history:
        if item.get("type") in _REASONING_TYPES:
            continue
        message = deepcopy(dict(item))
        # Keep tool arguments, outputs and call IDs intact, even when a tool
        # returns data with keys like "reasoning".
        if message.get("role") == "assistant":
            for key in ("reasoning", "reasoning_content", "reasoning_details", "encrypted_content"):
                message.pop(key, None)
            if isinstance(message.get("content"), list):
                message["content"] = [
                    part for part in message["content"] if part.get("type") not in _REASONING_TYPES
                ]
            if not (
                message.get("content")
                or message.get("tool_calls")
                or message.get("function_call")
                or message.get("refusal")
                or message.get("audio")
            ):
                continue
        messages.append(message)

    instruction = _HANDOFF if focus is None else f"{_HANDOFF}\nFocus: {focus}"
    messages.append({"role": "user", "content": instruction})
    return messages


def specialist_request(request: Mapping[str, Any], *, focus: str | None = None) -> dict[str, Any]:
    """Build a tool-free request from the original Chat or Responses body.

    Use the snapshot taken before Switchyard adds its routing instructions.
    The harness selects the specialist model and supplies its client settings.
    """
    if "messages" in request:
        return {"messages": specialist_messages(request["messages"], focus=focus)}
    history = request["input"]
    if isinstance(history, str):
        history = [{"role": "user", "content": history}]
    body: dict[str, Any] = {"input": specialist_messages(history, focus=focus)}
    if "instructions" in request:
        body["instructions"] = request["instructions"]
    return body
