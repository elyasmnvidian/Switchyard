# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fork a conversation for a specialist and validate its explicit handback."""

from collections.abc import Iterable, Mapping
from copy import deepcopy
from typing import Any

_REASONING_TYPES = {"reasoning", "thinking", "redacted_thinking", "reasoning_text"}
HANDBACK = "switchyard_handback"
_STATUSES = ("completed", "blocked", "needs_review")
_HANDOFF = (
    "You are the specialist. Work on the assignment below using the shared history "
    "and the tools available to you. Put the work itself in your messages or tool actions. "
    "When finished, blocked, or ready for review, call switchyard_handback alone. "
    "Plain text does not return control. Briefly summarize the outcome and any issues. "
    "The lead receives all your turns, so do not repeat the work in the summary."
)


def _handback_tool() -> dict[str, Any]:
    return {
        "name": HANDBACK,
        "description": "Return control to the lead with a short outcome or blocker.",
        "parameters": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": list(_STATUSES)},
                "summary": {"type": "string", "minLength": 1},
            },
            "required": ["status", "summary"],
            "additionalProperties": False,
        },
    }


def validate_handback(args: Any) -> None:
    """Check the decoded handback before ending the specialist loop."""
    if not (
        isinstance(args, dict)
        and args.keys() == {"status", "summary"}
        and args["status"] in _STATUSES
        and isinstance(args["summary"], str)
        and args["summary"].strip()
    ):
        raise ValueError("Invalid handback status or summary")


def visible_history(history: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Copy visible turns across model boundaries without forwarding private reasoning."""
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

    return messages


def specialist_messages(
    history: Iterable[Mapping[str, Any]], *, assignment: str
) -> list[dict[str, Any]]:
    """Append the lead's objective to a copy of the pre-routing history."""
    if not isinstance(assignment, str) or not assignment.strip():
        raise ValueError("Expected a nonempty assignment")
    messages = visible_history(history)
    messages.append({"role": "user", "content": f"{_HANDOFF}\nAssignment: {assignment}"})
    return messages


def specialist_request(
    request: Mapping[str, Any],
    *,
    assignment: str,
    tools: Iterable[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Fork a Chat or Responses request with explicitly authorized tools plus handback.

    Pass the full snapshot from before routing. The host supplies work tools in
    the same wire format and selects the specialist's own client and settings.
    """
    chat = "messages" in request
    key = "messages" if chat else "input"
    history = request[key]
    if isinstance(history, str):
        history = [{"role": "user", "content": history}]
    definitions = []
    for tool in tools:
        definition = tool.get("function") if chat else tool
        if tool.get("type") != "function" or not definition or not definition.get("name"):
            raise ValueError("Expected a function tool in the request format")
        if definition["name"] not in {"switchyard_delegate", HANDBACK}:
            definitions.append(deepcopy(dict(tool)))
    handback = _handback_tool()
    definitions.append(
        {"type": "function", "function": handback} if chat else {"type": "function", **handback}
    )
    body: dict[str, Any] = {
        key: specialist_messages(history, assignment=assignment),
        "tools": definitions,
    }
    if not chat and "instructions" in request:
        body["instructions"] = request["instructions"]
    return body
