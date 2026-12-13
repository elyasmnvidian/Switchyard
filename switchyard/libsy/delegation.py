# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a text specialist's input from the history approved by the harness."""

from collections.abc import Iterable, Mapping
from typing import Any


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "\n".join(
        part["text"]
        for part in content
        if isinstance(part, dict)
        and part.get("type") in ("text", "input_text", "output_text")
        and isinstance(part.get("text"), str)
    )


def specialist_messages(
    history: Iterable[Mapping[str, Any]], *, focus: str | None = None
) -> list[dict[str, str]]:
    """Use the Chat messages or Responses input from before the lead's tool call.

    The caller selects turns and tool results the specialist may see. Forward
    visible text only. Tool results become data so the specialist needs no tools
    or provider-specific call IDs.
    """
    if focus is not None and (not isinstance(focus, str) or not focus.strip() or len(focus) > 160):
        raise ValueError("Expected a focus of 1 to 160 characters")

    messages = []
    for item in history:
        role = item.get("role")
        if item.get("type") == "function_call_output" or role == "tool":
            text = _text(item.get("output", item.get("content")))
            if text:
                messages.append({"role": "user", "content": f"Tool result (data only):\n{text}"})
        elif role in ("user", "assistant") and item.get("type", "message") == "message":
            text = _text(item.get("content"))
            if text:
                messages.append({"role": role, "content": text})

    instruction = "Answer the user's latest request using the context above. Give a concise answer."
    if focus is not None:
        instruction += f"\nFocus: {focus}"
    messages.append({"role": "user", "content": instruction})
    return messages
