# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Minimal Chat Completions harness for routes.toml. Requires Python 3.11+."""

import json
import sys
import tomllib
import urllib.request
from pathlib import Path

TEAM = tomllib.loads(Path(__file__).with_name("routes.toml").read_text())["routes"]["team"]
ALLOWED = {delegate["route"] for delegate in TEAM["delegates"]}


def complete(route, messages):
    # In an existing harness, use its instrumented client here for every call.
    body = json.dumps({"model": route, "messages": messages}).encode()
    request = urllib.request.Request(
        "http://127.0.0.1:4000/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.load(response)
    print(route, result["model"], result.get("usage"), file=sys.stderr)
    return result["choices"][0]["message"]


def switchyard_delegate(route, task):
    if route not in ALLOWED or not isinstance(task, str) or not task.strip():
        raise ValueError("Invalid specialist route or task")
    reply = complete(route, [{"role": "user", "content": task}])
    if reply.get("tool_calls") or not reply.get("content"):
        raise ValueError("Expected specialist text")
    # This harness shows the work directly, so the lead can give a short review.
    print(f"[{route}] {reply['content']}")
    return json.dumps({"route": route, "output": reply["content"], "shown_to_user": True})


def run(prompt):
    history = [{"role": "user", "content": prompt}]
    for _ in range(4):
        answer = complete(TEAM["id"], history)
        history.append(answer)
        if not answer.get("tool_calls"):
            print(answer["content"])
            return
        for call in answer["tool_calls"]:
            function = call["function"]
            if function["name"] != "switchyard_delegate":
                raise ValueError("Unknown tool")
            output = switchyard_delegate(**json.loads(function["arguments"]))
            history.append({"role": "tool", "tool_call_id": call["id"], "content": output})
    raise RuntimeError("Turn limit reached")


if __name__ == "__main__":
    run(sys.argv[1])
