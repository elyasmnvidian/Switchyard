# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Embed Switchyard in a Chat Completions harness. Uses a local model provider."""

import asyncio
import json
import sys
import urllib.request
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from switchyard.libsy import AlgorithmFactory, Step
from switchyard.libsy.delegation import specialist_messages
from switchyard.translation import TranslationEngine

SOURCE = Path(__file__).with_name("routes.toml").read_text()
CLIENTS = tomllib.loads(SOURCE)["llm_clients"]
TEAM = AlgorithmFactory.from_toml(SOURCE).build_configured()["team"]
TARGETS = TEAM.target_models()
CODEC = TranslationEngine()


def complete(client, body):
    # Replace this function with the harness's instrumented provider client.
    request = urllib.request.Request(
        CLIENTS[client]["base_url"].rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


async def switchyard_delegate(call, allowed, history, args):
    if not isinstance(args, dict) or args.get("target") not in allowed:
        raise ValueError("Invalid specialist target")
    if args.keys() - {"target", "focus"} or not isinstance(args.get("focus", ""), str):
        raise ValueError("Invalid specialist arguments")
    target = args["target"]
    messages = specialist_messages(history, focus=args.get("focus"))
    reply = await call(target, {"messages": messages})
    if reply.get("tool_calls") or not reply.get("content"):
        raise ValueError("Expected specialist text")
    print(f"[{target}] {reply['content']}")
    return {"target": target, "output": reply["content"], "shown_to_user": True}


async def run(prompt, provider=complete):
    async def call(target, body):
        model = TARGETS[target]
        result = await asyncio.to_thread(provider, model["client"], {**body, "model": model["id"]})
        print(target, model["id"], result.get("usage"), file=sys.stderr)
        return result["choices"][0]["message"]

    history = [{"role": "user", "content": prompt}]
    for _ in range(4):
        request = CODEC.decode_request("openai_chat", {"model": "team", "messages": history})
        step = await anext(TEAM.run_stream(request["request"]))
        if not isinstance(step, Step.Done):
            raise RuntimeError("Delegation should select the lead without a model call")
        outcome = step.outcome
        body = CODEC.encode_request("openai_chat", outcome.request)["body"]
        allowed = next(
            tool["function"]["parameters"]["properties"]["target"]["enum"]
            for tool in body["tools"]
            if tool["function"]["name"] == "switchyard_delegate"
        )
        answer = await call(outcome.selected_model_ids[0], body)
        if not answer.get("tool_calls"):
            return answer["content"]
        # Sibling calls share the same history, without pending calls or partial results.
        results = []
        for tool in answer["tool_calls"]:
            function = tool["function"]
            if function["name"] != "switchyard_delegate":
                raise ValueError("Unknown tool")
            args = json.loads(function["arguments"])
            output = await switchyard_delegate(call, allowed, history, args)
            results.append(
                {"role": "tool", "tool_call_id": tool["id"], "content": json.dumps(output)}
            )
        history.extend([answer, *results])
    raise RuntimeError("Turn limit reached")


if __name__ == "__main__":
    print(asyncio.run(run(sys.argv[1])))
