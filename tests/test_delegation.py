# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the embedded harness with a recording provider."""

import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest import IsolatedAsyncioTestCase

from examples.delegation.harness import run


def tool_call(target):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "switchyard_delegate",
                    "arguments": json.dumps({"target": target, "task": "Translate hello"}),
                },
            }
        ],
    }


class DelegationTest(IsolatedAsyncioTestCase):
    async def test_harness_owns_history_and_usage(self):
        calls = []
        replies = iter([tool_call("translator"), {"content": "Hola"}, {"content": "Checked."}])

        def provider(client, body):
            calls.append((client, body))
            return {"choices": [{"message": next(replies)}], "usage": {"total_tokens": len(calls)}}

        usage, output = StringIO(), StringIO()
        with redirect_stderr(usage), redirect_stdout(output):
            self.assertEqual(await run("Translate hello", provider), "Checked.")
        self.assertEqual([client for client, _ in calls], ["local"] * 3)
        self.assertEqual([body["model"] for _, body in calls], ["frontier", "small", "frontier"])
        self.assertEqual(len(usage.getvalue().splitlines()), 3)
        self.assertEqual(output.getvalue().strip(), "[translator] Hola")
        self.assertEqual(
            calls[1][1],
            {"model": "small", "messages": [{"role": "user", "content": "Translate hello"}]},
        )
        history = calls[2][1]["messages"]
        self.assertIn("material errors", history[0]["content"])
        self.assertEqual(history[-2]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(history[-1]["tool_call_id"], "call_1")
        self.assertEqual(json.loads(history[-1]["content"])["output"], "Hola")

    async def test_model_cannot_select_an_unadvertised_target(self):
        def provider(client, body):
            return {"choices": [{"message": tool_call("lead")}]}

        with self.assertRaisesRegex(ValueError, "Invalid specialist"):
            await run("Translate hello", provider)
