# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the embedded harness with a recording provider."""

import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest import IsolatedAsyncioTestCase

from examples.delegation.harness import CODEC, TEAM, run
from switchyard.libsy.delegation import specialist_request


def tool_call(target, **extra):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "switchyard_delegate",
                    "arguments": json.dumps({"target": target, **extra}),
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
        schema = calls[0][1]["tools"][0]["function"]["parameters"]
        self.assertEqual(schema["required"], ["target"])
        self.assertNotIn("task", schema["properties"])
        specialist = calls[1][1]
        self.assertEqual(set(specialist), {"model", "messages"})
        original, handoff = specialist["messages"]
        self.assertEqual(original, {"role": "user", "content": "Translate hello"})
        self.assertIn("latest request", handoff["content"])
        history = calls[2][1]["messages"]
        self.assertIn("material errors", history[0]["content"])
        self.assertEqual(history[-2]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(history[-1]["tool_call_id"], "call_1")
        self.assertEqual(json.loads(history[-1]["content"])["output"], "Hola")
        self.assertNotIn(handoff, history)

    async def test_responses_allows_target_only(self):
        body = {"model": "team", "input": [{"role": "user", "content": "Translate hello"}]}
        request = CODEC.decode_request("openai_responses", body)["request"]
        step = await anext(TEAM.run_stream(request))
        routed = CODEC.encode_request("openai_responses", step.outcome.request)["body"]
        (tool,) = routed["tools"]
        self.assertEqual(tool["name"], "switchyard_delegate")
        self.assertEqual(tool["parameters"]["required"], ["target"])
        self.assertIs(tool["strict"], False)

    async def test_sibling_calls_share_the_original_context(self):
        answer = tool_call("translator")
        second = tool_call("translator", focus="Use formal Spanish")["tool_calls"][0]
        second["id"] = "call_2"
        answer["tool_calls"].append(second)
        calls = []
        replies = iter([answer, {"content": "Hola"}, {"content": "Buenas"}, {"content": "Done"}])

        def provider(client, body):
            calls.append(body["messages"])
            return {"choices": [{"message": next(replies)}]}

        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            await run("Translate hello", provider)
        self.assertEqual(calls[1][:-1], calls[2][:-1])
        self.assertTrue(calls[2][-1]["content"].endswith("Use formal Spanish"))
        self.assertEqual([m["tool_call_id"] for m in calls[3][-2:]], ["call_1", "call_2"])

    async def test_chat_forwards_original_instructions_and_completed_tool_calls(self):
        call = {
            "type": "function",
            "id": "read_1",
            "function": {"name": "read_file", "arguments": '{"path":"lib.py"}'},
        }
        history = [
            {"role": "system", "content": "You are a programmer."},
            {"role": "developer", "content": "Change one line."},
            {"role": "user", "content": "Fix the sign."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [call],
                "reasoning_content": "private",
                "reasoning_details": [{"text": "private"}],
            },
            {"role": "tool", "tool_call_id": "read_1", "content": "return a - b"},
        ]
        original = json.dumps(history)
        calls = []
        replies = iter([tool_call("translator"), {"content": "Use +."}, {"content": "Done"}])

        def provider(client, body):
            calls.append(body)
            return {"choices": [{"message": next(replies)}]}

        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            await run(history, provider)
        self.assertEqual(json.dumps(history), original)
        specialist = calls[1]
        self.assertEqual(set(specialist), {"model", "messages"})
        self.assertEqual(
            specialist["messages"][:-1],
            [
                *history[:3],
                {"role": "assistant", "content": None, "tool_calls": [call]},
                history[4],
            ],
        )
        self.assertIn("no tools", specialist["messages"][-1]["content"])
        self.assertNotIn("switchyard_delegate", json.dumps(specialist))

    def test_responses_preserves_native_items_and_top_level_instructions(self):
        history = [
            {"role": "developer", "content": "Check all edge cases."},
            {"role": "user", "content": [{"type": "input_text", "text": "Fix one line."}]},
            {"type": "reasoning", "encrypted_content": "private state"},
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Reading the file."}],
            },
            {
                "type": "function_call",
                "call_id": "a",
                "name": "read_file",
                "arguments": '{"path":"lib.py"}',
            },
            {"type": "function_call_output", "call_id": "a", "output": "return a - b"},
        ]
        request = {
            "instructions": "Preserve formatting.",
            "input": history,
            "tools": [{"type": "function", "name": "switchyard_delegate"}],
            "model": "lead",
            "previous_response_id": "lead-only",
        }
        body = specialist_request(request, focus="Check the sign")
        self.assertEqual(set(body), {"instructions", "input"})
        self.assertEqual(body["instructions"], request["instructions"])
        self.assertEqual(body["input"][:-1], history[:2] + history[3:])
        self.assertTrue(body["input"][-1]["content"].endswith("Check the sign"))
        self.assertNotIn("private", json.dumps(body))
        body["input"][1]["content"][0]["text"] = "edited"
        self.assertEqual(history[1]["content"][0]["text"], "Fix one line.")

    def test_responses_string_input_and_chat_reasoning_blocks(self):
        body = specialist_request({"input": "Translate hello"})
        self.assertEqual(body["input"][0], {"role": "user", "content": "Translate hello"})
        visible = {"type": "text", "text": "Reading the file."}
        history = [
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "private"}]},
            {"role": "assistant", "content": [{"type": "reasoning", "text": "private"}, visible]},
        ]
        messages = specialist_request({"messages": history})["messages"]
        self.assertEqual(messages[:-1], [{"role": "assistant", "content": [visible]}])

    async def test_rejects_task_copies_and_invalid_focus_before_calling_specialist(self):
        for args in (
            {"task": "Repeat the prompt"},
            {"focus": None},
            {"focus": " "},
            {"focus": "x" * 161},
        ):

            def provider(client, body, args=args):
                self.assertEqual(body["model"], "frontier")
                return {"choices": [{"message": tool_call("translator", **args)}]}

            with self.subTest(args=args), self.assertRaises(ValueError):
                await run("Translate hello", provider)

    async def test_model_cannot_select_an_unadvertised_target(self):
        def provider(client, body):
            return {"choices": [{"message": tool_call("lead")}]}

        with self.assertRaisesRegex(ValueError, "Invalid specialist"):
            await run("Translate hello", provider)
