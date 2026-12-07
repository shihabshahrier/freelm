"""The OpenAI Responses endpoint (`POST /v1/responses`) and `freelm codex`.

Translation is tested as pure functions; the routes run on a real localhost
socket with upstream providers mocked by respx, as in test_messages.py.
"""
import json
import os
import stat
import sys
import threading
import urllib.error
import urllib.request
from types import SimpleNamespace

import httpx
import pytest
import respx

from conftest import ok_payload
from freelm import AsyncFreeLLM, Groq, OpenRouter
from freelm import responses_compat as rc
from freelm._cli import main
from freelm._launch import launch_prefix
from freelm._types import ChatResponse, Choice, Message, Usage
from freelm.codex_cli import TOKEN_VAR, codex_config, codex_env, run_codex
from freelm.errors import AuthError, BadRequest, ModelNotFound, NoProvidersAvailable, ProviderError, RateLimited
from freelm.server import make_server

OR_URL = "https://openrouter.ai/api/v1/chat/completions"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

EXEC = {"type": "function", "name": "exec_command", "description": "Run a command", "strict": False,
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}
AGENTS = {"type": "namespace", "name": "multi_agent_v1", "description": "Sub-agents.", "tools": [
    {"type": "function", "name": "spawn_agent", "description": "Start one", "parameters": {"type": "object"}},
    {"type": "function", "name": "exec_command", "description": "A clash with the top-level name",
     "parameters": {"type": "object"}}]}
PATCH = {"type": "custom", "name": "apply_patch", "description": "Edit files.",
         "format": {"type": "grammar", "syntax": "lark", "definition": "start: begin_patch hunk+ end_patch"}}


def _user(text):
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


# -- request translation ------------------------------------------------------------

def test_request_from_a_plain_string():
    messages, kw, table = rc.to_chat_request({"model": "gpt-5", "input": "ping", "instructions": "Be brief.",
                                              "max_output_tokens": 64000, "temperature": 0.2, "top_p": 0.9,
                                              "reasoning": {"effort": "high"}, "store": False})
    assert messages == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "ping"}]
    assert kw == {"max_tokens": rc.DEFAULT_MAX_OUTPUT, "temperature": 0.2, "top_p": 0.9} and table == {}
    assert rc.to_chat_request({"input": "x", "max_output_tokens": 50})[1] == {"max_tokens": 50}
    assert rc.to_chat_request({"input": "x", "max_output_tokens": 64000}, max_output=None)[1] == {"max_tokens": 64000}


def test_request_the_way_codex_opens_a_conversation():
    """Two developer messages, then its context and the prompt as two user turns."""
    body = {"input": [
        {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "You are Codex."}]},
        {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Skills: none."}]},
        _user("<environment_context>cwd</environment_context>"),
        _user("say ok"),
        {"type": "reasoning", "summary": [], "encrypted_content": "gAAAA"},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]},
        {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Approvals changed."}]},
        {"role": "user", "content": "and again"},
    ]}
    picture = [{"type": "input_image", "image_url": "data:image/png;base64,AAAA"}]
    # an item with nothing a chat model can be sent leaves no empty message behind
    body["input"][:0] = [{"type": "message", "role": "developer", "content": picture}]
    body["input"].insert(6, {"type": "message", "role": "assistant", "content": picture})
    messages, kw, _ = rc.to_chat_request(body)
    assert messages == [
        {"role": "system", "content": "You are Codex.\n\nSkills: none."},
        {"role": "user", "content": "<environment_context>cwd</environment_context>\n\nsay ok"},
        {"role": "assistant", "content": "ok"},
        # many chat templates take a system message only first
        {"role": "user", "content": "<system>\nApprovals changed.\n</system>\n\nand again"},
    ]
    assert kw == {}


def test_request_tool_round_trip():
    body = {"tools": [EXEC, AGENTS, PATCH, {"type": "web_search", "external_web_access": False}],
            "tool_choice": "auto", "parallel_tool_calls": True,
            "input": [
                _user("go"),
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "On it."}]},
                {"type": "function_call", "call_id": "c1", "name": "exec_command", "arguments": '{"cmd": "ls"}'},
                {"type": "function_call", "call_id": "c2", "name": "spawn_agent", "namespace": "multi_agent_v1",
                 "arguments": ""},
                {"type": "function_call_output", "call_id": "c1", "output": "a.txt"},
                {"type": "function_call_output", "call_id": "c2", "output": [
                    {"type": "input_text", "text": "started"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}]},
                {"type": "custom_tool_call", "call_id": "c3", "name": "apply_patch", "input": "*** Begin Patch"},
                {"type": "custom_tool_call_output", "call_id": "c3", "output": ""},
            ]}
    messages, kw, table = rc.to_chat_request(body)
    assert [t["function"]["name"] for t in kw["tools"]] == [
        "exec_command", "multi_agent_v1__spawn_agent", "multi_agent_v1__exec_command", "apply_patch"]
    assert table["multi_agent_v1__spawn_agent"] == ("function_call", "spawn_agent", "multi_agent_v1")
    assert table["apply_patch"] == ("custom_tool_call", "apply_patch", None)
    patch = kw["tools"][3]["function"]
    assert patch["parameters"]["required"] == ["input"] and "start: begin_patch" in patch["description"]
    assert "tool_choice" not in kw and "parallel_tool_calls" not in kw  # the defaults are not sent upstream
    assert messages[1] == {"role": "assistant", "content": "On it.", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "exec_command", "arguments": '{"cmd": "ls"}'}},
        {"id": "c2", "type": "function", "function": {"name": "multi_agent_v1__spawn_agent", "arguments": "{}"}}]}
    assert messages[2] == {"role": "tool", "tool_call_id": "c1", "content": "a.txt"}
    assert messages[3] == {"role": "tool", "tool_call_id": "c2", "content": "started"}
    # the picture a tool returned rides in a user turn, after the results it must not split
    assert messages[4] == {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}
    assert messages[5] == {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c3", "type": "function",
         "function": {"name": "apply_patch", "arguments": '{"input": "*** Begin Patch"}'}}]}
    assert messages[6] == {"role": "tool", "tool_call_id": "c3", "content": "(no output)"}


def test_request_tools_declared_later_and_in_the_chat_shape():
    body = {"tools": [{"type": "function", "function": {"name": "a", "parameters": {"type": "object"}}}],
            "input": [_user("x"), {"type": "additional_tools", "role": "developer", "tools": [EXEC]}]}
    messages, kw, _ = rc.to_chat_request(body)
    assert [t["function"]["name"] for t in kw["tools"]] == ["a", "exec_command"] and len(messages) == 1
    # the same tool declared in both places is offered once
    twice = {"tools": [AGENTS], "input": [_user("x"), {"type": "additional_tools", "tools": [AGENTS, EXEC]}]}
    assert [t["function"]["name"] for t in rc.to_chat_request(twice)[1]["tools"]] == [
        "multi_agent_v1__spawn_agent", "multi_agent_v1__exec_command", "exec_command"]
    long = {"type": "namespace", "name": "n" * 60, "tools": [{"type": "function", "name": "tool"}]}
    assert [t["function"]["name"] for t in rc.to_chat_request({"input": "x", "tools": [long]})[1]["tools"]] == ["tool"]


@pytest.mark.parametrize("choice,want", [
    ("required", "required"), ("none", "none"), ("auto", None),
    ({"type": "function", "name": "exec_command"}, {"type": "function", "function": {"name": "exec_command"}}),
    ({"type": "function", "name": "spawn_agent", "namespace": "multi_agent_v1"},
     {"type": "function", "function": {"name": "multi_agent_v1__spawn_agent"}}),
    ({"type": "custom", "name": "apply_patch"}, {"type": "function", "function": {"name": "apply_patch"}}),
    ({"type": "function", "function": {"name": "exec_command"}},
     {"type": "function", "function": {"name": "exec_command"}}),
    ({"type": "function", "name": "nope"}, None), ({"type": "web_search"}, None),
])
def test_request_tool_choice(choice, want):
    kw = rc.to_chat_request({"input": "x", "tools": [EXEC, AGENTS, PATCH], "tool_choice": choice,
                             "parallel_tool_calls": False})[1]
    assert kw.get("tool_choice") == want and kw["parallel_tool_calls"] is False


def test_request_structured_output_and_attachments():
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    kw = rc.to_chat_request({"input": "x", "text": {"format": {"type": "json_schema", "name": "verdict",
                                                              "schema": schema, "strict": True}}})[1]
    assert kw["response_format"] == {"type": "json_schema",
                                     "json_schema": {"name": "verdict", "schema": schema, "strict": True}}
    assert rc.to_chat_request({"input": "x", "text": {"format": {"type": "json_object"}}})[1]["response_format"] == {
        "type": "json_object"}
    assert "response_format" not in rc.to_chat_request({"input": "x", "text": {"format": {"type": "text"}}})[1]
    messages, _, _ = rc.to_chat_request({"input": [{"role": "user", "content": [
        {"type": "input_text", "text": "see"}, {"type": "input_image", "image_url": "https://x/y.png"},
        {"type": "input_image", "file_id": "file_1"}, {"type": "input_file", "file_id": "file_2"}]}]})
    assert messages[0]["content"] == [
        {"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": "https://x/y.png"}},
        {"type": "text", "text": rc._NO_FILE}]


@pytest.mark.parametrize("body", [
    {}, {"input": []}, {"input": 5}, {"input": ["text"]}, {"input": [{"role": "robot", "content": "x"}]},
    {"input": [{"type": "reasoning", "summary": []}]}, {"input": "hi", "previous_response_id": "resp_1"},
])
def test_request_rejects_what_it_cannot_translate(body):
    with pytest.raises(rc.InvalidRequest):
        rc.to_chat_request(body)


def test_estimate_tokens_ignores_image_bytes():
    small = rc.estimate_tokens({"input": "x" * 350})
    assert 90 <= small <= 110
    image = {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "A" * 400000}]}]}
    assert rc.estimate_tokens(image) < 2000


# -- response translation ------------------------------------------------------------

def _resp(content=None, tool_calls=None, finish="stop", usage=None):
    return ChatResponse(id="x", model="m", provider="p", usage=Usage.from_dict(usage), latency_ms=1.0, raw={},
                        choices=[Choice(index=0, finish_reason=finish,
                                        message=Message(role="assistant", content=content, tool_calls=tool_calls))])


def test_response_from_chat_text():
    body = {"model": "gpt-5", "input": "x", "instructions": "Be brief.", "tools": [EXEC], "metadata": {"k": "v"}}
    out = rc.response_from_chat(_resp("hello", usage={"prompt_tokens": 7, "completion_tokens": 2}), body, "gpt-5", {})
    assert out["id"].startswith("resp_") and out["object"] == "response" and out["status"] == "completed"
    assert out["model"] == "gpt-5" and out["instructions"] == "Be brief." and out["metadata"] == {"k": "v"}
    assert out["tools"] == [] and out["error"] is None and out["incomplete_details"] is None
    (item,) = out["output"]
    assert item["id"].startswith("msg_") and item["role"] == "assistant" and item["status"] == "completed"
    assert item["content"] == [{"type": "output_text", "text": "hello", "annotations": [], "logprobs": []}]
    assert out["usage"] == {"input_tokens": 7, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 2,
                            "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 9}
    assert rc.response_from_chat(_resp("x"), body, "m", {}, input_estimate=40)["usage"]["input_tokens"] == 40
    cut = rc.response_from_chat(_resp("half a sen", finish="length"), body, "m", {})
    assert cut["status"] == "incomplete" and cut["incomplete_details"] == {"reason": "max_output_tokens"}
    assert cut["output"][0]["status"] == "incomplete"


def test_response_from_chat_tool_calls():
    table = rc.to_chat_request({"input": "x", "tools": [EXEC, AGENTS, PATCH]})[2]
    calls = [{"id": "call_1", "type": "function", "function": {"name": "exec_command", "arguments": '{"cmd": "ls"}'}},
             {"type": "function", "function": {"name": "multi_agent_v1__spawn_agent", "arguments": '{"task": '}},
             {"id": "call_3", "type": "function", "function": {"name": "apply_patch",
                                                               "arguments": '{"input": "*** Begin Patch"}'}},
             {"id": "call_4", "type": "function", "function": {"name": ""}}]
    out = rc.response_from_chat(_resp("Running.", calls + ["not a call"], finish="tool_calls"), {"input": "x"},
                                "m", table)
    message, run, spawn, patch = out["output"]
    assert out["status"] == "completed"
    assert message["type"] == "message"
    assert run["type"] == "function_call" and run["id"].startswith("fc_") and run["call_id"] == "call_1"
    assert run["name"] == "exec_command" and json.loads(run["arguments"]) == {"cmd": "ls"} and "namespace" not in run
    # broken JSON from the model becomes {}; the namespace Codex declared comes back with the bare name
    assert spawn["name"] == "spawn_agent" and spawn["namespace"] == "multi_agent_v1" and spawn["arguments"] == "{}"
    assert spawn["call_id"].startswith("call_")
    assert patch == {"id": patch["id"], "type": "custom_tool_call", "status": "completed", "call_id": "call_3",
                     "name": "apply_patch", "input": "*** Begin Patch"}


def test_a_call_cut_off_by_the_output_limit_is_not_passed_on():
    table = rc.to_chat_request({"input": "x", "tools": [EXEC, PATCH]})[2]
    whole = {"id": "c1", "type": "function", "function": {"name": "exec_command", "arguments": '{"cmd": "ls"}'}}
    half = {"id": "c2", "type": "function", "function": {"name": "apply_patch", "arguments": '{"input": "*** Beg'}}
    # every call arrived whole: the limit cost nothing
    out = rc.response_from_chat(_resp("Running.", [whole], finish="length"), {"input": "x"}, "m", table)
    assert out["status"] == "completed" and [i["type"] for i in out["output"]] == ["message", "function_call"]
    # the last one did not: sending it as {} would have the client run what the model never finished
    out = rc.response_from_chat(_resp("Running.", [whole, half], finish="length"), {"input": "x"}, "m", table)
    assert out["status"] == "incomplete" and out["incomplete_details"] == {"reason": "max_output_tokens"}
    assert [(i["type"], i["status"]) for i in out["output"]] == [("message", "incomplete"),
                                                                 ("function_call", "completed")]
    s = rc.ResponseStream({"input": "x"}, "m", table)
    s.start()
    s.feed(_chunk({"tool_calls": [{"index": 0, "id": "c2", "function": {"name": "apply_patch",
                                                                      "arguments": '{"input": "*** Beg'}}]},
                  finish="length"))
    (last,) = s.finish()
    assert last["type"] == "response.incomplete" and last["response"]["output"] == []
    # cut before a free-text call's first character: its input is never empty, so it is lost too
    for name, status in (("apply_patch", "incomplete"), ("exec_command", "completed")):
        bare = {"id": "c3", "type": "function", "function": {"name": name, "arguments": ""}}
        assert rc.response_from_chat(_resp(None, [bare], finish="length"), {"input": "x"}, "m", table)[
            "status"] == status
    # the same broken arguments on an ordinary stop are the model's mistake: {} lets the client say so
    out = rc.response_from_chat(_resp(None, [half], finish="tool_calls"), {"input": "x"}, "m", table)
    assert out["status"] == "completed" and out["output"][0]["type"] == "custom_tool_call"
    assert out["output"][0]["input"] == ""  # broken JSON is not the free text the model meant


def test_free_text_and_multi_line_arguments_survive():
    table = rc.to_chat_request({"input": "x", "tools": [EXEC, PATCH]})[2]

    def item(name, arguments):
        call = {"id": "c", "type": "function", "function": {"name": name, "arguments": arguments}}
        return rc.response_from_chat(_resp(None, [call], finish="tool_calls"), {"input": "x"}, "m", table)["output"][0]

    # a real newline inside a JSON string: read as written, not thrown away
    assert json.loads(item("exec_command", '{"cmd": "echo a\necho b"}')["arguments"]) == {"cmd": "echo a\necho b"}
    assert item("apply_patch", '{"input": "*** Begin Patch\n*** End Patch"}')["input"] == (
        "*** Begin Patch\n*** End Patch")
    # the model wrote the patch itself, with no JSON around it
    assert item("apply_patch", "*** Begin Patch\n*** End Patch")["input"] == "*** Begin Patch\n*** End Patch"
    assert item("apply_patch", '{"other": 1}')["input"] == ""


def test_a_provider_reply_that_is_not_what_it_should_be():
    table = rc.to_chat_request({"input": "x", "tools": [EXEC]})[2]

    def arguments(text):
        call = {"id": "c", "type": "function", "function": {"name": "exec_command", "arguments": text}}
        out = rc.response_from_chat(_resp(None, [call], finish="tool_calls"), {"input": "x"}, "m", table)
        return out["output"][0]["arguments"]

    # tool_calls that is no list at all
    assert [i["type"] for i in rc.response_from_chat(_resp("hi", 5), {"input": "x"}, "m", table)["output"]] == [
        "message"]
    # Python reads NaN and would write it back as JSON no client can parse
    assert arguments('{"x": NaN, "y": Infinity}') == "{}"
    # nested deeper than any tool's arguments are (old Pythons refuse to parse it, new ones to write it)
    assert arguments('{"a": ' + "[" * 100000 + "]" * 100000 + "}") == "{}"
    assert arguments('{"a": ' + "[" * 5000 + "]" * 5000 + "}") == "{}"
    assert arguments('{"a": ' + "[" * 50 + "]" * 50 + "}") != "{}"


def _chunk(delta=None, finish=None, usage=None):
    c = {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}
    if usage:
        c["usage"] = usage
    return c


def test_stream_text():
    s = rc.ResponseStream({"input": "x"}, "gpt-5", {}, input_estimate=11)
    events = s.start() + s.feed(_chunk({"role": "assistant"})) + s.feed(_chunk({"content": "Hel"}))
    events += s.feed(_chunk({"content": "lo"}, finish="stop")) + s.feed({"choices": [], "usage": {"completion_tokens": 4}})
    events += s.finish()
    assert [e["type"] for e in events] == [
        "response.created", "response.in_progress", "response.output_item.added", "response.content_part.added",
        "response.output_text.delta", "response.output_text.delta", "response.output_text.done",
        "response.content_part.done", "response.output_item.done", "response.completed"]
    assert [e["sequence_number"] for e in events] == list(range(10))
    assert events[0]["response"]["status"] == "in_progress" and events[0]["response"]["output"] == []
    item_id = events[2]["item"]["id"]
    assert events[2]["item"]["content"] == [] and events[2]["output_index"] == 0
    assert all(e["item_id"] == item_id for e in events[3:8])
    assert [e["delta"] for e in events[4:6]] == ["Hel", "lo"] and events[6]["text"] == "Hello"
    done = events[-1]["response"]
    assert done["status"] == "completed" and done["id"] == events[0]["response"]["id"]
    assert done["output"] == [events[8]["item"]] and done["output"][0]["content"][0]["text"] == "Hello"
    assert done["usage"]["input_tokens"] == 11 and done["usage"]["output_tokens"] == 4

    cut = rc.ResponseStream({"input": "x"}, "m", {})
    last = (cut.start() + cut.feed(_chunk({"content": "half"}, finish="length")) + cut.finish())[-1]
    assert last["type"] == "response.incomplete" and last["response"]["output"][0]["status"] == "incomplete"
    assert last["response"]["incomplete_details"] == {"reason": "max_output_tokens"}


def test_stream_tool_calls_are_sent_whole():
    table = rc.to_chat_request({"input": "x", "tools": [EXEC, PATCH]})[2]
    s = rc.ResponseStream({"input": "x"}, "m", table)
    events = s.start() + s.feed(_chunk({"content": "On it."}))
    held = s.feed(_chunk({"tool_calls": [{"index": 0, "id": "call_9", "function": {"name": "exec_command",
                                                                                 "arguments": '{"cmd":'}}]}))
    held += s.feed(_chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"ls"}'}},
                                          {"index": 1, "id": "call_10", "function": {
                                              "name": "apply_patch", "arguments": '{"input": "*** Begin"}'}}]},
                          finish="tool_calls"))
    assert held == []  # nothing reaches the client until the arguments are whole
    events += s.finish()
    kinds = [e["type"] for e in events]
    assert kinds[5:] == [
        "response.output_text.done", "response.content_part.done", "response.output_item.done",
        "response.output_item.added", "response.function_call_arguments.delta",
        "response.function_call_arguments.done", "response.output_item.done",
        "response.output_item.added", "response.custom_tool_call_input.delta",
        "response.custom_tool_call_input.done", "response.output_item.done", "response.completed"]
    added, done = events[8], events[11]
    assert added["output_index"] == 1 and added["item"]["arguments"] == "" and added["item"]["status"] == "in_progress"
    assert done["item"]["call_id"] == "call_9" and json.loads(done["item"]["arguments"]) == {"cmd": "ls"}
    assert events[15]["item"]["type"] == "custom_tool_call" and events[15]["item"]["input"] == "*** Begin"
    assert [i["type"] for i in events[-1]["response"]["output"]] == ["message", "function_call", "custom_tool_call"]


def test_stream_says_it_is_alive_while_nothing_can_be_shown():
    s = rc.ResponseStream({"input": "x"}, "m", {})
    s.start()
    quiet = [e for _ in range(rc._PING_EVERY * 2) for e in s.feed(_chunk({"reasoning_content": "hmm"}))]
    assert [e["type"] for e in quiet] == ["response.in_progress", "response.in_progress"]
    assert quiet[0]["response"]["status"] == "in_progress"
    assert [e["sequence_number"] for e in quiet] == [2, 3]


def test_stream_reports_a_late_failure():
    s = rc.ResponseStream({"input": "x"}, "m", {})
    events = s.start() + s.feed(_chunk({"content": "par"})) + s.fail(ProviderError("groq", 502, "upstream died"))
    assert [e["type"] for e in events][-4:] == ["response.output_text.done", "response.content_part.done",
                                                "response.output_item.done", "response.failed"]
    failed = events[-1]["response"]
    assert failed["status"] == "failed" and failed["error"]["code"] == "provider_error"
    assert "upstream died" in failed["error"]["message"]


_CAND = SimpleNamespace(provider=SimpleNamespace(name="groq"), model="m")


def test_error_mapping():
    def code(e):
        status, body = rc.error_for(e)
        return status, body["error"]["type"], body["error"]["code"]

    assert code(rc.InvalidRequest("bad")) == (400, "invalid_request_error", None)
    assert code(BadRequest("p", 422, "nope")) == (400, "invalid_request_error", "rejected_by_providers")
    # every free provider busy: the code Codex waits on and retries
    assert code(NoProvidersAvailable([], ["groq: cooling down"])) == (503, "server_error", "server_is_overloaded")
    assert code(NoProvidersAvailable([(_CAND, RateLimited("groq", 429, "slow"))])) == (
        503, "server_error", "server_is_overloaded")
    assert code(ProviderError("p", 500, "boom")) == (502, "server_error", "provider_error")
    status, body = rc.error_for(KeyError("secret detail"))
    assert status == 500 and body["error"]["message"] == "internal error: KeyError"


def test_errors_a_retry_cannot_fix_are_not_503():
    refused = NoProvidersAvailable([(_CAND, AuthError("groq", 401, "bad key"))], ["groq: disabled (auth 401)"])
    assert rc.error_for(refused)[0] == 401 and rc.error_for(refused)[1]["error"]["code"] == "invalid_api_key"
    big = NoProvidersAvailable([(_CAND, ModelNotFound("groq", 413, "Request too large ... tokens per minute")),
                                (_CAND, ModelNotFound("zai", 400, "maximum context length is 8192"))])
    status, body = rc.error_for(big)
    # the code Codex answers by compacting the conversation, or by saying the thread is full
    assert status == 400 and body["error"]["code"] == "context_length_exceeded"
    for attempts in (refused.attempts, big.attempts):
        assert rc.error_for(NoProvidersAvailable(attempts, ["google: cooling down ~20s"]))[0] == 503
    mixed = NoProvidersAvailable(big.attempts + [(_CAND, RateLimited("google", 429, "slow down"))])
    assert rc.error_for(mixed)[0] == 503


# -- the routes ------------------------------------------------------------------------

@pytest.fixture
def server():
    started = []

    def start(providers, **kw):
        srv = make_server(AsyncFreeLLM(providers), port=0, **kw)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        started.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}"

    yield start
    for srv in started:
        srv.shutdown()
        srv.server_close()


def _req(url, body=None, headers=None, method=None):
    data = json.dumps(body).encode() if body is not None else None
    h = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=h, method=method or ("POST" if data else "GET"))
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, dict(r.headers), r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read().decode()


def _events(text):
    out = []
    for block in text.strip().split("\n\n"):
        lines = block.split("\n")
        assert lines[0].startswith("event: ") and lines[1].startswith("data: ")
        data = json.loads(lines[1][6:])
        assert data["type"] == lines[0][7:]
        out.append(data)
    return out


@respx.mock
def test_responses_json(server):
    route = respx.post(OR_URL).mock(return_value=httpx.Response(200, json=ok_payload("pong", model="free-x")))
    base = server([OpenRouter("k", discover=False)])
    status, headers, text = _req(base + "/v1/responses", {"model": "gpt-5.5", "instructions": "Be brief.",
                                                         "input": "ping", "max_output_tokens": 128000})
    body = json.loads(text)
    assert status == 200 and body["object"] == "response" and body["model"] == "gpt-5.5"
    assert body["status"] == "completed" and body["output"][0]["content"][0]["text"] == "pong"
    assert body["usage"]["input_tokens"] == 3 and body["usage"]["total_tokens"] == 5
    assert headers["X-FreeLLM-Provider"] == "openrouter"
    sent = json.loads(route.calls.last.request.content)
    assert sent["messages"] == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "ping"}]
    assert sent["max_tokens"] == rc.DEFAULT_MAX_OUTPUT and not sent["model"].startswith("gpt")
    assert "/v1/responses" in json.loads(_req(base + "/v1")[2])["endpoints"]


@respx.mock
def test_responses_stream_with_a_tool_call(server):
    sse = (
        'data: {"model":"free-x","choices":[{"index":0,"delta":{"role":"assistant","content":"On it."}}]}\n\n'
        'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_9","type":"function",'
        '"function":{"name":"multi_agent_v1__spawn_agent","arguments":"{\\"task\\":"}}]}}]}\n\n'
        'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"a\\"}"}}]},'
        '"finish_reason":"tool_calls"}]}\n\n'
        "data: [DONE]\n\n"
    )
    route = respx.post(OR_URL).mock(return_value=httpx.Response(200, text=sse))
    base = server([OpenRouter("k", discover=False)])
    status, headers, text = _req(base + "/v1/responses", {
        "model": "auto", "stream": True, "tools": [EXEC, AGENTS], "tool_choice": "auto",
        "input": [_user("start one")]})
    assert status == 200 and headers["Content-Type"] == "text/event-stream"
    events = _events(text)
    assert [e["type"] for e in events] == [
        "response.created", "response.in_progress", "response.output_item.added", "response.content_part.added",
        "response.output_text.delta", "response.output_text.done", "response.content_part.done",
        "response.output_item.done", "response.output_item.added", "response.function_call_arguments.delta",
        "response.function_call_arguments.done", "response.output_item.done", "response.completed"]
    call = events[11]["item"]
    assert call["type"] == "function_call" and call["call_id"] == "call_9"
    assert call["name"] == "spawn_agent" and call["namespace"] == "multi_agent_v1"
    assert json.loads(call["arguments"]) == {"task": "a"}
    assert events[-1]["response"]["status"] == "completed" and len(events[-1]["response"]["output"]) == 2
    assert "[DONE]" not in text  # the Responses stream ends with its last event
    sent = json.loads(route.calls.last.request.content)
    assert [t["function"]["name"] for t in sent["tools"]][1] == "multi_agent_v1__spawn_agent"


@respx.mock
def test_responses_errors_speak_openai(server):
    respx.post(OR_URL).mock(return_value=httpx.Response(429, text="slow down"))
    base = server([OpenRouter("k", discover=False)], api_key="sekret")
    ok = {"Authorization": "Bearer sekret"}

    status, _, text = _req(base + "/v1/responses", {"input": "hi"})
    assert status == 401 and json.loads(text)["error"]["code"] == "invalid_api_key"
    # every free provider busy: 503 with the code Codex retries on, before any stream begins
    for stream in (False, True):
        status, _, text = _req(base + "/v1/responses", {"input": "hi", "stream": stream}, ok)
        assert status == 503 and json.loads(text)["error"]["code"] == "server_is_overloaded"
    for bad in ({"messages": [{"role": "user", "content": "hi"}]}, {"input": 5}, {"input": []},
                {"input": "hi", "previous_response_id": "resp_1"}):
        status, _, text = _req(base + "/v1/responses", bad, ok)
        assert status == 400 and json.loads(text)["error"]["type"] == "invalid_request_error"
    status, _, _ = _req(base + "/v1/responses", {"input": "hi"}, {**ok, "Content-Type": "text/plain"})
    assert status == 415
    status, _, text = _req(base + "/v1/responses/resp_123", None, ok)  # nothing is stored
    assert status == 404 and json.loads(text)["error"]["code"] == "not_found"


@respx.mock
def test_a_fault_in_translation_is_an_error_the_client_can_read(server, monkeypatch):
    sse = ('data: {"choices":[{"index":0,"delta":{"content":"par"}}]}\n\n'
           'data: {"choices":[{"index":0,"delta":{"content":"tial"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
    respx.post(OR_URL).mock(side_effect=lambda request: httpx.Response(
        200, text=sse) if json.loads(request.content).get("stream") else httpx.Response(200, json=ok_payload("pong")))
    base = server([OpenRouter("k", discover=False)])

    def boom(*a, **kw):
        raise TypeError("unexpected shape")

    monkeypatch.setattr(rc, "response_from_chat", boom)
    status, _, text = _req(base + "/v1/responses", {"input": "hi"})
    assert status == 500 and json.loads(text)["error"]["message"] == "internal error: TypeError"
    monkeypatch.setattr(rc.ResponseStream, "feed", boom)
    status, _, text = _req(base + "/v1/responses", {"input": "hi", "stream": True})
    events = _events(text)
    assert status == 200 and events[-1]["type"] == "response.failed"
    assert events[-1]["response"]["error"]["message"] == "internal error: TypeError"
    # JSON nested thousands of levels deep is a bad request, not a dropped connection
    deep = urllib.request.Request(base + "/v1/responses", data=("[" * 200000).encode(),
                                  headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(deep, timeout=10)
    assert err.value.code == 400


@respx.mock
def test_responses_with_tools_go_to_a_tool_model(server):
    groq = respx.post(GROQ_URL).mock(return_value=httpx.Response(200, json=ok_payload("ok", model="tool-m")))
    base = server([Groq("k", discover=False)])
    for model in ("gpt-5.5-codex", "auto"):
        assert _req(base + "/v1/responses", {"model": model, "input": "x", "tools": [EXEC]})[0] == 200
    tool_ids = {m.id for m in Groq("k", discover=False).models if "tools" in m.tags}
    assert tool_ids and all(json.loads(c.request.content)["model"] in tool_ids for c in groq.calls)


# -- freelm codex ----------------------------------------------------------------------

def test_codex_config_and_env():
    args = codex_config("http://127.0.0.1:9", model="chat:tools")
    assert args[0::2] == ["-c"] * 4
    values = args[1::2]
    assert values[0] == 'model_provider="freelm"' and values[2] == 'model="chat:tools"'
    assert values[1] == ('model_providers.freelm={name="freelm", base_url="http://127.0.0.1:9/v1", '
                         f'wire_api="responses", env_key="{TOKEN_VAR}"}}')
    assert values[3] == "model_context_window=100000"
    assert len(codex_config("http://x", context_window=None)) == 6
    assert codex_config("http://x")[5] == 'model="auto"'
    parent = {"PATH": "/bin", "OPENAI_API_KEY": "sk-real"}
    env = codex_env(parent, "tok")
    assert env == {"PATH": "/bin", "OPENAI_API_KEY": "sk-real", TOKEN_VAR: "tok"} and TOKEN_VAR not in parent


_FAKE_CODEX = """#!{python}
import json, os, re, sys, urllib.request
args = sys.argv[1:]
token = os.environ["FREELM_CODEX_TOKEN"]
base = re.search(r'base_url="([^"]+)"', " ".join(args)).group(1)
req = urllib.request.Request(base + "/responses",
    data=json.dumps({{"model": "auto", "input": args[-1]}}).encode(),
    headers={{"Authorization": "Bearer " + token, "Content-Type": "application/json"}})
reply = json.load(urllib.request.urlopen(req, timeout=10))
print("REPLY", reply["output"][0]["content"][0]["text"], "TOKEN_IN_ARGS", any(token in a for a in args))
print("ARGS", json.dumps(args))
sys.exit(7)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in for `codex` is a shebang script")
@respx.mock
def test_run_codex_serves_the_child_and_returns_its_exit_code(tmp_path, capfd):
    route = respx.post(OR_URL).mock(return_value=httpx.Response(200, json=ok_payload("pong", model="free-x")))
    fake = tmp_path / "codex"
    fake.write_text(_FAKE_CODEX.format(python=sys.executable))
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    log = tmp_path / "requests.log"
    code = run_codex(["exec", "hello there"], [OpenRouter("k", discover=False)], executable=str(fake),
                     model="chat:fast", log_file=str(log))
    out, err = capfd.readouterr()
    assert code == 7
    assert "REPLY pong TOKEN_IN_ARGS False" in out
    assert "Codex on free models (openrouter) via http://127.0.0.1:" in err
    args = json.loads(out.split("\nARGS ", 1)[1])
    # freelm's overrides come first, so the user's own -c or -m after them wins
    assert args[:2] == ["-c", 'model_provider="freelm"'] and args[-2:] == ["exec", "hello there"]
    assert 'model="chat:fast"' in args
    assert json.loads(route.calls.last.request.content)["messages"][-1]["content"] == "hello there"
    assert "POST /v1/responses 200" in log.read_text()


def test_run_codex_without_codex(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("FREELM_CODEX_BIN", raising=False)
    assert run_codex([], [OpenRouter("k", discover=False)]) == 127
    assert "Codex is not installed" in capsys.readouterr().err


def test_windows_codex_shim_is_started_without_cmd(tmp_path, monkeypatch):
    shim = tmp_path / "codex.cmd"
    shim.write_text("@echo off")
    kw = dict(package="@openai/codex", bin_name="codex", windows=True)
    # the provider overrides are arguments, and a bare .cmd cannot take them safely
    assert launch_prefix(str(shim), with_args=True, **kw) is None
    pkg = tmp_path / "node_modules" / "@openai" / "codex"
    (pkg / "bin").mkdir(parents=True)
    (pkg / "bin" / "codex.js").write_text("// entry")
    (pkg / "package.json").write_text(json.dumps({"bin": {"codex": "bin/codex.js"}}))
    (tmp_path / "node.exe").write_text("")
    assert launch_prefix(str(shim), with_args=True, **kw) == [str(tmp_path / "node.exe"),
                                                              str(pkg / "bin" / "codex.js")]
    assert launch_prefix(r"C:\\bin\\codex.exe", with_args=True, **kw) == [r"C:\\bin\\codex.exe"]
    # Windows drops a trailing dot or space from a file name, so this is still a .cmd
    assert launch_prefix(r"C:\\bin\\other.cmd. ", with_args=True, **kw) is None
    # node itself may be a version manager's batch file: starting that brings cmd.exe back in
    (tmp_path / "node.exe").unlink()
    monkeypatch.setattr("freelm._launch.shutil.which", lambda name: r"C:\\nvm\\node.cmd")
    assert launch_prefix(str(shim), with_args=True, **kw) is None


def test_cli_passes_unknown_arguments_to_codex(monkeypatch):
    seen = {}

    def fake(args, providers, **kw):
        seen.update(args=list(args), providers=[p.name for p in providers], **kw)
        return 3

    monkeypatch.setattr("freelm.codex_cli.run_codex", fake)
    monkeypatch.setenv("FREELM_KEYLESS", "0")
    for var in list(os.environ):
        if var.endswith("_API_KEY") or var.endswith("_API_TOKEN"):
            monkeypatch.delenv(var)
    monkeypatch.setenv("GROQ_API_KEY", "k")
    assert main(["codex", "--model", "chat:tools", "exec", "explain this", "-m", "theirs", "--sandbox",
                 "read-only"]) == 3
    assert seen["args"] == ["exec", "explain this", "-m", "theirs", "--sandbox", "read-only"]
    assert seen["model"] == "chat:tools" and seen["providers"] == ["groq"] and seen["log_file"] is None
    assert main(["codex", "--", "--model", "gpt-5"]) == 3 and seen["args"] == ["--model", "gpt-5"]
