"""The Anthropic Messages endpoint (`POST /v1/messages`) and `freelm claude`.

Translation is tested as pure functions; the routes run on a real localhost
socket with upstream providers mocked by respx, as in test_server.py.
"""
import json
import os
import signal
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
from freelm import AsyncFreeLLM, GoogleAIStudio, Groq, OpenRouter
from freelm import anthropic_compat as ac
from freelm._cli import main
from freelm._types import ChatResponse, Choice, Message, Usage
from freelm.claude_code import _command, _strip_separator, claude_env, run_claude
from freelm.errors import AuthError, BadRequest, ModelNotFound, NoProvidersAvailable, ProviderError, RateLimited
from freelm.server import make_server

OR_URL = "https://openrouter.ai/api/v1/chat/completions"
G_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

WRITE_TOOL = {"name": "Write", "description": "Write a file",
              "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}


# -- request translation ------------------------------------------------------------

def test_request_system_text_and_limits():
    messages, kw = ac.to_chat_request({
        "model": "claude-opus-5-5", "max_tokens": 64000, "temperature": 0.2, "top_p": 0.9,
        "stop_sequences": ["a", "b", "c", "d", "e"],
        "system": [{"type": "text", "text": "Be brief."}, {"type": "text", "text": "Be kind."}],
        "messages": [{"role": "user", "content": "hi"},
                     {"role": "assistant", "content": [{"type": "thinking", "thinking": "..."},
                                                       {"type": "text", "text": "hello"}]},
                     {"role": "user", "content": [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]}],
    })
    assert messages == [
        {"role": "system", "content": "Be brief.\n\nBe kind."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},  # the thinking block is dropped
        {"role": "user", "content": "one\n\ntwo"},
    ]
    assert kw == {"max_tokens": ac.DEFAULT_MAX_OUTPUT, "temperature": 0.2, "top_p": 0.9, "stop": ["a", "b", "c", "d"]}
    assert "stop" not in ac.to_chat_request({"stop_sequences": [5, ""], "messages": [{"role": "user", "content": "x"}]})[1]
    assert ac.to_chat_request({"max_tokens": 64000, "messages": [{"role": "user", "content": "x"}]},
                              max_output=None)[1]["max_tokens"] == 64000


def test_request_tool_round_trip():
    png = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    messages, kw = ac.to_chat_request({
        "max_tokens": 100,
        "tools": [WRITE_TOOL, {"type": "web_search_20260318", "name": "web_search"}],
        "tool_choice": {"type": "any", "disable_parallel_tool_use": True},
        "messages": [
            {"role": "user", "content": "make it"},
            {"role": "assistant", "content": [{"type": "text", "text": "ok"},
                                              {"type": "tool_use", "id": "t1", "name": "Write", "input": {"path": "a"}},
                                              {"type": "tool_use", "id": "t2", "name": "Shot", "input": {}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "boom", "is_error": True},
                {"type": "tool_result", "tool_use_id": "t2", "content": [{"type": "text", "text": "see"}, png]},
                {"type": "text", "text": "and now?"}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t3", "name": "Write", "input": {"path": "b"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t3", "content": ""}]},
        ],
    })
    assert messages[1] == {"role": "assistant", "content": "ok", "tool_calls": [
        {"id": "t1", "type": "function", "function": {"name": "Write", "arguments": '{"path": "a"}'}},
        {"id": "t2", "type": "function", "function": {"name": "Shot", "arguments": "{}"}}]}
    # tool results come first, right after the assistant turn that asked for them
    assert messages[2] == {"role": "tool", "tool_call_id": "t1", "content": "Error: boom"}
    assert messages[3] == {"role": "tool", "tool_call_id": "t2", "content": "see"}
    assert messages[4] == {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "text", "text": "and now?"}]}
    assert messages[5]["content"] is None and messages[5]["tool_calls"][0]["id"] == "t3"
    assert messages[6] == {"role": "tool", "tool_call_id": "t3", "content": "(no output)"}
    # only the tool the client runs itself is offered; the server tool has nothing here to run it
    assert kw["tools"] == [{"type": "function", "function": {
        "name": "Write", "description": "Write a file", "parameters": WRITE_TOOL["input_schema"]}}]
    assert kw["tool_choice"] == "required" and kw["parallel_tool_calls"] is False


@pytest.mark.parametrize("choice,want", [
    ({"type": "auto"}, "auto"),
    ({"type": "none"}, "none"),
    ({"type": "tool", "name": "Write"}, {"type": "function", "function": {"name": "Write"}}),
])
def test_request_tool_choice(choice, want):
    _, kw = ac.to_chat_request({"tools": [WRITE_TOOL], "tool_choice": choice,
                                "messages": [{"role": "user", "content": "x"}]})
    assert kw["tool_choice"] == want and "parallel_tool_calls" not in kw


def test_request_documents_and_mid_conversation_system():
    messages, _ = ac.to_chat_request({"messages": [
        {"role": "user", "content": [
            {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "the notes"}},
            {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0="}}]},
        {"role": "system", "content": "The user switched folders."},
    ]})
    assert messages[0]["content"].startswith("the notes\n\n[A PDF document was attached here.")
    assert messages[1] == {"role": "user", "content": "<system>\nThe user switched folders.\n</system>"}


def test_request_merges_consecutive_turns_of_one_role():
    # the Messages API reads them as one turn; apart, result B would follow the user's text
    messages, _ = ac.to_chat_request({"messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "A", "name": "f", "input": {}}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "B", "name": "g", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "A", "content": "a"},
                                     {"type": "text", "text": "and"}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "B", "content": "b"}]},
        {"role": "user", "content": "then"},
    ]})
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "tool", "user"]
    assert [c["id"] for c in messages[1]["tool_calls"]] == ["A", "B"]
    assert [m["tool_call_id"] for m in messages[2:4]] == ["A", "B"]
    assert messages[4]["content"] == "and\n\nthen"


@pytest.mark.parametrize("body", [
    {}, {"messages": []}, {"messages": "hi"}, {"messages": ["hi"]},
    {"messages": [{"role": "robot", "content": "x"}]},
    {"messages": [{"role": "user", "content": 5}]},
    {"system": "only a system prompt", "messages": [{"role": "assistant", "content": ""}]},
])
def test_request_rejects_what_it_cannot_translate(body):
    with pytest.raises(ac.InvalidRequest):
        ac.to_chat_request(body)


def test_estimate_tokens_ignores_image_bytes():
    text = {"messages": [{"role": "user", "content": "x" * 3500}]}
    image = {"messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "A" * 400000}}]}]}
    assert 1000 <= ac.estimate_tokens(text) <= 1100
    assert ac.estimate_tokens(image) < 2000
    assert ac.estimate_tokens({}) == 1


# -- response translation ------------------------------------------------------------

def _resp(content=None, tool_calls=None, finish="stop", usage=None):
    return ChatResponse(id="x", model="m", provider="p", usage=Usage.from_dict(usage), latency_ms=1.0, raw={},
                        choices=[Choice(index=0, finish_reason=finish,
                                        message=Message(role="assistant", content=content, tool_calls=tool_calls))])


def test_message_from_response_text():
    out = ac.message_from_response(_resp("hello", usage={"prompt_tokens": 7, "completion_tokens": 2}),
                                   "claude-opus-5-5")
    assert out["id"].startswith("msg_") and out["type"] == "message" and out["role"] == "assistant"
    assert out["model"] == "claude-opus-5-5"
    assert out["content"] == [{"type": "text", "text": "hello"}]
    assert out["stop_reason"] == "end_turn" and out["stop_sequence"] is None
    assert out["usage"] == {"input_tokens": 7, "output_tokens": 2,
                            "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    assert ac.message_from_response(_resp("cut", finish="length"), "m")["stop_reason"] == "max_tokens"
    assert ac.message_from_response(_resp("x"), "m", input_estimate=40)["usage"]["input_tokens"] == 40


def test_message_from_response_tool_calls():
    calls = [{"id": "call_1", "type": "function", "function": {"name": "Write", "arguments": '{"path": "a"}'}},
             {"type": "function", "function": {"name": "Read", "arguments": '{"path": '}},  # broken JSON, no id
             {"id": "call_3", "type": "function", "function": {"name": ""}}]
    out = ac.message_from_response(_resp(None, calls, finish="stop"), "m")
    assert out["stop_reason"] == "tool_use"  # whatever finish_reason the provider gave
    assert out["content"][0] == {"type": "tool_use", "id": "call_1", "name": "Write", "input": {"path": "a"}}
    assert out["content"][1]["name"] == "Read" and out["content"][1]["input"] == {}
    assert out["content"][1]["id"].startswith("toolu_")
    assert len(out["content"]) == 2
    # a raw newline inside a JSON string is read as written; an entry that is no call at all is skipped
    odd = [{"id": "c", "type": "function", "function": {"name": "Bash", "arguments": '{"command": "a\nb"}'}}, "junk"]
    assert ac.message_from_response(_resp(None, odd), "m")["content"] == [
        {"type": "tool_use", "id": "c", "name": "Bash", "input": {"command": "a\nb"}}]
    # a finish_reason of tool_calls with no usable call is an ordinary end of turn
    assert ac.message_from_response(_resp("hm", finish="tool_calls"), "m")["stop_reason"] == "end_turn"


def _chunk(delta=None, finish=None, usage=None):
    c = {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}
    if usage:
        c["usage"] = usage
    return c


def test_stream_text():
    s = ac.MessageStream("claude-opus-5-5", input_estimate=11)
    events = s.start()
    for c in (_chunk({"role": "assistant"}), _chunk({"content": "Hel"}), _chunk({"content": "lo"}, "stop"),
              {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 4}}):
        events += s.feed(c)
    events += s.finish()
    assert [n for n, _ in events] == ["message_start", "ping", "content_block_start", "content_block_delta",
                                      "content_block_delta", "content_block_stop", "message_delta", "message_stop"]
    assert all(d["type"] == n for n, d in events)
    start = events[0][1]["message"]
    assert start["model"] == "claude-opus-5-5" and start["content"] == [] and start["usage"]["input_tokens"] == 11
    assert [d["delta"]["text"] for n, d in events if n == "content_block_delta"] == ["Hel", "lo"]
    delta = events[-2][1]
    assert delta["delta"] == {"stop_reason": "end_turn", "stop_sequence": None}
    assert delta["usage"]["input_tokens"] == 9 and delta["usage"]["output_tokens"] == 4


def test_stream_tool_calls_are_sent_whole():
    s = ac.MessageStream("m")
    s.start()
    events = s.feed(_chunk({"content": "Writing."}))
    events += s.feed(_chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                             "function": {"name": "Write", "arguments": '{"pa'}}]}))
    events += s.feed(_chunk({"tool_calls": [{"index": 1, "id": "call_2", "function": {"name": "Read", "arguments": ""}}]}))
    events += s.feed(_chunk({"tool_calls": [{"index": 0, "function": {"arguments": 'th": "a"}'}}]}))
    events += s.feed(_chunk({"tool_calls": [{"index": 1, "function": {"arguments": "{oops"}}]}, "tool_calls"))
    assert [n for n, _ in events] == ["content_block_start", "content_block_delta"]  # nothing of the calls yet
    events = s.finish()
    assert [n for n, _ in events] == [
        "content_block_stop",
        "content_block_start", "content_block_delta", "content_block_stop",
        "content_block_start", "content_block_delta", "content_block_stop",
        "message_delta", "message_stop"]
    assert [d["index"] for n, d in events if n == "content_block_start"] == [1, 2]
    first, second = [d for n, d in events if n == "content_block_start"]
    assert first["content_block"] == {"type": "tool_use", "id": "call_1", "name": "Write", "input": {}}
    args = [d["delta"] for n, d in events if n == "content_block_delta"]
    assert args[0] == {"type": "input_json_delta", "partial_json": '{"path": "a"}'}
    assert args[1]["partial_json"] == "{}" and second["content_block"]["name"] == "Read"  # broken JSON -> {}
    assert events[-2][1]["delta"]["stop_reason"] == "tool_use"
    assert events[-2][1]["usage"]["output_tokens"] > 0  # estimated: no usage chunk came


def test_stream_pings_while_silent_and_reports_a_late_failure():
    s = ac.MessageStream("m")
    s.start()
    quiet = [e for _ in range(ac._PING_EVERY * 2) for e in s.feed(_chunk({"reasoning_content": "hmm"}))]
    assert [n for n, _ in quiet] == ["ping", "ping"]
    s.feed(_chunk({"content": "partial"}))
    busy = NoProvidersAvailable([])
    events = s.fail(busy)
    assert [n for n, _ in events] == ["content_block_stop", "error"]
    assert events[1][1] == {"type": "error", "error": {"type": "overloaded_error", "message": str(busy)}}


def test_error_mapping():
    assert ac.error_for(ac.InvalidRequest("bad"))[0] == 400
    status, body = ac.error_for(BadRequest("p", 400, "nope"))
    assert status == 400 and body["error"]["type"] == "invalid_request_error"
    busy = NoProvidersAvailable([], ["groq: cooling down"])
    status, body = ac.error_for(busy)
    assert status == 529 and body == {"type": "error", "error": {"type": "overloaded_error", "message": str(busy)}}
    assert "groq: cooling down" in body["error"]["message"]
    assert ac.error_for(ProviderError("p", 500, "x"))[1]["error"]["type"] == "api_error"


def test_errors_a_retry_cannot_fix_are_not_529():
    cand = SimpleNamespace(provider=SimpleNamespace(name="groq"), model="m")
    # every key refused: waiting changes nothing
    refused = NoProvidersAvailable([(cand, AuthError("groq", 401, "bad key"))], ["groq: disabled (auth 401)"])
    status, body = ac.error_for(refused)
    assert status == 401 and body["error"]["type"] == "authentication_error"
    # too long for every model tried (Groq's free tier and Claude Code's opening request)
    big = NoProvidersAvailable([(cand, ModelNotFound("groq", 413, "Request too large ... tokens per minute")),
                                (cand, ModelNotFound("zai", 400, "maximum context length is 8192"))])
    status, body = ac.error_for(big)
    assert status == 400 and body["error"]["type"] == "invalid_request_error"
    assert body["error"]["message"].startswith("prompt is too long")
    # but while another provider is only cooling down, a retry can still land
    for attempts in (refused.attempts, big.attempts):
        assert ac.error_for(NoProvidersAvailable(attempts, ["google: cooling down ~20s"]))[0] == 529
    mixed = NoProvidersAvailable(big.attempts + [(cand, RateLimited("google", 429, "slow down"))])
    assert ac.error_for(mixed)[0] == 529
    status, body = ac.error_for(KeyError("secret detail"))
    assert status == 500 and body["error"]["message"] == "internal error: KeyError"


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
        out.append((lines[0][7:], json.loads(lines[1][6:])))
    return out


@respx.mock
def test_messages_json(server):
    route = respx.post(OR_URL).mock(return_value=httpx.Response(200, json=ok_payload("pong", model="free-x")))
    base = server([OpenRouter("k", discover=False)])
    status, headers, text = _req(base + "/v1/messages?beta=true", {
        "model": "claude-opus-5-5", "max_tokens": 32000, "system": "Be brief.",
        "messages": [{"role": "user", "content": "ping"}]})
    body = json.loads(text)
    assert status == 200 and body["type"] == "message" and body["model"] == "claude-opus-5-5"
    assert body["content"] == [{"type": "text", "text": "pong"}] and body["stop_reason"] == "end_turn"
    assert body["usage"]["input_tokens"] == 3 and body["usage"]["output_tokens"] == 2
    assert headers["X-FreeLLM-Provider"] == "openrouter"
    sent = json.loads(route.calls.last.request.content)
    assert sent["messages"] == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "ping"}]
    assert sent["max_tokens"] == ac.DEFAULT_MAX_OUTPUT and not sent["model"].startswith("claude")


@respx.mock
def test_messages_stream_with_a_tool_call(server):
    sse = (
        'data: {"model":"free-x","choices":[{"index":0,"delta":{"role":"assistant","content":"On it."}}]}\n\n'
        'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_9","type":"function",'
        '"function":{"name":"Write","arguments":"{\\"path\\":"}}]}}]}\n\n'
        'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"a\\"}"}}]},'
        '"finish_reason":"tool_calls"}]}\n\n'
        "data: [DONE]\n\n"
    )
    respx.post(OR_URL).mock(return_value=httpx.Response(200, text=sse))
    base = server([OpenRouter("k", discover=False)])
    status, headers, text = _req(base + "/v1/messages", {
        "model": "claude-sonnet-5-5", "max_tokens": 1000, "stream": True, "tools": [WRITE_TOOL],
        "messages": [{"role": "user", "content": "write a"}]})
    assert status == 200 and headers["Content-Type"] == "text/event-stream"
    events = _events(text)
    assert [n for n, _ in events] == [
        "message_start", "ping", "content_block_start", "content_block_delta", "content_block_stop",
        "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop"]
    assert events[5][1]["content_block"] == {"type": "tool_use", "id": "call_9", "name": "Write", "input": {}}
    assert json.loads(events[6][1]["delta"]["partial_json"]) == {"path": "a"}
    assert events[8][1]["delta"]["stop_reason"] == "tool_use"


@respx.mock
def test_messages_errors_speak_anthropic(server):
    respx.post(OR_URL).mock(return_value=httpx.Response(429, text="slow down"))
    base = server([OpenRouter("k", discover=False)], api_key="sekret")
    ok = {"x-api-key": "sekret"}
    user = {"messages": [{"role": "user", "content": "hi"}]}

    status, _, text = _req(base + "/v1/messages", user)
    assert status == 401 and json.loads(text)["error"]["type"] == "authentication_error"
    # every free provider busy: 529, which Anthropic clients wait on and retry
    for stream in (False, True):
        status, _, text = _req(base + "/v1/messages", {**user, "stream": stream}, ok)
        assert status == 529 and json.loads(text) == {
            "type": "error", "error": {"type": "overloaded_error", "message": json.loads(text)["error"]["message"]}}
    status, _, text = _req(base + "/v1/messages", {"messages": []}, {"Authorization": "Bearer sekret"})
    assert status == 400 and json.loads(text)["error"]["type"] == "invalid_request_error"
    status, _, text = _req(base + "/v1/messages", None, ok, method="POST")
    assert status == 400 and json.loads(text)["type"] == "error"
    # a media type a browser sends cross-origin without a preflight must not get in
    status, _, text = _req(base + "/v1/messages", user, {**ok, "Content-Type": "text/plain; charset=application/json"})
    assert status == 415 and json.loads(text)["type"] == "error"
    status, _, _ = _req(base + "/v1/chat/completions", user,
                        {**ok, "Content-Type": "text/plain; charset=application/json"})
    assert status == 415
    status, _, text = _req(base + "/v1/messages", None, ok, method="GET")
    assert status == 404 and json.loads(text)["error"]["type"] == "not_found_error"
    # the OpenAI routes keep their own error shape
    status, _, text = _req(base + "/v1/chat/completions", user)
    assert status == 401 and json.loads(text)["error"]["code"] == "invalid_api_key"


def test_count_tokens(server):
    base = server([OpenRouter("k", discover=False)])
    status, _, text = _req(base + "/v1/messages/count_tokens?beta=true", {
        "model": "claude-opus-5-5", "tools": [WRITE_TOOL], "messages": [{"role": "user", "content": "x" * 700}]})
    assert status == 200 and list(json.loads(text)) == ["input_tokens"]
    assert 200 <= json.loads(text)["input_tokens"] <= 400


def test_messages_model_mapping():
    srv = make_server(AsyncFreeLLM([Groq("k", discover=False)]), port=0)
    try:
        pick = srv.messages_model
        assert pick("claude-opus-5-5", tools=True) == "chat:tools"
        assert pick("claude-opus-5-5", tools=False) == "auto"
        assert pick("claude-haiku-5-5", tools=False) == "chat:fast"
        assert pick("claude-haiku-5-5", tools=True) == "chat:tools"
        assert pick("chat:fast", tools=True) == "chat:fast"       # an alias the caller chose is kept
        assert pick("auto", tools=True) == "chat:tools"           # but plain `auto` must be able to call tools
        assert pick("vision", tools=False) == "vision"
        assert pick("openai/gpt-oss-120b", tools=True) == "openai/gpt-oss-120b"  # a model a provider lists
        assert pick(None, tools=False) == "auto"
    finally:
        srv.server_close()
    strict = make_server(AsyncFreeLLM([Groq("k", discover=False)]), port=0, fallback_model=None)
    try:
        assert strict.messages_model("claude-opus-5-5", tools=True) == "claude-opus-5-5"
    finally:
        strict.server_close()


# -- Gemini: a tool call without its thought signature -------------------------------

def test_google_signs_unsigned_tool_calls():
    signed = {"id": "c0", "type": "function", "function": {"name": "f", "arguments": "{}"},
              "extra_content": {"google": {"thought_signature": "REAL"}}}
    plain = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    second = {"id": "c2", "type": "function", "function": {"name": "g", "arguments": "{}"}}
    body = {"model": "gemini-x", "messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "tool_calls": [signed]},
        {"role": "tool", "tool_call_id": "c0", "content": "ok"},
        {"role": "assistant", "content": None, "tool_calls": [plain, second]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]}
    before = json.dumps(body)
    out = GoogleAIStudio("k").adapt_payload(body)
    assert json.dumps(body) == before  # the caller's messages are not touched
    assert out["messages"][1]["tool_calls"] == [signed]
    fixed = out["messages"][3]["tool_calls"]
    assert fixed[0]["extra_content"] == {"google": {"thought_signature": "skip_thought_signature_validator"}}
    assert fixed[1] == second  # only the first call of a turn carries one
    untouched = {"model": "gemini-x", "messages": [{"role": "user", "content": "hi"}]}
    assert GoogleAIStudio("k").adapt_payload(untouched) is untouched


@respx.mock
def test_tool_history_reaches_gemini_signed(server):
    route = respx.post(G_URL).mock(return_value=httpx.Response(200, json=ok_payload("done", model="gemini-x")))
    base = server([GoogleAIStudio("k")])
    status, _, _ = _req(base + "/v1/messages", {"model": "claude-opus-5-5", "tools": [WRITE_TOOL], "messages": [
        {"role": "user", "content": "write a"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Write", "input": {"path": "a"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "written"}]}]})
    assert status == 200
    call = json.loads(route.calls.last.request.content)["messages"][1]["tool_calls"][0]
    assert call["extra_content"]["google"]["thought_signature"] == "skip_thought_signature_validator"


# -- freelm claude -----------------------------------------------------------------------

def test_claude_env():
    parent = {"PATH": "/bin", "ANTHROPIC_API_KEY": "sk-ant-real", "CLAUDE_CODE_USE_BEDROCK": "1",
              "ANTHROPIC_MODEL": "opus", "ANTHROPIC_DEFAULT_HAIKU_MODEL": "haiku",
              "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "4000"}
    env = claude_env(parent, "http://127.0.0.1:9", "tok")
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:9" and env["ANTHROPIC_AUTH_TOKEN"] == "tok"
    assert env["PATH"] == "/bin"
    for gone in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_USE_BEDROCK", "ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL"):
        assert gone not in env
    assert env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "4000"  # the user's own value wins
    assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1" and env["DISABLE_PROMPT_CACHING"] == "1"
    assert parent["ANTHROPIC_API_KEY"] == "sk-ant-real"  # the parent's environment is left alone

    pinned = claude_env({}, "http://x", "t", model="chat:tools")
    assert pinned["ANTHROPIC_MODEL"] == pinned["ANTHROPIC_DEFAULT_OPUS_MODEL"] == "chat:tools"
    assert pinned["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "chat:tools"
    assert claude_env({}, "http://x", "t", model="a", fast_model="b")["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "b"
    fast_only = claude_env({}, "http://x", "t", fast_model="b")
    assert fast_only["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "b" and "ANTHROPIC_MODEL" not in fast_only


def test_provider_keys_stay_with_freelm(monkeypatch):
    from freelm._launch import keys_note, pass_keys_default, secret_vars, without_keys
    from freelm.codex_cli import codex_env

    parent = {"PATH": "/bin", "GEMINI_API_KEY": "g", "FREELM_GROQ_KEYS": "a,b", "CO_API_KEY": "c",
              "FREELM_SERVER_KEY": "s", "CLOUDFLARE_ACCOUNT_ID": "0" * 32, "OPENAI_API_KEY": "sk-own"}
    kept = {"PATH": "/bin", "CLOUDFLARE_ACCOUNT_ID": "0" * 32, "OPENAI_API_KEY": "sk-own"}
    assert without_keys(parent) == kept and parent["GEMINI_API_KEY"] == "g"
    assert without_keys(parent, pass_keys=True) == parent
    for name in ("OPENROUTER_API_KEY", "NVIDIA_API_KEY", "ZAI_API_KEY", "REQUESTY_API_KEY", "KILO_API_KEY",
                 "CLOUDFLARE_API_TOKEN"):
        assert name in secret_vars()
    env = claude_env(parent, "http://x", "t")
    assert "GEMINI_API_KEY" not in env and "FREELM_SERVER_KEY" not in env and env["OPENAI_API_KEY"] == "sk-own"
    assert claude_env(parent, "http://x", "t", pass_keys=True)["GEMINI_API_KEY"] == "g"
    assert "CO_API_KEY" not in codex_env(parent, "t") and codex_env(parent, "t", pass_keys=True)["CO_API_KEY"] == "c"
    assert keys_note(parent) == ("; kept out of its environment (--pass-keys hands them on): "
                                 "CO_API_KEY, FREELM_GROQ_KEYS, FREELM_SERVER_KEY, GEMINI_API_KEY")
    # a blank variable (a copied .env.example) is removed too, and not announced
    assert without_keys({"GROQ_API_KEY": ""}) == {} and keys_note({"GROQ_API_KEY": "", "PATH": "/bin"}) == ""
    assert keys_note(parent, pass_keys=True) == "" and keys_note({"PATH": "/bin"}) == ""
    monkeypatch.delenv("FREELM_PASS_KEYS", raising=False)
    assert pass_keys_default() is False
    monkeypatch.setenv("FREELM_PASS_KEYS", "Yes")
    assert pass_keys_default() is True


_FAKE_CLAUDE = """#!{python}
import json, os, sys, urllib.request
req = urllib.request.Request(os.environ["ANTHROPIC_BASE_URL"] + "/v1/messages?beta=true",
    data=json.dumps({{"model": "claude-opus-5-5", "max_tokens": 50,
                      "messages": [{{"role": "user", "content": " ".join(sys.argv[1:])}}]}}).encode(),
    headers={{"Authorization": "Bearer " + os.environ["ANTHROPIC_AUTH_TOKEN"], "Content-Type": "application/json"}})
reply = json.load(urllib.request.urlopen(req, timeout=10))
print("REPLY", reply["content"][0]["text"], "KEY", os.environ.get("ANTHROPIC_API_KEY", "none"),
      "GROQ", os.environ.get("GROQ_API_KEY", "none"))
sys.exit(7)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in for `claude` is a shebang script")
@respx.mock
def test_run_claude_serves_the_child_and_returns_its_exit_code(tmp_path, monkeypatch, capfd):
    route = respx.post(OR_URL).mock(return_value=httpx.Response(200, json=ok_payload("pong", model="free-x")))
    fake = tmp_path / "claude"
    fake.write_text(_FAKE_CLAUDE.format(python=sys.executable))
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-real")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-mine")
    monkeypatch.delenv("FREELM_PASS_KEYS", raising=False)
    log = tmp_path / "requests.log"
    code = run_claude(["-p", "hello there"], [OpenRouter("k", discover=False)], executable=str(fake),
                      log_file=str(log))
    out, err = capfd.readouterr()
    assert code == 7
    assert "REPLY pong KEY none GROQ none" in out  # the provider key stayed with freelm
    assert "Claude Code on free models (openrouter) via http://127.0.0.1:" in err
    assert "kept out of its environment (--pass-keys hands them on)" in err
    assert run_claude(["-p", "hello there"], [OpenRouter("k", discover=False)], executable=str(fake), pass_keys=True) == 7
    out, err = capfd.readouterr()
    assert "KEY none GROQ gsk-mine" in out and "kept out" not in err
    assert json.loads(route.calls.last.request.content)["messages"][-1]["content"] == "-p hello there"
    assert "POST /v1/messages 200" in log.read_text()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_run_claude_passes_sigterm_to_the_child(tmp_path):
    fake = tmp_path / "claude"
    fake.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(60)\n")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    before = signal.getsignal(signal.SIGTERM)
    timer = threading.Timer(1.0, os.kill, (os.getpid(), signal.SIGTERM))
    timer.start()
    try:
        code = run_claude([], [OpenRouter("k", discover=False)], executable=str(fake))
    finally:
        timer.cancel()
    assert code == 128 + signal.SIGTERM  # the child was ended, not left running against a dead endpoint
    assert signal.getsignal(signal.SIGTERM) is before


def test_windows_cmd_shim_is_never_given_arguments(tmp_path, monkeypatch):
    shim = tmp_path / "claude.cmd"
    shim.write_text("@echo off")
    risky = ["-p", 'fix "a & b" %PATH%']
    assert _command("/usr/bin/claude", risky, windows=False) == ["/usr/bin/claude", *risky]
    assert _command(r"C:\bin\claude.exe", risky, windows=True) == [r"C:\bin\claude.exe", *risky]
    # a shim with nothing known behind it: fine bare, refused with arguments
    assert _command(str(shim), [], windows=True) == [str(shim)]
    assert _command(str(shim), risky, windows=True) is None
    # npm's shim: the script it points at is started with node, no cmd.exe in between
    pkg = tmp_path / "node_modules" / "@anthropic-ai" / "claude-code"
    pkg.mkdir(parents=True)
    (pkg / "cli.js").write_text("// entry")
    (pkg / "package.json").write_text(json.dumps({"bin": {"claude": "cli.js"}}))
    (tmp_path / "node.exe").write_text("")
    assert _command(str(shim), risky, windows=True) == [str(tmp_path / "node.exe"), str(pkg / "cli.js"), *risky]
    for manifest in ({"bin": "missing.js"}, ["not", "an", "object"]):
        (pkg / "package.json").write_text(json.dumps(manifest))
        assert _command(str(shim), risky, windows=True) is None


def test_separator_is_dropped_wherever_it_stands():
    assert _strip_separator(["--", "--model", "opus"]) == ["--model", "opus"]
    assert _strip_separator(["-p", "hi", "--", "--model", "x"]) == ["-p", "hi", "--model", "x"]
    assert _strip_separator(["--", "-p", "--", "-odd prompt"]) == ["-p", "--", "-odd prompt"]
    assert _strip_separator(["-p", "hi"]) == ["-p", "hi"]


def test_run_claude_without_claude_code(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("FREELM_CLAUDE_BIN", raising=False)
    assert run_claude([], [OpenRouter("k", discover=False)]) == 127
    assert "Claude Code is not installed" in capsys.readouterr().err


def test_cli_passes_unknown_arguments_to_claude(monkeypatch):
    seen = {}

    def fake(args, providers, **kw):
        seen.update(args=list(args), providers=[p.name for p in providers], **kw)
        return 3

    monkeypatch.setattr("freelm.claude_code.run_claude", fake)
    monkeypatch.setenv("FREELM_KEYLESS", "0")
    for var in list(os.environ):
        if var.endswith("_API_KEY") or var.endswith("_API_TOKEN"):
            monkeypatch.delenv(var)
    monkeypatch.setenv("GROQ_API_KEY", "k")
    assert main(["claude", "--model", "chat:tools", "-p", "explain this", "--max-turns", "3"]) == 3
    assert seen["args"] == ["-p", "explain this", "--max-turns", "3"]
    assert seen["model"] == "chat:tools" and seen["fast_model"] is None and seen["providers"] == ["groq"]
    assert main(["claude", "--", "--model", "opus"]) == 3 and seen["args"] == ["--model", "opus"]
    with pytest.raises(SystemExit):
        main(["health", "--bogus"])
