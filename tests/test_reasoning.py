"""``reasoning=False``: ask the model not to think. Each provider says it in its
own request fields; a model that refuses them is asked again without."""
import asyncio
import json
import threading
import urllib.request

import httpx
import pytest
import respx

from conftest import ok_payload
from freelm import (
    NIM,
    ZAI,
    AsyncFreeLLM,
    BadRequest,
    Cohere,
    ConfigError,
    FreeLLM,
    GoogleAIStudio,
    Groq,
    Kilo,
    ModelSpec,
    OpenRouter,
    Provider,
    Requesty,
)
from freelm import _engine as engine
from freelm._cli import _build_parser, _reasoning, main
from freelm._types import build_request
from freelm.config import PROVIDER_ENV
from freelm.discovery import to_specs
from freelm.server import make_server

URL = "https://sw.test/v1/chat/completions"
OFF = {"reasoning_effort": "none"}
LOW = {"reasoning_effort": "low"}
MANDATORY = httpx.Response(400, json={"error": {"message": "Reasoning is mandatory for this endpoint and cannot be disabled."}})
SSE_OK = 'data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'


class Switchable(Provider):
    """A provider with a thinking-off switch and a fallback for it."""

    OPTIONS = [OFF, LOW]

    def reasoning_off(self, model_id):
        return list(self.OPTIONS)


def prov(cls=Switchable, name="sw", **kw):
    return cls("k-" + name, name=name, base_url=f"https://{name}.test/v1",
               models=[ModelSpec("m", ("chat", "reasoning"))], rpm=None, **kw)


def sent(route, i=-1):
    return json.loads(route.calls[i].request.content)


# -- the request ----------------------------------------------------------------------


def test_reasoning_false_is_a_switch_and_never_goes_upstream_as_a_boolean():
    req = build_request("hi", "auto", {"reasoning": False})
    assert req.reasoning_off is True and "reasoning" not in req.extra
    assert "reasoning" not in req.payload("m")
    on = build_request("hi", "auto", {"reasoning": True})  # True = let it think: the default, nothing to send
    assert on.reasoning_off is False and "reasoning" not in on.extra


def test_the_client_default_applies_unless_the_call_says_otherwise():
    assert build_request("hi", "auto", {}, False).reasoning_off is True
    assert build_request("hi", "auto", {}, None).reasoning_off is False
    assert build_request("hi", "auto", {}, True).reasoning_off is False
    assert build_request("hi", "auto", {"reasoning": True}, False).reasoning_off is False  # this call thinks
    assert build_request("hi", "auto", {"reasoning": False}, True).reasoning_off is True


@pytest.mark.parametrize("own", [
    {"reasoning_effort": "high"},
    {"reasoning": {"effort": "high"}},
    {"thinking": {"type": "enabled", "budget_tokens": 2000}},
    {"include_reasoning": True},
])
def test_a_call_that_steers_reasoning_by_hand_is_sent_as_written(own):
    for kw, default in ((dict(own), False), ({**own, "reasoning": False} if "reasoning" not in own else dict(own), None)):
        req = build_request("hi", "auto", kw, default)
        assert req.reasoning_off is False
        body = req.payload("m")
        assert all(body[k] == v for k, v in own.items())


def test_the_switch_leaves_the_small_cap_tiebreak_alone():
    # `reasoning` in a request used to mean "the caller is steering": a boolean is not that
    assert engine.avoid_reasoning(build_request("hi", "auto", {"reasoning": False, "max_tokens": 100})) is True
    assert engine.avoid_reasoning(build_request("hi", "auto", {"reasoning": False})) is False
    assert engine.avoid_reasoning(build_request("hi", "auto", {"reasoning": {"effort": "low"}, "max_tokens": 100})) is False


def test_client_option_is_validated():
    with pytest.raises(ConfigError):
        FreeLLM([prov()], reasoning="off")
    assert FreeLLM([prov()], reasoning=False).reasoning is False
    assert FreeLLM([prov()]).reasoning is None


# -- what each provider sends (every entry was seen working against the live API, 2026-12-27) ---


def test_base_provider_knows_no_switch():
    p = prov(Provider)
    assert p.reasoning_off("m") == [] and p.off_fields("m") == {}


def test_openrouter_disables_and_knows_models_that_cannot_stop():
    p = OpenRouter("k", discover=False)
    assert p.off_fields("nvidia/nemotron-3.5-lightning:free") == {"reasoning": {"enabled": False}}
    assert p.off_fields("openrouter/free") == {"reasoning": {"enabled": False}}
    assert p.off_fields("some/unlisted-model:free") == {"reasoning": {"enabled": False}}
    # flint is marked mandatory in the catalog: `enabled: false` is a 400 there
    assert p.off_fields("recursive/flint-v1.1:free") == {"reasoning": {"effort": "low"}}
    assert p.reasoning_off("nvidia/nemotron-3.5-lightning:free")[1] == {"reasoning": {"effort": "low"}}


def test_discovery_marks_models_whose_reasoning_is_mandatory():
    data = [
        {"id": "a/locked:free", "context_length": 8192, "supported_parameters": ["reasoning"],
         "pricing": {"prompt": "0", "completion": "0"}, "reasoning": {"mandatory": True}},
        {"id": "a/open:free", "context_length": 8192, "supported_parameters": ["reasoning"],
         "pricing": {"prompt": "0", "completion": "0"}, "reasoning": {"mandatory": False}},
        {"id": "a/silent:free", "context_length": 8192, "pricing": {"prompt": "0", "completion": "0"}},
    ]
    tags = {s.id: s.tags for s in to_specs(data, free_only=True)}
    assert "always-reasoning" in tags["a/locked:free"]
    assert "always-reasoning" not in tags["a/open:free"] and "always-reasoning" not in tags["a/silent:free"]
    p = OpenRouter("k", discover=False, models=to_specs(data, free_only=True))
    assert p.off_fields("a/locked:free") == {"reasoning": {"effort": "low"}}
    assert p.off_fields("a/open:free") == {"reasoning": {"enabled": False}}


def test_the_other_providers():
    assert Kilo().off_fields("nvidia/nemotron-3.5-lightning:free") == {"reasoning": {"enabled": False}}
    assert Requesty("k", discover=False).off_fields("nvidia/nemotron-3.5-lightning-30b-a3b") == OFF
    z = ZAI("k")
    assert all(z.off_fields(m.id) == {"thinking": {"type": "disabled"}} for m in z.models)  # tagged or not: all think
    g = Groq("k", discover=False)
    assert g.off_fields("openai/gpt-oss-120b") == LOW and g.off_fields("openai/gpt-oss-20b") == LOW  # cannot stop
    assert g.off_fields("qwen/qwen3.8-27b") == {}  # does not think unless asked; "low" would turn it on
    c = Cohere("k")
    assert c.off_fields("command-a-reasoning-08-2025") == OFF
    assert c.off_fields("command-a-plus-05-2026") == {} and c.off_fields("command-r7b-12-2024") == {}
    n = NIM("k")
    assert n.off_fields("nvidia/nemotron-3.5-super-vl-120b-a12b") == OFF
    assert n.off_fields("nvidia/nemotron-3.5-bolt-e4b") == {}  # not a thinker
    assert n.off_fields("minimaxai/minimax-m3.1-flash") == {}  # a thinker nothing is known about
    go = GoogleAIStudio("k")
    assert go.reasoning_off("gemini-3.5-flash") == [OFF, LOW]
    assert go.off_fields("gemini-3.5-flash-lite") == {} and go.off_fields("gemma-3-27b-it") == {}


# -- on the wire ----------------------------------------------------------------------


@respx.mock
def test_the_fields_are_sent_only_when_asked():
    route = respx.post(URL).mock(return_value=httpx.Response(200, json=ok_payload("ok")))
    llm = FreeLLM([prov()], hedge=False)
    llm.chat("hi")
    assert "reasoning_effort" not in sent(route) and "reasoning" not in sent(route)
    llm.chat("hi", reasoning=False)
    assert sent(route)["reasoning_effort"] == "none" and "reasoning" not in sent(route)
    llm.chat("hi", reasoning=True)
    assert "reasoning_effort" not in sent(route) and "reasoning" not in sent(route)
    llm.chat("hi", reasoning=False, reasoning_effort="high")  # steering by hand wins
    assert sent(route)["reasoning_effort"] == "high"


@respx.mock
def test_client_default_and_per_call_override():
    route = respx.post(URL).mock(return_value=httpx.Response(200, json=ok_payload("ok")))
    llm = FreeLLM([prov()], hedge=False, reasoning=False)
    llm.chat("hi")
    assert sent(route)["reasoning_effort"] == "none"
    llm.chat("hi", reasoning=True)
    assert "reasoning_effort" not in sent(route)
    llm.chat("hi", reasoning={"effort": "high"})  # an object is the caller's own field: passed through
    assert sent(route)["reasoning"] == {"effort": "high"} and "reasoning_effort" not in sent(route)


@respx.mock
def test_a_provider_with_no_switch_gets_the_request_unchanged():
    url = "https://plain.test/v1/chat/completions"
    route = respx.post(url).mock(return_value=httpx.Response(200, json=ok_payload("ok")))
    FreeLLM([prov(Provider, "plain")], hedge=False).chat("hi", reasoning=False, max_tokens=50)
    assert sent(route) == {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 50}


# -- a model that refuses the switch --------------------------------------------------


@respx.mock
def test_a_refused_switch_is_retried_with_the_next_option_and_remembered():
    route = respx.post(URL).mock(side_effect=[MANDATORY, httpx.Response(200, json=ok_payload("ok"))])
    p = prov()
    llm = FreeLLM([p], hedge=False)
    events = []
    llm._on_event = lambda e: events.append(e.kind)
    assert llm.text("hi", reasoning=False) == "ok"
    assert [sent(route, 0)["reasoning_effort"], sent(route, 1)["reasoning_effort"]] == ["none", "low"]
    # nothing about it counts against the key or the model: the request was ours
    k = p.keys[0]
    assert k.last_error is None and k.cooldown_until == 0.0 and not k.disabled and p.model_ready("m", 0.0)
    assert "error" not in events
    route.mock(return_value=httpx.Response(200, json=ok_payload("again")))
    assert llm.text("hi", reasoning=False) == "again"
    assert route.call_count == 3 and sent(route)["reasoning_effort"] == "low"  # asked the working way at once


@respx.mock
def test_a_model_that_refuses_every_option_is_asked_without_one():
    refusal = httpx.Response(422, json={"error": {"message": "reasoning_effort 'none' is not supported for this model."}})
    route = respx.post(URL).mock(side_effect=[refusal, refusal, httpx.Response(200, json=ok_payload("ok"))])
    p = prov()
    assert FreeLLM([p], hedge=False).text("hi", reasoning=False) == "ok"
    assert "reasoning_effort" not in sent(route) and route.call_count == 3
    # "not supported" reads like a missing capability, which benches a model for an hour
    assert p.model_ready("m", 0.0) and p.off_fields("m") == {}


@respx.mock
def test_a_400_about_something_else_is_still_the_callers():
    route = respx.post(URL).mock(return_value=httpx.Response(400, json={"error": {"message": "messages: field required"}}))
    p = prov()
    with pytest.raises(BadRequest):
        FreeLLM([p], hedge=False).text("hi", reasoning=False)
    assert route.call_count == 1 and p.off_fields("m") == OFF  # nothing learned from it


@respx.mock
def test_a_400_about_reasoning_without_the_switch_is_not_retried():
    route = respx.post(URL).mock(return_value=MANDATORY)
    with pytest.raises(BadRequest):
        FreeLLM([prov()], hedge=False).text("hi", reasoning_effort="none")  # the caller's own field
    assert route.call_count == 1


def test_two_refusals_at_once_move_one_step():
    p = prov()
    first = p.off_fields("m")
    p.off_refused("m", first)
    p.off_refused("m", first)  # the hedge's answer to the same fields
    assert p.off_fields("m") == LOW
    p.off_refused("m", {})
    assert p.off_fields("m") == LOW


def test_switch_refused_reads_status_and_words():
    assert engine.switch_refused(400, "Reasoning is mandatory for this endpoint")
    assert engine.switch_refused(422, "reasoning_effort 'none' is not supported for this model.")
    assert engine.switch_refused(400, "Thinking level MINIMAL is not supported for this model.")
    assert not engine.switch_refused(400, "messages: field required")
    assert not engine.switch_refused(429, "reasoning quota exceeded")
    assert not engine.switch_refused(500, "reasoning backend down")
    assert not engine.switch_refused(400, "")


# -- streams and the async client -----------------------------------------------------


@respx.mock
def test_stream_sends_the_fields_and_survives_a_refusal():
    route = respx.post(URL).mock(side_effect=[MANDATORY, httpx.Response(200, text=SSE_OK)])
    p = prov()
    llm = FreeLLM([p], hedge=False)
    assert "".join(llm.stream("hi", reasoning=False)) == "hi"
    first, second = sent(route, 0), sent(route, 1)
    assert first["reasoning_effort"] == "none" and second["reasoning_effort"] == "low"
    assert first["stream"] is True and second["stream"] is True
    assert p.keys[0].last_error is None
    route.mock(return_value=httpx.Response(200, text=SSE_OK))
    assert [c["choices"][0]["delta"]["content"] for c in llm.stream_chunks("hi", reasoning=False)] == ["hi"]
    assert route.call_count == 3


@respx.mock
def test_async_chat_and_stream():
    route = respx.post(URL).mock(side_effect=[
        MANDATORY, httpx.Response(200, json=ok_payload("ok")), httpx.Response(200, text=SSE_OK),
        httpx.Response(200, json=ok_payload("thinks")),
    ])
    p = prov()

    async def main():
        async with AsyncFreeLLM([p], hedge=False, reasoning=False) as llm:
            assert await llm.text("hi") == "ok"
            assert "".join([t async for t in llm.astream("hi")]) == "hi"
            assert await llm.text("hi", reasoning=True) == "thinks"

    asyncio.run(main())
    assert [sent(route, i).get("reasoning_effort") for i in range(4)] == ["none", "low", "low", None]
    assert p.keys[0].last_error is None


@respx.mock
def test_async_stream_refusal():
    route = respx.post(URL).mock(side_effect=[MANDATORY, MANDATORY, httpx.Response(200, text=SSE_OK)])
    p = prov()

    async def main():
        async with AsyncFreeLLM([p], hedge=False) as llm:
            return "".join([t async for t in llm.astream("hi", reasoning=False)])

    assert asyncio.run(main()) == "hi"
    assert "reasoning_effort" not in sent(route) and route.call_count == 3


# -- failover keeps asking each provider its own way ----------------------------------


@respx.mock
def test_failover_translates_for_each_provider():
    a = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(return_value=httpx.Response(503, text="down"))
    b = respx.post("https://api.z.ai/api/paas/v4/chat/completions").mock(return_value=httpx.Response(200, json=ok_payload("ok")))
    llm = FreeLLM([OpenRouter("k", discover=False), ZAI("k2")], hedge=False, strategy="priority")
    assert llm.text("hi", reasoning=False) == "ok"
    assert sent(a)["reasoning"] == {"enabled": False} and "thinking" not in sent(a)
    assert sent(b)["thinking"] == {"type": "disabled"} and "reasoning" not in sent(b)


# -- gateway and CLI -------------------------------------------------------------------


@pytest.fixture
def server():
    started = []

    def start(llm):
        srv = make_server(llm, port=0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        started.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}"

    yield start
    for srv in started:
        srv.shutdown()
        srv.server_close()


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.status, json.loads(r.read().decode())


@respx.mock
def test_gateway_takes_the_switch_in_the_body_or_as_its_default(server):
    route = respx.post(URL).mock(return_value=httpx.Response(200, json=ok_payload("ok")))
    msg = [{"role": "user", "content": "hi"}]
    base = server(AsyncFreeLLM([prov()], hedge=False))
    assert _post(base + "/v1/chat/completions", {"model": "auto", "messages": msg, "reasoning": False})[0] == 200
    assert sent(route)["reasoning_effort"] == "none" and "reasoning" not in sent(route)
    _post(base + "/v1/chat/completions", {"model": "auto", "messages": msg})
    assert "reasoning_effort" not in sent(route)
    quiet = server(AsyncFreeLLM([prov()], hedge=False, reasoning=False))  # what `serve --no-reasoning` builds
    _post(quiet + "/v1/chat/completions", {"model": "auto", "messages": msg})
    assert sent(route)["reasoning_effort"] == "none"
    _post(quiet + "/v1/messages", {"model": "auto", "max_tokens": 64, "messages": msg})
    assert sent(route)["reasoning_effort"] == "none"
    _post(quiet + "/v1/responses", {"model": "auto", "input": "hi"})
    assert sent(route)["reasoning_effort"] == "none"


@pytest.mark.parametrize("command", [["chat", "hi"], ["serve"], ["claude"], ["codex"]])
def test_cli_flag_and_env(command, monkeypatch):
    monkeypatch.delenv("FREELM_REASONING", raising=False)
    assert _reasoning(_build_parser().parse_known_args(command)[0]) is None
    assert _reasoning(_build_parser().parse_known_args(command + ["--no-reasoning"])[0]) is False
    monkeypatch.setenv("FREELM_REASONING", "off")
    assert _reasoning(_build_parser().parse_known_args(command)[0]) is False
    monkeypatch.setenv("FREELM_REASONING", "on")
    assert _reasoning(_build_parser().parse_known_args(command)[0]) is None


# every variable from_env() reads, so a developer's real env can't leak into a test
_ALL_KEY_VARS = [v for s in PROVIDER_ENV for v in (*s.key_vars, *(n for _, names in s.option_vars for n in names))]


@respx.mock
def test_cli_commands_hand_the_flag_to_the_client(monkeypatch, capsys):
    for var in _ALL_KEY_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("FREELM_REASONING", raising=False)
    monkeypatch.setenv("FREELM_KEYLESS", "0")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    respx.get("https://openrouter.ai/api/v1/models").mock(return_value=httpx.Response(500))  # discovery falls back
    route = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=ok_payload("pong")))
    assert main(["chat", "ping"]) == 0
    assert "reasoning" not in sent(route)
    assert main(["chat", "ping", "--no-reasoning"]) == 0
    assert sent(route)["reasoning"] == {"enabled": False}
    route.mock(return_value=httpx.Response(200, text=SSE_OK))
    assert main(["chat", "ping", "--stream", "--no-reasoning"]) == 0
    assert sent(route)["reasoning"] == {"enabled": False} and sent(route)["stream"] is True

    seen = []

    def fake(*args, **kw):
        seen.append((args, kw))
        return 0

    monkeypatch.setattr("freelm.server.serve", fake)
    monkeypatch.setattr("freelm.claude_code.run_claude", fake)
    monkeypatch.setattr("freelm.codex_cli.run_codex", fake)
    for command in ("serve", "claude", "codex"):
        seen.clear()
        assert main([command]) == 0 and seen[0][1]["reasoning"] is None
        assert main([command, "--no-reasoning"]) == 0 and seen[1][1]["reasoning"] is False
    # the launchers take the flag themselves: it is not handed on to the tool
    seen.clear()
    assert main(["claude", "--no-reasoning", "-p", "hi"]) == 0
    assert list(seen[0][0][0]) == ["-p", "hi"]
