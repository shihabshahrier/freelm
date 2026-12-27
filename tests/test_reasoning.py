"""``reasoning=False``: ask the model not to think. Each provider says it in its
own request fields; a model that refuses them is asked again without."""
import asyncio
import json
import threading
import time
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
    FreeLLMError,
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
from freelm.strategy import Candidate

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
    assert go.off_fields("models/gemini-3.5-flash") == go.off_fields("gemini-3.5-flash") != {}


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
    # asked once more as the caller wrote it (the words were not about our field), then given up
    assert route.call_count == 2 and "reasoning_effort" not in sent(route)
    assert p.off_fields("m") == OFF and p._off_refused == {}  # nothing learned from it


@respx.mock
@pytest.mark.parametrize("words", [
    "Invalid schema for function 'save_reasoning': 'strict' is not a boolean",  # the caller's tool
    "invalid request: temperature must be between 0 and 1 (command-a-reasoning-08-2025)",  # the model's own name
])
def test_a_bad_request_that_happens_to_say_reasoning_teaches_nothing(words):
    route = respx.post(URL).mock(return_value=httpx.Response(400, json={"error": {"message": words}}))
    p = prov()
    llm = FreeLLM([p], hedge=False)
    with pytest.raises(BadRequest):
        llm.text("hi", reasoning=False)
    assert route.call_count == 3 and "reasoning_effort" not in sent(route)  # each option, then without
    assert p._off_refused == {} and p.off_fields("m") == OFF
    route.mock(return_value=httpx.Response(200, json=ok_payload("ok")))
    assert llm.text("hi", reasoning=False) == "ok"
    assert sent(route)["reasoning_effort"] == "none"  # the switch still works for the next caller


@respx.mock
def test_a_refusal_in_words_we_do_not_know_goes_straight_to_the_callers_request():
    def answer(request):  # refuses the field, whichever value, in words that name nothing
        if "reasoning_effort" in json.loads(request.content):
            return httpx.Response(400, json={"error": {"message": "Unsupported parameter combination."}})
        return httpx.Response(200, json=ok_payload("ok"))

    route = respx.post(URL).mock(side_effect=answer)
    p = prov()
    llm = FreeLLM([p], hedge=False)
    assert llm.text("hi", reasoning=False) == "ok"
    assert route.call_count == 2 and "reasoning_effort" not in sent(route)  # not on to the next option
    assert p.off_fields("m") == LOW and p.keys[0].last_error is None  # the one that was sent is learned
    for _ in range(4):
        assert llm.text("hi", reasoning=False) == "ok"
    # the second option went the same way once; after that the model costs no extra request
    assert [sent(route, i).get("reasoning_effort") for i in range(route.call_count)] == ["none", None, "low", None, None, None, None]


@respx.mock
@pytest.mark.parametrize("body", [
    # Groq: the model wrote a tool call that could not be accepted, and the body quotes the model
    {"error": {"message": "Failed to call a function. Please adjust your prompt.", "type": "invalid_request_error",
               "code": "tool_use_failed", "failed_generation": "I was thinking we should call save()"}},
    {"error": {"message": "Failed to generate JSON.", "code": "json_validate_failed",
               "failed_generation": "{\"reasoning\": \"let me think"}},
])
def test_the_models_own_failure_is_not_a_refusal(body):
    route = respx.post(URL).mock(side_effect=[httpx.Response(400, json=body), httpx.Response(200, json=ok_payload("ok"))])
    p = prov()
    with pytest.raises(FreeLLMError):
        FreeLLM([p], hedge=False, max_attempts=1).text("hi", reasoning=False)
    assert route.call_count == 1 and p._off_refused == {} and p.off_fields("m") == OFF


@respx.mock
@pytest.mark.parametrize("code", [None, "400", "invalid_request_error"])
def test_a_refusal_inside_200_needs_no_numeric_code(code):
    err = {"message": "Reasoning is mandatory for this endpoint and cannot be disabled."}
    if code is not None:
        err["code"] = code
    route = respx.post(URL).mock(side_effect=[
        httpx.Response(200, json={"error": err}), httpx.Response(200, json=ok_payload("ok")),
        httpx.Response(200, text="data: " + json.dumps({"error": err}) + "\n\n"), httpx.Response(200, text=SSE_OK)])
    p = prov()
    assert FreeLLM([p], hedge=False).text("hi", reasoning=False) == "ok"
    assert sent(route)["reasoning_effort"] == "low" and p.keys[0].last_error is None
    q = prov()
    assert "".join(FreeLLM([q], hedge=False).stream("hi", reasoning=False)) == "hi"
    assert sent(route)["reasoning_effort"] == "low" and q.keys[0].last_error is None and route.call_count == 4


@respx.mock
@pytest.mark.parametrize("err", [
    {"message": "upstream connect error"},  # no code, and not about reasoning: an upstream failure, as before
    {"code": 429, "message": "reasoning quota exceeded"},  # a code that says what it is
    {"code": 503, "message": "the thinking backend is down"},
    {"code": "429", "message": "Rate limit reached for command-a-reasoning"},  # a status written as a string
])
def test_other_errors_inside_200_are_left_alone(err):
    route = respx.post(URL).mock(return_value=httpx.Response(200, json={"error": err}))
    p = prov()
    with pytest.raises(FreeLLMError):
        FreeLLM([p], hedge=False, max_attempts=1).text("hi", reasoning=False)
    assert route.call_count == 1 and p._off_refused == {}


@respx.mock
def test_a_refusal_delivered_with_http_200_is_a_refusal():
    wrapped = httpx.Response(200, json={"error": {
        "code": 400, "metadata": {"raw": "x" * 400},  # the words sit past where an error message is cut
        "message": "Reasoning is mandatory for this endpoint and cannot be disabled."}})
    route = respx.post(URL).mock(side_effect=[wrapped, httpx.Response(200, json=ok_payload("ok"))])
    p = prov()
    assert FreeLLM([p], hedge=False).text("hi", reasoning=False) == "ok"
    assert sent(route)["reasoning_effort"] == "low" and p.off_fields("m") == LOW
    assert p.keys[0].last_error is None


@respx.mock
def test_a_refusal_as_the_first_frame_of_a_stream_is_a_refusal():
    frame = 'data: {"error":{"code":400,"message":"Thinking level MINIMAL is not supported for this model."}}\n\n'
    route = respx.post(URL).mock(side_effect=[httpx.Response(200, text=frame), httpx.Response(200, text=SSE_OK),
                                              httpx.Response(200, text=frame), httpx.Response(200, text=SSE_OK)])
    p = prov()
    assert "".join(FreeLLM([p], hedge=False).stream("hi", reasoning=False)) == "hi"
    assert sent(route, 1)["reasoning_effort"] == "low" and p.off_fields("m") == LOW
    assert p.keys[0].last_error is None
    q = prov()

    async def main():
        async with AsyncFreeLLM([q], hedge=False) as llm:
            return "".join([t async for t in llm.astream("hi", reasoning=False)])

    assert asyncio.run(main()) == "hi"
    assert sent(route, 2)["reasoning_effort"] == "none" and sent(route, 3)["reasoning_effort"] == "low"
    assert q.off_fields("m") == LOW


@respx.mock
def test_an_error_frame_after_output_is_not_asked_again():
    cut = ('data: {"choices":[{"index":0,"delta":{"content":"par"}}]}\n\n'
           'data: {"error":{"code":400,"message":"reasoning backend closed the stream"}}\n\n')
    route = respx.post(URL).mock(return_value=httpx.Response(200, text=cut))
    p = prov()
    got = []
    with pytest.raises(FreeLLMError):
        for t in FreeLLM([p], hedge=False).stream("hi", reasoning=False):
            got.append(t)
    assert got == ["par"] and route.call_count == 1 and p._off_refused == {}


@respx.mock
def test_a_field_passed_as_none_does_not_block_the_switch():
    route = respx.post(URL).mock(return_value=httpx.Response(200, json=ok_payload("ok")))
    llm = FreeLLM([prov()], hedge=False)
    llm.text("hi", reasoning=False, reasoning_effort=None)
    assert sent(route)["reasoning_effort"] == "none"
    route.mock(return_value=httpx.Response(200, text=SSE_OK))
    assert "".join(llm.stream("hi", reasoning=False, reasoning_effort=None)) == "hi"
    assert sent(route)["reasoning_effort"] == "none" and route.call_count == 2


@respx.mock
def test_what_was_learned_is_forgotten_on_reset_and_survives_a_changed_list():
    route = respx.post(URL).mock(side_effect=[MANDATORY, httpx.Response(200, json=ok_payload("ok"))])
    p = prov()
    llm = FreeLLM([p], hedge=False)
    llm.text("hi", reasoning=False)
    assert p.off_options("m") == [LOW]
    p.OPTIONS = [LOW]  # discovery now knows the model cannot stop: the list got shorter
    assert p.off_fields("m") == LOW
    p.OPTIONS = [OFF]  # or lost the option that worked
    assert p.off_fields("m") == {}
    p.OPTIONS = [OFF, LOW]
    llm.reset_keys()
    assert p.off_fields("m") == OFF and route.call_count == 2


def test_learning_is_per_option_and_never_for_a_router():
    p = prov()
    p.off_learned("m", [OFF])
    p.off_learned("m", [OFF])  # the hedge learned the same thing
    assert list(p._off_refused["m"]) == [json.dumps(OFF)] and p.off_fields("m") == LOW and p.off_fields("other") == OFF
    for cls, router in ((OpenRouter, "openrouter/free"), (Kilo, "kilo-auto/free"), (Kilo, "openrouter/free")):
        r = cls("k", discover=False) if cls is OpenRouter else cls()
        before = r.off_fields(router)
        r.off_learned(router, [before])  # whichever model it reached refused; the next one may not
        assert r.off_fields(router) == before and r._off_refused == {}


@respx.mock
def test_what_was_learned_is_kept_for_an_hour_not_for_ever():
    p = prov()
    p.off_learned("m", [OFF], now=100.0)
    assert p.off_options("m", now=100.0 + 3599) == [LOW]
    assert p.off_options("m", now=100.0 + 3601) == [OFF, LOW]
    p.off_learned("m", [OFF, LOW], now=5000.0)
    assert p.off_fields("m", now=5001.0) == {} and p.off_fields("m", now=9000.0) == OFF

    route = respx.post(URL).mock(side_effect=[MANDATORY, httpx.Response(200, json=ok_payload("ok")),
                                              httpx.Response(200, json=ok_payload("ok"))])
    q = prov()
    q.OFF_MEMORY = 0.05
    llm = FreeLLM([q], hedge=False)
    llm.text("hi", reasoning=False)
    assert q.off_fields("m") == LOW
    time.sleep(0.08)
    llm.text("hi", reasoning=False)
    assert sent(route)["reasoning_effort"] == "none"  # asked again: it may have been chance


@respx.mock
def test_a_none_from_the_caller_does_not_go_upstream_next_to_the_switch():
    route = respx.post(URL).mock(return_value=httpx.Response(200, json=ok_payload("ok")))
    FreeLLM([prov()], hedge=False, reasoning=False).text("hi", reasoning=None, thinking=None, include_reasoning=None)
    body = sent(route)
    assert body["reasoning_effort"] == "none"
    assert not {"reasoning", "thinking", "include_reasoning"} & set(body)
    # without the switch a None is the caller's business, as before
    FreeLLM([prov()], hedge=False).text("hi", thinking=None)
    assert sent(route)["thinking"] is None and "reasoning_effort" not in sent(route)


@respx.mock
def test_a_providers_own_field_never_replaces_the_callers_value():
    class Template(Provider):  # a custom endpoint whose switch is a field freelm does not treat as reasoning
        def reasoning_off(self, model_id):
            return [{"chat_template_kwargs": {"enable_thinking": False}}]

    route = respx.post(URL).mock(return_value=httpx.Response(200, json=ok_payload("ok")))
    llm = FreeLLM([prov(Template)], hedge=False, reasoning=False)
    llm.text("hi")
    assert sent(route)["chat_template_kwargs"] == {"enable_thinking": False}
    llm.text("hi", chat_template_kwargs={"foo": 1})
    assert sent(route)["chat_template_kwargs"] == {"foo": 1}


@respx.mock
def test_a_field_the_caller_set_is_not_ours_to_be_refused():
    class Template(Provider):
        def reasoning_off(self, model_id):
            return [{"chat_template_kwargs": {"enable_thinking": False}}]

    route = respx.post(URL).mock(side_effect=[
        httpx.Response(400, json={"error": {"message": "messages: field required"}}), httpx.Response(200, json=ok_payload("ok"))])
    p = prov(Template)
    with pytest.raises(BadRequest):
        FreeLLM([p], hedge=False, max_attempts=1, reasoning=False).text("hi", chat_template_kwargs={"foo": 1})
    # our field was never in the body: nothing to take out and send again, nothing to learn
    assert route.call_count == 1 and sent(route)["chat_template_kwargs"] == {"foo": 1}
    assert p._off_refused == {}
    sw = engine.OffSwitch(p, build_request("hi", "m", {"chat_template_kwargs": None}, False), "m")
    assert sw.fields == {"chat_template_kwargs": {"enable_thinking": False}}  # a None is not a value


@respx.mock
@pytest.mark.parametrize("switch", [{}, {"reasoning": False}])
@pytest.mark.parametrize("code", ["\u00b2", "\uff14\uff12\uff19", "9" * 5000])
def test_an_odd_code_inside_200_is_an_error_like_any_other(code, switch):
    respx.post(URL).mock(return_value=httpx.Response(200, json={"error": {"code": code, "message": "x"}}))
    respx.post("https://b.test/v1/chat/completions").mock(return_value=httpx.Response(200, json=ok_payload("from b")))
    llm = FreeLLM([prov(), prov(name="b")], hedge=False, strategy="priority")
    assert llm.text("hi", **switch) == "from b"  # the next provider answers: no ValueError out of int()


@respx.mock
def test_a_hedge_that_lost_is_not_sent_again():
    to_a = []  # counted as each request arrives (a route counts a call only once it is answered)

    def a_refuses_slowly(request):
        to_a.append(1)
        time.sleep(0.3)
        return MANDATORY

    def b_answers(request):
        time.sleep(0.05)
        return httpx.Response(200, json=ok_payload("from b"))

    respx.post("https://a.test/v1/chat/completions").mock(side_effect=a_refuses_slowly)
    respx.post("https://b.test/v1/chat/completions").mock(side_effect=b_answers)
    a, b = prov(name="a"), prov(name="b")
    assert FreeLLM([a, b], hedge=0.05, strategy="priority").text("hi", reasoning=False) == "from b"
    time.sleep(0.5)  # a's refusal lands after the call is over
    assert len(to_a) == 1 and a._off_refused == {}
    time.sleep(0.2)


@respx.mock
def test_an_async_stream_is_not_sent_again_after_the_deadline():
    async def slow_refusal(request):
        await asyncio.sleep(0.25)
        return MANDATORY

    route = respx.post(URL).mock(side_effect=slow_refusal)
    p = prov()

    async def main():
        async with AsyncFreeLLM([p], hedge=False, timeout=0.2, max_attempts=1) as llm:
            return "".join([t async for t in llm.astream("hi", reasoning=False)])

    with pytest.raises(FreeLLMError):
        asyncio.run(main())
    assert route.call_count == 1 and p._off_refused == {}


@respx.mock
def test_a_stream_sent_again_is_timed_from_the_send_that_answered():
    def slow_refusal(request):
        time.sleep(0.3)
        return MANDATORY

    respx.post(URL).mock(side_effect=[slow_refusal, httpx.Response(200, text=SSE_OK)])
    took = []
    llm = FreeLLM([prov()], hedge=False, on_event=lambda e: e.kind == "success" and took.append(e.latency_ms))
    assert "".join(llm.stream("hi", reasoning=False)) == "hi"
    assert len(took) == 1 and took[0] < 250  # the refused send is not the model's speed


@respx.mock
def test_an_async_stream_sent_again_is_timed_from_the_send_that_answered():
    async def slow_refusal(request):
        await asyncio.sleep(0.3)
        return MANDATORY

    respx.post(URL).mock(side_effect=[slow_refusal, httpx.Response(200, text=SSE_OK)])
    took = []

    async def main():
        async with AsyncFreeLLM([prov()], hedge=False,
                                on_event=lambda e: e.kind == "success" and took.append(e.latency_ms)) as llm:
            return "".join([t async for t in llm.astream("hi", reasoning=False)])

    assert asyncio.run(main()) == "hi"
    assert len(took) == 1 and took[0] < 250


@respx.mock
def test_a_hedge_that_lost_is_timed_from_its_first_send():
    to_a = []

    def a_side(request):
        to_a.append(1)
        if len(to_a) == 1:
            time.sleep(0.2)
            return MANDATORY
        time.sleep(0.6)  # sent again, and still waiting when b wins
        return httpx.Response(200, text=SSE_OK)

    def b_side(request):
        time.sleep(0.3)
        return httpx.Response(200, text=SSE_OK)

    respx.post("https://a.test/v1/chat/completions").mock(side_effect=a_side)
    respx.post("https://b.test/v1/chat/completions").mock(side_effect=b_side)
    a, b = prov(name="a"), prov(name="b")
    assert "".join(FreeLLM([a, b], hedge=0.05, strategy="priority").stream("hi", reasoning=False)) == "hi"
    # about 350 ms since a was first sent; 150 since its second send, which is not how slow it was
    assert len(to_a) == 2 and a.keys[0].ewma_latency > 300
    time.sleep(0.8)  # a's late answer lands before the mock goes away


@respx.mock
def test_the_clock_restarts_only_when_a_stream_is_really_sent_again():
    route = respx.post(URL).mock(side_effect=[httpx.Response(200, text=SSE_OK), MANDATORY, httpx.Response(200, text=SSE_OK)])
    p = prov()
    llm = FreeLLM([p], hedge=False)
    once = Candidate(p, p.keys[0], "m")
    llm._open(once, build_request("hi", "m", {}, False), False)[0].close()
    assert once.sent_at == 0.0  # sent once: every number as it was before the option existed
    twice = Candidate(p, p.keys[0], "m")
    llm._open(twice, build_request("hi", "m", {}, False), False)[0].close()
    assert twice.sent_at > 0.0 and route.call_count == 3


@respx.mock
def test_no_second_send_once_the_call_is_out_of_time_or_over():
    def slow_refusal(request):
        time.sleep(0.25)
        return MANDATORY

    route = respx.post(URL).mock(side_effect=slow_refusal)
    p = prov()
    with pytest.raises(FreeLLMError):
        FreeLLM([p], hedge=False, timeout=0.2, max_attempts=1).text("hi", reasoning=False)
    assert route.call_count == 1 and p._off_refused == {}
    q = prov()
    with pytest.raises(FreeLLMError):
        "".join(FreeLLM([q], hedge=False, timeout=0.2, max_attempts=1).stream("hi", reasoning=False))
    assert route.call_count == 2 and q._off_refused == {}

    # an attempt the call has already left (a hedge that lost) stops at the refusal too
    route.mock(side_effect=None, return_value=MANDATORY)
    p = prov()
    llm = FreeLLM([p], hedge=False)
    cand = Candidate(p, p.keys[0], "m")
    cand.dropped = True
    with pytest.raises(FreeLLMError, match="no time left"):
        llm._do(cand, build_request("hi", "m", {}, False), None)
    assert route.call_count == 3


@respx.mock
def test_a_400_about_reasoning_without_the_switch_is_not_retried():
    route = respx.post(URL).mock(return_value=MANDATORY)
    with pytest.raises(BadRequest):
        FreeLLM([prov()], hedge=False).text("hi", reasoning_effort="none")  # the caller's own field
    assert route.call_count == 1


@pytest.mark.parametrize("status,body,coded,again,then", [
    (400, "Reasoning is mandatory for this endpoint", True, True, LOW),
    (422, "reasoning_effort 'none' is not supported for this model.", True, True, LOW),
    (400, "Thinking level MINIMAL is not supported for this model.", True, True, LOW),
    (400, "messages: field required", True, True, {}),  # not our words: as the caller wrote it
    (400, "", True, True, {}),
    (429, "reasoning quota exceeded", True, False, OFF),
    (500, "reasoning backend down", True, False, OFF),
    (0, "Reasoning is mandatory for this endpoint", False, True, LOW),  # inside a 200, no usable code
    (0, "upstream connect error", False, False, OFF),
    (400, '{"error":{"code":"tool_use_failed","message":"Failed to call a function","failed_generation":"thinking"}}', True, False, OFF),
    (400, "tool call validation failed: reasoning is not a parameter of save()", True, False, OFF),
])
def test_what_an_answer_does_to_the_attempt(status, body, coded, again, then):
    sw = engine.OffSwitch(prov(), build_request("hi", "m", {}, False), "m")
    assert sw.fields == OFF and not sw.resent
    assert sw.again(status, body, coded=coded) is again and sw.fields == then
    assert sw.resent is again  # with the next option, or as written: either way it goes out again
    plain = engine.OffSwitch(prov(), build_request("hi", "m", {}), "m")  # the switch was not asked for
    assert plain.fields == {} and plain.again(status, body, coded=coded) is False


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
