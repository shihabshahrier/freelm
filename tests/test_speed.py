"""Failover speed: hedged attempts, smart (latency-aware) routing, parallel
discovery, connect timeout."""
import asyncio
import time

import httpx
import pytest
import respx

from conftest import ok_payload
from freelm import AsyncFreeLLM, BadRequest, FreeLLM, ModelSpec, NoProvidersAvailable, Provider
from freelm import _engine as engine
from freelm._types import build_request
from freelm.client import CONNECT_TIMEOUT, _attempt_timeout
from freelm.errors import CONCURRENCY_RETRY, CONCURRENCY_STUCK_RETRY, CONCURRENCY_STUCK_WINDOW, RateLimited, classify
from freelm.providers.base import LATENCY_PRIOR_MS, LATENCY_TTL
from freelm.strategy import Candidate, order_candidates


def prov(name, **kw):
    return Provider("k-" + name, name=name, base_url=f"https://{name}.test/v1",
                    models=[ModelSpec("m", ("chat",))], rpm=None, **kw)


def url(name):
    return f"https://{name}.test/v1/chat/completions"


SSE_OK = 'data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'


# -- pure helpers ---------------------------------------------------------------------


def test_hedge_delay_adapts_to_measured_latency():
    p = prov("a")
    cand = Candidate(p, p.keys[0], "m")
    assert engine.hedge_delay(cand, False, stream=False) is None
    assert engine.hedge_delay(cand, 0, stream=False) is None
    assert engine.hedge_delay(cand, 2.5, stream=False) == 2.5  # fixed
    floor, cap, unmeasured = engine.HEDGE_CHAT
    assert engine.hedge_delay(cand, True, stream=False) == unmeasured
    assert engine.hedge_delay(cand, True, stream=True) == engine.HEDGE_STREAM[2]  # streams hedge sooner
    p.keys[0].ewma_latency = 100.0  # fast key: never below the floor
    assert engine.hedge_delay(cand, True, stream=False) == floor
    p.keys[0].ewma_latency = 2000.0  # 3x its usual latency
    assert engine.hedge_delay(cand, True, stream=False) == 6.0
    p.keys[0].ewma_latency = 60000.0
    assert engine.hedge_delay(cand, True, stream=False) == cap


def test_smart_order_prefers_fast_tries_unknown_and_forgets_old_samples():
    fast, slow, new = prov("fast"), prov("slow"), prov("new")
    now = 1000.0
    for p, ms in ((fast, 300.0), (slow, 9000.0)):
        p.keys[0].ewma_latency, p.keys[0].latency_at = ms, now
    names = lambda: [c.provider.name for c in order_candidates([slow, new, fast], "auto", now, "smart", {})]  # noqa: E731
    assert names() == ["fast", "new", "slow"]  # unknown = typical (LATENCY_PRIOR_MS)
    assert new.expected_latency(now) == LATENCY_PRIOR_MS
    slow.keys[0].latency_at = now - LATENCY_TTL - 1  # stale: slow gets another chance
    assert names() == ["fast", "slow", "new"]  # ties keep the given order
    fast.priority = 1  # priority tiers still come first
    assert names()[-1] == "fast"


def test_connect_timeout_is_short_even_with_a_long_deadline():
    t = _attempt_timeout(60.0, time.monotonic() + 60.0)
    assert t.connect == CONNECT_TIMEOUT and t.read > 50
    assert _attempt_timeout(60.0, time.monotonic() + 2.0).connect <= 2.0


# -- the race ---------------------------------------------------------------------------


@respx.mock
def test_a_slow_provider_is_hedged_and_remembered():
    def slow(req):
        time.sleep(0.6)
        return httpx.Response(200, json=ok_payload("slow"))

    respx.post(url("a")).mock(side_effect=slow)
    fast = respx.post(url("b")).mock(return_value=httpx.Response(200, json=ok_payload("fast")))
    a, b = prov("a"), prov("b")
    events = []
    with FreeLLM([a, b], hedge=0.05, on_event=events.append) as llm:
        t0 = time.monotonic()
        assert llm.chat("hi").text == "fast"
        assert time.monotonic() - t0 < 0.5  # didn't wait for the slow one
        assert [e.kind for e in events[:2]] == ["attempt", "hedge"]
        assert a.keys[0].ewma_latency >= 50  # marked slow ...
        events.clear()
        assert llm.chat("again").text == "fast"  # ... so smart routing goes to b first
        assert [e.provider for e in events if e.kind == "attempt"] == ["b"]
    assert fast.call_count == 2


@respx.mock
def test_hedging_off_waits_for_the_running_attempt():
    def slow(req):
        time.sleep(0.2)
        return httpx.Response(200, json=ok_payload("slow"))

    respx.post(url("a")).mock(side_effect=slow)
    b = respx.post(url("b")).mock(return_value=httpx.Response(200, json=ok_payload("fast")))
    events = []
    with FreeLLM([prov("a"), prov("b")], hedge=False, on_event=events.append) as llm:
        assert llm.chat("hi").text == "slow"
    assert b.call_count == 0 and "hedge" not in [e.kind for e in events]


@respx.mock
def test_a_hedge_failing_fast_keeps_waiting_for_the_original():
    def slow(req):
        time.sleep(0.3)
        return httpx.Response(200, json=ok_payload("slow"))

    respx.post(url("a")).mock(side_effect=slow)
    respx.post(url("b")).mock(return_value=httpx.Response(429, text="limit"))
    with FreeLLM([prov("a"), prov("b")], hedge=0.05) as llm:
        assert llm.chat("hi").text == "slow"


@respx.mock
def test_a_stalled_stream_is_hedged_before_the_first_token():
    def stalled(req):
        time.sleep(0.6)
        return httpx.Response(200, text=SSE_OK.replace("hi", "late"))

    respx.post(url("a")).mock(side_effect=stalled)
    respx.post(url("b")).mock(side_effect=lambda req: httpx.Response(200, text=SSE_OK))
    with FreeLLM([prov("a"), prov("b")], hedge=0.05) as llm:
        t0 = time.monotonic()
        assert "".join(llm.stream("hi")) == "hi"
        assert time.monotonic() - t0 < 0.5
        assert [c["choices"][0]["delta"]["content"] for c in llm.stream_chunks("hi")] == ["hi"]


@respx.mock
def test_an_attempt_that_outlives_the_deadline_is_recorded_as_a_timeout():
    def hang(req):
        time.sleep(1.0)
        return httpx.Response(200, json=ok_payload())

    respx.post(url("a")).mock(side_effect=hang)
    a = prov("a")
    with FreeLLM([a], timeout=0.2) as llm:
        t0 = time.monotonic()
        with pytest.raises(NoProvidersAvailable, match="Transient"):
            llm.chat("hi")
        assert time.monotonic() - t0 < 0.6
    assert a.keys[0].last_error == "transient:0"  # cooled: the next call skips it


@respx.mock
def test_async_hedge_cancels_the_loser():
    cancelled = []

    async def slow(req):
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise
        return httpx.Response(200, json=ok_payload("slow"))

    respx.post(url("a")).mock(side_effect=slow)
    respx.post(url("b")).mock(return_value=httpx.Response(200, json=ok_payload("fast")))

    async def main():
        async with AsyncFreeLLM([prov("a"), prov("b")], hedge=0.05) as llm:
            t0 = time.monotonic()
            assert (await llm.chat("hi")).text == "fast"
            assert time.monotonic() - t0 < 0.5
            await asyncio.sleep(0.05)  # let the cancellation land

    asyncio.run(main())
    assert cancelled  # the slow attempt didn't keep running


@respx.mock
def test_async_stalled_stream_is_hedged():
    async def stalled(req):
        await asyncio.sleep(5)
        return httpx.Response(200, text=SSE_OK.replace("hi", "late"))

    respx.post(url("a")).mock(side_effect=stalled)
    respx.post(url("b")).mock(side_effect=lambda req: httpx.Response(200, text=SSE_OK))

    async def main():
        async with AsyncFreeLLM([prov("a"), prov("b")], hedge=0.05) as llm:
            t0 = time.monotonic()
            assert "".join([t async for t in llm.astream("hi")]) == "hi"
            assert time.monotonic() - t0 < 0.5

    asyncio.run(main())


@respx.mock
def test_sync_discovery_runs_in_parallel():
    def catalog(req):
        time.sleep(0.3)
        return httpx.Response(200, json={"data": [{"id": "m"}]})

    respx.get(url__regex=r"https://p\d\.test/v1/models").mock(side_effect=catalog)
    respx.post(url__regex=r"https://p\d\.test/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=ok_payload()))
    provs = [Provider("k", name=f"p{i}", base_url=f"https://p{i}.test/v1", discover=True) for i in range(4)]
    with FreeLLM(provs) as llm:
        t0 = time.monotonic()
        llm.chat("hi")
        assert time.monotonic() - t0 < 0.9  # 4 x 0.3 s one after another would be 1.2 s
    assert all(p._discovered for p in provs)


# -- thinking models and one-at-a-time free tiers (0.7.8) ------------------------------

THINK = 'data: {"choices":[{"index":0,"delta":{"reasoning":"hm"}}]}\n\n'
BUSY = ('{"error": {"origin": "router", "message": "Your organization reached its limit of concurrent requests. '
        'The limit scales with your organization\'s balance."}}')


class _Slow(httpx.SyncByteStream, httpx.AsyncByteStream):
    """An SSE body that arrives piece by piece: ``[(seconds_before, text), ...]``."""

    def __init__(self, parts):
        self.parts = parts

    def __iter__(self):
        for gap, text in self.parts:
            time.sleep(gap)
            yield text.encode()

    async def __aiter__(self):
        for gap, text in self.parts:
            await asyncio.sleep(gap)
            yield text.encode()


def _thinking(seconds, gap=0.05):
    """A stream that reasons out loud for ``seconds``, then answers "answer"."""
    parts = [(gap, THINK)] * round(seconds / gap) + [(gap, SSE_OK.replace("hi", "answer"))]
    return lambda req: httpx.Response(200, stream=_Slow(parts))


def _goes_quiet(req):
    return httpx.Response(200, stream=_Slow([(0.02, THINK), (0.02, THINK), (0.8, SSE_OK.replace("hi", "late"))]))


def _thinker(name="think"):
    return Provider("k-" + name, name=name, base_url=f"https://{name}.test/v1", rpm=None,
                    models=[ModelSpec("t", ("chat", "reasoning"))])


def _plain(name, n):
    return Provider("k-" + name, name=name, base_url=f"https://{name}.test/v1", rpm=None,
                    models=[ModelSpec(f"p{i}", ("chat",)) for i in range(n)])


def test_which_requests_ask_for_non_thinking_models_first():
    req = lambda model="auto", **kw: build_request("hi", model, kw)  # noqa: E731
    assert engine.avoid_reasoning(req(max_tokens=64))
    assert engine.avoid_reasoning(req("chat:tools", max_completion_tokens=200))
    assert engine.avoid_reasoning(req("vision", max_tokens=64))
    assert not engine.avoid_reasoning(req())  # no cap
    assert not engine.avoid_reasoning(req(max_tokens=engine.THINKING_ROOM))  # room to think
    assert not engine.avoid_reasoning(req("reasoning", max_tokens=64))  # asked for thinking
    assert not engine.avoid_reasoning(req("chat:reasoning", max_tokens=64))
    assert not engine.avoid_reasoning(req("chat:fast", max_tokens=64))  # a size is the caller's preference
    assert not engine.avoid_reasoning(req("large", max_tokens=64))
    assert not engine.avoid_reasoning(req("some/model", max_tokens=64))  # the caller's model
    assert not engine.avoid_reasoning(req(["auto", "large"], max_tokens=64))  # the caller's chain
    assert not engine.avoid_reasoning(req(max_tokens=64, reasoning_effort="low"))


def test_a_thinking_led_provider_goes_second_only_on_a_tie():
    def pair():
        think = Provider("k-t", name="think", base_url="https://think.test/v1", rpm=None,
                         models=[ModelSpec("t1", ("chat", "reasoning")), ModelSpec("t2", ("chat", "reasoning"))])
        mixed = Provider("k-m", name="mixed", base_url="https://mixed.test/v1", rpm=None,
                         models=[ModelSpec("p1", ("chat",)), ModelSpec("t3", ("chat", "reasoning")), ModelSpec("p2", ("chat",))])
        return think, mixed

    def order(provs, avoid=True, strategy="smart"):
        return [c.model for c in order_candidates(list(provs), "auto", 1000.0, strategy, {}, avoid)]

    usual = ["t1", "p1", "t2", "t3", "p2"]  # the given order, breadth-first
    assert order(pair(), avoid=False) == usual
    # nothing separates the two: the one that leads with a plain model goes first.
    # Each provider's own order and the interleave are untouched.
    assert order(pair()) == ["p1", "t1", "t3", "t2", "p2"]
    for strategy in ("priority", "latency", "quota_aware"):
        assert order(pair(), strategy=strategy) == usual  # only the default strategy has the tiebreak

    think, mixed = pair()
    mixed.priority = 1  # a priority tier is not a tie
    assert order((think, mixed)) == usual
    think, mixed = pair()
    mixed.keys[0].ewma_latency, mixed.keys[0].latency_at = 9000.0, 1000.0  # nor is a slow sample
    assert order((think, mixed)) == usual
    think, mixed = pair()
    think.prefer = ["t2"]  # nor a model the caller put first through prefer
    assert order((think, mixed)) == ["t2", "p1", "t1", "t3", "p2"]


@respx.mock
def test_a_capped_request_on_a_fresh_pool_starts_on_a_model_that_does_not_think():
    a = respx.post(url("think")).mock(return_value=httpx.Response(200, json=ok_payload("thought")))
    respx.post(url("b")).mock(return_value=httpx.Response(200, json=ok_payload("plain")))
    with FreeLLM([_thinker(), prov("b")]) as llm:
        assert llm.text("hi", max_tokens=64) == "plain" and a.call_count == 0
    with FreeLLM([_thinker(), prov("b")]) as llm:
        assert llm.text("hi") == "thought"  # no cap: the given order
    with FreeLLM([_thinker(), prov("b")]) as llm:
        assert llm.text("hi", model="reasoning", max_tokens=64) == "thought"
    with FreeLLM([_thinker()]) as llm:
        assert llm.text("hi", max_tokens=64) == "thought"  # nothing else to try: still served


@respx.mock
def test_capped_requests_still_learn_to_leave_a_hung_provider():
    asked = []

    def hang(req):
        asked.append(1)  # counted on arrival: the route itself counts a call only once it returns
        time.sleep(0.6)
        return httpx.Response(200, json=ok_payload("late"))

    respx.post(url("plain")).mock(side_effect=hang)
    respx.post(url("think")).mock(return_value=httpx.Response(200, json=ok_payload("thought")))
    with FreeLLM([_thinker(), _plain("plain", 3)], hedge=0.1) as llm:
        t0 = time.monotonic()
        # the tie puts the plain provider first; it hangs; the hedge goes to the
        # other provider, not to the hung one's second model
        assert llm.text("hi", max_tokens=64) == "thought"
        assert time.monotonic() - t0 < 0.5
        for _ in range(3):  # ... and it is now known to be slow: no longer a tie
            assert llm.text("hi", max_tokens=64) == "thought"
    assert len(asked) == 1


@respx.mock
def test_a_capped_request_reaches_the_next_provider_before_a_second_dead_model():
    dead = respx.post(url("dead")).mock(return_value=httpx.Response(404, json={"error": {"message": "model not found"}}))
    respx.post(url("think")).mock(return_value=httpx.Response(200, json=ok_payload("thought")))
    with FreeLLM([_thinker(), _plain("dead", 14)], hedge=False) as llm:
        assert llm.text("hi", max_tokens=64) == "thought"
    assert dead.call_count == 1  # not twelve attempts on one provider's plain models


@respx.mock
def test_a_hedge_goes_to_another_provider_not_to_the_hung_ones_next_key():
    asked = []

    def hang(req):
        asked.append(req.headers["authorization"])
        time.sleep(2.0)
        return httpx.Response(200, json=ok_payload("late"))

    respx.post(url("a")).mock(side_effect=hang)
    respx.post(url("b")).mock(return_value=httpx.Response(200, json=ok_payload("fast")))
    two_keys = Provider(["k-1", "k-2"], name="a", base_url="https://a.test/v1", rpm=None, models=[ModelSpec("m", ("chat",))])
    with FreeLLM([two_keys, prov("b")], hedge=0.1) as llm:
        t0 = time.monotonic()
        assert llm.text("hi") == "fast"  # keys rotate between picks: the hedge used to go to k-2
        assert time.monotonic() - t0 < 1.5
    assert len(asked) == 1


@respx.mock
def test_with_one_provider_the_hedge_still_goes_to_its_next_key():
    asked = []

    def slow_first(req):
        asked.append(req.headers["authorization"])
        if len(asked) == 1:
            time.sleep(2.0)
            return httpx.Response(200, json=ok_payload("late"))
        return httpx.Response(200, json=ok_payload("fast"))

    respx.post(url("a")).mock(side_effect=slow_first)
    two_keys = Provider(["k-1", "k-2"], name="a", base_url="https://a.test/v1", rpm=None, models=[ModelSpec("m", ("chat",))])
    with FreeLLM([two_keys], hedge=0.1) as llm:
        t0 = time.monotonic()
        assert llm.text("hi") == "fast"
        assert time.monotonic() - t0 < 1.5
    assert len(set(asked)) == 2  # nowhere else to go: the other key, as before


REJECTED = httpx.Response(400, json={"error": {"message": "unsupported parameter: response_format"}})


@respx.mock
def test_two_rejections_do_not_abandon_an_attempt_that_is_still_running():
    def slow_but_fine(req):
        time.sleep(0.5)
        return httpx.Response(200, json=ok_payload("from a"))

    respx.post(url("a")).mock(side_effect=slow_but_fine)
    b = respx.post(url("b")).mock(return_value=REJECTED)
    c = respx.post(url("c")).mock(return_value=REJECTED)
    d = respx.post(url("d")).mock(return_value=httpx.Response(200, json=ok_payload("from d")))
    with FreeLLM([prov("a"), prov("b"), prov("c"), prov("d")], hedge=0.1) as llm:
        # a took the request and is working on it; b and c refuse it. That used
        # to raise BadRequest on the spot and throw a's answer away.
        assert llm.text("hi") == "from a"
    assert b.call_count == 1 and c.call_count == 1
    assert d.call_count == 0  # nothing new is started once the request has been refused twice


@respx.mock
def test_two_rejections_still_raise_when_the_running_attempt_fails_too():
    def slow_then_down(req):
        time.sleep(0.4)
        return httpx.Response(503, text="overloaded")

    respx.post(url("a")).mock(side_effect=slow_then_down)
    respx.post(url("b")).mock(return_value=REJECTED)
    respx.post(url("c")).mock(return_value=REJECTED)
    d = respx.post(url("d")).mock(return_value=httpx.Response(200, json=ok_payload("from d")))
    with FreeLLM([prov("a"), prov("b"), prov("c"), prov("d")], hedge=0.1) as llm:
        t0 = time.monotonic()
        with pytest.raises(BadRequest):
            llm.text("hi")
        assert time.monotonic() - t0 >= 0.35  # it waited for a, and no longer
    assert d.call_count == 0


@respx.mock
def test_two_rejections_raise_at_the_deadline_when_the_running_attempt_hangs():
    def hang(req):
        time.sleep(2.0)
        return httpx.Response(200, json=ok_payload("late"))

    respx.post(url("a")).mock(side_effect=hang)
    respx.post(url("b")).mock(return_value=REJECTED)
    respx.post(url("c")).mock(return_value=REJECTED)
    with FreeLLM([prov("a"), prov("b"), prov("c")], hedge=0.1, timeout=0.6) as llm:
        t0 = time.monotonic()
        with pytest.raises(BadRequest):  # the rejection, not "no providers available"
            llm.text("hi")
        assert 0.5 <= time.monotonic() - t0 < 1.5  # at the deadline: not at once, not when a returns


@respx.mock
def test_with_no_timeout_two_rejections_wait_a_bounded_time(monkeypatch):
    monkeypatch.setattr(engine, "REJECTED_PATIENCE", 0.4)

    def hang(req):
        time.sleep(2.0)
        return httpx.Response(200, json=ok_payload("late"))

    respx.post(url("a")).mock(side_effect=hang)
    respx.post(url("b")).mock(return_value=REJECTED)
    respx.post(url("c")).mock(return_value=REJECTED)
    with FreeLLM([prov("a"), prov("b"), prov("c")], hedge=0.1, timeout=None) as llm:
        t0 = time.monotonic()
        with pytest.raises(BadRequest):
            llm.text("hi")
        assert 0.4 <= time.monotonic() - t0 < 1.5  # no deadline to end the wait, and still it ends


@respx.mock
def test_async_two_rejections_wait_for_the_running_attempt():
    async def slow_but_fine(req):
        await asyncio.sleep(0.5)
        return httpx.Response(200, json=ok_payload("from a"))

    async def slow_then_down(req):
        await asyncio.sleep(0.4)
        return httpx.Response(503, text="overloaded")

    route = respx.post(url("a")).mock(side_effect=slow_but_fine)
    respx.post(url("b")).mock(return_value=REJECTED)
    respx.post(url("c")).mock(return_value=REJECTED)

    async def main():
        async with AsyncFreeLLM([prov("a"), prov("b"), prov("c")], hedge=0.1) as llm:
            assert await llm.text("hi") == "from a"
        route.mock(side_effect=slow_then_down)
        async with AsyncFreeLLM([prov("a"), prov("b"), prov("c")], hedge=0.1) as llm:
            with pytest.raises(BadRequest):
                await llm.text("hi")

    asyncio.run(main())


def test_hedge_time_gives_a_thinking_stream_bounded_patience():
    d = 3.0
    assert engine.hedge_time(100.0, 0.0, d, None) == 103.0  # nothing heard: the plain delay
    assert engine.hedge_time(100.0, 104.0, d, None) == 107.0  # heard at 104: one delay of silence from there
    assert engine.hedge_time(100.0, 111.5, d, None) == 100.0 + engine.THINKING_PATIENCE * d  # ... with an end
    assert engine.hedge_time(100.0, 104.0, d, 118.0) == 106.0  # no later than a third of the way to the deadline
    assert engine.hedge_time(100.0, 100.5, d, 102.0) == 103.0  # and never sooner than the plain delay


@respx.mock
def test_a_stream_that_is_thinking_is_not_hedged():
    respx.post(url("a")).mock(side_effect=_thinking(0.75))
    b = respx.post(url("b")).mock(side_effect=lambda req: httpx.Response(200, text=SSE_OK))
    events = []
    with FreeLLM([prov("a"), prov("b")], hedge=0.3, on_event=events.append) as llm:
        # 0.75 s of reasoning: longer than the delay, inside the patience (1.2 s)
        assert "".join(llm.stream("hi")) == "answer"
    assert b.call_count == 0 and "hedge" not in [e.kind for e in events]


@respx.mock
def test_a_stream_that_thinks_too_long_is_hedged():
    respx.post(url("a")).mock(side_effect=_thinking(2.0))
    respx.post(url("b")).mock(side_effect=lambda req: httpx.Response(200, text=SSE_OK))
    with FreeLLM([prov("a"), prov("b")], hedge=0.1) as llm:
        t0 = time.monotonic()
        assert "".join(llm.stream("hi")) == "hi"  # the patience ends 0.4 s in
        assert 0.3 < time.monotonic() - t0 < 1.5


@respx.mock
def test_a_thinking_stream_is_hedged_in_time_for_a_short_deadline():
    respx.post(url("a")).mock(side_effect=_thinking(2.0))
    respx.post(url("b")).mock(side_effect=lambda req: httpx.Response(200, text=SSE_OK))
    with FreeLLM([prov("a"), prov("b")], hedge=0.3, timeout=1.0) as llm:
        assert "".join(llm.stream("hi")) == "hi"  # hedged a third of the way to the deadline, not 1.2 s in


@respx.mock
def test_a_stream_that_goes_quiet_after_thinking_is_still_hedged():
    respx.post(url("a")).mock(side_effect=_goes_quiet)
    respx.post(url("b")).mock(side_effect=lambda req: httpx.Response(200, text=SSE_OK))
    with FreeLLM([prov("a"), prov("b")], hedge=0.1) as llm:
        t0 = time.monotonic()
        assert "".join(llm.stream("hi")) == "hi"
        assert time.monotonic() - t0 < 0.6


@respx.mock
def test_async_streams_get_the_same_patience():
    b = respx.post(url("b")).mock(side_effect=lambda req: httpx.Response(200, text=SSE_OK))

    async def main():
        respx.post(url("a")).mock(side_effect=_thinking(0.75))
        async with AsyncFreeLLM([prov("a"), prov("b")], hedge=0.3) as llm:
            assert "".join([t async for t in llm.astream("hi")]) == "answer"
        assert b.call_count == 0
        respx.post(url("a")).mock(side_effect=_goes_quiet)
        async with AsyncFreeLLM([prov("a"), prov("b")], hedge=0.1) as llm:
            t0 = time.monotonic()
            assert "".join([t async for t in llm.astream("hi")]) == "hi"
            assert time.monotonic() - t0 < 0.6

    asyncio.run(main())


def test_a_concurrency_limit_rests_the_key_for_a_moment_not_a_minute():
    exc = classify(429, {}, BUSY, "requesty")
    assert isinstance(exc, RateLimited) and exc.busy and exc.retry_after is None
    timed = classify(429, {"retry-after": "7"}, BUSY, "requesty")
    assert timed.retry_after == 7.0 and not timed.busy  # the provider's own time wins
    assert not classify(429, {}, '{"error": {"message": "Rate limit exceeded"}}', "requesty").busy

    p = prov("a")
    k, cand = p.keys[0], Candidate(p, p.keys[0], "m")
    engine.apply_error(cand, exc, 100.0)
    assert k.cooldown_until == 100.0 + CONCURRENCY_RETRY and k.last_error == "rate_limited:busy"
    engine.apply_error(cand, exc, 100.05)  # a second attempt that was already on its way: not a stuck slot
    assert k.cooldown_until == 100.05 + CONCURRENCY_RETRY
    engine.apply_error(cand, exc, 103.0)  # refused again after resting: the provider still counts something
    assert k.cooldown_until == 103.0 + CONCURRENCY_STUCK_RETRY
    engine.apply_success(cand, 50.0, 140.0)
    engine.apply_error(cand, exc, 141.0)  # a success in between starts over
    assert k.cooldown_until == 141.0 + CONCURRENCY_RETRY
    later = k.cooldown_until + CONCURRENCY_STUCK_WINDOW + 1.0
    engine.apply_error(cand, exc, later)  # and so does a long time
    assert k.cooldown_until == later + CONCURRENCY_RETRY

    fresh = prov("f")  # a marker restored from saved state, its rest long over (cooldown 0)
    fresh.keys[0].last_error = "rate_limited:busy"
    engine.apply_error(Candidate(fresh, fresh.keys[0], "m"), exc, 5.0)
    assert fresh.keys[0].cooldown_until == 5.0 + CONCURRENCY_RETRY

    q = prov("q")  # a provider that scopes its 429s to the model keeps its usual bench
    exc.scope = "upstream"
    engine.apply_error(Candidate(q, q.keys[0], "m"), exc, 100.0)
    assert q.model_wait("m", 100.0) == engine.MODEL_THROTTLE_TTL and q.keys[0].cooldown_until == 0.0


@respx.mock
def test_a_hedge_refused_for_concurrency_does_not_bench_the_only_key():
    seen = []

    def one_at_a_time(req):
        seen.append(1)
        if len(seen) > 1:
            return httpx.Response(429, text=BUSY)
        time.sleep(0.3)
        return httpx.Response(200, json=ok_payload("done"))

    respx.post(url("a")).mock(side_effect=one_at_a_time)
    with FreeLLM([_plain("a", 2)], hedge=0.05) as llm:
        assert llm.text("hi") == "done"
        assert len(seen) == 2  # the hedge went out on the busy key and was refused
        assert llm.providers[0].keys[0].cooldown_until - time.monotonic() < CONCURRENCY_RETRY
