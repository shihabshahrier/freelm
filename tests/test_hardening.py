"""Hardening from the 2026-10 review: error taxonomy edge cases, secret-safe
reprs, persistence correctness, discovery tagging and model-list control."""
import asyncio
import json
import time

import httpx
import pytest
import respx

from conftest import ok_payload
from freelm import (
    AsyncFreeLLM,
    BadRequest,
    Cerebras,
    ConfigError,
    FreeLLM,
    GoogleAIStudio,
    Groq,
    ModelNotFound,
    ModelSpec,
    NoProvidersAvailable,
    OpenRouter,
    Requesty,
)
from freelm._state import DISABLED_TTL, StateStore
from freelm.discovery import _size_tags, to_specs
from freelm.errors import (
    KEY_LIMIT_MAX_REST,
    KEY_LIMIT_MIN_REST,
    AuthError,
    QuotaExhausted,
    RateLimited,
    Transient,
    classify,
)
from freelm.registry import resolve_models

OR_URL = "https://openrouter.ai/api/v1/chat/completions"
OR_MODELS = "https://openrouter.ai/api/v1/models"
G_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
CEREBRAS_URL = "https://api.cerebras.ai/v1/chat/completions"


# -- error taxonomy -------------------------------------------------------------


@pytest.mark.parametrize(
    "status,body,cls",
    [
        (520, "cloudflare: web server returned an unknown error", Transient),
        (524, "a timeout occurred", Transient),
        (501, "not implemented", Transient),
        (400, '{"error":{"code":400,"message":"API key not valid. Please pass a valid API key.",'
              '"status":"INVALID_ARGUMENT","details":[{"reason":"API_KEY_INVALID"}]}}', AuthError),
        (400, '{"error":{"message":"User location is not supported for the API use."}}', AuthError),
        (403, '{"error":{"message":"Your input was flagged by moderation","code":403}}', BadRequest),
        (413, "Request too large for model `llama` on tokens per minute (TPM): Limit 6000", ModelNotFound),
        (400, "Please reduce the length of the messages or completion", ModelNotFound),
        (451, "unavailable for legal reasons", BadRequest),
        (418, "teapot", BadRequest),
    ],
)
def test_classify_never_returns_a_bare_abort(status, body, cls):
    assert type(classify(status, {}, body, "p")) is cls


def test_capability_404_does_not_bench_the_model():
    err = classify(404, {}, '{"error":{"message":"No endpoints found that support tool use."}}', "openrouter")
    assert isinstance(err, ModelNotFound) and err.gone is False
    gone = classify(404, {}, '{"error":{"message":"No endpoints found for x/y:free."}}', "openrouter")
    assert gone.gone is True


@respx.mock
def test_groq_413_tpm_fails_over_instead_of_raising():
    respx.post(GROQ_URL).mock(return_value=httpx.Response(413, text="Request too large ... tokens per minute (TPM)"))
    respx.post(G_URL).mock(return_value=httpx.Response(200, json=ok_payload("g")))
    groq = Groq("gsk_test", discover=False, models=[ModelSpec("m", ("chat",))])
    with FreeLLM([groq, GoogleAIStudio("k")]) as llm:
        assert llm.chat("long prompt").provider == "google"
    assert groq.keys[0].disabled is False


@respx.mock
def test_moderation_403_does_not_disable_the_key():
    respx.post(OR_URL).mock(return_value=httpx.Response(403, text='{"error":{"message":"input was flagged"}}'))
    respx.post(G_URL).mock(return_value=httpx.Response(200, json=ok_payload("g")))
    with FreeLLM([OpenRouter("k", discover=False), GoogleAIStudio("k2")]) as llm:
        assert llm.chat("hi").provider == "google"
        assert llm.providers[0].keys[0].disabled is False


@respx.mock
def test_402_naming_the_model_benches_model_not_key():
    body = '{"message":"Payment required to use gpt-oss-120b on the free tier"}'
    route = respx.post(CEREBRAS_URL).mock(
        side_effect=lambda req: httpx.Response(402, text=body)
        if json.loads(req.content)["model"] == "gpt-oss-120b"
        else httpx.Response(200, json=ok_payload("free-model"))
    )
    c = Cerebras("csk-test", discover=False, models=[ModelSpec("gpt-oss-120b", ("chat",)), ModelSpec("qwen", ("chat",))])
    with FreeLLM([c]) as llm:
        assert llm.chat("hi").text == "free-model"
        assert llm.chat("hi").text == "free-model"
    assert c.keys[0].disabled is False
    assert [json.loads(x.request.content)["model"] for x in route.calls] == ["gpt-oss-120b", "qwen", "qwen"]


@respx.mock
def test_cerebras_429_benches_the_model_not_the_key():
    # gpt-oss-120b allows 5 requests a minute on the trial and qwen-3.8-27b 300:
    # the first one running out must not take the key's other models with it
    route = respx.post(CEREBRAS_URL).mock(
        side_effect=lambda req: httpx.Response(429, headers={"retry-after": "12"}, text='{"message":"Requests per minute limit exceeded"}')
        if json.loads(req.content)["model"] == "gpt-oss-120b"
        else httpx.Response(200, json=ok_payload("other-model"))
    )
    c = Cerebras("csk-test", discover=False, models=[ModelSpec("gpt-oss-120b", ("chat",)), ModelSpec("qwen", ("chat",))])
    assert c.rate_limit_scope("") == "model"
    with FreeLLM([c]) as llm:
        assert llm.chat("hi").text == "other-model"
        assert llm.chat("hi").text == "other-model"
    assert c.keys[0].disabled is False
    assert [json.loads(x.request.content)["model"] for x in route.calls] == ["gpt-oss-120b", "qwen", "qwen"]


def test_groq_keeps_no_key_wide_daily_cap():
    # 10 requests a minute and 100 a day per model on 2026-12-22. Both are per
    # model: the key is paced at the three built-in chat models' 10 each and
    # carries no daily cap of its own (it counted 1,000, which no model allows).
    g = Groq("gsk_test", discover=False)
    assert (g.rpm, g.rpd) == (30, None)
    assert g.keys[0].bucket.rate_per_min == 30 and g.keys[0].rpd is None
    assert g.rate_limit_scope("") == "model"  # what makes a per-model limit safe to meet
    assert Groq("gsk_test", discover=False, rpm=10).rpm == 10  # your own figure still wins


@respx.mock
def test_402_account_wide_still_disables_key():
    respx.post(CEREBRAS_URL).mock(return_value=httpx.Response(402, text='{"message":"Payment required"}'))
    c = Cerebras("csk-test", discover=False)
    llm = FreeLLM([c])
    with pytest.raises(NoProvidersAvailable):
        llm.chat("hi")
    assert c.keys[0].disabled is True
    llm.close()


@respx.mock
def test_retry_after_zero_means_retry_now():
    err = classify(429, {"retry-after": "0"}, "slow down", "p")
    assert isinstance(err, RateLimited) and err.retry_after == 0.0
    respx.post(OR_URL).mock(side_effect=[httpx.Response(429, headers={"retry-after": "0"}),
                                         httpx.Response(200, json=ok_payload("ok"))])
    with FreeLLM([OpenRouter("k", discover=False)], wait=True, max_wait=5) as llm:
        k = llm.providers[0].keys[0]
        llm.chat("hi")
        assert k.cooldown_until <= time.monotonic()


def test_chat_rejects_stream_kwarg():
    with FreeLLM([OpenRouter("k", discover=False)]) as llm:
        with pytest.raises(ConfigError):
            llm.chat("hi", stream=True)


# -- secrets never in reprs ------------------------------------------------------------


@respx.mock
def test_reprs_never_contain_raw_keys():
    secret = "sk-or-v1-THIS-IS-A-VERY-SECRET-KEY-123456"
    respx.post(OR_URL).mock(return_value=httpx.Response(401, text="no"))
    llm = FreeLLM([OpenRouter(secret, discover=False)])
    with pytest.raises(NoProvidersAvailable) as ei:
        llm.chat("hi")
    dumps = [repr(ei.value.attempts), str(ei.value), repr(llm.providers[0].keys), repr(llm.health())]
    assert all("VERY-SECRET" not in d for d in dumps)
    llm.close()


# -- persistence ----------------------------------------------------------------------


def test_state_expired_daily_window_resets_counter(tmp_path):
    store = StateStore(str(tmp_path / "state.json"))
    # Requesty: a 24-hour window (OpenRouter follows the UTC day, see test_state.py)
    p = Requesty("rq-abc", discover=False)
    k = p.keys[0]
    k.rpd_used = 50
    k.rpd_reset = 10.0  # window already over by the time we save
    store.save([p], now_mono=20.0)
    p2 = Requesty("rq-abc", discover=False)
    store.load_into([p2], 0.0)
    assert p2.keys[0].rpd_used == 0  # a new day, not another 24h of "exhausted"


def test_state_tolerates_bad_field_types(tmp_path):
    f = tmp_path / "state.json"
    p = OpenRouter("sk-or-abc", discover=False)
    from freelm._state import _key_id

    f.write_text(json.dumps({_key_id("openrouter", "sk-or-abc"): {"rpd_used": "n/a", "rpd_reset_wall": "x",
                                                                   "cooldown_until_wall": None, "disabled": False}}))
    StateStore(str(f)).load_into([p], 0.0)  # must not raise
    assert p.keys[0].rpd_used == 0


def test_state_disabled_flag_expires(tmp_path):
    from freelm._state import _key_id

    f = tmp_path / "state.json"
    old = time.time() - DISABLED_TTL - 60
    f.write_text(json.dumps({_key_id("openrouter", "k"): {"disabled": True, "disabled_since_wall": old}}))
    p = OpenRouter("k", discover=False)
    StateStore(str(f)).load_into([p], 0.0)
    assert p.keys[0].disabled is False  # a day later the key gets another chance

    f.write_text(json.dumps({_key_id("openrouter", "k"): {"disabled": True, "disabled_since_wall": time.time()}}))
    p = OpenRouter("k", discover=False)
    StateStore(str(f)).load_into([p], 0.0)
    assert p.keys[0].disabled is True


def test_state_save_leaves_no_temp_files(tmp_path):
    store = StateStore(str(tmp_path / "state.json"))
    p = OpenRouter("k", discover=False)
    for _ in range(5):
        store.save([p], 0.0)
    assert sorted(x.name for x in tmp_path.iterdir()) == ["state.json"]


@respx.mock
def test_reset_keys_gives_a_clean_slate():
    respx.post(OR_URL).mock(return_value=httpx.Response(401, text="bad"))
    llm = FreeLLM([OpenRouter("k", discover=False)])
    with pytest.raises(NoProvidersAvailable):
        llm.chat("hi")
    assert llm.providers[0].keys[0].disabled
    llm.reset_keys()
    assert not llm.providers[0].keys[0].disabled
    assert llm.health()[0]["ready"] is True
    llm.close()


# -- discovery & model lists ------------------------------------------------------------


@pytest.mark.parametrize(
    "mid,tags",
    [
        ("gemini-2.5-flash", []),
        ("minimax-m2", []),
        ("gpt-4o-mini", ["small", "fast"]),
        ("gemini-2.5-flash-lite", ["small", "fast"]),
        ("nemotron-3-super-120b-a12b", ["large"]),
        ("llama-3.1-405b-instruct", ["large"]),
        ("llama-3.1-8b-instant", ["small", "fast"]),
    ],
)
def test_size_tags_match_whole_tokens(mid, tags):
    assert _size_tags(mid) == tags


def test_to_specs_reads_groq_and_mistral_metadata_and_strips_google_prefix():
    specs = to_specs(
        [
            {"id": "llama-3.3-70b-versatile", "context_window": 131072},
            {"id": "mistral-small-latest", "max_context_length": 32000,
             "capabilities": {"completion_chat": True, "function_calling": True, "vision": True}},
            {"id": "mistral-embed", "capabilities": {"completion_chat": False}},
            {"id": "models/gemini-3.1-flash-lite"},
            {"id": "nvidia/nemotron-3.5-content-safety"},
        ],
        free_only=False,
    )
    by = {s.id: s for s in specs}
    assert set(by) == {"llama-3.3-70b-versatile", "mistral-small-latest", "gemini-3.1-flash-lite"}
    assert by["llama-3.3-70b-versatile"].ctx == 131072
    assert {"tools", "vision"} <= set(by["mistral-small-latest"].tags)
    assert by["mistral-small-latest"].ctx == 32000


def test_capability_aliases_do_not_fall_back_to_incapable_models():
    models = [ModelSpec("plain", ("chat",))]
    assert resolve_models(models, "chat:tools") == []
    assert resolve_models(models, "vision") == []
    assert resolve_models(models, "reasoning") == ["plain"]  # soft preference
    assert resolve_models(models, "chat:large") == ["plain"]  # soft preference


@respx.mock
def test_tools_request_skips_provider_without_tool_models():
    g = respx.post(G_URL).mock(return_value=httpx.Response(200, json=ok_payload("g")))
    orr = respx.post(OR_URL).mock(return_value=httpx.Response(200, json=ok_payload("or")))
    plain = OpenRouter("k", models=[ModelSpec("plain:free", ("chat",))])
    with FreeLLM([plain, GoogleAIStudio("k2")]) as llm:
        assert llm.chat("hi", model="chat:tools", tools=[{"type": "function"}]).provider == "google"
    assert orr.call_count == 0 and g.call_count == 1


def test_explicit_models_list_is_not_overwritten_by_discovery():
    p = OpenRouter("k", models=[ModelSpec("mine:free", ("chat",))])
    assert p.discover is False
    assert Groq("gsk", models=[ModelSpec("m", ("chat",))]).discover is False
    assert OpenRouter("k").discover is True


@respx.mock
def test_discovery_skips_a_dead_first_key():
    def models(req):
        if req.headers["authorization"] == "Bearer dead":
            return httpx.Response(401)
        return httpx.Response(200, json={"data": [{"id": "fresh/model", "context_window": 1000}]})

    route = respx.get("https://api.groq.com/openai/v1/models").mock(side_effect=models)
    respx.post(GROQ_URL).mock(return_value=httpx.Response(200, json=ok_payload("ok")))
    with FreeLLM([Groq(["dead", "alive"])]) as llm:
        llm.chat("hi")
        assert [m.id for m in llm.providers[0].models] == ["fresh/model"]
    assert route.call_count == 2


@respx.mock
def test_refresh_models_bypasses_disk_cache():
    route = respx.get(OR_MODELS).mock(return_value=httpx.Response(200, json={"data": [{"id": "a/b:free"}]}))
    respx.post(OR_URL).mock(return_value=httpx.Response(200, json=ok_payload("ok")))
    with FreeLLM([OpenRouter("k")]) as llm:
        llm.chat("hi")
        llm.refresh_models()
        llm.chat("hi")
    assert route.call_count == 2


def test_cache_with_wrong_shape_is_ignored(tmp_path, monkeypatch):
    from freelm import _cache

    monkeypatch.setenv("FREELM_CACHE_DIR", str(tmp_path))
    (tmp_path / "models-openrouter.json").write_text(json.dumps(["not", "a", "dict"]))
    assert _cache.load("openrouter") is None
    (tmp_path / "models-openrouter.json").write_text(json.dumps({"data": "nope", "expires_at": 9e12}))
    assert _cache.load("openrouter") is None


def test_async_concurrent_first_calls_discover_once():
    @respx.mock
    async def run():
        route = respx.get(OR_MODELS).mock(return_value=httpx.Response(200, json={"data": [{"id": "a/b:free"}]}))
        respx.post(OR_URL).mock(return_value=httpx.Response(200, json=ok_payload("ok")))
        async with AsyncFreeLLM([OpenRouter("k")]) as llm:
            await asyncio.gather(*(llm.chat("hi") for _ in range(10)))
        return route.call_count

    assert asyncio.run(run()) == 1



def test_discovery_skips_audio_generators_and_partially_priced_entries():
    specs = to_specs(
        [
            {"id": "google/lyria-3-pro-preview", "pricing": {"prompt": "0", "completion": "0"},
             "architecture": {"output_modalities": ["text", "audio"]}},
            {"id": "vendor/img-fee", "pricing": {"prompt": "0", "completion": "0", "image": "0.002"}},
            {"id": "inclusionai/ling-3.1-flash", "pricing": {"prompt": "0", "completion": "0"},
             "architecture": {"output_modalities": ["text"]}},
            {"id": "openrouter/auto", "pricing": {"prompt": "-1", "completion": "-1"}},
        ],
        free_only=True,
    )
    assert [s.id for s in specs] == ["inclusionai/ling-3.1-flash"]


# -- 0.7.6: a restricted Groq organization, a capped OpenRouter key ------------

# Groq's body as public reports logged it in December 2026.
GROQ_RESTRICTED = (
    '{"error":{"message":"Organization has been restricted. Please reach out to support if you '
    'believe this was in error.","type":"invalid_request_error","code":"organization_restricted"}}'
)
THREE_DAYS = 3 * 86400


def _key_limit(kind: str, tail: str) -> str:
    # The message as a public report logged it on 2026-12-16. The JSON around it
    # follows OpenRouter's usual error shape; it is not a captured body.
    return (
        '{"error":{"code":403,"message":"Key limit exceeded (' + kind + ' limit). Manage it using '
        'https://openrouter.ai/workspaces/default/keys/abc $80.60 of $80.00 used; ' + tail
        + ' Limit: Per-API key limit."}}'
    )


def _resets_in(seconds: float) -> str:
    return "resets " + time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(time.time() + seconds)) + "."


@respx.mock
def test_groq_restricted_organization_disables_the_key():
    assert isinstance(classify(400, {}, GROQ_RESTRICTED, "groq"), AuthError)
    route = respx.post(GROQ_URL).mock(return_value=httpx.Response(400, text=GROQ_RESTRICTED))
    respx.post(G_URL).mock(return_value=httpx.Response(200, json=ok_payload("g")))
    groq = Groq("gsk_test", discover=False, models=[ModelSpec("m", ("chat",))])
    with FreeLLM([groq, GoogleAIStudio("k")]) as llm:
        assert llm.chat("hi").provider == "google"
        assert llm.chat("hi").provider == "google"
    assert groq.keys[0].disabled is True and groq.keys[0].last_error == "auth:400"
    assert route.call_count == 1  # the second call does not ask Groq again


def test_openrouter_key_limit_is_a_spent_allowance_not_a_rejected_key():
    err = classify(403, {}, _key_limit("weekly", _resets_in(600)), "openrouter")
    assert isinstance(err, QuotaExhausted)
    assert 480 < err.retry_after <= 600
    # a reset days away is looked at again within the hour: the rest is a
    # monotonic deadline, which runs late on a machine that sleeps
    far = classify(403, {}, _key_limit("weekly", _resets_in(THREE_DAYS)), "openrouter")
    assert far.retry_after == KEY_LIMIT_MAX_REST
    # a lifetime cap names no reset time: there is nothing to wait for
    total = classify(403, {}, _key_limit("total", "does not reset."), "openrouter")
    assert isinstance(total, QuotaExhausted) and total.retry_after is None
    # a reset time already past on this clock still rests the key for a minute
    past = classify(403, {}, _key_limit("daily", "resets 2020-01-01T00:00:00.000Z."), "openrouter")
    assert past.retry_after == KEY_LIMIT_MIN_REST
    # OpenRouter's limits page lists the cap under 402 as well
    as_402 = classify(402, {}, _key_limit("weekly", _resets_in(THREE_DAYS)), "openrouter")
    assert isinstance(as_402, QuotaExhausted) and as_402.retry_after == KEY_LIMIT_MAX_REST
    # a date that does not exist names no reset
    assert classify(403, {}, _key_limit("weekly", "resets 2027-02-30T00:00:00.000Z."), "openrouter").retry_after is None
    # both readings belong to the provider the body was seen from: the same
    # words from another provider keep the class they had
    assert isinstance(classify(403, {}, _key_limit("weekly", _resets_in(600)), "requesty"), AuthError)
    assert isinstance(classify(400, {}, GROQ_RESTRICTED, "openrouter"), BadRequest)
    # a plain 402 names no reset and still disables; any other 403 is a rejected key
    assert classify(402, {}, "Payment required", "openrouter").retry_after is None
    assert isinstance(classify(403, {}, '{"error":{"message":"Forbidden"}}', "openrouter"), AuthError)


@respx.mock
def test_openrouter_key_limit_with_a_reset_rests_the_key_until_then():
    route = respx.post(OR_URL).mock(return_value=httpx.Response(403, text=_key_limit("weekly", _resets_in(THREE_DAYS))))
    respx.post(G_URL).mock(return_value=httpx.Response(200, json=ok_payload("g")))
    with FreeLLM([OpenRouter("k", discover=False), GoogleAIStudio("k2")]) as llm:
        assert llm.chat("hi").provider == "google"
        assert llm.chat("hi").provider == "google"
        k = llm.providers[0].keys[0]
        assert k.disabled is False and k.last_error == "quota:403"
        assert KEY_LIMIT_MAX_REST - 120 < k.wait_time(time.monotonic()) <= KEY_LIMIT_MAX_REST
        assert route.call_count == 1  # resting: the second call does not ask OpenRouter
        llm.reset_keys()  # what to call after raising the limit
        assert k.cooldown_until == 0.0 and k.last_error is None


@respx.mock
def test_openrouter_lifetime_key_limit_reads_as_out_of_quota():
    respx.post(OR_URL).mock(return_value=httpx.Response(403, text=_key_limit("total", "does not reset.")))
    llm = FreeLLM([OpenRouter("k", discover=False)])
    with pytest.raises(NoProvidersAvailable) as e:
        llm.chat("hi")
    k = llm.providers[0].keys[0]
    assert k.disabled is True and k.last_error == "quota:403"
    # it was "auth:403, key invalid/expired?" with advice to run the doctor
    assert "out of credits/quota" in str(e.value) and "freelm doctor" not in str(e.value)
    llm.close()


# -- 0.7.7: a rest that is not cut short, a status line that says why -----------
def test_a_shorter_answer_does_not_cut_a_longer_rest_short():
    from freelm._engine import apply_error
    from freelm.strategy import Candidate

    p = OpenRouter("k", discover=False)
    k = p.keys[0]
    cand = Candidate(p, k, p.models[0].id)
    now = time.monotonic()
    apply_error(cand, QuotaExhausted("openrouter", 403, "Key limit exceeded", retry_after=3600.0), now)
    # two more attempts were already in flight on the same key (a hedge, another call)
    apply_error(cand, Transient("openrouter", 503, "busy"), now + 1)  # before 0.7.7: awake in 30 s at most
    apply_error(cand, RateLimited("openrouter", 429, "slow down", retry_after=5.0), now + 2)  # was: in 5 s
    assert k.cooldown_until == now + 3600.0 and k.last_error == "quota:403"
    # a longer rest still replaces a shorter one, and brings its own reason
    apply_error(cand, RateLimited("openrouter", 429, "slow down", retry_after=7200.0), now + 3)
    assert k.cooldown_until == now + 3 + 7200.0 and k.last_error == "rate_limited"
    # once a rest is over, the next answer sets its own
    later = now + 3 + 7200.0 + 1
    apply_error(cand, RateLimited("openrouter", 429, "slow down", retry_after=5.0), later)
    assert k.cooldown_until == later + 5.0 and k.last_error == "rate_limited"


@respx.mock
def test_a_resting_capped_key_says_why_in_the_status_line():
    import re

    from freelm._engine import provider_status

    respx.post(OR_URL).mock(return_value=httpx.Response(403, text=_key_limit("weekly", _resets_in(THREE_DAYS))))
    llm = FreeLLM([OpenRouter("k", discover=False)])
    with pytest.raises(NoProvidersAvailable) as e:
        llm.chat("hi")
    llm.close()
    # it was "cooling down ~3600s (quota:403)", which reads like a rate limit
    assert re.search(r"openrouter: cooling down ~3\d{3}s \(quota:403, key spending limit reached\)", str(e.value))

    now = time.monotonic()
    # a key that is only rate limited gets no such words
    p = OpenRouter("k", discover=False)
    p.keys[0].cooldown_until, p.keys[0].last_error = now + 30, "rate_limited"
    assert provider_status([p], now) == ["openrouter: cooling down ~30s (rate_limited)"]
    # nor does a rate-limited key beside a disabled one that ran out of credits:
    # the words describe a key that is resting, and that one is not
    p = OpenRouter(["a", "b"], discover=False)
    p.keys[0].disabled, p.keys[0].last_error = True, "quota:402"
    p.keys[1].cooldown_until, p.keys[1].last_error = now + 40, "rate_limited"
    assert provider_status([p], now) == ["openrouter: cooling down ~40s (quota:402, rate_limited)"]
    # nor does one paid model noted on a key that rests for another reason
    p = OpenRouter("k", discover=False)
    p.keys[0].cooldown_until, p.keys[0].last_error = now + 30, "quota:402:model"
    assert provider_status([p], now) == ["openrouter: cooling down ~30s (quota:402:model)"]


@respx.mock
def test_groq_json_mode_failure_stays_a_rejection_on_purpose():
    # Received with a free key on 2026-12-24: the output ran out of tokens.
    body = (
        '{"error":{"message":"Failed to generate JSON. Please adjust your prompt. See \'failed_generation\' for more '
        'details.","type":"invalid_request_error","code":"json_validate_failed","failed_generation":"max completion '
        'tokens reached before generating a valid document"}}'
    )
    assert isinstance(classify(400, {}, body, "groq"), BadRequest)
    route = respx.post(GROQ_URL).mock(return_value=httpx.Response(400, text=body))
    llm = FreeLLM([Groq("gk", discover=False)])
    with pytest.raises(BadRequest) as e:
        llm.chat("Reply in JSON.")
    llm.close()
    # one request, and Groq's own words reach the caller. "Next model" (as for
    # a broken tool call) would ask every Groq model and hide the message: see
    # the note beside _TOOL_GENERATION_HINTS before changing this.
    assert route.call_count == 1 and "Failed to generate JSON" in str(e.value)
