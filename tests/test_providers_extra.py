import json

import httpx
import pytest
import respx

from conftest import ok_payload
from freelm import Cerebras, Groq, Mistral, providers_from_env
from freelm.config import PROVIDER_ENV

# every variable from_env() reads, so a developer's real env can't leak into a test
ALL_ENV_VARS = [v for s in PROVIDER_ENV for v in (*s.key_vars, *(n for _, names in s.option_vars for n in names))]


def test_new_providers_construct():
    for P, host in [(Groq, "groq.com"), (Cerebras, "cerebras.ai"), (Mistral, "mistral.ai")]:
        p = P("key")
        assert host in p.url
        assert p.url.endswith("/chat/completions")
        assert p.resolve_models("auto")  # non-empty default models
        assert p.headers("key")["Authorization"] == "Bearer key"


def test_new_providers_have_discovery_enabled():
    # runtime /models discovery self-corrects their model IDs
    assert Groq("k").discover is True
    assert Cerebras("k").discover is True
    assert Mistral("k").discover is True


def test_from_env_includes_new_providers(monkeypatch):
    for var in ("OPENROUTER_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "NVIDIA_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gk")
    monkeypatch.setenv("CEREBRAS_API_KEY", "ck")
    monkeypatch.setenv("MISTRAL_API_KEY", "mk")
    names = {p.name for p in providers_from_env()}
    assert {"groq", "cerebras", "mistral"} <= names



# -- keyless providers + keyless mode ------------------------------------------------


def test_keyless_providers_send_no_credentials():
    from freelm import Kilo, OVHcloud

    k = Kilo()
    assert k.headers(k.keys[0].key).get("Authorization") is None
    assert k.keys[0].masked() == "(keyless)"
    assert Kilo("my-kilo-key").headers("my-kilo-key")["Authorization"] == "Bearer my-kilo-key"
    o = OVHcloud(keys=["paid-key"])  # an OVH key would be pay-as-you-go: ignored
    assert o.keys[0].masked() == "(keyless)"
    assert o.rate_limit_scope("") == "model"


def test_kilo_is_free_only():
    import pytest

    from freelm import ConfigError, Kilo

    k = Kilo(discover=False)
    assert k.resolve_models("poolside/laguna-s-2.1:free") == ["poolside/laguna-s-2.1:free"]
    assert k.resolve_models("kilo-auto/free") == ["kilo-auto/free"]
    with pytest.raises(ConfigError):
        k.resolve_models("anthropic/claude-sonnet-4.5")


def test_keyless_modes(monkeypatch):
    import pytest

    from freelm import ConfigError, providers_from_env

    for var in (*ALL_ENV_VARS, "FREELM_KEYLESS"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(ConfigError, match="FREELM_KEYLESS=1"):
        providers_from_env()  # the library never goes keyless on its own
    assert [p.name for p in providers_from_env(keyless="auto")] == ["kilo", "ovh"]
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-x")
    assert [p.name for p in providers_from_env(keyless="auto")] == ["google"]
    provs = providers_from_env(keyless=True)
    assert [p.name for p in provs] == ["google", "kilo", "ovh"]
    assert provs[1].priority == 100  # keyless are last resorts
    monkeypatch.setenv("FREELM_KEYLESS", "1")
    assert [p.name for p in providers_from_env()] == ["google", "kilo", "ovh"]


# -- Z.ai, Cohere, Cloudflare Workers AI ----------------------------------------------

CF_ACCOUNT = "0123456789abcdef0123456789abcdef"
CF_CHAT = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT}/ai/v1/chat/completions"
ZAI_CHAT = "https://api.z.ai/api/paas/v4/chat/completions"


def _cf(**kw):
    from freelm import CloudflareWorkersAI

    return CloudflareWorkersAI("cf-token-0123456789", account_id=CF_ACCOUNT, **kw)


def test_more_free_providers_construct():
    from freelm import ZAI, CloudflareWorkersAI, Cohere

    for p, url in [
        (ZAI("zk"), ZAI_CHAT),
        (Cohere("ck"), "https://api.cohere.ai/compatibility/v1/chat/completions"),
        (CloudflareWorkersAI("cft", account_id=CF_ACCOUNT), CF_CHAT),
    ]:
        assert p.url == url
        assert p.headers(p.keys[0].key)["Authorization"] == f"Bearer {p.keys[0].key}"
        assert p.resolve_models("auto")
        assert p.discover is False  # no usable /models list: curated defaults
    # limits are per model on Z.ai and Cohere; Cloudflare's daily allowance is the account's
    assert ZAI("k").rate_limit_scope("") == "model" and Cohere("k").rate_limit_scope("") == "model"
    assert _cf().rate_limit_scope('{"errors":[{"code":3040,"message":"Capacity temporarily exceeded"}]}') == "model"
    assert _cf().rate_limit_scope('{"errors":[{"code":4006,"message":"daily free allocation"}]}') == "key"


def test_zai_only_offers_its_free_flash_models():
    from freelm import ZAI, ConfigError

    z = ZAI("k")
    assert z.resolve_models("vision") == ["glm-4.6v-flash"]
    assert z.resolve_models("glm-4.5-flash") == ["glm-4.5-flash"]
    with pytest.raises(ConfigError, match="not a free model"):
        z.resolve_models("glm-4.6")  # billed against the account balance


def test_cloudflare_needs_a_valid_account_id():
    from freelm import CloudflareWorkersAI, ConfigError

    with pytest.raises(ConfigError, match="CLOUDFLARE_ACCOUNT_ID"):
        CloudflareWorkersAI("tok")
    with pytest.raises(ConfigError, match="32-character"):
        CloudflareWorkersAI("tok", account_id="my-account")
    assert CloudflareWorkersAI("tok", account_id=CF_ACCOUNT.upper()).account_id == CF_ACCOUNT
    # an explicit base_url (e.g. an AI Gateway route) needs no account id
    assert CloudflareWorkersAI("tok", base_url="https://gw.example/v1").url == "https://gw.example/v1/chat/completions"


def test_from_env_builds_the_new_providers(monkeypatch, capsys):
    for var in (*ALL_ENV_VARS, "FREELM_KEYLESS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ZAI_API_KEY", "zk")
    monkeypatch.setenv("CO_API_KEY", "ck")  # the Cohere SDK's variable works too
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cft")
    # a token without its account id is skipped with a notice, not a crash
    assert [p.name for p in providers_from_env()] == ["zai", "cohere"]
    assert "CLOUDFLARE_ACCOUNT_ID" in capsys.readouterr().err
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", CF_ACCOUNT)
    cf = providers_from_env()[-1]
    assert cf.name == "cloudflare" and cf.url == CF_CHAT


@respx.mock
def test_cloudflare_requests_get_room_to_answer():
    from freelm import FreeLLM

    model = "@cf/meta/llama-4-scout-17b-16e-instruct"
    route = respx.post(CF_CHAT).mock(return_value=httpx.Response(200, json=ok_payload("hi", model=model)))
    with FreeLLM([_cf()]) as llm:
        assert llm.chat("hello").text == "hi"
        llm.chat("hello", max_tokens=50)
    first, second = (json.loads(c.request.content) for c in route.calls)
    assert route.calls[0].request.headers["authorization"] == "Bearer cf-token-0123456789"
    assert first["model"] == model
    assert first["max_tokens"] == 4096  # Workers AI would stop at 256 tokens
    assert second["max_tokens"] == 50  # the caller's choice wins


@respx.mock
def test_numeric_tokens_become_text():
    from freelm import FreeLLM

    sse = (
        'data: {"choices":[{"index":0,"delta":{"content":"2 + 4 = "}}]}\n\n'
        'data: {"choices":[{"index":0,"delta":{"content":6}}]}\n\n'
        'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
        "data: [DONE]\n\n"
    )
    whole = ok_payload()
    whole["choices"][0]["message"]["content"] = 6

    def reply(req):
        if json.loads(req.content).get("stream"):
            return httpx.Response(200, text=sse)
        return httpx.Response(200, json=whole)

    respx.post(CF_CHAT).mock(side_effect=reply)
    with FreeLLM([_cf()]) as llm:
        assert "".join(llm.stream("2+4?")) == "2 + 4 = 6"  # the 6 used to vanish
        assert list(llm.stream_chunks("2+4?"))[1]["choices"][0]["delta"]["content"] == "6"
        assert llm.chat("2+4?").text == "6"


def test_quota_429s_rest_the_key_instead_of_retrying_every_minute():
    from freelm.errors import DAILY_QUOTA_RETRY, QuotaExhausted, RateLimited, classify

    cf_daily = json.dumps({"result": None, "success": False, "messages": [], "errors": [{"code": 4006, "message": (
        "you have used up your daily free allocation of 10,000 neurons, please upgrade to Cloudflare's "
        "Workers Paid plan if you would like to continue usage.")}]})
    e = classify(429, None, cf_daily, "cloudflare")
    assert isinstance(e, RateLimited) and e.retry_after == DAILY_QUOTA_RETRY
    or_daily = '{"error":{"message":"Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model requests per day","code":429}}'
    assert classify(429, None, or_daily, "openrouter").retry_after == DAILY_QUOTA_RETRY
    assert classify(429, {"retry-after": "7"}, or_daily, "openrouter").retry_after == 7  # a given wait wins
    per_minute = '{"id":"x","message":"You are using a Trial key, which is limited to 20 API calls / minute."}'
    assert classify(429, None, per_minute, "cohere").retry_after is None  # the usual short cooldown
    monthly = '{"id":"x","message":"You are using a Trial key, which is limited to 1000 API calls / month."}'
    assert isinstance(classify(429, None, monthly, "cohere"), QuotaExhausted)  # disables the key


def test_a_model_missing_from_the_plan_benches_the_model_not_the_key():
    from freelm.errors import ModelNotFound, classify

    paid_only = '{"errors":[{"code":5035,"message":"This model requires the Workers Paid plan."}],"success":false}'
    e = classify(403, None, paid_only, "cloudflare")
    assert isinstance(e, ModelNotFound) and e.gone and not e.retired
    e = classify(400, None, '{"errors":[{"code":5007,"message":"No such model @cf/x/y or task"}]}', "cloudflare")
    assert isinstance(e, ModelNotFound) and e.gone


@respx.mock
def test_cloudflare_daily_allowance_rests_the_key_for_an_hour():
    import time

    from freelm import FreeLLM, NoProvidersAvailable

    body = {"success": False, "errors": [{"code": 4006, "message": "you have used up your daily free allocation of 10,000 neurons"}]}
    route = respx.post(CF_CHAT).mock(return_value=httpx.Response(429, json=body))
    p = _cf()
    with FreeLLM([p]) as llm:
        with pytest.raises(NoProvidersAvailable):
            llm.chat("hi")
    assert route.call_count == 1  # not every model in turn: the account is out
    assert p.keys[0].cooldown_until - time.monotonic() > 3000


@respx.mock
def test_zai_429_benches_only_that_model():
    from freelm import ZAI, FreeLLM

    def reply(req):
        model = json.loads(req.content)["model"]
        if model == "glm-4.5-flash":  # the first model tried
            return httpx.Response(429, json={"error": {"code": "1302", "message": "Rate limit reached for requests"}})
        return httpx.Response(200, json=ok_payload("ok", model=model))

    route = respx.post(ZAI_CHAT).mock(side_effect=reply)
    p = ZAI("zk")
    with FreeLLM([p]) as llm:
        assert llm.chat("a").model == "glm-4.7-flash"
        assert llm.chat("b").model == "glm-4.7-flash"  # the benched model isn't retried
    assert [json.loads(c.request.content)["model"] for c in route.calls] == [
        "glm-4.5-flash", "glm-4.7-flash", "glm-4.7-flash"]
    assert p.keys[0].cooldown_until == 0.0  # the key itself stays hot


def test_openrouter_sends_app_attribution_headers():
    from freelm import OpenRouter

    h = OpenRouter("k", discover=False).headers("k")
    assert h["HTTP-Referer"] == "https://github.com/shihabshahrier/freelm"
    assert h["X-OpenRouter-Title"] == "freelm" and h["X-Title"] == "freelm"  # current + legacy name
    assert h["X-OpenRouter-Categories"] == "programming-app,general-chat"  # at most 2 per request
    custom = OpenRouter("k", discover=False, extra_headers={"X-OpenRouter-Title": "my-app"}).headers("k")
    assert custom["X-OpenRouter-Title"] == "my-app"  # callers can attribute their own app


def test_gemini_daily_quota_rests_the_model_despite_a_short_retry_delay():
    from freelm.errors import DAILY_QUOTA_RETRY, AuthError, RateLimited, classify

    daily = json.dumps({"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "You exceeded your current quota.",
        "details": [{"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
            {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "29s"}]}})
    e = classify(429, None, daily, "google")
    assert isinstance(e, RateLimited) and e.retry_after == DAILY_QUOTA_RETRY  # not 29 s
    per_minute = daily.replace("PerDayPerProjectPerModel", "PerMinutePerProjectPerModel")
    assert classify(429, None, per_minute, "google").retry_after == 29.0  # minute quotas keep Google's hint
    tokens_per_day = daily.replace("GenerateRequestsPerDayPerProjectPerModel", "GenerateContentInputTokensPerModelPerDay")
    assert classify(429, None, tokens_per_day, "google").retry_after == DAILY_QUOTA_RETRY
    # Gemini's newer auth keys fail with new wording: still a dead key
    assert isinstance(classify(400, None, '{"error": {"code": 400, "message": "Invalid Auth key."}}', "google"), AuthError)
    assert isinstance(classify(401, None, '{"error":{"status":"UNAUTHENTICATED","details":[{"reason":"ACCESS_TOKEN_TYPE_UNSUPPORTED"}]}}', "google"), AuthError)


def test_requesty_is_free_only():
    from freelm import ConfigError, Requesty

    p = Requesty("rk")
    assert p.url == "https://router.requesty.ai/v1/chat/completions"
    assert p.headers("rk")["Authorization"] == "Bearer rk"
    assert p.discover is True and p.discover_free_only is True and p.free_only is True
    assert p.resolve_models("chat:tools")[0] == "nvidia/nemotron-3.5-lightning-30b-a3b"
    assert p.resolve_models("vision") == ["google/gemma-4-31b-it"]
    with pytest.raises(ConfigError, match="not a free model"):
        p.resolve_models("openai/gpt-5")  # in the same catalog, billed
    assert Requesty("rk", tier="credit").rpd == 1000


def test_from_env_picks_up_requesty(monkeypatch):
    for v in (*ALL_ENV_VARS, "FREELM_KEYLESS"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("REQUESTY_API_KEY", "rk")
    assert [p.name for p in providers_from_env()] == ["requesty"]


def test_paid_only_providers_are_never_suggested(monkeypatch):
    from freelm import ConfigError

    by_name = {s.name: s for s in PROVIDER_ENV}
    assert [n for n, s in by_name.items() if not s.free] == ["cerebras", "mistral"]
    for v in (*ALL_ENV_VARS, "FREELM_KEYLESS"):
        monkeypatch.delenv(v, raising=False)
    with pytest.raises(ConfigError) as e:
        providers_from_env()
    assert "GROQ_API_KEY" in str(e.value) and "REQUESTY_API_KEY" in str(e.value)
    assert "MISTRAL_API_KEY" not in str(e.value) and "CEREBRAS_API_KEY" not in str(e.value)
    monkeypatch.setenv("MISTRAL_API_KEY", "mk")  # a key you already have is still used
    assert [p.name for p in providers_from_env()] == ["mistral"]


def test_builtin_lists_lead_with_models_that_answered_when_last_checked():
    from freelm import NIM, ZAI, CloudflareWorkersAI, GoogleAIStudio, Kilo, OpenRouter

    # 2026-12-22: gemini-3-flash-preview answered every check while 3.6-flash answered one in five
    large = GoogleAIStudio("k").resolve_models("chat:large")
    assert large[:2] == ["gemini-3-flash-preview", "gemini-3.6-flash"] and large[-1] == "gemini-4-hydrogen"
    assert GoogleAIStudio("k").resolve_models("auto")[0] == "gemini-3.5-flash-lite"
    assert "gemini-helium" not in [m.id for m in GoogleAIStudio.DEFAULT_MODELS]  # 503 on every check
    assert "gemini-3.7-flash" not in [m.id for m in GoogleAIStudio.DEFAULT_MODELS]
    assert NIM("k").resolve_models("auto")[0] == "nvidia/nemotron-3.5-bolt-e4b"
    assert ZAI("k").resolve_models("auto")[0] == "glm-4.5-flash"
    gone = {"nvidia/nemotron-3-super-120b-a12b", "deepseek-ai/deepseek-v4.1-flash", "moonshotai/kimi-k2.6",
            "openai/gpt-oss-20b", "@cf/meta/llama-3.1-8b-instruct-fp8", "poolside/laguna-s-2.1:free",
            "nvidia/nemotron-3-super-120b-a12b:free", "thinkingmachines/inkling-small:free"}
    for cls in (NIM, CloudflareWorkersAI, OpenRouter, Kilo):
        assert not gone & {m.id for m in cls.DEFAULT_MODELS}, cls.__name__


# Groq's two bodies for a tool call the model got wrong, as received on 2026-12-07
GROQ_TOOL_400S = [
    '{"error":{"message":"Failed to call a function. Please adjust your prompt. See \'failed_generation\' for more '
    'details.","type":"invalid_request_error","code":"tool_use_failed","failed_generation":"<tool>"}}',
    '{"error":{"message":"tool call validation failed: parameters for tool get_weather did not match schema",'
    '"type":"invalid_request_error"}}',
]


def test_a_broken_tool_call_is_the_models_failure_not_a_bad_request():
    from freelm.errors import ModelNotFound, classify

    for body in GROQ_TOOL_400S:
        err = classify(400, None, body, "groq")
        assert isinstance(err, ModelNotFound) and err.gone is False  # next model; the model stays in rotation


@respx.mock
def test_groq_alone_moves_to_its_next_model_when_one_writes_a_broken_tool_call():
    from freelm import FreeLLM

    def reply(req):
        model = json.loads(req.content)["model"]
        if model == "qwen/qwen3.8-27b":
            return httpx.Response(400, text=GROQ_TOOL_400S[0])
        return httpx.Response(200, json=ok_payload("ok", model=model))

    route = respx.post("https://api.groq.com/openai/v1/chat/completions").mock(side_effect=reply)
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    with FreeLLM([Groq("gk", discover=False)]) as llm:  # before 0.5.3 this raised BadRequest
        assert llm.chat("weather?", model="chat:tools", tools=tools).model == "openai/gpt-oss-120b"
    assert [json.loads(c.request.content)["model"] for c in route.calls] == ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"]
