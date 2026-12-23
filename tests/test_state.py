import json

import httpx
import pytest
import respx

from conftest import ok_payload
from freelm import FreeLLM, OpenRouter
from freelm._state import StateStore

OR_URL = "https://openrouter.ai/api/v1/chat/completions"


@pytest.fixture(autouse=True)
def _tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("FREELM_CACHE_DIR", str(tmp_path))
    return tmp_path


def test_state_roundtrip_carries_quota_and_disable(tmp_path):
    store = StateStore(str(tmp_path / "state.json"))
    p = OpenRouter("sk-or-abc", discover=False)
    k = p.keys[0]
    now = 100.0
    k.rpd_used = 7
    k.rpd_reset = now + 1000
    k.cooldown_until = now + 30
    k.disabled = True
    k.last_error = "auth:401"
    store.save([p], now)

    p2 = OpenRouter("sk-or-abc", discover=False)
    store.load_into([p2], 5.0)  # fresh process: different monotonic origin
    k2 = p2.keys[0]
    assert k2.rpd_used == 7
    assert k2.disabled is True
    assert k2.last_error == "auth:401"
    assert k2.cooldown_until > 5.0
    assert k2.rpd_reset > 5.0


def test_state_file_never_contains_raw_keys(tmp_path):
    store = StateStore(str(tmp_path / "state.json"))
    p = OpenRouter("sk-or-supersecret-key", discover=False)
    store.save([p], 0.0)
    raw = (tmp_path / "state.json").read_text()
    assert "supersecret" not in raw


def test_state_ignores_corrupt_file(tmp_path):
    f = tmp_path / "state.json"
    f.write_text("{not json")
    store = StateStore(str(f))
    p = OpenRouter("k", discover=False)
    store.load_into([p], 0.0)  # must not raise
    assert p.keys[0].rpd_used == 0
    store.save([p], 0.0)  # rewrites cleanly
    assert isinstance(json.loads(f.read_text()), dict)


@respx.mock
def test_client_persist_survives_restart(tmp_path):
    respx.post(OR_URL).mock(return_value=httpx.Response(200, json=ok_payload("hi")))
    with FreeLLM([OpenRouter("sk-or-x", discover=False)], persist=True) as llm:
        llm.chat("hello")
        used = llm.providers[0].keys[0].rpd_used
        assert used == 1

    # "restart": new client, same env -> state reloaded from disk
    llm2 = FreeLLM([OpenRouter("sk-or-x", discover=False)], persist=True)
    assert llm2.providers[0].keys[0].rpd_used == used
    llm2.close()


# -- 0.7.5: the daily count follows the provider's own day ---------------------
def _half_hour_before_utc_midnight():
    return 1_800_000_000 - (1_800_000_000 % 86400) + 86400 - 1800


def test_openrouter_daily_count_starts_over_at_utc_midnight(monkeypatch):
    from freelm import _keys

    monkeypatch.setattr(_keys, "_wall_clock", _half_hour_before_utc_midnight)
    k = OpenRouter("sk-or-abc", discover=False).keys[0]
    assert k.daily_reset == "utc"
    now = 1000.0
    assert k.ready(now)
    k.rpd_used = k.rpd  # the day's 50 are spent
    assert not k.ready(now)
    assert k.wait_time(now) == pytest.approx(1800.0)
    assert not k.ready(now + 1799)
    assert k.ready(now + 1801)  # 00:00 UTC has passed, not 24 hours
    assert k.rpd_used == 0


def test_other_daily_caps_still_run_24_hours_from_first_use(monkeypatch):
    from freelm import Requesty, _keys

    monkeypatch.setattr(_keys, "_wall_clock", _half_hour_before_utc_midnight)
    k = Requesty("rq-abc", discover=False).keys[0]
    assert k.daily_reset == "rolling"
    now = 1000.0
    assert k.ready(now)
    k.rpd_used = k.rpd
    assert k.wait_time(now) == pytest.approx(86400.0)
    assert not k.ready(now + 1801)


def test_saved_count_never_outlives_the_utc_day(tmp_path):
    import time

    from freelm import _keys
    from freelm._state import _key_id

    # a 0.7.4 state file: the window was 24 hours from first use
    f = tmp_path / "state.json"
    kid = _key_id("openrouter", "sk-or-abc")
    f.write_text(json.dumps({kid: {"rpd_used": 50, "rpd_reset_wall": time.time() + 86400 - 10}}))
    p = OpenRouter("sk-or-abc", discover=False)
    StateStore(str(f)).load_into([p], 5.0)
    k = p.keys[0]
    assert k.rpd_used == 50
    assert k.rpd_reset - 5.0 <= _keys.seconds_to_utc_midnight() + 1


# -- 0.7.5: a key whose models are all benched says so, with a time -----------
def test_all_models_benched_reports_when_one_returns():
    from freelm import Groq
    from freelm._engine import provider_status
    from freelm.registry import ModelSpec

    p = Groq("gsk-abc", models=[ModelSpec("m-a", ("chat",)), ModelSpec("m-b", ("chat",))], discover=False)
    k = p.keys[0]
    now = 100.0
    k.bench_model("m-a", now + 45)
    k.bench_model("m-b", now + 300)
    assert provider_status([p], now) == ["groq: no usable model (all benched) ~45s"]


def test_health_lists_benched_models():
    import time

    from freelm import Groq
    from freelm.registry import ModelSpec

    p = Groq("gsk-abc", models=[ModelSpec("m-a", ("chat",)), ModelSpec("m-b", ("chat",))], discover=False)
    p.keys[0].bench_model("m-a", time.monotonic() + 45)
    with FreeLLM([p]) as llm:
        row = llm.health()[0]
    assert row["ready"] is True  # the key itself is fine
    assert list(row["benched"]) == ["m-a"]
    assert 40 < row["benched"]["m-a"] <= 45
