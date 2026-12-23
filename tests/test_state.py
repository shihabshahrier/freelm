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
MIDNIGHT = 1_800_000_000 - (1_800_000_000 % 86400) + 86400  # a 00:00 UTC


class _Wall:
    """A wall clock the test moves by hand."""

    def __init__(self, t):
        self.t = float(t)

    def __call__(self):
        return self.t


@pytest.fixture
def wall(monkeypatch):
    from freelm import _keys

    w = _Wall(MIDNIGHT - 1800)
    monkeypatch.setattr(_keys, "_wall_clock", w)
    return w


def test_openrouter_daily_count_starts_over_at_utc_midnight(wall):
    k = OpenRouter("sk-or-abc", discover=False).keys[0]
    assert k.daily_reset == "utc"
    now = 1000.0
    assert k.ready(now)
    k.rpd_used = k.rpd  # the day's 50 are spent, half an hour before 00:00 UTC
    assert not k.ready(now)
    assert k.wait_time(now) == pytest.approx(1800.0)
    wall.t += 1799
    assert not k.ready(now + 1799)
    wall.t += 2
    assert k.ready(now + 1801)  # 00:00 UTC has passed, not 24 hours
    assert k.rpd_used == 0
    k.rpd_used = k.rpd  # the new day's count lasts until the next 00:00 UTC
    assert k.wait_time(now + 1801) == pytest.approx(86399.0)


def test_utc_count_follows_the_wall_clock_through_a_sleep(wall):
    # a suspended machine: the monotonic clock stood still, the wall clock did not
    k = OpenRouter("sk-or-abc", discover=False).keys[0]
    now = 1000.0
    assert k.ready(now)
    k.rpd_used = k.rpd
    assert not k.ready(now)
    wall.t = MIDNIGHT + 8 * 3600
    assert k.ready(now + 60)
    assert k.rpd_used == 0


def test_other_daily_caps_still_run_24_hours_from_first_use(wall):
    from freelm import Requesty

    k = Requesty("rq-abc", discover=False).keys[0]
    assert k.daily_reset == "rolling"
    now = 1000.0
    assert k.ready(now)
    k.rpd_used = k.rpd
    assert k.wait_time(now) == pytest.approx(86400.0)
    wall.t += 1801
    assert not k.ready(now + 1801)


def _state_file(tmp_path, rpd_reset_wall):
    from freelm._state import _key_id

    f = tmp_path / "state.json"
    f.write_text(json.dumps({_key_id("openrouter", "sk-or-abc"): {"rpd_used": 50, "rpd_reset_wall": rpd_reset_wall}}))
    return StateStore(str(f))


def test_saved_count_from_yesterdays_utc_day_is_dropped(tmp_path, wall):
    # a 0.7.4 state file: 24 hours from first use, begun at 22:00 UTC yesterday
    wall.t = MIDNIGHT + 3600
    p = OpenRouter("sk-or-abc", discover=False)
    _state_file(tmp_path, MIDNIGHT + 22 * 3600).load_into([p], 5.0)
    assert p.keys[0].rpd_used == 0
    assert p.keys[0].ready(5.0)


def test_saved_count_from_today_is_kept_until_utc_midnight(tmp_path, wall):
    # a 0.7.4 state file whose 24 hours began at 00:30 UTC today
    wall.t = MIDNIGHT + 3600
    p = OpenRouter("sk-or-abc", discover=False)
    _state_file(tmp_path, MIDNIGHT + 1800 + 86400).load_into([p], 5.0)
    k = p.keys[0]
    assert k.rpd_used == 50
    assert not k.ready(5.0)
    assert k.wait_time(5.0) == pytest.approx(23 * 3600.0)  # 00:00 UTC, not 00:30


def test_utc_count_roundtrips_within_the_day_only(tmp_path, wall):
    wall.t = MIDNIGHT + 3600
    store = StateStore(str(tmp_path / "state.json"))
    p = OpenRouter("sk-or-abc", discover=False)
    assert p.keys[0].ready(100.0)
    p.keys[0].rpd_used = 7
    store.save([p], 100.0)
    saved = json.loads((tmp_path / "state.json").read_text())
    assert [e["rpd_reset_wall"] for e in saved.values()] == [MIDNIGHT + 86400]

    wall.t += 3600  # later the same UTC day
    p2 = OpenRouter("sk-or-abc", discover=False)
    store.load_into([p2], 5.0)
    assert p2.keys[0].rpd_used == 7

    wall.t = MIDNIGHT + 86400 + 60  # the next UTC day
    p3 = OpenRouter("sk-or-abc", discover=False)
    store.load_into([p3], 5.0)
    assert p3.keys[0].rpd_used == 0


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
