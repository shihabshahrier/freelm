import httpx
import pytest
import respx

from conftest import ok_payload
from freelm import FreeLLM, OpenRouter
from freelm.discovery import discover_sync, to_specs

OR_MODELS = "https://openrouter.ai/api/v1/models"
OR_CHAT = "https://openrouter.ai/api/v1/chat/completions"

MODELS_JSON = {
    "data": [
        {"id": "vendor/big-70b:free", "context_length": 131072, "supported_parameters": ["tools"]},
        {"id": "vendor/small-8b:free", "context_length": 8192, "supported_parameters": []},
        {"id": "vendor/think-70b:free", "context_length": 200000, "supported_parameters": ["tools", "reasoning"]},
        {"id": "vendor/paid-70b", "context_length": 1000},  # not free -> filtered
        {
            "id": "vendor/img-only:free",
            "context_length": 4096,
            "architecture": {"output_modalities": ["image"]},  # not text -> filtered
        },
    ]
}

# expected order: plain large instruct first, then small, reasoning deprioritized last
EXPECTED_ORDER = ["vendor/big-70b:free", "vendor/small-8b:free", "vendor/think-70b:free"]


@pytest.fixture(autouse=True)
def _tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("FREELM_CACHE_DIR", str(tmp_path))


def test_to_specs_excludes_non_chat_models():
    data = [
        {"id": "vendor/chat-70b", "context_length": 8192},
        {"id": "whisper-large-v3", "context_length": 0},
        {"id": "vendor/text-embedding-3", "context_length": 0},
        {"id": "playai-tts", "context_length": 0},
        {"id": "vendor/llama-guard-8b", "context_length": 8192},
    ]
    ids = [s.id for s in to_specs(data, free_only=False)]
    assert ids == ["vendor/chat-70b"]  # audio/embed/tts/guard dropped


def test_to_specs_detects_reasoning_by_name():
    # providers whose /models lacks metadata (Groq/Cerebras) — detect by id
    data = [
        {"id": "vendor/gpt-oss-120b", "context_length": 8192},
        {"id": "vendor/llama-3.3-70b", "context_length": 8192},
    ]
    specs = to_specs(data, free_only=False)
    assert specs[0].id == "vendor/llama-3.3-70b"  # plain instruct leads
    assert specs[-1].id == "vendor/gpt-oss-120b" and "reasoning" in specs[-1].tags


def test_to_specs_filters_and_tags():
    specs = to_specs(MODELS_JSON["data"], free_only=True)
    ids = [s.id for s in specs]
    assert ids == EXPECTED_ORDER  # paid + image-only dropped; reasoning sorted last
    big = specs[0]
    assert "large" in big.tags and "tools" in big.tags and "reasoning" not in big.tags
    small = next(s for s in specs if s.id == "vendor/small-8b:free")
    assert "small" in small.tags and "fast" in small.tags
    assert "reasoning" in specs[-1].tags  # reasoning models deprioritized for `auto`


@respx.mock
def test_discover_sync_replaces_models_and_caches():
    route = respx.get(OR_MODELS).mock(return_value=httpx.Response(200, json=MODELS_JSON))
    p = OpenRouter("k")
    assert discover_sync(p) is True
    assert [m.id for m in p.models] == EXPECTED_ORDER

    # second provider hits the disk cache, not the network
    p2 = OpenRouter("k")
    assert discover_sync(p2) is True
    assert route.call_count == 1
    assert [m.id for m in p2.models] == EXPECTED_ORDER


@respx.mock
def test_discover_falls_back_to_defaults_on_error():
    respx.get(OR_MODELS).mock(return_value=httpx.Response(500))
    p = OpenRouter("k")
    before = [m.id for m in p.models]
    assert discover_sync(p) is False
    assert [m.id for m in p.models] == before  # untouched hardcoded fallback


@respx.mock
def test_discover_refetches_when_cache_yields_no_specs():
    from freelm import _cache

    # cached raw list filters down to zero usable chat models -> must NOT block
    # the live fetch until TTL expiry
    _cache.save("openrouter", [{"id": "whisper-large-v3"}])
    route = respx.get(OR_MODELS).mock(return_value=httpx.Response(200, json=MODELS_JSON))
    p = OpenRouter("k")
    assert discover_sync(p) is True
    assert route.call_count == 1
    assert [m.id for m in p.models] == EXPECTED_ORDER


@respx.mock
def test_client_discovers_then_chats():
    respx.get(OR_MODELS).mock(return_value=httpx.Response(200, json=MODELS_JSON))
    respx.post(OR_CHAT).mock(return_value=httpx.Response(200, json=ok_payload("hi")))
    with FreeLLM([OpenRouter("k")]) as llm:
        r = llm.chat("hello")
        # discovery ran -> provider now serves the live free list
        assert [m.id for m in llm.providers[0].models][0] == "vendor/big-70b:free"
    assert r.text == "hi"


GROQ_MODELS = "https://api.groq.com/openai/v1/models"
# Groq's catalog as it answered on 2026-12-07: ids and context only, no capability fields
GROQ_JSON = {
    "data": [
        {"id": "allam-2-7b", "context_window": 4096},
        {"id": "openai/gpt-oss-120b", "context_window": 131072},
        {"id": "qwen/qwen3.8-27b", "context_window": 131072},
        {"id": "whisper-large-v3", "context_window": 448},
    ]
}


@respx.mock
def test_discovery_keeps_builtin_capabilities_when_the_catalog_is_silent():
    from freelm import Groq
    from freelm.registry import resolve_models

    respx.get(GROQ_MODELS).mock(return_value=httpx.Response(200, json=GROQ_JSON))
    p = Groq("k")
    assert discover_sync(p) is True
    by_id = {m.id: m for m in p.models}
    assert "tools" in by_id["qwen/qwen3.8-27b"].tags
    assert "tools" in by_id["openai/gpt-oss-120b"].tags
    assert "tools" not in by_id["allam-2-7b"].tags  # not in the built-in list: nothing is invented
    # `chat:tools` used to resolve to nothing here, so Groq never served a tool call
    assert resolve_models(p.models, "chat:tools") == ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"]


@respx.mock
def test_tiny_context_models_rank_last_for_auto():
    from freelm import Groq

    respx.get(GROQ_MODELS).mock(return_value=httpx.Response(200, json=GROQ_JSON))
    p = Groq("k")
    discover_sync(p)
    assert [m.id for m in p.models] == ["qwen/qwen3.8-27b", "openai/gpt-oss-120b", "allam-2-7b"]


def test_catalog_capability_metadata_wins_over_the_builtin_list():
    from freelm import Mistral
    from freelm.discovery import _apply

    p = Mistral("k")
    assert "tools" in p.models[0].tags  # built-in entry says tools
    raw = [{"id": p.models[0].id, "capabilities": {"completion_chat": True, "function_calling": False}}]
    assert _apply(p, raw) is True
    assert "tools" not in p.models[0].tags  # the catalog said no, and it knows better


def test_tool_only_decoders_are_not_chat_models():
    # OpenRouter's entry for scaledown/toolcall:free on 2026-12-07; plain chat got HTTP 400 from it
    data = [
        {"id": "scaledown/toolcall:free", "context_length": 1000000, "supported_parameters": ["tool_choice", "tools"]},
        {"id": "vendor/chat-70b:free", "context_length": 131072,
         "supported_parameters": ["max_tokens", "temperature", "tool_choice", "tools"]},
    ]
    assert [s.id for s in to_specs(data, free_only=True)] == ["vendor/chat-70b:free"]


def test_requesty_catalog_prices_and_capabilities():
    raw = [
        {"id": "nvidia/free-30b", "api": "chat", "input_price": 0, "output_price": 0, "cached_price": 0,
         "pricing": [{"prompt_tokens_threshold": 0, "input_price": 0, "output_price": 0}], "context_window": 1048576,
         "supports_tool_calling": True, "supports_vision": False, "supports_reasoning": True},
        {"id": "vendor/paid-70b", "api": "chat", "input_price": 1.54e-06, "output_price": 4.84e-06,
         "supports_tool_calling": True},
        {"id": "vendor/free-image", "input_price": 0, "output_price": 0, "supports_output_text": False},
    ]
    specs = to_specs(raw, free_only=True)
    assert [s.id for s in specs] == ["nvidia/free-30b"]  # paid and image-only entries dropped
    assert {"tools", "reasoning"} <= set(specs[0].tags) and "vision" not in specs[0].tags
    assert specs[0].ctx == 1048576 and specs[0].free is True
    assert {s.id: s.free for s in to_specs(raw[:2], free_only=False)} == {"nvidia/free-30b": True, "vendor/paid-70b": False}
