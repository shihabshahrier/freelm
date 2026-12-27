"""OpenRouter (https://openrouter.ai) — OpenAI-compatible.

Free models carry a ``:free`` suffix. Daily caps depend on credit balance:
~50 free requests/day under $10 lifetime credit, ~1000/day at >= $10. Pick the
matching tier or override ``rpd``. The day is the UTC day: the count starts
over at 00:00 UTC.
"""
from __future__ import annotations

from typing import Any, Dict, List

from ..registry import ModelSpec
from .base import Provider


class OpenRouter(Provider):
    name = "openrouter"
    base_url = "https://openrouter.ai/api/v1"

    TIERS: Dict[str, Dict[str, Any]] = {
        "free": {"rpm": 20, "rpd": 50},        # < $10 lifetime credit
        "credit": {"rpm": 20, "rpd": 1000},    # >= $10 lifetime credit
    }
    # A free-models-per-day 429 carries X-RateLimit-Reset set to the next
    # 00:00 UTC, so the count follows the UTC day, not 24 hours from first use.
    DAILY_RESET = "utc"

    # Free model ids churn constantly; these were listed as free in the public
    # catalog on 2026-12-07 (three of the seven listed in October were gone).
    # Diverse upstreams, so one throttle still fails over. Live discovery
    # replaces this list at runtime.
    DEFAULT_MODELS = [
        ModelSpec("nvidia/nemotron-3.5-super-vl:free", ("chat", "large", "tools", "vision", "reasoning"), ctx=1000000),
        ModelSpec("nvidia/nemotron-3.5-lightning:free", ("chat", "fast", "tools", "reasoning"), ctx=1000000),
        ModelSpec("google/gemma-4-31b-it:free", ("chat", "large", "tools", "vision", "reasoning"), ctx=262144),
        ModelSpec("google/gemma-4-26b-a4b-it:free", ("chat", "fast", "tools", "vision", "reasoning"), ctx=262144),
        ModelSpec("particle-ai/particle-1:free", ("chat", "tools", "vision", "reasoning"), ctx=1048576),
        ModelSpec("recursive/flint-v1.1:free", ("chat", "tools", "reasoning", "always-reasoning"), ctx=262144),
        # OpenRouter's own router across whatever free models are up right now
        ModelSpec("openrouter/free", ("chat",), ctx=200000),
    ]

    def __init__(self, keys, **kw):
        # App attribution: OpenRouter lists apps that send a referer + title on
        # openrouter.ai/apps and in each model's "Apps" tab (X-Title is the legacy
        # name of X-OpenRouter-Title; categories: at most 2 per request, from
        # openrouter.ai/docs/app-attribution). Override via extra_headers.
        extra = {
            "HTTP-Referer": "https://github.com/shihabshahrier/freelm",
            "X-OpenRouter-Title": "freelm",
            "X-Title": "freelm",
            "X-OpenRouter-Categories": "programming-app,general-chat",
        }
        extra.update(kw.pop("extra_headers", None) or {})
        # Free models churn constantly -> discover live by default, free-only.
        kw.setdefault("discover", not kw.get("models"))  # an explicit models= list wins
        kw.setdefault("discover_free_only", True)
        # OpenRouter's catalog mixes paid and free models -> guard paid ids.
        kw.setdefault("free_only", True)
        super().__init__(keys, extra_headers=extra, **kw)

    def rate_limit_scope(self, body: str) -> str:
        b = (body or "").lower()
        # e.g. "<model> is temporarily rate-limited upstream". Deliberately narrow:
        # a bare "temporarily" also appears in account-wide 429s, which must cool
        # the key instead of hammering it with the next model.
        if "rate-limited upstream" in b:
            return "upstream"  # the free model is throttled for everyone, not just this key
        return "key"

    ROUTER_IDS = ("openrouter/free",)

    def reasoning_off(self, model_id: str) -> List[Dict[str, Any]]:
        # `reasoning.enabled: false` stopped the thinking of the nemotron models
        # and of openrouter/free (2026-12-27; the gemma and particle routes were
        # rate-limited upstream all day and could not be asked). A model the catalog marks
        # `reasoning.mandatory` (tag "always-reasoning") answers 400 "Reasoning
        # is mandatory for this endpoint and cannot be disabled"; the lowest
        # effort is what it takes (flint: 44 reasoning tokens down to 14).
        low = {"reasoning": {"effort": "low"}}
        spec = next((m for m in self.models if m.id == model_id), None)
        if spec is not None and "always-reasoning" in spec.tags:
            return [low]
        return [{"reasoning": {"enabled": False}}, low]
