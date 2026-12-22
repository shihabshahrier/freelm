"""Cerebras (https://cerebras.ai) — OpenAI-compatible, very fast inference.

As of 2026-10 Cerebras has no permanently free tier: new accounts get trial
credits (payment method required). freelm still supports a key you already
have; when the credits run out requests fail with 402 and the key is
disabled — nothing is billed through freelm."""
from __future__ import annotations

from typing import Any, Dict

from ..registry import ModelSpec
from .base import Provider


class Cerebras(Provider):
    name = "cerebras"
    base_url = "https://api.cerebras.ai/v1"

    # Trial limits are per model (inference-docs.cerebras.ai/support/rate-limits,
    # read 2026-12-22; not checked with a live key): gpt-oss-120b 5 RPM,
    # inkling-2-small 15, qwen-3.8-27b 300, each with its own token limits. One
    # key-wide pace cannot fit all three, so it stays at 30 and a 429 is read as
    # that model's limit (rate_limit_scope below): gpt-oss-120b past its 5 a
    # minute rests alone and the key goes on serving the other models.
    TIERS: Dict[str, Dict[str, Any]] = {
        "free": {"rpm": 30, "rpd": None},
    }

    # The live catalog (2026-10-09) lists only these two; llama-3.3-70b and
    # qwen-3-32b are gone (404). Runtime discovery replaces this list.
    DEFAULT_MODELS = [
        ModelSpec("qwen-3.8-27b", ("chat", "small", "fast"), ctx=8192),
        ModelSpec("gpt-oss-120b", ("chat", "large", "reasoning"), ctx=8192),
    ]

    def __init__(self, keys, **kw):
        kw.setdefault("discover", not kw.get("models"))  # an explicit models= list wins
        super().__init__(keys, **kw)

    def rate_limit_scope(self, body: str) -> str:
        # Cerebras limits (requests and tokens, per minute, hour and day) apply
        # per model, so a 429 on one model leaves the others usable on the key.
        return "model"
