"""Mistral AI (https://mistral.ai) — OpenAI-compatible. **No longer free.**

Mistral's free plan stopped covering the API: on 2026-12-07 a key from a free
account answered every request with HTTP 402 "You need a subscription to access
this API". The provider stays for accounts that pay; freelm no longer suggests
it as free capacity (``ProviderEnv.free`` is False), and a key without a
subscription is disabled on its first 402 like any other spent key.
"""
from __future__ import annotations

from typing import Any, Dict

from ..registry import ModelSpec
from .base import Provider


class Mistral(Provider):
    name = "mistral"
    base_url = "https://api.mistral.ai/v1"

    # Pacing kept from the retired free "Experiment" plan (2 req/min); a paying
    # account should pass its own rpm.
    TIERS: Dict[str, Dict[str, Any]] = {
        "free": {"rpm": 2, "rpd": None},
    }

    # Mistral maintains rolling "-latest" aliases; exact dated IDs churn, so
    # runtime discovery replaces this fallback with the account's real /models.
    DEFAULT_MODELS = [
        ModelSpec("mistral-small-latest", ("chat", "large", "tools"), ctx=32000),
        ModelSpec("mistral-large-latest", ("chat", "large", "tools"), ctx=128000),
    ]

    def __init__(self, keys, **kw):
        kw.setdefault("discover", not kw.get("models"))  # an explicit models= list wins
        super().__init__(keys, **kw)
