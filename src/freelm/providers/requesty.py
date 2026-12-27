"""Requesty (https://requesty.ai) — an OpenAI-compatible router with a few
zero-priced models.

Free models are the catalog entries whose input and output price are both 0.
On 2026-12-07 there were four (Nemotron 3.5 Lightning, Gemma 4 31B, Nemotron 3
Nano Omni, Nemotron 3 Ultra) and each answered a chat and a tool call on a new
account with no card. The catalog mixes them with about 800 paid models, so
like OpenRouter the provider is free-only by default: a paid id raises
``ConfigError`` instead of spending credit.

Limits (docs.requesty.ai/features/free-models, read 2026-12): a new
organisation gets 200 requests/day and 20 requests/minute across all free
models together; one that has bought credits gets 1,000/day and 60/minute
(``tier="credit"``). The catalog's ``data_used_for_training`` flag says which
free routes train on prompts (the three Nemotron routes did on 2026-12-07).
"""
from __future__ import annotations

from typing import Any, Dict, List

from ..registry import ModelSpec
from .base import Provider


class Requesty(Provider):
    name = "requesty"
    base_url = "https://router.requesty.ai/v1"

    TIERS: Dict[str, Dict[str, Any]] = {
        "free": {"rpm": 20, "rpd": 200},       # no credits bought
        "credit": {"rpm": 60, "rpd": 1000},    # credits bought
    }

    # Zero-priced in the public catalog on 2026-12-07; discovery replaces the list.
    DEFAULT_MODELS = [
        ModelSpec("nvidia/nemotron-3.5-lightning-30b-a3b", ("chat", "large", "tools", "reasoning"), ctx=1048576),
        ModelSpec("google/gemma-4-31b-it", ("chat", "large", "tools", "vision", "reasoning"), ctx=262144),
        ModelSpec("nvidia/nemotron-3-nano-omni-30b-a3b-reasoning", ("chat", "small", "fast", "tools", "reasoning"),
                  ctx=131072),
        ModelSpec("nvidia/nemotron-3-ultra-550b-a55b", ("chat", "large", "tools", "reasoning"), ctx=1048576),
    ]

    def __init__(self, keys, **kw: Any) -> None:
        kw.setdefault("discover", not kw.get("models"))  # an explicit models= list wins
        kw.setdefault("discover_free_only", True)
        # the catalog mixes paid and free models -> guard paid ids
        kw.setdefault("free_only", True)
        super().__init__(keys, **kw)

    def reasoning_off(self, model_id: str) -> List[Dict[str, Any]]:
        # "none" stopped the thinking of the nemotron models (2026-12-27);
        # gemma-4-31b-it takes it and thinks anyway. OpenRouter's
        # `reasoning.enabled` is accepted here and ignored.
        return [{"reasoning_effort": "none"}]
