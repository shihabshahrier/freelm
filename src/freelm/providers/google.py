"""Google AI Studio (Gemini) via its OpenAI-compatible endpoint.

Base: https://generativelanguage.googleapis.com/v1beta/openai
Auth: Authorization: Bearer <AI Studio API key>

Free tier rpm/rpd are per-model and change often; values below are conservative
defaults for flash-class models. Tier 1 (billing enabled) lifts them sharply.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..registry import ModelSpec
from .base import Provider

# https://ai.google.dev/gemini-api/docs/thought-signatures
_NO_SIGNATURE = "skip_thought_signature_validator"


def _signed(call: Any) -> bool:
    extra = call.get("extra_content") if isinstance(call, dict) else None
    google = extra.get("google") if isinstance(extra, dict) else None
    return isinstance(google, dict) and bool(google.get("thought_signature"))


class GoogleAIStudio(Provider):
    name = "google"
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai"

    TIERS: Dict[str, Dict[str, Any]] = {
        # Free quotas are per project *per model* (about 20 requests/day each on
        # the 3.x models, checked 2026-10), so there is no useful key-wide daily
        # cap: a model's 429 benches just that model (rate_limit_scope below).
        "free": {"rpm": 15, "rpd": None},
        "tier1": {"rpm": 2000, "rpd": None},
    }

    # Checked live on the free tier on 2026-12-22, four to seven small requests
    # a model over about half an hour. Google's pricing page lists the Flash and
    # Flash-Lite models, 3 Flash Preview, Hydrogen and Helium as free of charge.
    # The lite models answered every time and lead for `auto`.
    # gemini-3-flash-preview answered every check in 1 to 3 s and leads the
    # large models. 3.6-flash and 3.5-flash answered one check in five (the rest
    # 503 "high demand" or no answer in 30 s); 3.8-flash and flash-latest none.
    # A 503 benches one model (transient_scope) and the call moves on, and all
    # four answered on 2026-12-07, so they stay behind the preview model.
    # gemini-4-hydrogen answered four checks of six (1.6 s to 29 s) and is last.
    # gemini-helium answered 503 to every check and is left out. 3.5-flash is
    # not on the pricing page's free list but still answers a free key. 3.7-flash
    # hung in three checks of four on 2026-12-07 and is out. Gemini 2.0 is shut
    # down and 2.5 answers new accounts with 404 "no longer available to new
    # users". Pro, Omni, Carbon and Neon have no free quota and are left out.
    # Both models added here took a tool definition and an image. Thinking models
    # (3.x flash, hydrogen) can spend a small max_tokens budget entirely on
    # reasoning (empty text, finish_reason=length): the lite models lead for
    # `auto`, and the thinkers are tagged "reasoning".
    DEFAULT_MODELS = [
        ModelSpec("gemini-3.5-flash-lite", ("chat", "fast", "small", "tools", "vision"), ctx=1048576),
        ModelSpec("gemini-3.1-flash-lite", ("chat", "fast", "small", "tools", "vision"), ctx=1048576),
        ModelSpec("gemini-flash-lite-latest", ("chat", "fast", "small", "tools", "vision"), ctx=1048576),
        ModelSpec("gemini-3-flash-preview", ("chat", "large", "tools", "vision", "reasoning"), ctx=1048576),
        ModelSpec("gemini-3.6-flash", ("chat", "large", "tools", "vision", "reasoning"), ctx=1048576),
        ModelSpec("gemini-3.5-flash", ("chat", "large", "tools", "vision", "reasoning"), ctx=1048576),
        ModelSpec("gemini-3.8-flash", ("chat", "large", "tools", "vision", "reasoning"), ctx=1048576),
        ModelSpec("gemini-flash-latest", ("chat", "large", "tools", "vision", "reasoning"), ctx=1048576),
        ModelSpec("gemini-4-hydrogen", ("chat", "large", "tools", "vision", "reasoning"), ctx=1048576),
    ]

    def adapt_payload(self, body: Dict[str, Any]) -> Dict[str, Any]:
        # Gemini 3 answers 400 "Function call is missing a thought_signature"
        # when a tool call in the history arrives without the signature it was
        # issued with: a call another provider made before a failover, or one a
        # client passed back without `extra_content` (the Anthropic endpoint has
        # nowhere to carry it). Google documents a placeholder for exactly
        # that; it goes on the first call of each unsigned assistant turn.
        msgs = body.get("messages")
        if not isinstance(msgs, list):
            return body
        out: Optional[List[Any]] = None
        for i, m in enumerate(msgs):
            calls = m.get("tool_calls") if isinstance(m, dict) and m.get("role") == "assistant" else None
            if not isinstance(calls, list) or not calls or not isinstance(calls[0], dict):
                continue
            if any(_signed(c) for c in calls):
                continue
            extra = calls[0].get("extra_content")
            extra = dict(extra) if isinstance(extra, dict) else {}
            google = dict(extra["google"]) if isinstance(extra.get("google"), dict) else {}
            google["thought_signature"] = _NO_SIGNATURE
            extra["google"] = google
            if out is None:
                out = list(msgs)
            out[i] = {**m, "tool_calls": [{**calls[0], "extra_content": extra}, *calls[1:]]}
        return body if out is None else {**body, "messages": out}

    def rate_limit_scope(self, body: str) -> str:
        # AI Studio quotas (RPM/TPM/RPD) are per model, so a 429 on one model
        # leaves the others usable on the same key.
        return "model"

    def transient_scope(self, body: str) -> str:
        # "This model is currently experiencing high demand" (503) is about one
        # model; other Gemini models on the same key keep working.
        b = (body or "").lower()
        return "model" if ("high demand" in b or "overloaded" in b) else "key"


    def reasoning_off(self, model_id: str) -> List[Dict[str, Any]]:
        # "none" stopped the thinking of 3-flash-preview, 3.5-flash and
        # 3.6-flash (2026-12-27). 3.8-flash, flash-latest and 4-hydrogen answer
        # 400 "Thinking level MINIMAL is not supported for this model" to it, so
        # "low" follows: 4-hydrogen answered with it (43 hidden tokens); the
        # other two were not answering that day, with or without the field.
        # The lite models do not think: left alone.
        if "gemini" in model_id and "lite" not in model_id:  # also `models/gemini-...`
            return [{"reasoning_effort": "none"}, {"reasoning_effort": "low"}]
        return []


# Friendly alias
Gemini = GoogleAIStudio
