"""Base provider. All three shipped providers speak OpenAI-compatible HTTP,
so the base does request shaping + response parsing; subclasses just declare
endpoint, auth, default free models, and tier limits.

Providers are pure (no I/O): the engine owns the httpx client and calls
``url`` / ``headers`` / ``parse_response`` on them.
"""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional, Sequence, Union

from .._keys import ANONYMOUS, KeyState, new_key_state
from .._types import ChatResponse, Choice, Message, Usage
from ..errors import ConfigError
from ..registry import ModelSpec, resolve_models

# ``smart`` routing: a provider with no fresh latency sample is assumed to answer
# in LATENCY_PRIOR_MS (a typical free tier), and samples older than LATENCY_TTL
# are forgotten — so unknown providers get tried and a provider that was slow
# once is reconsidered after a while.
LATENCY_PRIOR_MS = 2000.0
LATENCY_TTL = 600.0


def _as_text(v: Any) -> Any:
    """Workers AI sometimes sends a numeric token as a JSON number (``"content": 6``)."""
    return str(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v



def _option_key(fields: Dict[str, Any]) -> str:
    return json.dumps(fields, sort_keys=True)


class Provider:
    name: str = "base"
    base_url: str = ""
    chat_path: str = "/chat/completions"
    models_path: str = "/models"
    DEFAULT_MODELS: List[ModelSpec] = []
    # tier -> {"rpm": float|None, "rpd": int|None}
    TIERS: Dict[str, Dict[str, Any]] = {"free": {"rpm": 20, "rpd": None}}
    # When a daily cap starts over: "rolling" (24 hours after the first request
    # counted, the safe guess) or "utc" (00:00 UTC, where the provider says so).
    DAILY_RESET: str = "rolling"

    def __init__(
        self,
        keys: Union[str, Sequence[str]],
        *,
        tier: str = "free",
        models: Optional[Sequence[ModelSpec]] = None,
        rpm: Optional[float] = None,
        rpd: Optional[int] = None,
        priority: int = 0,
        prefer: Optional[Sequence[str]] = None,
        free_only: bool = False,
        name: Optional[str] = None,
        base_url: Optional[str] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        discover: bool = False,
        discover_free_only: bool = False,
        cache_ttl: Optional[float] = None,
    ) -> None:
        if isinstance(keys, str):
            keys = [keys]
        keys = [k.strip() for k in (keys or []) if k and k.strip()]
        if not keys:
            raise ConfigError(f"{name or self.name}: no API keys provided")

        if name:
            self.name = name
        if base_url:
            self.base_url = base_url

        self.tier = tier
        tdef = self.TIERS.get(tier, {})
        self.rpm = rpm if rpm is not None else tdef.get("rpm", 20)
        self.rpd = rpd if rpd is not None else tdef.get("rpd", None)
        self.priority = priority
        self.prefer = list(prefer or [])
        self.free_only = free_only
        self.extra_headers = dict(extra_headers or {})
        self.discover = discover
        self.discover_free_only = discover_free_only
        self.cache_ttl = cache_ttl
        self._discovered = False
        self.models: List[ModelSpec] = list(models) if models else list(self.DEFAULT_MODELS)
        self.keys: List[KeyState] = [
            new_key_state(k, tier=tier, rpm=self.rpm, rpd=self.rpd, daily_reset=self.DAILY_RESET)
            for k in keys
        ]
        self._rr = 0  # key round-robin cursor
        # model id -> monotonic ts until which it is benched (retired, or
        # throttled upstream); the router skips benched models.
        self._model_until: Dict[str, float] = {}
        # model id -> {a ``reasoning_off`` option, as JSON: the monotonic time
        # it may be sent again}. Each one was refused AND the request then
        # worked without it (see ``off_learned``).
        self._off_refused: Dict[str, Dict[str, float]] = {}

    # -- request shaping -------------------------------------------------
    @property
    def url(self) -> str:
        return self.base_url.rstrip("/") + self.chat_path

    def discovery_url(self) -> str:
        return self.base_url.rstrip("/") + self.models_path

    def auth_headers(self, key: str) -> Dict[str, str]:
        if key == ANONYMOUS:
            return {}  # keyless provider: no credentials at all
        return {"Authorization": f"Bearer {key}"}

    def headers(self, key: str) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        h.update(self.auth_headers(key))
        h.update(self.extra_headers)
        return h

    def adapt_payload(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Last look at the OpenAI-style request body before it is sent, for
        this provider's quirks (default: unchanged)."""
        return body

    # -- thinking off ----------------------------------------------------
    def reasoning_off(self, model_id: str) -> List[Dict[str, Any]]:
        """Request fields that tell ``model_id`` not to think, best first. A
        later entry is the fallback for a model that refuses the one before it
        (usually the lowest effort, for a model that cannot stop). Default:
        none known, so the request goes out unchanged. Only switches seen
        working against the live API belong here."""
        return []

    # Ids that hand the request to a different model each time: what one of
    # them refuses says nothing about the next, so nothing is remembered.
    ROUTER_IDS: Sequence[str] = ()

    # How long (seconds) a learned refusal is kept. Not for ever: "refused,
    # then answered without" can be chance (a 400 that had another cause), or
    # true of one kind of request only (the field together with tools).
    OFF_MEMORY: float = 3600.0

    def off_options(self, model_id: str, now: Optional[float] = None) -> List[Dict[str, Any]]:
        """``reasoning_off`` without the options ``model_id`` refused lately."""
        options = [dict(o) for o in self.reasoning_off(model_id)]
        refused = self._off_refused.get(model_id)
        if not refused:
            return options
        now = time.monotonic() if now is None else now
        return [o for o in options if refused.get(_option_key(o), 0.0) <= now]

    def off_fields(self, model_id: str, now: Optional[float] = None) -> Dict[str, Any]:
        """The thinking-off fields to send to ``model_id`` first ({} = none)."""
        options = self.off_options(model_id, now)
        return options[0] if options else {}

    def off_learned(self, model_id: str, refused: Sequence[Dict[str, Any]], now: Optional[float] = None) -> None:
        """``model_id`` answered 400 to each of ``refused``, and then answered
        the same request without them: do not send it those for a while
        (``OFF_MEMORY``). Only a refusal followed by an answer gets here, so a
        request that was wrong in itself teaches nothing."""
        if model_id in self.ROUTER_IDS:
            return
        until = (time.monotonic() if now is None else now) + self.OFF_MEMORY
        known = self._off_refused.setdefault(model_id, {})
        for fields in refused:
            known[_option_key(fields)] = until

    def resolve_models(self, alias: Union[str, Sequence[str]]) -> List[str]:
        """Resolve an alias — or an ordered list of aliases (per-call fallback
        chain) — to concrete model ids, applying ``prefer`` and the free guard.

        An alias the free guard rejects is skipped; ``ConfigError`` is raised
        only when it leaves nothing to try."""
        aliases = [alias] if isinstance(alias, str) else list(alias)
        out: List[str] = []
        seen = set()
        guard: Optional[ConfigError] = None
        for a in aliases:
            try:
                ids = self._resolve_one(a)
            except ConfigError as e:
                guard = guard or e
                continue
            for mid in ids:
                if mid not in seen:
                    seen.add(mid)
                    out.append(mid)
        if not out and guard is not None:
            raise guard
        return out

    def knows_model(self, model_id: str) -> bool:
        """Is ``model_id`` in this provider's (discovered or built-in) list?"""
        return any(m.id == model_id for m in self.models)

    # -- per-model availability ------------------------------------------
    def bench_model(self, model_id: str, until: float) -> None:
        """Stop offering ``model_id`` until monotonic time ``until``."""
        self._model_until[model_id] = max(until, self._model_until.get(model_id, 0.0))

    def model_wait(self, model_id: str, now: float) -> float:
        """Seconds until ``model_id`` is offered again on this provider (0 = now)."""
        until = self._model_until.get(model_id)
        if until is None:
            return 0.0
        if now >= until:
            del self._model_until[model_id]
            return 0.0
        return until - now

    def model_ready(self, model_id: str, now: float) -> bool:
        return self.model_wait(model_id, now) == 0.0

    def _resolve_one(self, alias: str) -> List[str]:
        ids = resolve_models(self.models, alias)
        if len(ids) == 1 and ids[0] == alias:
            # exact id or passthrough — guard it, but don't reorder a direct ask
            self._check_free(alias)
            return ids
        if self.free_only:
            # an alias must never resolve to a paid model on a free-only provider
            paid = {m.id for m in self.models if not m.free}
            ids = [i for i in ids if i not in paid]
        return self._apply_prefer(ids)

    def _apply_prefer(self, ids: List[str]) -> List[str]:
        """Move ids matching ``prefer`` patterns (exact id, else case-insensitive
        substring) to the front, in pattern order; the rest keep their order."""
        if not self.prefer:
            return ids
        front: List[str] = []
        rest = list(ids)
        for pat in self.prefer:
            low = pat.lower()
            matches = [i for i in rest if i == pat] or [i for i in rest if low in i.lower()]
            for m in matches:
                rest.remove(m)
                front.append(m)
        return front + rest

    # A provider that works without any key (Kilo Gateway, OVHcloud anonymous).
    keyless: bool = False

    def _check_free(self, model_id: str) -> None:
        """Guard for catalogs that mix paid and free models (``free_only=True``):
        a concrete id must be ``:free`` or listed as free. Providers whose whole
        account is free-tier keep ``free_only=False`` and skip the check."""
        if not self.free_only or model_id.endswith(":free"):
            return
        spec = next((m for m in self.models if m.id == model_id), None)
        if spec is not None and spec.free:
            return
        raise ConfigError(
            f"[{self.name}] {model_id!r} is not a free model. freelm is free-only by default. Pass "
            f"{type(self).__name__}(key, free_only=False) to allow paid ids on your own account."
        )

    def rate_limit_scope(self, body: str) -> str:
        """Who does a 429 throttle? ``"key"`` (this key/account — cool it; the
        default), ``"model"`` (this key's per-model quota — Gemini, Groq) or
        ``"upstream"`` (the model, for everyone — OpenRouter's shared free pool)."""
        return "key"

    def transient_scope(self, body: str) -> str:
        """Is a 5xx/timeout about the whole provider (``"key"``, default — cool
        the key) or one overloaded model (``"model"`` — bench just the model)?"""
        return "key"

    # -- response parsing ------------------------------------------------
    def parse_response(self, data: Dict[str, Any], latency_ms: float) -> ChatResponse:
        choices: List[Choice] = []
        for c in data.get("choices", []) or []:
            m = c.get("message") or {}
            choices.append(
                Choice(
                    index=c.get("index", 0),
                    message=Message(
                        role=m.get("role", "assistant"),
                        content=_as_text(m.get("content")),
                        tool_calls=m.get("tool_calls"),
                    ),
                    finish_reason=c.get("finish_reason"),
                )
            )
        return ChatResponse(
            id=data.get("id"),
            model=data.get("model"),
            provider=self.name,
            choices=choices,
            usage=Usage.from_dict(data.get("usage")),
            latency_ms=latency_ms,
            raw=data,
        )

    # -- routing helpers -------------------------------------------------
    def capacity(self, now: float) -> float:
        return sum(k.remaining(now) for k in self.keys)

    def expected_latency(self, now: float) -> float:
        """Routing estimate (ms) for the ``smart`` strategy: the average of this
        provider's fresh latency samples, else ``LATENCY_PRIOR_MS``."""
        vals = [k.ewma_latency for k in self.keys if k.ewma_latency > 0 and now - k.latency_at < LATENCY_TTL]
        return sum(vals) / len(vals) if vals else LATENCY_PRIOR_MS

    def avg_latency(self) -> float:
        vals = [k.ewma_latency for k in self.keys if k.ewma_latency > 0]
        return sum(vals) / len(vals) if vals else float("inf")

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<{type(self).__name__} name={self.name!r} keys={len(self.keys)} tier={self.tier!r}>"
