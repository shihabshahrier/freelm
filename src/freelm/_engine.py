"""Pure (no-I/O) orchestration helpers shared by the sync and async clients.

The actual HTTP call differs between sync/async, but candidate selection and
post-attempt state updates are identical, so they live here.
"""
from __future__ import annotations

from typing import Any, Collection, Dict, List, Optional, Sequence, Set, Tuple, Union

from ._backoff import compute_delay
from ._types import REASONING_PARAMS as _REASONING_PARAMS
from .errors import (
    _TOOL_GENERATION_HINTS,
    CONCURRENCY_RETRY,
    CONCURRENCY_STUCK_RETRY,
    CONCURRENCY_STUCK_WINDOW,
    AuthError,
    BadRequest,
    ModelNotFound,
    NoProvidersAvailable,
    ProviderError,
    QuotaExhausted,
    RateLimited,
    Transient,
)
from .registry import is_virtual
from .strategy import Candidate, order_candidates, routable

TriedKey = Tuple[str, str, str]

# How long a retired model (404/410 "gone") stays benched before we try it again.
MODEL_GONE_TTL = 3600.0
# Default bench for a model throttled upstream when no Retry-After is given.
MODEL_THROTTLE_TTL = 60.0
# Bench for a model reported overloaded (model-scoped 5xx).
MODEL_OVERLOAD_TTL = 30.0
# A request rejected (BadRequest) by this many distinct providers is a caller bug.
REJECTIONS_TO_RAISE = 2
# ... unless an attempt of the call is still running: that one may finish first.
# A call with a timeout waits until its deadline; one without waits this long (s).
REJECTED_PATIENCE = 60.0
# Hedging: an attempt still running after this long gets a parallel one on the
# next candidate, and the first answer wins. Adaptive: 3x the key's latency
# average, clamped — (floor, cap, unmeasured) in seconds. Streams race to the
# first token, so they hedge sooner than whole responses.
HEDGE_STREAM = (1.5, 6.0, 3.0)
HEDGE_CHAT = (4.0, 12.0, 6.0)
# A thinking model spends output tokens on its reasoning before it answers, so
# an output cap below this can be used up before any answer text exists. Such a
# request tries the models that don't think first (see ``avoid_reasoning``).
THINKING_ROOM = 1024
# A 400 or 422 that names one of these, in answer to a request that carried a
# thinking-off field, is probably about that field: the model cannot stop
# thinking, or not that way. Probably: a tool called `save_reasoning` or a
# model id with "reasoning" in it puts the same words in an unrelated error,
# which is why nothing is remembered until the request works without the field.
_SWITCH_HINTS = ("reasoning", "thinking")
# aliases that leave the choice to the router: `auto` / `chat`, alone or with a
# hard capability. A size (`fast`, `large`) or `reasoning` is the caller's own
# preference, which the reordering must not outrank.
_OPEN_ALIASES = frozenset({"auto", "chat", "default", "tools", "vision"})
# A stream that is thinking out loud is alive, so its hedge waits: the delay
# counts from its last chunk. Not without end: this many hedge delays after the
# start (and no later than a third of the way to the call's deadline) it is
# hedged anyway, so a long think is still raced and the second attempt keeps
# two thirds of the time to answer.
THINKING_PATIENCE = 4.0


def hedge_time(t0: float, alive_at: float, delay: float, deadline: Optional[float]) -> float:
    """When (monotonic) an attempt started at ``t0`` gets its hedge. ``alive_at``
    is its last sign of life before any answer text; at or before ``t0`` = none."""
    if alive_at <= t0:
        return t0 + delay
    latest = t0 + THINKING_PATIENCE * delay
    if deadline is not None:
        latest = min(latest, t0 + (deadline - t0) / 3.0)
    return min(alive_at + delay, max(t0 + delay, latest))


def avoid_reasoning(req: Any) -> bool:
    """Should this request try non-thinking models first?

    Yes when the caller capped the output below ``THINKING_ROOM``, left the
    choice of model to the router (``auto`` / ``chat``, alone or with ``tools``
    / ``vision``) and said nothing about reasoning. A concrete model id, a
    fallback chain, a size and the ``reasoning`` alias are the caller's own
    choice and keep their order."""
    cap = req.max_tokens
    if cap is None:
        cap = req.extra.get("max_completion_tokens")
    if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not 0 < cap < THINKING_ROOM:
        return False
    if any(k in req.extra for k in _REASONING_PARAMS):
        return False
    alias = req.model
    if not isinstance(alias, str) or not is_virtual(alias):
        return False
    return set(alias.strip().lower().split(":")) <= _OPEN_ALIASES


class OffSwitch:
    """The thinking-off fields of ONE attempt: which option is being sent, and
    what the model said to the ones before it.

    A 400 or 422 to a body that carried such fields does not end the attempt:
    it is sent again, with the next option when the answer reads as a refusal
    of the field, else as the caller wrote it. So a provider's objection to
    the field is not what fails a call. (The extra sends still take time and
    count against the provider's own limits.) What was refused is remembered
    (``Provider.off_learned``) only once a later send is answered."""

    __slots__ = ("provider", "model", "options", "step", "refused")

    def __init__(self, provider: Any, req: Any, model: str) -> None:
        self.provider = provider
        self.model = model
        options: List[Dict[str, Any]] = provider.off_options(model) if req.reasoning_off else []
        if options:
            # an option naming a field the caller set is never sent (the caller's
            # value stays), so it can be neither refused nor learned from
            written = req.payload(model)
            options = [o for o in options if all(written.get(k) is None for k in o)]
        self.options = options
        self.step = 0
        self.refused: List[Dict[str, Any]] = []

    @property
    def fields(self) -> Dict[str, Any]:
        return self.options[self.step] if self.step < len(self.options) else {}

    @property
    def resent(self) -> bool:
        """Has this attempt been sent more than once?"""
        return self.step > 0

    def again(self, status: int, body: str, coded: bool = True) -> bool:
        """The provider answered ``status`` / ``body``. True: send the attempt
        again (``fields`` has moved on). ``coded=False``: an error object
        inside a 200 that carried no usable status; the words alone decide."""
        if not self.fields:
            return False
        low = (body or "").lower()
        if "failed_generation" in low or any(h in low for h in _TOOL_GENERATION_HINTS):
            # Groq: the MODEL failed (a tool call or JSON it wrote), and the
            # body quotes what it wrote. Not about our field, whatever it says.
            return False
        known = any(h in low for h in _SWITCH_HINTS)
        if status not in (400, 422) and (coded or not known):
            return False
        self.refused.append(self.fields)
        # in words we do not know: straight to the caller's request, untouched
        self.step = self.step + 1 if known else len(self.options)
        return True

    def answered(self) -> None:
        if self.refused:
            self.provider.off_learned(self.model, self.refused)
            self.refused = []


def hedge_delay(cand: Candidate, setting: Union[bool, float, None], stream: bool) -> Optional[float]:
    """Seconds after which a still-running attempt on ``cand`` gets a parallel
    hedge, or None. ``setting`` is the client's ``hedge``: True = adaptive, a
    number = fixed seconds, False/None/0 = off."""
    if setting is None or setting is False:
        return None
    if setting is not True:
        return float(setting) if setting > 0 else None
    floor, cap, unmeasured = HEDGE_STREAM if stream else HEDGE_CHAT
    ewma = cand.key.ewma_latency
    if ewma <= 0:
        return unmeasured
    return min(cap, max(floor, 3.0 * ewma / 1000.0))


def select_candidate(
    providers: List[Any],
    strategy: str,
    rr: Dict[str, int],
    alias: Union[str, Sequence[str]],
    tried: Set[TriedKey],
    now: float,
    skip: Collection[str] = (),
    avoid_reasoning: bool = False,
    busy: Collection[str] = (),
) -> Optional[Candidate]:
    """First ready candidate not already tried this call, in strategy order.
    ``skip`` holds provider names that already rejected this request;
    ``avoid_reasoning`` is the tiebreak described in ``order_candidates``.

    ``busy`` holds the providers with an attempt of this call still running.
    A hedge goes to another provider when one is ready: keys rotate between
    picks, so the plain order would race a hung provider against its own next
    key. With nowhere else to go, it is the first ready candidate as before."""
    fallback: Optional[Candidate] = None
    for c in order_candidates(providers, alias, now, strategy, rr, avoid_reasoning):
        if c.provider.name in skip:
            continue
        if (c.provider.name, c.key.key, c.model) in tried:
            continue
        if not c.provider.model_ready(c.model, now) or not c.key.model_ready(c.model, now):
            continue  # benched model (for everyone, or just for this key)
        if not c.key.ready(now):
            continue
        if c.provider.name not in busy:
            return c
        fallback = fallback or c
    return fallback


def forget_recovered(providers: List[Any], tried: Set[TriedKey], now: float) -> Set[TriedKey]:
    """Drop ``tried`` entries whose key is ready again, so a key that was cooling
    can be retried after a ``wait``. Bounded by ``max_attempts`` in the caller."""
    ready_keys = {(p.name, k.key) for p in providers for k in p.keys if k.ready(now)}
    return {t for t in tried if (t[0], t[1]) not in ready_keys}


def soonest_wait(
    providers: List[Any],
    now: float,
    alias: Optional[Union[str, Sequence[str]]] = None,
    tried: Collection[TriedKey] = (),
    skip: Collection[str] = (),
) -> Optional[float]:
    """Seconds until some candidate for ``alias`` could be tried again: the
    largest of its key's wait and its model benches (provider-wide and
    per-key). Candidates already tried whose state can't change are ignored, so
    0 never comes back — None means waiting can't help. Without ``alias`` it is
    the soonest any non-disabled key frees up."""
    if alias is None:
        key_waits = [w for p in providers for k in p.keys for w in (k.wait_time(now),) if w is not None]
        return min(key_waits) if key_waits else None
    waits: List[float] = []
    routes, _ = routable([p for p in providers if p.name not in skip], alias)
    for p, models in routes:
        for k in p.keys:
            kw = k.wait_time(now)
            if kw is None:
                continue  # disabled
            for m in models:
                w = max(kw, p.model_wait(m, now), k.model_wait(m, now))
                if w > 0:
                    waits.append(w)
    return min(waits) if waits else None


def _resting_on_spending_limit(k: Any, now: float) -> bool:
    """An enabled key waiting out its own spending limit. ``quota:<status>`` on
    a key that is not disabled is left only by a limit with a known reset (an
    OpenRouter key's cap); ``quota:<status>:model`` is one paid model."""
    err = k.last_error or ""
    return not k.disabled and now < k.cooldown_until and err.startswith("quota:") and err.count(":") == 1


def provider_status(providers: List[Any], now: float) -> List[str]:
    """One line per provider that can't serve right now, saying why — appended
    to ``NoProvidersAvailable`` so a failed call is self-explaining."""
    out: List[str] = []
    for p in providers:
        keys = list(p.keys)
        if keys and all(k.disabled for k in keys):
            errs = sorted({k.last_error or "disabled" for k in keys})
            why = ", ".join(errs)
            if any(e.startswith("auth") for e in errs):
                why += ", key invalid/expired?"
            elif any(e.startswith("quota") for e in errs):
                why += ", out of credits/quota"
            out.append(f"{p.name}: disabled ({why})")
        elif not any(k.ready(now) for k in keys):
            waits = [w for w in (k.wait_time(now) for k in keys) if w is not None]
            errs = sorted({k.last_error for k in keys if k.last_error})
            why = ", ".join(errs)
            if any(_resting_on_spending_limit(k, now) for k in keys):
                # without these words the line reads like a rate limit that
                # clears in a moment
                why += ", key spending limit reached"
            soon = f" ~{max(1, round(min(waits)))}s" if waits else ""
            out.append(f"{p.name}: cooling down{soon}" + (f" ({why})" if errs else ""))
        elif p.models and not any(
            k.ready(now) and p.model_ready(m.id, now) and k.model_ready(m.id, now) for k in keys for m in p.models
        ):
            # soonest a benched model comes back on a key that is not disabled
            waits = [
                max(kw, p.model_wait(m.id, now), k.model_wait(m.id, now))
                for k in keys
                for kw in (k.wait_time(now),)
                if kw is not None
                for m in p.models
            ]
            waits = [w for w in waits if w > 0]
            soon = f" ~{max(1, round(min(waits)))}s" if waits else ""
            out.append(f"{p.name}: no usable model (all benched){soon}")
    return out


def apply_success(cand: Candidate, latency_ms: float, now: Optional[float] = None) -> None:
    k = cand.key
    k.breaker.on_success()
    k.last_error = None
    if latency_ms > 0:  # <=0 means "no sample" (e.g. an empty stream) — don't decay the EWMA
        k.ewma_latency = latency_ms if k.ewma_latency == 0 else 0.7 * k.ewma_latency + 0.3 * latency_ms
        if now is not None:
            k.latency_at = now


def apply_slow(cand: Candidate, elapsed_ms: float, now: float) -> None:
    """A hedge beat this attempt. Not an error — but the key was at least this
    slow, so ``smart`` routing puts it behind faster ones for a while."""
    k = cand.key
    k.ewma_latency = max(k.ewma_latency, elapsed_ms)
    k.latency_at = now


def _refund(k: Any) -> None:
    if k.rpd is not None and k.rpd_used > 0:
        k.rpd_used -= 1  # the request never reached inference -> give the daily slot back


def _rest(k: Any, until: float, why: str) -> None:
    """Rest a key until ``until``, unless it already rests for longer. Several
    attempts can be in flight on one key (concurrent calls, a call and its
    hedge) and their answers arrive in any order: a later, shorter one must not
    wake a key that an earlier answer put away for an hour. An answer that
    does not move the deadline does not replace its reason either. (Other
    paths still write ``last_error`` while a key rests: a success on an
    attempt already in flight clears it.)"""
    if until >= k.cooldown_until:
        k.cooldown_until = until
        k.last_error = why


def apply_error(cand: Candidate, exc: ProviderError, now: float) -> None:
    """Update key/model state after a failed attempt. Returns nothing; raising is
    the caller's decision (see ``should_raise``)."""
    k = cand.key
    if isinstance(exc, AuthError):
        k.disabled = True
        k.last_error = f"auth:{exc.status}"
    elif isinstance(exc, QuotaExhausted):
        if cand.model and cand.model.lower() in (exc.message or "").lower():
            # "payment required for <model>": that model is paid for this account
            k.bench_model(cand.model, now + MODEL_GONE_TTL)
            k.last_error = f"quota:{exc.status}:model"
        elif exc.retry_after is not None:
            # a spending limit with a known reset (an OpenRouter key's weekly
            # cap): rest the key, it comes back on its own
            _rest(k, now + exc.retry_after, f"quota:{exc.status}")
        else:
            k.disabled = True  # out of credits — won't recover without human action
            k.last_error = f"quota:{exc.status}"
    elif isinstance(exc, RateLimited):
        wait = exc.retry_after  # NB: 0 is a valid answer ("retry now"), so no `or default`
        until = now + (wait if wait is not None else MODEL_THROTTLE_TTL)
        scope = getattr(exc, "scope", "key")
        if scope == "upstream":
            # the model is throttled for everyone (OpenRouter's shared free
            # pool): bench it on every key, keep the keys hot
            cand.provider.bench_model(cand.model, until)
            k.last_error = "rate_limited:upstream"
        elif scope == "model":
            # this key's quota for this model (Gemini, Groq): other models on
            # the key and this model on other keys stay usable
            k.bench_model(cand.model, until)
            k.last_error = "rate_limited:model"
        elif getattr(exc, "busy", False):
            # requests in flight at once, not a quota (see CONCURRENCY_RETRY).
            # Refused again soon after that rest ended: the provider still
            # counts a request nobody is waiting for, so look again later. A
            # refusal while the key is still resting is just a second attempt
            # that was already on its way, and an old marker means nothing.
            again = (k.last_error == "rate_limited:busy" and 0.0 < k.cooldown_until <= now
                     and now - k.cooldown_until < CONCURRENCY_STUCK_WINDOW)
            _rest(k, now + (CONCURRENCY_STUCK_RETRY if again else CONCURRENCY_RETRY), "rate_limited:busy")
        else:
            _rest(k, now + (wait if wait is not None else 60.0), "rate_limited")
    elif isinstance(exc, ModelNotFound):
        k.last_error = "model_missing"  # don't penalise the key for a bad model id
        if getattr(exc, "gone", False):
            # stop offering it instead of re-trying it first on every call:
            # for everyone when retired, else just for this key (no access)
            if getattr(exc, "retired", False):
                cand.provider.bench_model(cand.model, now + MODEL_GONE_TTL)
            else:
                k.bench_model(cand.model, now + MODEL_GONE_TTL)
        _refund(k)
    elif isinstance(exc, Transient):
        if getattr(exc, "scope", "key") == "model":
            # one model overloaded upstream (e.g. Gemini "high demand") — the
            # key is fine, so bench only the model and move on
            ttl = exc.retry_after if exc.retry_after is not None else MODEL_OVERLOAD_TTL
            cand.provider.bench_model(cand.model, now + min(MODEL_OVERLOAD_TTL, ttl))
            k.last_error = f"transient:{exc.status}:model"
            return
        k.breaker.on_failure(now)
        delay = exc.retry_after if exc.retry_after is not None else compute_delay(k.breaker.failures)
        _rest(k, now + min(30.0, delay), f"transient:{exc.status}")
    elif isinstance(exc, BadRequest):
        # the provider refused this request; nothing is wrong with the key
        k.last_error = f"rejected:{exc.status}"
        _refund(k)
    else:  # an unclassified ProviderError (custom providers)
        k.breaker.on_failure(now)
        k.last_error = f"error:{exc.status}"


def rejected_by(attempts: Sequence[Tuple[Any, Exception]]) -> Set[str]:
    """Names of the providers that rejected this request (``BadRequest``)."""
    return {c.provider.name for c, e in attempts if isinstance(e, BadRequest)}


def should_raise(exc: ProviderError, attempts: Sequence[Tuple[Any, Exception]] = ()) -> bool:
    """Abort the call now instead of failing over?

    Only a ``BadRequest`` can abort, and only once ``REJECTIONS_TO_RAISE``
    different providers rejected the same request — then it's the caller's bug,
    not one provider's quirk. Everything else (auth, quota, rate limits,
    retired models, 5xx) fails over."""
    if isinstance(exc, BadRequest):
        return len(rejected_by(attempts)) >= REJECTIONS_TO_RAISE
    if isinstance(exc, (AuthError, QuotaExhausted, RateLimited, Transient, ModelNotFound)):
        return False
    return not exc.retryable and not exc.model_missing


def exhausted(
    attempts: Sequence[Tuple[Any, Exception]], providers: List[Any], now: float
) -> Exception:
    """The error to raise when the loop runs out of candidates: the providers'
    own rejection when every attempt was one *and* every provider rejected it
    (the request itself is the problem — e.g. a one-provider setup), else
    ``NoProvidersAvailable`` with a per-provider explanation (others may just
    have been cooling down)."""
    if (
        attempts
        and all(isinstance(e, BadRequest) for _, e in attempts)
        and rejected_by(attempts) >= {p.name for p in providers}
    ):
        return attempts[0][1]
    return NoProvidersAvailable(list(attempts), provider_status(providers, now))
