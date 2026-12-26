"""Exception hierarchy and HTTP-status -> error classification."""
from __future__ import annotations

import calendar
import re
import time
from typing import Any, Dict, List, Optional, Tuple


class FreeLLMError(Exception):
    """Base class for all freelm errors."""


class ConfigError(FreeLLMError):
    """Bad or missing configuration (no keys, unknown provider, ...)."""


class ProviderError(FreeLLMError):
    """A provider returned an error response."""

    def __init__(
        self,
        provider: str,
        status: int,
        message: str = "",
        *,
        retryable: bool = False,
        retry_after: Optional[float] = None,
        model_missing: bool = False,
    ) -> None:
        super().__init__(f"[{provider}] {status} {message}".strip())
        self.provider = provider
        self.status = status
        self.message = message
        self.retryable = retryable
        self.retry_after = retry_after
        self.model_missing = model_missing


class AuthError(ProviderError):
    """401/403 — key is invalid or lacks access. Key gets disabled."""

    def __init__(self, provider: str, status: int, message: str = "") -> None:
        super().__init__(provider, status, message, retryable=False)


class RateLimited(ProviderError):
    """429 — rotate to another key/provider, cool this key down.

    ``scope`` is ``"key"`` (this key/account is throttled — cool it, default),
    ``"model"`` (this key's quota for this one model — bench the pair, other
    models stay usable) or ``"upstream"`` (the model is throttled upstream for
    everyone, e.g. OpenRouter — bench it on every key). ``busy`` marks a 429
    about requests in flight at once: not a quota, see ``CONCURRENCY_RETRY``.
    """

    def __init__(
        self,
        provider: str,
        status: int,
        message: str = "",
        retry_after: Optional[float] = None,
        scope: str = "key",
    ) -> None:
        super().__init__(provider, status, message, retryable=True, retry_after=retry_after)
        self.scope = scope
        self.busy = False


class Transient(ProviderError):
    """Timeout / 5xx — back off and retry elsewhere.

    ``scope`` is ``"key"`` (default: the provider/key is struggling — cool it)
    or ``"model"`` (only this model is overloaded — bench it, keep the key)."""

    def __init__(
        self,
        provider: str,
        status: int,
        message: str = "",
        retry_after: Optional[float] = None,
        scope: str = "key",
    ) -> None:
        super().__init__(provider, status, message, retryable=True, retry_after=retry_after)
        self.scope = scope


class ModelNotFound(ProviderError):
    """This model can't serve the request on this provider — try another model/provider.

    ``gone`` is True when the model id is unknown or retired (404/410, "no longer
    available", "decommissioned", ...): the provider remembers it and stops
    offering it for a while. False means only *this* request was rejected for
    the model (e.g. context too long), so the model stays in rotation.
    """

    def __init__(self, provider: str, status: int, message: str = "", gone: bool = False,
                 retired: bool = False) -> None:
        super().__init__(provider, status, message, retryable=False, model_missing=True)
        self.gone = gone
        # retired for everyone (410, "end of life", "decommissioned", ...) vs
        # merely unavailable to this key ("does not exist or you do not have access")
        self.retired = retired


class QuotaExhausted(ProviderError):
    """The account or key is out of credits/quota: a 402 (e.g. OpenRouter below
    the free threshold), a 429 saying the month's quota is gone, or an
    OpenRouter key over its own limit. The key is disabled for this process
    and the call fails over, as with an auth error: it will not recover
    without human action.

    The exception is a limit whose message names the time it resets. Then
    ``retry_after`` is set and the key rests (``KEY_LIMIT_MAX_REST`` at most
    at a stretch) instead of being disabled."""

    def __init__(self, provider: str, status: int, message: str = "",
                 retry_after: Optional[float] = None) -> None:
        super().__init__(provider, status, message, retryable=False, retry_after=retry_after)


class BadRequest(ProviderError):
    """This provider rejected the request itself (an unrecognised 4xx — e.g. a
    parameter it doesn't support, or content its moderation flagged).

    Free tiers disagree about what they accept, so the call fails over to the
    next *provider*. Once two different providers reject the same request (or
    every reachable one has), it is treated as a caller bug and raised."""

    def __init__(self, provider: str, status: int, message: str = "") -> None:
        super().__init__(provider, status, message, retryable=False)


class NoProvidersAvailable(FreeLLMError):
    """Every candidate provider/key was exhausted or unavailable.

    ``attempts`` is ``[(candidate, exception), ...]`` for this call; ``status``
    holds one human-readable line per provider explaining why it's unusable
    (disabled key, cooling down, no usable model, ...)."""

    def __init__(self, attempts: List[Tuple[Any, Exception]], status: Optional[List[str]] = None) -> None:
        self.attempts = attempts
        self.status = list(status or [])
        detail = "; ".join(
            "{}/{}:{}{}".format(
                c.provider.name,
                c.model,
                type(e).__name__,
                "({})".format(e.status) if isinstance(e, ProviderError) and e.status else "",
            )
            for c, e in attempts[:8]
        )
        msg = "all providers/keys exhausted after {} attempt(s): {}".format(len(attempts), detail or "none ready")
        if self.status:
            msg += ". Provider status: " + " | ".join(self.status)
        if any(isinstance(e, AuthError) for _, e in attempts) or any("invalid/expired" in s for s in self.status):
            msg += ". Run `freelm doctor` to check your keys."
        super().__init__(msg)


def parse_retry_after(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        pass
    try:  # HTTP-date form
        import datetime
        from email.utils import parsedate_to_datetime

        dt = parsedate_to_datetime(value)
        now = datetime.datetime.now(dt.tzinfo)
        return max(0.0, (dt - now).total_seconds())
    except Exception:
        return None


# Retryable statuses besides the whole 5xx range (Cloudflare 52x, 501, ...).
_TRANSIENT_STATUS = {408, 409, 425}
# 404 Not Found / 410 Gone: the model id is unknown or retired on this provider
# (e.g. NVIDIA NIM answers 410 for end-of-life models).
_GONE_STATUS = {404, 410}
# A model retired for everyone (vs. one this key can't access).
_RETIRED_HINTS = ("no longer", "decommission", "deprecated", "end of life", "end-of-life", "retired")
# Phrases that mark a 400/422 "model" error as permanent for that model id,
# not just a problem with this particular request.
_GONE_HINTS = (
    "no longer", "decommission", "deprecated", "end of life", "end-of-life", "retired",
    "not found", "not_found", "does not exist", "unknown model", "invalid model",
    "model not available", "no such model",
)
# The model exists but lacks a capability this request needs (tools, images, ...).
_CAPABILITY_HINTS = ("support", "tool use", "not enabled")
# The request is too big for this model (another model/provider may take it):
# context window overflow, Groq's 413 "Request too large ... tokens per minute".
_TOO_BIG_HINTS = (
    "context", "too long", "too large", "reduce the length", "maximum length",
    "token limit", "tokens per minute",
)
# The model wrote a tool call the provider could not accept (Groq: code
# "tool_use_failed", "Failed to call a function", "tool call validation
# failed"). The request is fine and the same model often succeeds next time, so
# this is that model's failure: try the next model, do not blame the request.
_TOOL_GENERATION_HINTS = ("tool_use_failed", "failed to call a function", "tool call validation failed")
# Groq's JSON-mode twin, code "json_validate_failed", is NOT in this list on
# purpose (tried and withdrawn in 0.7.7). When no model can write the JSON, or
# the caller's token limit cuts every answer off, "next model" spends one
# request per model and the caller gets NoProvidersAvailable in place of
# Groq's own message. It stays a BadRequest: Groq is left after one request.
# Tool calls above have the same weakness; a limit on such retries per
# provider would let both be handled this way.
# Groq locks a whole organization (code "organization_restricted", sent as a
# 400): no key of that account works until Groq's support lifts it. Read only
# on a response from Groq itself, so the same words passed through by a gateway
# do not cost the gateway's key.
ORG_RESTRICTED_HINTS = ("organization_restricted", "organization has been restricted")
# Bad-key errors some providers send as 400 (Google: API_KEY_INVALID).
_AUTH_HINTS = (
    "api key not valid", "api_key_invalid", "api key expired", "api_key_expired",
    "invalid api key", "invalid_api_key", "incorrect api key",
    # Gemini's newer "AQ." auth keys: "Invalid Auth key." on the OpenAI endpoint,
    # ACCESS_TOKEN_TYPE_UNSUPPORTED when a client sends one the old way
    "invalid auth key", "access_token_type_unsupported",
)
# A 403 about the *content* (OpenRouter moderation), not the key.
_MODERATION_HINTS = ("flagged", "moderation")
# A model this account's plan doesn't include (Cloudflare's Workers Paid-only
# models answer 403 on the Free plan) — the key itself is fine.
_PLAN_HINTS = ("workers paid", "paid plan")
# An OpenRouter key that has spent its own credit limit: 403 "Key limit exceeded
# (weekly limit) ... resets 2026-12-21T00:00:00.000Z", as a public report logged
# it; OpenRouter's limits page names the limit_source "openrouter_key_limit".
# The key is valid, its budget is gone. A limit with a reset interval names the
# time it comes back; a lifetime one names none. Read only on OpenRouter.
_KEY_LIMIT_HINTS = ("key limit exceeded", "openrouter_key_limit")
_RESETS_AT_RE = re.compile(r"resets\s+(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.\d+)?Z", re.I)
# Shortest rest after a key limit, for a reset time that has already passed here
# (clock skew): one request a minute finds out, not one per call.
KEY_LIMIT_MIN_REST = 60.0
# Longest rest at a stretch. A reset days away is looked at again every hour:
# the rest is a monotonic deadline, which runs late on a machine that sleeps,
# and the owner may raise the limit long before it resets.
KEY_LIMIT_MAX_REST = 3600.0
# A 429 meaning the quota is spent for the month (Cohere trial keys) — no
# recovery soon, like a 402 — or for the day (Cloudflare's daily free Neurons,
# OpenRouter's free-models-per-day): when no retry time is given, look again in
# an hour rather than every minute (daily resets aren't reliably at 00:00 UTC).
_MONTHLY_HINTS = ("/ month", "per month", "monthly limit", "monthly quota")
_DAILY_HINTS = ("per day", "per-day", "daily free allocation", "daily limit", "daily quota")
DAILY_QUOTA_RETRY = 3600.0
# A 429 about requests in flight at once (Requesty's free tier allows one). The
# key is free again the moment the running request ends, so without a retry
# time it rests for a moment, not for the default minute: a hedge on the key
# that is already busy runs into this while the first request is still fine.
# Refused again within CONCURRENCY_STUCK_WINDOW of that rest ending, the
# provider still counts a request nobody is waiting for (seen live: it cleared
# after about two minutes), so the key then rests longer instead of being
# asked every 2 s. Only a key-scoped refusal is treated this way: a provider
# that scopes its 429s to a model keeps its usual bench.
_CONCURRENCY_HINTS = ("concurrent requests",)
CONCURRENCY_RETRY = 2.0
CONCURRENCY_STUCK_RETRY = 30.0
CONCURRENCY_STUCK_WINDOW = 60.0
# Gemini names the violated quota (quotaId "GenerateRequestsPerDayPerProjectPerModel-
# FreeTier") but still suggests a ~30 s retryDelay; for a daily cap that just
# burns requests, so a PerDay quota id rests for at least DAILY_QUOTA_RETRY.
_DAILY_QUOTA_IDS = ("perdayperproject", "permodelperday")
# Google AI Studio refuses whole regions with a 400.
_LOCATION_HINTS = ("location is not supported", "unsupported_country", "not available in your country")
# Google puts the server-suggested wait in the JSON body: "retryDelay": "36s"
_RETRY_DELAY_RE = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"')


def _seconds_until_reset(body: str) -> Optional[float]:
    """How long to rest a key whose limit message names the UTC time it
    "resets": the seconds until then, kept between ``KEY_LIMIT_MIN_REST`` and
    ``KEY_LIMIT_MAX_REST``. None when no real time is named."""
    m = _RESETS_AT_RE.search(body or "")
    if not m or m.group(1)[17:19] > "59":  # strptime would take a leap second
        return None
    try:
        reset = calendar.timegm(time.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S"))
    except ValueError:
        return None
    return min(KEY_LIMIT_MAX_REST, max(KEY_LIMIT_MIN_REST, reset - time.time()))


def classify(status: int, headers: Optional[Dict[str, str]], body: str, provider: str) -> ProviderError:
    """Map an HTTP error response to the right exception.

    Nothing here aborts a call on its own: even an unrecognised 4xx becomes a
    ``BadRequest`` that fails over, and the engine raises only once several
    providers reject the same request (see ``_engine.should_raise``)."""
    retry_after = parse_retry_after((headers or {}).get("retry-after"))
    if retry_after is None and body:
        m = _RETRY_DELAY_RE.search(body)
        if m:
            retry_after = float(m.group(1))
    msg = (body or "")[:300]
    low = (body or "").lower()
    if status in (400, 401, 403) and any(h in low for h in _AUTH_HINTS):
        return AuthError(provider, status, msg)
    if provider == "groq" and status == 400 and any(h in low for h in ORG_RESTRICTED_HINTS):
        return AuthError(provider, status, msg)  # the account is locked: none of its keys work
    if status == 403 and any(h in low for h in _MODERATION_HINTS):
        return BadRequest(provider, status, msg)
    if status == 403 and any(h in low for h in _PLAN_HINTS):
        return ModelNotFound(provider, status, msg, gone=True)  # not on this account's plan
    if provider == "openrouter" and status in (402, 403) and any(h in low for h in _KEY_LIMIT_HINTS):
        # the key's own spending limit, not a rejected key
        return QuotaExhausted(provider, status, msg, retry_after=_seconds_until_reset(body))
    if status in (401, 403):
        return AuthError(provider, status, msg)
    if status == 402:
        return QuotaExhausted(provider, status, msg)
    if status == 429:
        if any(h in low for h in _MONTHLY_HINTS):
            return QuotaExhausted(provider, status, msg)
        if retry_after is None and any(h in low for h in _DAILY_HINTS):
            retry_after = DAILY_QUOTA_RETRY
        elif any(h in low for h in _DAILY_QUOTA_IDS):
            retry_after = max(retry_after or 0.0, DAILY_QUOTA_RETRY)
        busy = retry_after is None and any(h in low for h in _CONCURRENCY_HINTS)
        err = RateLimited(provider, status, msg, retry_after=retry_after)
        err.busy = busy
        return err
    if status in _TRANSIENT_STATUS or 500 <= status <= 599:
        return Transient(provider, status, msg, retry_after=retry_after)
    if status in _GONE_STATUS:
        # OpenRouter 404s "No endpoints found that support tool use": the model
        # is fine, it just can't do what this request asks — don't bench it
        gone = not any(h in low for h in _CAPABILITY_HINTS)
        retired = gone and (status == 410 or any(h in low for h in _RETIRED_HINTS))
        return ModelNotFound(provider, status, msg, gone=gone, retired=retired)
    if status in (400, 413, 422):
        if "model" in low and any(h in low for h in _GONE_HINTS):
            return ModelNotFound(provider, status, msg, gone=True, retired=any(h in low for h in _RETIRED_HINTS))
        if (status == 413 or any(h in low for h in _TOO_BIG_HINTS) or "model" in low
                or any(h in low for h in _TOOL_GENERATION_HINTS)):
            # this model can't take *this* request (too big, unsupported
            # parameter, ...) — another model or provider may
            return ModelNotFound(provider, status, msg)
    if any(h in low for h in _LOCATION_HINTS):
        return AuthError(provider, status, msg)  # the key is unusable from here
    return BadRequest(provider, status, msg)
