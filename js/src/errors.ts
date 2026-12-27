/** Exception hierarchy + HTTP-status -> error classification. */

export class FreeLLMError extends Error {
  constructor(message: string) {
    super(message);
    this.name = new.target.name;
  }
}

export class ConfigError extends FreeLLMError {}

/** "key": this key/account (cool it) · "model": this key's quota for one model
 * (bench the pair) · "upstream": the model for everyone (bench it on every key). */
export type ErrorScope = "key" | "model" | "upstream";
/** @deprecated alias kept for 0.2.x imports — use ErrorScope. */
export type RateScope = ErrorScope;

export class ProviderError extends FreeLLMError {
  constructor(
    public provider: string,
    public status: number,
    public detail = "",
    public retryable = false,
    public retryAfter: number | null = null,
    public modelMissing = false,
    public scope: ErrorScope = "key",
  ) {
    super(`[${provider}] ${status} ${detail}`.trim());
  }
}

/** 401/403 — key is invalid or lacks access. Key gets disabled. */
export class AuthError extends ProviderError {
  constructor(provider: string, status: number, detail = "") {
    super(provider, status, detail, false);
  }
}

/** 429 — rotate to another key/provider. `scope` "key" cools the key; "model"
 * benches only the throttled model (e.g. Gemini/Groq per-model quotas). */
export class RateLimited extends ProviderError {
  /** A 429 about requests in flight at once: not a quota, see `CONCURRENCY_RETRY`. */
  busy = false;
  constructor(provider: string, status: number, detail = "", retryAfter: number | null = null, scope: ErrorScope = "key") {
    super(provider, status, detail, true, retryAfter, false, scope);
  }
}

/** Timeout / 5xx — back off and retry elsewhere. `scope` "model" means one
 * overloaded model (bench it, keep the key). */
export class Transient extends ProviderError {
  constructor(provider: string, status: number, detail = "", retryAfter: number | null = null, scope: ErrorScope = "key") {
    super(provider, status, detail, true, retryAfter, false, scope);
  }
}

/** This model can't serve the request on this provider — try another.
 * `gone` = the id is unknown/retired (404/410, "decommissioned", ...): the
 * provider benches it for a while. Otherwise only *this* request was rejected
 * for the model (e.g. context too long), so it stays in rotation. */
export class ModelNotFound extends ProviderError {
  /** `retired`: gone for everyone (410, "end of life", "decommissioned") vs.
   * unavailable to this key ("does not exist or you do not have access"). */
  constructor(provider: string, status: number, detail = "", public gone = false, public retired = false) {
    super(provider, status, detail, false, null, true);
  }
}

/** The account or key is out of credits/quota: a 402, a 429 saying the month's
 * quota is gone, or an OpenRouter key over its own limit. The key is disabled
 * and the call fails over. The exception is a limit whose message names the
 * time it resets: then `retryAfter` is set and the key rests (KEY_LIMIT_MAX_REST
 * at most at a stretch) instead of being disabled. */
export class QuotaExhausted extends ProviderError {
  constructor(provider: string, status: number, detail = "", retryAfter: number | null = null) {
    super(provider, status, detail, false, retryAfter);
  }
}

/** This provider rejected the request itself (an unrecognised 4xx — a
 * parameter it doesn't support, content its moderation flagged, ...). Free
 * tiers disagree about what they accept, so the call fails over to the next
 * provider; once two providers reject the same request it's raised. */
export class BadRequest extends ProviderError {
  constructor(provider: string, status: number, detail = "") {
    super(provider, status, detail, false);
  }
}

/** Every candidate provider/key was exhausted or unavailable. `attempts` is
 * [[candidate, error], ...] for this call; `status` has one line per provider
 * explaining why it's unusable (disabled key, cooling down, ...). */
export class NoProvidersAvailable extends FreeLLMError {
  status: string[];
  constructor(public attempts: Array<[any, Error]>, status: string[] = []) {
    const detail = attempts
      .slice(0, 8)
      .map(([c, e]) => {
        const st = e instanceof ProviderError && e.status ? `(${e.status})` : "";
        return `${c.provider.name}/${c.model}:${e.constructor.name}${st}`;
      })
      .join("; ");
    let msg = `all providers/keys exhausted after ${attempts.length} attempt(s): ${detail || "none ready"}`;
    if (status.length) msg += `. Provider status: ${status.join(" | ")}`;
    if (attempts.some(([, e]) => e instanceof AuthError) || status.some((s) => s.includes("invalid/expired"))) {
      msg += ". Run `freelm doctor` to check your keys.";
    }
    super(msg);
    this.status = [...status];
  }
}

export function parseRetryAfter(value: string | null | undefined): number | null {
  if (!value) return null;
  const v = value.trim();
  if (/^\d+(\.\d+)?$/.test(v)) return Math.max(0, Number(v)); // decimal seconds only (no "0x10")
  const t = Date.parse(value);
  if (!Number.isNaN(t)) return Math.max(0, (t - Date.now()) / 1000);
  return null;
}

// Retryable statuses besides the whole 5xx range (Cloudflare 52x, 501, ...).
const TRANSIENT_STATUS = new Set([408, 409, 425]);
// 404 Not Found / 410 Gone: the model id is unknown or retired on this provider
// (e.g. NVIDIA NIM answers 410 for end-of-life models).
const GONE_STATUS = new Set([404, 410]);
// A model retired for everyone (vs. one this key can't access).
const RETIRED_HINTS = ["no longer", "decommission", "deprecated", "end of life", "end-of-life", "retired"];
// Phrases that mark a 400/422 "model" error as permanent for that model id.
const GONE_HINTS = [
  "no longer", "decommission", "deprecated", "end of life", "end-of-life", "retired",
  "not found", "not_found", "does not exist", "unknown model", "invalid model",
  "model not available", "no such model",
];
// The model exists but lacks a capability this request needs (tools, images, ...).
const CAPABILITY_HINTS = ["support", "tool use", "not enabled"];
// The request is too big for this model (another model/provider may take it).
const TOO_BIG_HINTS = [
  "context", "too long", "too large", "reduce the length", "maximum length",
  "token limit", "tokens per minute",
];
// The model wrote a tool call the provider could not accept (Groq: code
// "tool_use_failed", "Failed to call a function", "tool call validation
// failed"). The request is fine and the same model often succeeds next time, so
// this is that model's failure: try the next model, do not blame the request.
export const TOOL_GENERATION_HINTS = ["tool_use_failed", "failed to call a function", "tool call validation failed"];
// Groq's JSON-mode twin, code "json_validate_failed", is NOT in this list on
// purpose (tried and withdrawn in 0.7.7). When no model can write the JSON, or
// the caller's token limit cuts every answer off, "next model" spends one
// request per model and the caller gets NoProvidersAvailable in place of
// Groq's own message. It stays a BadRequest: Groq is left after one request.
// Tool calls above have the same weakness; a limit on such retries per
// provider would let both be handled this way.
// Groq locks a whole organization (code "organization_restricted", sent as a
// 400): no key of that account works until Groq's support lifts it. Read only
// on a response from Groq itself, so the same words passed through by a gateway
// do not cost the gateway's key.
export const ORG_RESTRICTED_HINTS = ["organization_restricted", "organization has been restricted"];
// Bad-key errors some providers send as 400 (Google: API_KEY_INVALID).
const AUTH_HINTS = [
  "api key not valid", "api_key_invalid", "api key expired", "api_key_expired",
  "invalid api key", "invalid_api_key", "incorrect api key",
  // Gemini's newer "AQ." auth keys: "Invalid Auth key." on the OpenAI endpoint,
  // ACCESS_TOKEN_TYPE_UNSUPPORTED when a client sends one the old way
  "invalid auth key", "access_token_type_unsupported",
];
// A 403 about the *content* (OpenRouter moderation), not the key.
const MODERATION_HINTS = ["flagged", "moderation"];
// A model this account's plan doesn't include (Cloudflare's Workers Paid-only
// models answer 403 on the Free plan) — the key itself is fine.
const PLAN_HINTS = ["workers paid", "paid plan"];
// An OpenRouter key that has spent its own credit limit: 403 "Key limit exceeded
// (weekly limit) ... resets 2026-12-21T00:00:00.000Z", as a public report logged
// it; OpenRouter's limits page names the limit_source "openrouter_key_limit".
// The key is valid, its budget is gone. A limit with a reset interval names the
// time it comes back; a lifetime one names none. Read only on OpenRouter.
const KEY_LIMIT_HINTS = ["key limit exceeded", "openrouter_key_limit"];
const RESETS_AT_RE = /resets\s+(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.\d+)?Z/i;
// Shortest rest after a key limit, for a reset time that has already passed here
// (clock skew): one request a minute finds out, not one per call.
export const KEY_LIMIT_MIN_REST = 60;
// Longest rest at a stretch. A reset days away is looked at again every hour:
// the rest is a monotonic deadline, which runs late on a machine that sleeps,
// and the owner may raise the limit long before it resets.
export const KEY_LIMIT_MAX_REST = 3600;
// A 429 meaning the quota is spent for the month (Cohere trial keys) — no
// recovery soon, like a 402 — or for the day (Cloudflare's daily free Neurons,
// OpenRouter's free-models-per-day): when no retry time is given, look again in
// an hour rather than every minute (daily resets aren't reliably at 00:00 UTC).
const MONTHLY_HINTS = ["/ month", "per month", "monthly limit", "monthly quota"];
const DAILY_HINTS = ["per day", "per-day", "daily free allocation", "daily limit", "daily quota"];
export const DAILY_QUOTA_RETRY = 3600;
/** A 429 about requests in flight at once (Requesty's free tier allows one). The
 * key is free again the moment the running request ends, so without a retry
 * time it rests for a moment, not for the default minute: a hedge on the key
 * that is already busy runs into this while the first request is still fine.
 * Refused again within CONCURRENCY_STUCK_WINDOW of that rest ending, the
 * provider still counts a request nobody is waiting for (seen live: it cleared
 * after about two minutes), so the key then rests longer instead of being
 * asked every 2 s. Only a key-scoped refusal is treated this way: a provider
 * that scopes its 429s to a model keeps its usual bench. */
const CONCURRENCY_HINTS = ["concurrent requests"];
export const CONCURRENCY_RETRY = 2;
export const CONCURRENCY_STUCK_RETRY = 30;
export const CONCURRENCY_STUCK_WINDOW = 60;
// Gemini names the violated quota (quotaId "GenerateRequestsPerDayPerProjectPerModel-
// FreeTier") but still suggests a ~30 s retryDelay; for a daily cap that just
// burns requests, so a PerDay quota id rests for at least DAILY_QUOTA_RETRY.
const DAILY_QUOTA_IDS = ["perdayperproject", "permodelperday"];
// Google AI Studio refuses whole regions with a 400.
const LOCATION_HINTS = ["location is not supported", "unsupported_country", "not available in your country"];
// Google puts the server-suggested wait in the JSON body: "retryDelay": "36s"
const RETRY_DELAY_RE = /"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"/;

const has = (low: string, hints: string[]) => hints.some((h) => low.includes(h));

/** How long to rest a key whose limit message names the UTC time it "resets":
 * the seconds until then, kept between KEY_LIMIT_MIN_REST and
 * KEY_LIMIT_MAX_REST. null when no real time is named. Whole seconds, as the
 * Python side reads it. */
function secondsUntilReset(body: string): number | null {
  const m = RESETS_AT_RE.exec(body || "");
  if (!m) return null;
  const stamp = m[1].toUpperCase();
  const t = Date.parse(`${stamp}Z`);
  // Date.parse rolls February 30 into March: take only a time that reads back the same
  if (Number.isNaN(t) || new Date(t).toISOString().slice(0, 19) !== stamp) return null;
  return Math.min(KEY_LIMIT_MAX_REST, Math.max(KEY_LIMIT_MIN_REST, (t - Date.now()) / 1000));
}

/** Map an HTTP error response to the right error. Nothing here aborts a call on
 * its own: even an unrecognised 4xx is a BadRequest that fails over (the engine
 * raises only once several providers reject the same request). */
export function classify(status: number, headers: Record<string, string> | null | undefined, body: string, provider: string): ProviderError {
  let retryAfter = parseRetryAfter(headers?.["retry-after"]);
  if (retryAfter === null && body) {
    const m = RETRY_DELAY_RE.exec(body);
    if (m) retryAfter = parseFloat(m[1]);
  }
  const msg = (body || "").slice(0, 300);
  const low = (body || "").toLowerCase();
  if ((status === 400 || status === 401 || status === 403) && has(low, AUTH_HINTS)) return new AuthError(provider, status, msg);
  // the account is locked: none of its keys work
  if (provider === "groq" && status === 400 && has(low, ORG_RESTRICTED_HINTS)) return new AuthError(provider, status, msg);
  if (status === 403 && has(low, MODERATION_HINTS)) return new BadRequest(provider, status, msg);
  if (status === 403 && has(low, PLAN_HINTS)) return new ModelNotFound(provider, status, msg, true); // not on this account's plan
  if (provider === "openrouter" && (status === 402 || status === 403) && has(low, KEY_LIMIT_HINTS)) {
    // the key's own spending limit, not a rejected key
    return new QuotaExhausted(provider, status, msg, secondsUntilReset(body));
  }
  if (status === 401 || status === 403) return new AuthError(provider, status, msg);
  if (status === 402) return new QuotaExhausted(provider, status, msg);
  if (status === 429) {
    if (has(low, MONTHLY_HINTS)) return new QuotaExhausted(provider, status, msg);
    if (retryAfter === null && has(low, DAILY_HINTS)) retryAfter = DAILY_QUOTA_RETRY;
    else if (has(low, DAILY_QUOTA_IDS)) retryAfter = Math.max(retryAfter ?? 0, DAILY_QUOTA_RETRY);
    const busy = retryAfter === null && has(low, CONCURRENCY_HINTS);
    const err = new RateLimited(provider, status, msg, retryAfter);
    err.busy = busy;
    return err;
  }
  if (TRANSIENT_STATUS.has(status) || (status >= 500 && status <= 599)) return new Transient(provider, status, msg, retryAfter);
  if (GONE_STATUS.has(status)) {
    // OpenRouter 404s "No endpoints found that support tool use": the model is
    // fine, it just can't do what this request asks — don't bench it
    const gone = !has(low, CAPABILITY_HINTS);
    return new ModelNotFound(provider, status, msg, gone, gone && (status === 410 || has(low, RETIRED_HINTS)));
  }
  if (status === 400 || status === 413 || status === 422) {
    if (low.includes("model") && has(low, GONE_HINTS)) return new ModelNotFound(provider, status, msg, true, has(low, RETIRED_HINTS));
    if (status === 413 || has(low, TOO_BIG_HINTS) || low.includes("model") || has(low, TOOL_GENERATION_HINTS)) {
      return new ModelNotFound(provider, status, msg); // too big / unsupported for this model only
    }
  }
  if (has(low, LOCATION_HINTS)) return new AuthError(provider, status, msg); // key unusable from here
  return new BadRequest(provider, status, msg);
}
