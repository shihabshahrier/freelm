/** Base provider. All shipped providers speak OpenAI-compatible HTTP, so the base
 * does request shaping + response parsing; subclasses declare endpoint, auth,
 * default models, and tier limits as STATIC members (read via this.constructor,
 * which sidesteps JS class-field init ordering). Providers are pure (no I/O). */
import { ConfigError, ErrorScope } from "../errors.js";
import { ANONYMOUS, DailyReset, KeyState, newKeyState } from "../keys.js";
import { ModelSpec, resolveModels } from "../registry.js";
import { nowS } from "../time.js";
import { ChatResponse, Choice, usageFrom } from "../types.js";

/** `smart` routing: a provider with no fresh latency sample is assumed to answer
 * in LATENCY_PRIOR_MS (a typical free tier), and samples older than LATENCY_TTL
 * are forgotten — so unknown providers get tried and a provider that was slow
 * once is reconsidered after a while. */
export const LATENCY_PRIOR_MS = 2000;
export const LATENCY_TTL = 600;

/** Workers AI sometimes sends a numeric token as a JSON number (`"content": 6`). */
const asText = (v: any) => (typeof v === "number" ? String(v) : v);

export interface TierLimit {
  rpm: number | null;
  rpd: number | null;
}

export interface ProviderOptions {
  tier?: string;
  models?: ModelSpec[];
  rpm?: number | null;
  rpd?: number | null;
  priority?: number;
  prefer?: string[];
  freeOnly?: boolean;
  name?: string;
  baseUrl?: string;
  extraHeaders?: Record<string, string>;
  discover?: boolean;
  discoverFreeOnly?: boolean;
  cacheTtl?: number | null;
}

export class Provider {
  static providerName = "base";
  static baseUrl = "";
  static chatPath = "/chat/completions";
  static modelsPath = "/models";
  static tiers: Record<string, TierLimit> = { free: { rpm: 20, rpd: null } };
  /** When a daily cap starts over: "rolling" (24 hours after the first request
   * counted, the safe guess) or "utc" (00:00 UTC, where the provider says so). */
  static dailyReset: DailyReset = "rolling";
  static defaultModels: ModelSpec[] = [];
  /** Works without any key (Kilo Gateway, OVHcloud anonymous). */
  static keyless = false;

  name: string;
  baseUrl: string;
  chatPath: string;
  modelsPath: string;
  tier: string;
  rpm: number | null;
  rpd: number | null;
  priority: number;
  prefer: string[];
  freeOnly: boolean;
  extraHeaders: Record<string, string>;
  discover: boolean;
  discoverFreeOnly: boolean;
  cacheTtl: number | null;
  models: ModelSpec[];
  keys: KeyState[];
  _rr = 0;
  _discovered = false;
  /** model id -> monotonic ts until which it is benched (retired, or throttled
   * upstream); the router skips benched models. */
  _modelUntil = new Map<string, number>();
  /** model id -> {a `reasoningOff` option, as JSON: the monotonic second it may
   * be sent again}. Each one was refused AND the request then worked without
   * it (see `offLearned`). */
  _offRefused = new Map<string, Map<string, number>>();
  /** How long (seconds) a learned refusal is kept. Not for ever: "refused, then
   * answered without" can be chance (a 400 that had another cause), or true of
   * one kind of request only (the field together with tools). */
  offMemory = 3600;

  constructor(keys: string | string[], opts: ProviderOptions = {}) {
    const cls = this.constructor as typeof Provider;
    const keyList = (Array.isArray(keys) ? keys : [keys]).map((k) => (k ?? "").trim()).filter(Boolean);
    this.name = opts.name ?? cls.providerName;
    this.baseUrl = opts.baseUrl ?? cls.baseUrl;
    this.chatPath = cls.chatPath;
    this.modelsPath = cls.modelsPath;
    if (!keyList.length) throw new ConfigError(`${this.name}: no API keys provided`);

    this.tier = opts.tier ?? "free";
    const tdef = cls.tiers[this.tier] ?? {};
    this.rpm = opts.rpm !== undefined ? opts.rpm : tdef.rpm ?? 20;
    this.rpd = opts.rpd !== undefined ? opts.rpd : tdef.rpd ?? null;
    this.priority = opts.priority ?? 0;
    this.prefer = [...(opts.prefer ?? [])];
    this.freeOnly = opts.freeOnly ?? false;
    this.extraHeaders = { ...(opts.extraHeaders ?? {}) };
    this.discover = opts.discover ?? false;
    this.discoverFreeOnly = opts.discoverFreeOnly ?? false;
    this.cacheTtl = opts.cacheTtl ?? null;
    this.models = opts.models ? [...opts.models] : [...cls.defaultModels];
    this.keys = keyList.map((k) => newKeyState(k, this.tier, this.rpm, this.rpd, cls.dailyReset));
  }

  /** Last look at the OpenAI-style request body before it is sent, for this
   * provider's quirks (default: unchanged). */
  adaptPayload(body: Record<string, any>): Record<string, any> {
    return body;
  }

  /** Request fields that tell `modelId` not to think, best first. A later
   * entry is the fallback for a model that refuses the one before it (usually
   * the lowest effort, for a model that cannot stop). Default: none known, so
   * the request goes out unchanged. Only switches seen working against the live
   * API belong here. */
  reasoningOff(_modelId: string): Record<string, any>[] {
    return [];
  }

  /** Ids that hand the request to a different model each time: what one of
   * them refuses says nothing about the next, so nothing is remembered. */
  static routerIds: string[] = [];

  /** `reasoningOff` without the options `modelId` refused lately. */
  offOptions(modelId: string, now: number = nowS()): Record<string, any>[] {
    const refused = this._offRefused.get(modelId);
    return this.reasoningOff(modelId)
      .filter((o) => (refused?.get(JSON.stringify(o)) ?? 0) <= now)
      .map((o) => ({ ...o }));
  }

  /** The thinking-off fields to send to `modelId` first ({} = none). */
  offFields(modelId: string, now: number = nowS()): Record<string, any> {
    return this.offOptions(modelId, now)[0] ?? {};
  }

  /** `modelId` answered 400 to each of `refused`, and then answered the same
   * request without them: do not send it those for a while (`offMemory`).
   * Only a refusal followed by an answer gets here, so a request that was
   * wrong in itself teaches nothing. */
  offLearned(modelId: string, refused: Record<string, any>[], now: number = nowS()): void {
    if ((this.constructor as typeof Provider).routerIds.includes(modelId)) return;
    let known = this._offRefused.get(modelId);
    if (!known) this._offRefused.set(modelId, (known = new Map()));
    for (const fields of refused) known.set(JSON.stringify(fields), now + this.offMemory);
  }

  get url(): string {
    return this.baseUrl.replace(/\/+$/, "") + this.chatPath;
  }

  discoveryUrl(): string {
    return this.baseUrl.replace(/\/+$/, "") + this.modelsPath;
  }

  authHeaders(key: string): Record<string, string> {
    if (key === ANONYMOUS) return {}; // keyless provider: no credentials at all
    return { Authorization: `Bearer ${key}` };
  }

  headers(key: string): Record<string, string> {
    return { "Content-Type": "application/json", ...this.authHeaders(key), ...this.extraHeaders };
  }

  /** Resolve an alias — or an ordered list of aliases (per-call fallback
   * chain) — to concrete model ids, applying `prefer` and the free guard.
   * An alias the free guard rejects is skipped; ConfigError is thrown only
   * when that leaves nothing to try. */
  resolveModels(alias: string | string[]): string[] {
    const aliases = Array.isArray(alias) ? alias : [alias];
    const out: string[] = [];
    const seen = new Set<string>();
    let guard: ConfigError | null = null;
    for (const a of aliases) {
      let ids: string[];
      try {
        ids = this.resolveOne(a);
      } catch (e) {
        if (!(e instanceof ConfigError)) throw e;
        guard ??= e;
        continue;
      }
      for (const mid of ids) {
        if (!seen.has(mid)) {
          seen.add(mid);
          out.push(mid);
        }
      }
    }
    if (!out.length && guard) throw guard;
    return out;
  }

  /** Is `modelId` in this provider's (discovered or built-in) list? */
  knowsModel(modelId: string): boolean {
    return this.models.some((m) => m.id === modelId);
  }

  /** Stop offering `modelId` until monotonic time `until`. */
  benchModel(modelId: string, until: number): void {
    this._modelUntil.set(modelId, Math.max(until, this._modelUntil.get(modelId) ?? 0));
  }

  /** Seconds until `modelId` is offered again on this provider (0 = now). */
  modelWait(modelId: string, now: number): number {
    const until = this._modelUntil.get(modelId);
    if (until === undefined) return 0;
    if (now >= until) {
      this._modelUntil.delete(modelId);
      return 0;
    }
    return until - now;
  }

  modelReady(modelId: string, now: number): boolean {
    return this.modelWait(modelId, now) === 0;
  }

  private resolveOne(alias: string): string[] {
    let ids = resolveModels(this.models, alias);
    if (ids.length === 1 && ids[0] === alias) {
      // exact id or passthrough — guard it, but don't reorder a direct ask
      this.checkFree(alias);
      return ids;
    }
    if (this.freeOnly) {
      // an alias must never resolve to a paid model on a free-only provider
      const paid = new Set(this.models.filter((m) => !m.free).map((m) => m.id));
      ids = ids.filter((i) => !paid.has(i));
    }
    return this.applyPrefer(ids);
  }

  /** Move ids matching `prefer` patterns (exact id, else case-insensitive
   * substring) to the front, in pattern order; the rest keep their order. */
  private applyPrefer(ids: string[]): string[] {
    if (!this.prefer.length) return ids;
    const front: string[] = [];
    const rest = [...ids];
    for (const pat of this.prefer) {
      const low = pat.toLowerCase();
      let matches = rest.filter((i) => i === pat);
      if (!matches.length) matches = rest.filter((i) => i.toLowerCase().includes(low));
      for (const m of matches) {
        rest.splice(rest.indexOf(m), 1);
        front.push(m);
      }
    }
    return [...front, ...rest];
  }

  /** Guard for catalogs that mix paid and free models (`freeOnly: true`): a
   * concrete id must be `:free` or listed as free. Providers whose whole
   * account is free-tier keep `freeOnly: false` and skip the check. */
  protected checkFree(modelId: string): void {
    if (!this.freeOnly || modelId.endsWith(":free")) return;
    const spec = this.models.find((m) => m.id === modelId);
    if (spec && spec.free) return;
    throw new ConfigError(
      `[${this.name}] '${modelId}' is not a free model. freelm is free-only by default. ` +
        `Pass new ${this.constructor.name}(key, { freeOnly: false }) to allow paid ids on your own account.`,
    );
  }

  /** Who does a 429 throttle? "key" (this key/account — cool it; default),
   * "model" (this key's per-model quota — Gemini, Groq) or "upstream" (the
   * model, for everyone — OpenRouter's shared free pool). */
  rateLimitScope(_body: string): ErrorScope {
    return "key";
  }

  /** Is a 5xx/timeout about the whole provider ("key", default — cool the key)
   * or one overloaded model ("model" — bench just the model)? */
  transientScope(_body: string): ErrorScope {
    return "key";
  }

  parseResponse(data: any, latencyMs: number): ChatResponse {
    const choices: Choice[] = (data.choices ?? []).map((c: any) => ({
      index: c.index ?? 0,
      message: {
        role: c.message?.role ?? "assistant",
        content: asText(c.message?.content) ?? null,
        tool_calls: c.message?.tool_calls ?? null,
      },
      finish_reason: c.finish_reason ?? null,
    }));
    return new ChatResponse(data.id ?? null, data.model ?? null, this.name, choices, usageFrom(data.usage), latencyMs, data);
  }

  capacity(now: number): number {
    return this.keys.reduce((s, k) => s + k.remaining(now), 0);
  }

  /** Routing estimate (ms) for the `smart` strategy: the average of this
   * provider's fresh latency samples, else LATENCY_PRIOR_MS. */
  expectedLatency(now: number): number {
    const v = this.keys.filter((k) => k.ewmaLatency > 0 && now - k.latencyAt < LATENCY_TTL).map((k) => k.ewmaLatency);
    return v.length ? v.reduce((a, b) => a + b, 0) / v.length : LATENCY_PRIOR_MS;
  }

  avgLatency(): number {
    const v = this.keys.map((k) => k.ewmaLatency).filter((x) => x > 0);
    return v.length ? v.reduce((a, b) => a + b, 0) / v.length : Infinity;
  }
}
