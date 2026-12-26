import { ErrorScope } from "../errors.js";
import { modelSpec, ModelSpec } from "../registry.js";
import { DailyReset } from "../keys.js";
import { Provider, ProviderOptions, TierLimit } from "./base.js";

/** OpenRouter — OpenAI-compatible. Free models carry a `:free` suffix.
 * Live `/models` discovery on by default (free model ids churn constantly). */
export class OpenRouter extends Provider {
  static providerName = "openrouter";
  static baseUrl = "https://openrouter.ai/api/v1";
  static tiers: Record<string, TierLimit> = {
    free: { rpm: 20, rpd: 50 }, // < $10 lifetime credit
    credit: { rpm: 20, rpd: 1000 }, // >= $10 lifetime credit
  };
  // A free-models-per-day 429 carries X-RateLimit-Reset set to the next
  // 00:00 UTC, so the count follows the UTC day, not 24 hours from first use.
  static dailyReset: DailyReset = "utc";
  // Free model ids churn constantly; these were listed as free in the public
  // catalog on 2026-12-07 (three of the seven listed in October were gone).
  // Diverse upstreams, so one throttle still fails over. Live discovery
  // replaces this list at runtime.
  static defaultModels: ModelSpec[] = [
    modelSpec("nvidia/nemotron-3.5-super-vl:free", ["chat", "large", "tools", "vision", "reasoning"], 1000000),
    modelSpec("nvidia/nemotron-3.5-lightning:free", ["chat", "fast", "tools", "reasoning"], 1000000),
    modelSpec("google/gemma-4-31b-it:free", ["chat", "large", "tools", "vision", "reasoning"], 262144),
    modelSpec("google/gemma-4-26b-a4b-it:free", ["chat", "fast", "tools", "vision", "reasoning"], 262144),
    modelSpec("particle-ai/particle-1:free", ["chat", "tools", "vision", "reasoning"], 1048576),
    modelSpec("recursive/flint-v1.1:free", ["chat", "tools", "reasoning", "always-reasoning"], 262144),
    // OpenRouter's own router across whatever free models are up right now
    modelSpec("openrouter/free", ["chat"], 200000),
  ];

  constructor(keys: string | string[], opts: ProviderOptions = {}) {
    // App attribution: OpenRouter lists apps that send a referer + title on
    // openrouter.ai/apps and in each model's "Apps" tab (X-Title is the legacy
    // name of X-OpenRouter-Title; categories: at most 2 per request, from
    // openrouter.ai/docs/app-attribution). Override via extraHeaders.
    const extraHeaders = {
      "HTTP-Referer": "https://github.com/shihabshahrier/freelm",
      "X-OpenRouter-Title": "freelm",
      "X-Title": "freelm",
      "X-OpenRouter-Categories": "programming-app,general-chat",
      ...(opts.extraHeaders ?? {}),
    };
    // OpenRouter's catalog mixes paid and free models -> guard paid ids by default.
    super(keys, { discover: !opts.models, discoverFreeOnly: true, freeOnly: true, ...opts, extraHeaders });
  }

  rateLimitScope(body: string): ErrorScope {
    // e.g. "<model> is temporarily rate-limited upstream". Deliberately narrow:
    // a bare "temporarily" also appears in account-wide 429s, which must cool
    // the key instead of hammering it with the next model.
    const b = (body || "").toLowerCase();
    return b.includes("rate-limited upstream") ? "upstream" : "key"; // throttled for everyone, not just this key
  }
  /** `reasoning.enabled: false` stopped the thinking of the nemotron models and
   * of openrouter/free (2026-12-27; the gemma and particle routes were
   * rate-limited upstream all day and could not be asked). A model the catalog marks
   * `reasoning.mandatory` (tag "always-reasoning") answers 400 "Reasoning is
   * mandatory for this endpoint and cannot be disabled"; the lowest effort is
   * what it takes (flint: 44 reasoning tokens down to 14). */
  static routerIds = ["openrouter/free"];

  reasoningOff(modelId: string): Record<string, any>[] {
    const low = { reasoning: { effort: "low" } };
    const spec = this.models.find((m) => m.id === modelId);
    if (spec?.tags.includes("always-reasoning")) return [low];
    return [{ reasoning: { enabled: false } }, low];
  }
}
