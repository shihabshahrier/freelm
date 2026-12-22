import { ErrorScope } from "../errors.js";
import { modelSpec, ModelSpec } from "../registry.js";
import { Provider, ProviderOptions, TierLimit } from "./base.js";

/** Cerebras — OpenAI-compatible, very fast inference.
 * As of 2026-10 Cerebras has no permanently free tier: new accounts get trial
 * credits (payment method required). freelm still supports a key you already
 * have; when the credits run out requests fail with 402 and the key is
 * disabled — nothing is billed through freelm. */
export class Cerebras extends Provider {
  static providerName = "cerebras";
  static baseUrl = "https://api.cerebras.ai/v1";
  // Trial limits are per model (inference-docs.cerebras.ai/support/rate-limits,
  // read 2026-12-22; not checked with a live key): gpt-oss-120b 5 RPM,
  // inkling-2-small 15, qwen-3.8-27b 300, each with its own token limits. One
  // key-wide pace cannot fit all three, so it stays at 30 and a 429 is read as
  // that model's limit (rateLimitScope below): gpt-oss-120b past its 5 a minute
  // rests alone and the key goes on serving the other models.
  static tiers: Record<string, TierLimit> = {
    free: { rpm: 30, rpd: null },
  };
  // The live catalog (2026-10-09) lists only these two; llama-3.3-70b and
  // qwen-3-32b are gone (404). Runtime discovery replaces this list.
  static defaultModels: ModelSpec[] = [
    modelSpec("qwen-3.8-27b", ["chat", "small", "fast"], 8192),
    modelSpec("gpt-oss-120b", ["chat", "large", "reasoning"], 8192),
  ];

  constructor(keys: string | string[], opts: ProviderOptions = {}) {
    super(keys, { discover: !opts.models, ...opts });
  }

  /** Cerebras limits (requests and tokens, per minute, hour and day) apply per
   * model, so a 429 on one model leaves the others usable on the key. */
  rateLimitScope(_body: string): ErrorScope {
    return "model";
  }
}
