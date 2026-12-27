import { ErrorScope } from "../errors.js";
import { modelSpec, ModelSpec } from "../registry.js";
import { Provider, ProviderOptions, TierLimit } from "./base.js";

/** Groq — OpenAI-compatible, very fast inference, free dev tier.
 * Free plan (console.groq.com/docs/rate-limits and live x-ratelimit headers,
 * checked 2026-12-22): per model 10 RPM, 100 RPD, 8K TPM, 200K TPD. It read
 * 30 RPM and 1K RPD in 2026-10. No credit card required.
 *
 * The pace is per key and the limits are per model. 30 a minute is the three
 * built-in chat models' 10 each: pacing the whole key at 10 would leave two
 * thirds of it unused, and would not stop a burst reaching one model anyway
 * (the bucket starts full). A model past its own limit answers 429 and is
 * benched alone (rateLimitScope below) while the key's other models keep
 * serving. The daily cap is per model too, so no key-wide count is kept: the
 * 1,000 a day counted before is a figure no model allows now. */
export class Groq extends Provider {
  static providerName = "groq";
  static baseUrl = "https://api.groq.com/openai/v1";
  static tiers: Record<string, TierLimit> = {
    free: { rpm: 30, rpd: null },
  };
  // llama-3.3-70b-versatile and llama-3.1-8b-instant were shut down for free/dev
  // accounts on 2026-08-16; these are Groq's named successors (deprecations
  // page, checked 2026-10). Live discovery replaces this list at runtime.
  static defaultModels: ModelSpec[] = [
    modelSpec("qwen/qwen3.8-27b", ["chat", "tools"]),
    modelSpec("openai/gpt-oss-120b", ["chat", "large", "tools", "reasoning"], 131072),
    modelSpec("openai/gpt-oss-20b", ["chat", "small", "fast", "tools", "reasoning"], 131072),
  ];

  constructor(keys: string | string[], opts: ProviderOptions = {}) {
    // live /models self-corrects the list — unless the caller pinned models
    super(keys, { discover: !opts.models, ...opts });
  }

  /** Groq limits (RPM/RPD/TPM/TPD) apply per model, so a 429 on one model
   * leaves the others usable on the same key. */
  rateLimitScope(_body: string): ErrorScope {
    return "model";
  }

  /** gpt-oss cannot stop thinking ("`reasoning_effort` must be one of `low`,
   * `medium`, or `high`"): "low" took it from 67 reasoning tokens to 12
   * (2026-12-27). The other models are left alone: qwen3.8-27b does not think
   * unless asked, and "low" turns its thinking on. */
  reasoningOff(modelId: string): Record<string, any>[] {
    return modelId.includes("gpt-oss") ? [{ reasoning_effort: "low" }] : [];
  }
}
