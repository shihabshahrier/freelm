import { ErrorScope } from "../errors.js";
import { modelSpec, ModelSpec } from "../registry.js";
import { Provider, TierLimit } from "./base.js";

/** Google AI Studio (Gemini) via its OpenAI-compatible endpoint. */
export class GoogleAIStudio extends Provider {
  static providerName = "google";
  static baseUrl = "https://generativelanguage.googleapis.com/v1beta/openai";
  static tiers: Record<string, TierLimit> = {
    // Free quotas are per project *per model* (about 20 requests/day each on the
    // 3.x models, checked 2026-10), so there is no useful key-wide daily cap: a
    // model's 429 benches just that model (rateLimitScope below).
    free: { rpm: 15, rpd: null },
    tier1: { rpm: 2000, rpd: null },
  };
  // Checked live on the free tier 2026-12-07. gemini-3.6-flash answered every
  // check and leads the large models (gemini-3.5-flash is now served by it).
  // 3.8-flash and flash-latest are on Google's free list but answered 503
  // "high demand" during the checks: that benches one model (transientScope)
  // and the call moves on, so they stay, last. 3.7-flash left the free list and
  // hung for 25 s or more in three checks of four, so it is out. Gemini 2.0 is
  // shut down and 2.5 answers new accounts with 404 "no longer available to new
  // users". Pro, Omni and the 4.x models have no free quota
  // (429, limit 0) and are left out. Thinking models (3.x flash) can spend a
  // small max_tokens budget entirely on reasoning (empty text,
  // finish_reason=length): the lite models lead for `auto`, and the thinkers are
  // tagged "reasoning".
  static defaultModels: ModelSpec[] = [
    modelSpec("gemini-3.5-flash-lite", ["chat", "fast", "small", "tools", "vision"], 1048576),
    modelSpec("gemini-3.1-flash-lite", ["chat", "fast", "small", "tools", "vision"], 1048576),
    modelSpec("gemini-flash-lite-latest", ["chat", "fast", "small", "tools", "vision"], 1048576),
    modelSpec("gemini-3.6-flash", ["chat", "large", "tools", "vision", "reasoning"], 1048576),
    modelSpec("gemini-3.5-flash", ["chat", "large", "tools", "vision", "reasoning"], 1048576),
    modelSpec("gemini-3.8-flash", ["chat", "large", "tools", "vision", "reasoning"], 1048576),
    modelSpec("gemini-flash-latest", ["chat", "large", "tools", "vision", "reasoning"], 1048576),
  ];

  /** AI Studio quotas (RPM/TPM/RPD) are per model, so a 429 on one model
   * leaves the others usable on the same key. */
  rateLimitScope(_body: string): ErrorScope {
    return "model";
  }

  /** "This model is currently experiencing high demand" (503) is about one
   * model; other Gemini models on the same key keep working. */
  transientScope(body: string): ErrorScope {
    const b = (body || "").toLowerCase();
    return b.includes("high demand") || b.includes("overloaded") ? "model" : "key";
  }
}

export { GoogleAIStudio as Gemini };
