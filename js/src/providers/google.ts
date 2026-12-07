import { ErrorScope } from "../errors.js";
import { modelSpec, ModelSpec } from "../registry.js";
import { Provider, TierLimit } from "./base.js";

// https://ai.google.dev/gemini-api/docs/thought-signatures
const NO_SIGNATURE = "skip_thought_signature_validator";

function isObject(v: unknown): v is Record<string, any> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function signed(call: unknown): boolean {
  return isObject(call) && isObject(call.extra_content) && isObject(call.extra_content.google)
    && Boolean(call.extra_content.google.thought_signature);
}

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

  /** Gemini 3 answers 400 "Function call is missing a thought_signature" when a
   * tool call in the history arrives without the signature it was issued with:
   * a call another provider made before a failover, or one a client passed back
   * without `extra_content` (the Anthropic endpoint has nowhere to carry it).
   * Google documents a placeholder for exactly that; it goes on the first call
   * of each unsigned assistant turn. */
  adaptPayload(body: Record<string, any>): Record<string, any> {
    const msgs = body.messages;
    if (!Array.isArray(msgs)) return body;
    let out: any[] | null = null;
    msgs.forEach((m, i) => {
      const calls = m && typeof m === "object" && m.role === "assistant" ? m.tool_calls : null;
      if (!Array.isArray(calls) || !calls.length || !calls[0] || typeof calls[0] !== "object") return;
      if (calls.some(signed)) return;
      const extra = isObject(calls[0].extra_content) ? { ...calls[0].extra_content } : {};
      extra.google = { ...(isObject(extra.google) ? extra.google : {}), thought_signature: NO_SIGNATURE };
      out ??= [...msgs];
      out[i] = { ...m, tool_calls: [{ ...calls[0], extra_content: extra }, ...calls.slice(1)] };
    });
    return out ? { ...body, messages: out } : body;
  }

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
