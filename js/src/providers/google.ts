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
  // Checked live on the free tier on 2026-12-22, four to seven small requests a
  // model over about half an hour. Google's pricing page lists the Flash and
  // Flash-Lite models, 3 Flash Preview, Hydrogen and Helium as free of charge.
  // The lite models answered every time and lead for `auto`.
  // gemini-3-flash-preview answered every check in 1 to 3 s and leads the large
  // models. 3.6-flash and 3.5-flash answered one check in five (the rest 503
  // "high demand" or no answer in 30 s); 3.8-flash and flash-latest none. A 503
  // benches one model (transientScope) and the call moves on, and all four
  // answered on 2026-12-07, so they stay behind the preview model.
  // gemini-4-hydrogen answered four checks of six (1.6 s to 29 s) and is last.
  // gemini-helium answered 503 to every check and is left out. 3.5-flash is not
  // on the pricing page's free list but still answers a free key. 3.7-flash hung
  // in three checks of four on 2026-12-07 and is out. Gemini 2.0 is shut down
  // and 2.5 answers new accounts with 404 "no longer available to new users".
  // Pro, Omni, Carbon and Neon have no free quota and are left out. Both models
  // added here took a tool definition and an image. Thinking models (3.x flash,
  // hydrogen) can spend a small max_tokens budget entirely on reasoning (empty
  // text, finish_reason=length): the lite models lead for `auto`, and the
  // thinkers are tagged "reasoning".
  static defaultModels: ModelSpec[] = [
    modelSpec("gemini-3.5-flash-lite", ["chat", "fast", "small", "tools", "vision"], 1048576),
    modelSpec("gemini-3.1-flash-lite", ["chat", "fast", "small", "tools", "vision"], 1048576),
    modelSpec("gemini-flash-lite-latest", ["chat", "fast", "small", "tools", "vision"], 1048576),
    modelSpec("gemini-3-flash-preview", ["chat", "large", "tools", "vision", "reasoning"], 1048576),
    modelSpec("gemini-3.6-flash", ["chat", "large", "tools", "vision", "reasoning"], 1048576),
    modelSpec("gemini-3.5-flash", ["chat", "large", "tools", "vision", "reasoning"], 1048576),
    modelSpec("gemini-3.8-flash", ["chat", "large", "tools", "vision", "reasoning"], 1048576),
    modelSpec("gemini-flash-latest", ["chat", "large", "tools", "vision", "reasoning"], 1048576),
    modelSpec("gemini-4-hydrogen", ["chat", "large", "tools", "vision", "reasoning"], 1048576),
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

  /** "none" stopped the thinking of 3-flash-preview, 3.5-flash and 3.6-flash
   * (2026-12-27). 3.8-flash, flash-latest and 4-hydrogen answer 400 "Thinking
   * level MINIMAL is not supported for this model" to it, so "low" follows:
   * 4-hydrogen answered with it (43 hidden tokens); the other two were not
   * answering that day, with or without the field. The lite models do not
   * think: left alone. */
  reasoningOff(modelId: string): Record<string, any>[] {
    // `includes`: also `models/gemini-...`
    if (modelId.includes("gemini") && !modelId.includes("lite")) return [{ reasoning_effort: "none" }, { reasoning_effort: "low" }];
    return [];
  }
}

export { GoogleAIStudio as Gemini };
