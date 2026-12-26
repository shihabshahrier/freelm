import { modelSpec, ModelSpec } from "../registry.js";
import { Provider, ProviderOptions, TierLimit } from "./base.js";

/** Requesty — an OpenAI-compatible router with a few zero-priced models.
 *
 * Free models are the catalog entries whose input and output price are both 0.
 * On 2026-12-07 there were four (Nemotron 3.5 Lightning, Gemma 4 31B, Nemotron 3
 * Nano Omni, Nemotron 3 Ultra) and each answered a chat and a tool call on a new
 * account with no card. The catalog mixes them with about 800 paid models, so
 * like OpenRouter the provider is free-only by default: a paid id throws
 * ConfigError instead of spending credit.
 *
 * Limits (docs.requesty.ai/features/free-models, read 2026-12): a new
 * organisation gets 200 requests/day and 20 requests/minute across all free
 * models together; one that has bought credits gets 1,000/day and 60/minute
 * (`tier: "credit"`). The catalog's `data_used_for_training` flag says which
 * free routes train on prompts (the three Nemotron routes did on 2026-12-07). */
export class Requesty extends Provider {
  static providerName = "requesty";
  static baseUrl = "https://router.requesty.ai/v1";
  static tiers: Record<string, TierLimit> = {
    free: { rpm: 20, rpd: 200 }, // no credits bought
    credit: { rpm: 60, rpd: 1000 }, // credits bought
  };
  // Zero-priced in the public catalog on 2026-12-07; discovery replaces the list.
  static defaultModels: ModelSpec[] = [
    modelSpec("nvidia/nemotron-3.5-lightning-30b-a3b", ["chat", "large", "tools", "reasoning"], 1048576),
    modelSpec("google/gemma-4-31b-it", ["chat", "large", "tools", "vision", "reasoning"], 262144),
    modelSpec("nvidia/nemotron-3-nano-omni-30b-a3b-reasoning", ["chat", "small", "fast", "tools", "reasoning"], 131072),
    modelSpec("nvidia/nemotron-3-ultra-550b-a55b", ["chat", "large", "tools", "reasoning"], 1048576),
  ];

  constructor(keys: string | string[], opts: ProviderOptions = {}) {
    // the catalog mixes paid and free models -> discover free ones only and guard paid ids
    super(keys, { discover: !opts.models, discoverFreeOnly: true, freeOnly: true, ...opts });
  }
  /** "none" stopped the thinking of the nemotron models (2026-12-27);
   * gemma-4-31b-it takes it and thinks anyway. OpenRouter's `reasoning.enabled`
   * is accepted here and ignored. */
  reasoningOff(_modelId: string): Record<string, any>[] {
    return [{ reasoning_effort: "none" }];
  }
}
