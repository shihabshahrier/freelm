import { modelSpec, ModelSpec } from "../registry.js";
import { Provider, ProviderOptions, TierLimit } from "./base.js";

/** Mistral AI — OpenAI-compatible. **No longer free.**
 *
 * Mistral's free plan stopped covering the API: on 2026-12-07 a key from a free
 * account answered every request with HTTP 402 "You need a subscription to
 * access this API". The provider stays for accounts that pay; freelm no longer
 * suggests it as free capacity (`ProviderEnv.free` is false), and a key without
 * a subscription is disabled on its first 402 like any other spent key. The
 * pacing (2 req/min) is kept from the retired free plan: a paying account
 * should pass its own `rpm`. Model ids self-correct via live /models discovery. */
export class Mistral extends Provider {
  static providerName = "mistral";
  static baseUrl = "https://api.mistral.ai/v1";
  static tiers: Record<string, TierLimit> = {
    free: { rpm: 2, rpd: null },
  };
  static defaultModels: ModelSpec[] = [
    modelSpec("mistral-small-latest", ["chat", "large", "tools"], 32000),
    modelSpec("mistral-large-latest", ["chat", "large", "tools"], 128000),
  ];

  constructor(keys: string | string[], opts: ProviderOptions = {}) {
    super(keys, { discover: !opts.models, ...opts });
  }
}
