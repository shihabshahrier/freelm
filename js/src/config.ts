/** Build providers from environment variables (comma-separate several keys).
 *
 * Keyless public endpoints (Kilo Gateway, OVHcloud) need no signup at all. They
 * are added only when asked: `keyless: true` / FREELM_KEYLESS=1 (always, as
 * last-resort fallbacks) or "auto" (only when no keys are configured — what the
 * CLI uses). The library never routes prompts to them silently. */
import { ConfigError } from "./errors.js";
import {
  Cerebras,
  CloudflareWorkersAI,
  Cohere,
  GoogleAIStudio,
  Groq,
  Kilo,
  Mistral,
  NIM,
  OpenRouter,
  OVHcloud,
  Provider,
  Requesty,
  ZAI,
} from "./providers/index.js";
import { env } from "./runtime.js";

/** How one provider is configured from the environment. */
export interface ProviderEnv {
  name: string;
  cls: new (keys: string[], opts?: any) => Provider;
  keyVars: string[]; // first non-empty wins; comma-separated = several keys
  tierVar: string;
  signupUrl: string; // where to get a free key
  /** Extra constructor options from the env: { option: [VAR, ...] }, first non-empty VAR wins. */
  optionVars?: Record<string, string[]>;
  /** false = the provider has no free tier today (Cerebras, Mistral): a key you
   * already have still works, but setup hints never suggest signing up for one. */
  free?: boolean;
}

// Order = default provider order for fromEnv().
// NB: Groq (gsk_...) is the free provider here; xAI Grok (xai-...) is a
// different, paid service and is intentionally not supported.
export const PROVIDER_ENV: ProviderEnv[] = [
  { name: "openrouter", cls: OpenRouter, keyVars: ["OPENROUTER_API_KEY", "FREELM_OPENROUTER_KEYS"],
    tierVar: "FREELM_OPENROUTER_TIER", signupUrl: "https://openrouter.ai/keys" },
  { name: "google", cls: GoogleAIStudio, keyVars: ["GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_AI_STUDIO_KEY", "FREELM_GOOGLE_KEYS"],
    tierVar: "FREELM_GOOGLE_TIER", signupUrl: "https://aistudio.google.com/apikey" },
  { name: "nim", cls: NIM, keyVars: ["NVIDIA_API_KEY", "NIM_API_KEY", "FREELM_NIM_KEYS"],
    tierVar: "FREELM_NIM_TIER", signupUrl: "https://build.nvidia.com/settings/api-keys" },
  { name: "groq", cls: Groq, keyVars: ["GROQ_API_KEY", "FREELM_GROQ_KEYS"],
    tierVar: "FREELM_GROQ_TIER", signupUrl: "https://console.groq.com/keys" },
  { name: "cerebras", cls: Cerebras, keyVars: ["CEREBRAS_API_KEY", "FREELM_CEREBRAS_KEYS"],
    tierVar: "FREELM_CEREBRAS_TIER", signupUrl: "https://cloud.cerebras.ai", free: false },
  { name: "mistral", cls: Mistral, keyVars: ["MISTRAL_API_KEY", "FREELM_MISTRAL_KEYS"],
    tierVar: "FREELM_MISTRAL_TIER", signupUrl: "https://console.mistral.ai/api-keys", free: false },
  { name: "zai", cls: ZAI, keyVars: ["ZAI_API_KEY", "FREELM_ZAI_KEYS"],
    tierVar: "FREELM_ZAI_TIER", signupUrl: "https://z.ai/manage-apikey/apikey-list" },
  { name: "cohere", cls: Cohere, keyVars: ["COHERE_API_KEY", "CO_API_KEY", "FREELM_COHERE_KEYS"],
    tierVar: "FREELM_COHERE_TIER", signupUrl: "https://dashboard.cohere.com/api-keys" },
  { name: "cloudflare", cls: CloudflareWorkersAI, keyVars: ["CLOUDFLARE_API_TOKEN", "FREELM_CLOUDFLARE_KEYS"],
    tierVar: "FREELM_CLOUDFLARE_TIER", signupUrl: "https://dash.cloudflare.com/profile/api-tokens",
    optionVars: { accountId: ["CLOUDFLARE_ACCOUNT_ID"] } },
  { name: "requesty", cls: Requesty, keyVars: ["REQUESTY_API_KEY", "FREELM_REQUESTY_KEYS"],
    tierVar: "FREELM_REQUESTY_TIER", signupUrl: "https://app.requesty.ai" },
  { name: "kilo", cls: Kilo, keyVars: ["KILO_API_KEY", "FREELM_KILO_KEYS"],
    tierVar: "FREELM_KILO_TIER", signupUrl: "https://app.kilo.ai" },
];

/** No-signup endpoints, tried last (priority 100) when keyless mode is on. */
export const KEYLESS: Array<new (...args: any[]) => Provider> = [Kilo, OVHcloud];
export const KEYLESS_NOTICE =
  "freelm: no API keys found — using keyless public endpoints (Kilo Gateway, OVHcloud). " +
  "Limits are low and free routes may log prompts; add a free key for more: `freelm doctor`.";
export type KeylessArg = boolean | "auto" | "always" | "never" | string | null | undefined;

/** "always" | "auto" | "never" from an argument or FREELM_KEYLESS (library default: never). */
export function keylessMode(value?: KeylessArg): "always" | "auto" | "never" {
  if (value === true) return "always";
  if (value === false) return "never";
  const v = String(value ?? env("FREELM_KEYLESS") ?? "").trim().toLowerCase();
  if (["1", "true", "yes", "on", "always"].includes(v)) return "always";
  if (v === "auto") return "auto";
  return "never";
}

function split(value: string | undefined): string[] {
  return value ? value.split(",").map((s) => s.trim()).filter(Boolean) : [];
}

function firstEnv(...names: string[]): string | undefined {
  for (const n of names) {
    const v = env(n);
    if (v) return v;
  }
  return undefined;
}

/** The keys configured for one provider (empty if none). */
export function envKeys(spec: ProviderEnv): string[] {
  return split(firstEnv(...spec.keyVars));
}

/** The variables to set for one provider (key first), for setup hints. */
export function envVars(spec: ProviderEnv): string[] {
  return [spec.keyVars[0], ...Object.values(spec.optionVars ?? {}).map((names) => names[0])];
}

/** `spec`'s provider for `keys`, with its tier and options from the env. Throws
 * ConfigError when a required option is missing (Cloudflare's account id). */
export function buildProvider(spec: ProviderEnv, keys: string[]): Provider {
  const opts: Record<string, unknown> = { tier: env(spec.tierVar) ?? "free" };
  for (const [opt, names] of Object.entries(spec.optionVars ?? {})) {
    const v = firstEnv(...names);
    if (v) opts[opt] = v;
  }
  return new spec.cls(keys, opts);
}

/** Providers for every key found in the environment, plus the keyless
 * endpoints when `keyless` (or FREELM_KEYLESS) asks for them. */
export function providersFromEnv(keyless?: KeylessArg): Provider[] {
  const provs: Provider[] = [];
  for (const spec of PROVIDER_ENV) {
    const keys = envKeys(spec);
    if (!keys.length) continue;
    try {
      provs.push(buildProvider(spec, keys));
    } catch (e) {
      if (!(e instanceof ConfigError)) throw e;
      // e.g. a Cloudflare token without its account id
      (globalThis as any).process?.stderr?.write?.(`freelm: ${e.message}; skipping it.\n`);
    }
  }
  const mode = keylessMode(keyless);
  if (mode === "always" || (mode === "auto" && !provs.length)) {
    const keyed = provs.length > 0;
    const have = new Set(provs.map((p) => p.name));
    for (const cls of KEYLESS) {
      const p = cls === OVHcloud ? new OVHcloud({ priority: 100 }) : new (cls as any)(null, { priority: 100 });
      if (!have.has(p.name)) provs.push(p);
    }
    if (!keyed) (globalThis as any).process?.stderr?.write?.(KEYLESS_NOTICE + "\n");
  }
  if (!provs.length) {
    throw new ConfigError(
      "no provider keys found in environment. Set at least one of " +
        PROVIDER_ENV.filter((s) => s.cls !== Kilo && s.free !== false).map((s) => s.keyVars[0]).join(", ") +
        " (free keys: run `freelm doctor` for signup links), or set FREELM_KEYLESS=1 to use " +
        "keyless public endpoints (Kilo Gateway, OVHcloud).",
    );
  }
  return provs;
}
