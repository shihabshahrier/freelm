/** `freelm codex`: run the Codex CLI on free models.
 *
 * Starts the router as a private endpoint on a random local port, then runs the
 * `codex` command with a model provider that points there:
 *
 *   npx freelm codex                        # interactive Codex
 *   npx freelm codex exec "explain this repo"
 *
 * The endpoint lives only as long as that command, takes a one-time token, and
 * listens on 127.0.0.1. Nothing is written to `~/.codex/config.toml`: the
 * provider is a few `-c` overrides on the command line, and the token reaches
 * Codex in an environment variable, never in its arguments. */
import type { FreeLLMOptions } from "./client.js";
import { providersFromEnv } from "./config.js";
import { findExecutable, isWindows, keysNote, launchPrefix, passKeysDefault, runChild, withoutKeys } from "./launch.js";
import { Provider } from "./providers/base.js";

export const INSTALL_HINT =
  "Codex is not installed (no `codex` command on PATH). Install it with\n" +
  "  npm install -g @openai/codex\n" +
  "then run `freelm codex` again. FREELM_CODEX_BIN points at a binary elsewhere.";

/** `codex` here is a .cmd script with no known target (and there are always arguments). */
export const noSafeStart = (exe: string) =>
  `\`codex\` here is a .cmd script (${exe}), which Windows starts through cmd.exe, and cmd.exe would\n` +
  "re-read the arguments as commands. Point FREELM_CODEX_BIN at codex.exe, or install Codex with npm\n" +
  "so the script behind the shim can be started directly.";

export const PROVIDER_ID = "freelm";
export const TOKEN_VAR = "FREELM_CODEX_TOKEN";
// Codex assumes a 272K window for a model it has no metadata for, and compacts
// the conversation only near that. Free models are smaller.
export const CONTEXT_WINDOW = 100_000;

/** A string as a TOML basic string, written the way Python's json.dumps writes
 * it (non-ASCII as \uXXXX), so both languages produce the same bytes. */
function tomlString(s: string): string {
  return JSON.stringify(s).replace(/[\u007f-￿]/g, (c) => "\\u" + c.charCodeAt(0).toString(16).padStart(4, "0"));
}

/** The `-c` overrides that point Codex at `baseUrl` (no `/v1`).
 *
 * Each value is TOML. They come before the user's own arguments, so a later
 * `-c` or `-m` of theirs wins. */
export function codexConfig(
  baseUrl: string,
  { model = "auto", contextWindow = CONTEXT_WINDOW }: { model?: string; contextWindow?: number | null } = {},
): string[] {
  const provider = `{name="freelm", base_url=${tomlString(baseUrl + "/v1")}, wire_api="responses", env_key="${TOKEN_VAR}"}`;
  const out = ["-c", `model_provider="${PROVIDER_ID}"`, "-c", `model_providers.${PROVIDER_ID}=${provider}`, "-c", `model=${tomlString(model)}`];
  if (contextWindow) out.push("-c", `model_context_window=${Math.trunc(contextWindow)}`);
  return out;
}

/** The environment for the Codex process: the user's own, plus the token. */
export function codexEnv(
  environ: Record<string, string | undefined>,
  token: string,
  { passKeys = false }: { passKeys?: boolean } = {},
): Record<string, string> {
  environ = withoutKeys(environ, passKeys); // the provider keys stay with freelm, see launch.ts
  // Windows variable names are case-insensitive: a `freelm_codex_token` would be a second copy
  const norm = isWindows() ? (k: string) => k.toUpperCase() : (k: string) => k;
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(environ)) if (typeof v === "string" && norm(k) !== TOKEN_VAR) out[k] = v;
  out[TOKEN_VAR] = token;
  return out;
}

export interface RunCodexOptions extends FreeLLMOptions {
  /** Default: from the environment, like `serve`. */
  providers?: Provider[];
  /** Pin Codex to this alias or model id (default: "auto", freelm picks per request). */
  model?: string | null;
  /** Port of the private endpoint (default: a free one). */
  port?: number;
  /** Append one line per request here (the terminal belongs to Codex). */
  logFile?: string | null;
  /** The `codex` binary (default: FREELM_CODEX_BIN, then PATH). */
  executable?: string | null;
  /** Let Codex see the provider keys (default: FREELM_PASS_KEYS, else no). */
  passKeys?: boolean | null;
}

/** Run Codex against a private freelm endpoint; resolves with its exit code. */
export async function runCodex(codexArgs: string[] = [], opts: RunCodexOptions = {}): Promise<number> {
  const { providers, model = null, port = 0, logFile = null, executable = null, passKeys = null, ...clientOpts } = opts;
  const keep = passKeys ?? passKeysDefault();
  const exe = findExecutable("codex", executable, "FREELM_CODEX_BIN");
  if (!exe) {
    process.stderr.write(INSTALL_HINT + "\n");
    return 127;
  }
  // the provider overrides are arguments, so there are always some
  const prefix = launchPrefix(exe, { packageName: "@openai/codex", binName: "codex", withArgs: true });
  if (!prefix) {
    process.stderr.write(noSafeStart(exe) + "\n");
    return 2;
  }
  const provs = providers ?? providersFromEnv();
  return runChild(
    (base, token) => [
      [...prefix, ...codexConfig(base, { model: model || "auto" }), ...codexArgs],
      codexEnv(process.env, token, { passKeys: keep }),
    ],
    provs,
    { ...clientOpts, note: keysNote(process.env, keep), what: "Codex", port, logFile },
  );
}
