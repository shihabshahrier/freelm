/** `freelm claude`: run Claude Code on free models.
 *
 * Starts the router as a private endpoint on a random local port, then runs the
 * `claude` command with its API pointed there:
 *
 *   npx freelm claude                       # interactive Claude Code
 *   npx freelm claude -p "explain this repo"
 *
 * The endpoint lives only as long as that command, takes a one-time token, and
 * listens on 127.0.0.1. Nothing is written to Claude Code's own configuration:
 * the redirect is a handful of environment variables on the child process.
 * Node built-ins are loaded at runtime (runtime.ts), like the server's. */
import { DEFAULT_MAX_OUTPUT } from "./anthropic.js";
import type { FreeLLMOptions } from "./client.js";
import { providersFromEnv } from "./config.js";
import { findExecutable, isWindows, keysNote, launchPrefix, passKeysDefault, runChild, withoutKeys } from "./launch.js";
import { Provider } from "./providers/base.js";

// the CLI and older imports take it from here
export { stripSeparator } from "./launch.js";

export const INSTALL_HINT =
  "Claude Code is not installed (no `claude` command on PATH). Install it with\n" +
  "  curl -fsSL https://claude.ai/install.sh | bash\n" +
  "or  npm install -g @anthropic-ai/claude-code\n" +
  "then run `freelm claude` again. FREELM_CLAUDE_BIN points at a binary elsewhere.";

// Variables that would send the child to another backend, or put a second
// credential next to ours.
const REMOVED = ["ANTHROPIC_API_KEY", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY"];
// Applied only where the user has not chosen a value: no background traffic to
// services a local endpoint cannot stand in for, no beta fields or thinking
// (free models take neither), and limits sized for free models, not for Claude.
const DEFAULTS: Record<string, string> = {
  CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC: "1",
  CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS: "1",
  CLAUDE_CODE_DISABLE_THINKING: "1",
  DISABLE_PROMPT_CACHING: "1",
  CLAUDE_CODE_ATTRIBUTION_HEADER: "0",
  CLAUDE_CODE_MAX_OUTPUT_TOKENS: String(DEFAULT_MAX_OUTPUT),
  CLAUDE_CODE_AUTO_COMPACT_WINDOW: "100000",
};
// Model variables a parent shell may carry: with no --model they are cleared, so
// Claude Code asks for its own default ids and the endpoint maps them.
const MODEL_VARS = [
  "ANTHROPIC_MODEL",
  "ANTHROPIC_DEFAULT_OPUS_MODEL",
  "ANTHROPIC_DEFAULT_SONNET_MODEL",
  "ANTHROPIC_DEFAULT_FABLE_MODEL",
  "CLAUDE_CODE_SUBAGENT_MODEL",
];
const FAST_VARS = ["ANTHROPIC_DEFAULT_HAIKU_MODEL", "ANTHROPIC_SMALL_FAST_MODEL"];

/** The environment for a Claude Code process that talks to `baseUrl` (no
 * `/v1`: Claude Code adds `/v1/messages` itself).
 *
 * With no `model` Claude Code keeps asking for Claude ids, which the endpoint
 * serves with a free model (a tool-capable one when the call carries tools, a
 * fast one for Haiku). Naming a model pins every tier to it. */
export function claudeEnv(
  environ: Record<string, string | undefined>,
  baseUrl: string,
  token: string,
  {
    model = null,
    fastModel = null,
    passKeys = false,
  }: { model?: string | null; fastModel?: string | null; passKeys?: boolean } = {},
): Record<string, string> {
  environ = withoutKeys(environ, passKeys); // the provider keys stay with freelm, see launch.ts
  // Windows variable names are case-insensitive: `anthropic_api_key` counts too
  const norm = isWindows() ? (k: string) => k.toUpperCase() : (k: string) => k;
  const drop = new Set([...REMOVED, ...MODEL_VARS, ...FAST_VARS, "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN"]);
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(environ)) if (typeof v === "string" && !drop.has(norm(k))) out[k] = v;
  out.ANTHROPIC_BASE_URL = baseUrl;
  out.ANTHROPIC_AUTH_TOKEN = token; // takes precedence over a saved claude.ai login
  if (model) for (const k of MODEL_VARS) out[k] = model;
  if (fastModel || model) out.ANTHROPIC_DEFAULT_HAIKU_MODEL = fastModel || model || "";
  const present = new Set(Object.keys(out).map(norm));
  for (const [k, v] of Object.entries(DEFAULTS)) if (!present.has(k)) out[k] = v;
  return out;
}

/** `claude` here is a .cmd script with no known target, and there are arguments. */
export const noSafeStart = (exe: string) =>
  `\`claude\` here is a .cmd script (${exe}), which Windows starts through cmd.exe, and cmd.exe would\n` +
  "re-read your arguments as commands. Install the native Claude Code build, or point FREELM_CLAUDE_BIN\n" +
  "at claude.exe. `freelm claude` with no arguments works as it is.";

/** The argv to start, or null when there is no safe way to pass `args` (a
 * Windows .cmd shim with nothing known behind it, see launch.ts). `windows`
 * is for tests. */
export function claudeCommand(exe: string, args: string[], { windows = isWindows() }: { windows?: boolean } = {}): string[] | null {
  const prefix = launchPrefix(exe, { packageName: "@anthropic-ai/claude-code", binName: "claude", withArgs: args.length > 0, windows });
  return prefix === null ? null : [...prefix, ...args];
}

export interface RunClaudeOptions extends FreeLLMOptions {
  /** Default: from the environment, like `serve`. */
  providers?: Provider[];
  /** Pin every Claude Code tier to this alias or model id. */
  model?: string | null;
  /** Model for Claude Code's small background calls. */
  fastModel?: string | null;
  /** Port of the private endpoint (default: a free one). */
  port?: number;
  /** Append one line per request here (the terminal belongs to Claude Code). */
  logFile?: string | null;
  /** The `claude` binary (default: FREELM_CLAUDE_BIN, then PATH). */
  executable?: string | null;
  /** Let Claude Code see the provider keys (default: FREELM_PASS_KEYS, else no). */
  passKeys?: boolean | null;
}

/** Run Claude Code against a private freelm endpoint; resolves with its exit code. */
export async function runClaude(claudeArgs: string[] = [], opts: RunClaudeOptions = {}): Promise<number> {
  const { providers, model = null, fastModel = null, port = 0, logFile = null, executable = null, passKeys = null, ...clientOpts } = opts;
  const keep = passKeys ?? passKeysDefault();
  const exe = findExecutable("claude", executable, "FREELM_CLAUDE_BIN");
  if (!exe) {
    process.stderr.write(INSTALL_HINT + "\n");
    return 127;
  }
  const argv = claudeCommand(exe, claudeArgs);
  if (!argv) {
    process.stderr.write(noSafeStart(exe) + "\n");
    return 2;
  }
  const provs = providers ?? providersFromEnv();
  return runChild((base, token) => [argv, claudeEnv(process.env, base, token, { model, fastModel, passKeys: keep })], provs, {
    ...clientOpts,
    note: keysNote(process.env, keep),
    what: "Claude Code",
    port,
    logFile,
  });
}
