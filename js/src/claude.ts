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
import type { Server } from "node:http";
import { DEFAULT_MAX_OUTPUT } from "./anthropic.js";
import { FreeLLM, FreeLLMOptions } from "./client.js";
import { providersFromEnv } from "./config.js";
import { ConfigError } from "./errors.js";
import { Provider } from "./providers/base.js";
import { builtin, env } from "./runtime.js";
import { createServer } from "./server.js";
import { VERSION } from "./version.js";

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

const isWindows = () => (globalThis as any).process?.platform === "win32";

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
  { model = null, fastModel = null }: { model?: string | null; fastModel?: string | null } = {},
): Record<string, string> {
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

function isFile(file: string): boolean {
  try {
    return Boolean(builtin("node:fs")?.statSync(file).isFile());
  } catch {
    return false;
  }
}

/** `name` on PATH, or null. On Windows a name without an extension is tried
 * with every PATHEXT one: the npm install of Claude Code is `claude.cmd`. */
function which(name: string): string | null {
  const fs = builtin("node:fs");
  const path = builtin("node:path");
  if (!fs || !path) return null;
  const win = isWindows();
  const exts = win && !path.extname(name) ? (env("PATHEXT") || ".COM;.EXE;.BAT;.CMD").split(";").filter(Boolean) : [""];
  for (const dir of (env("PATH") ?? "").split(path.delimiter)) {
    if (!dir) continue;
    for (const ext of exts) {
      const file = path.join(dir, name + ext);
      if (!isFile(file)) continue;
      try {
        if (!win) fs.accessSync(file, fs.constants.X_OK);
        return file;
      } catch {
        /* not executable */
      }
    }
  }
  return null;
}

function findClaude(executable: string | null): string | null {
  const exe = executable || env("FREELM_CLAUDE_BIN");
  if (exe) return exe;
  if (isWindows()) {
    // a real executable before npm's claude.cmd, see claudeCommand
    for (const name of ["claude.exe", "claude.com"]) {
      const hit = which(name);
      if (hit) return hit;
    }
  }
  return which("claude");
}

/** What npm's `claude.cmd` would start, read from the package beside it. */
function npmTarget(shim: string): string[] | null {
  const fs = builtin("node:fs");
  const path = builtin("node:path");
  if (!fs || !path) return null;
  const here = path.dirname(path.resolve(shim));
  const pkg = path.join(here, "node_modules", "@anthropic-ai", "claude-code");
  let entry: unknown;
  try {
    entry = JSON.parse(fs.readFileSync(path.join(pkg, "package.json"), "utf-8"))?.bin;
  } catch {
    return null;
  }
  if (typeof entry === "object" && entry !== null) entry = (entry as any).claude || Object.values(entry)[0];
  if (typeof entry !== "string") return null;
  const target: string = path.normalize(path.join(pkg, entry));
  if (!isFile(target)) return null;
  const low = target.toLowerCase();
  if (low.endsWith(".exe")) return [target];
  if (low.endsWith(".js") || low.endsWith(".mjs") || low.endsWith(".cjs")) {
    const beside = path.join(here, "node.exe");
    return [isFile(beside) ? beside : process.execPath, target];
  }
  return null;
}

/** The argv to start, or null when there is no safe way to pass `args`.
 *
 * On Windows a .cmd or .bat only runs through cmd.exe, which parses the whole
 * command line again: a quote, `&`, `|` or `%NAME%` inside an argument (a
 * prompt, say) is run or expanded, and no quoting rule covers all of it. So
 * the script npm's shim points at is started directly. `windows` is for tests. */
export function claudeCommand(exe: string, args: string[], { windows = isWindows() }: { windows?: boolean } = {}): string[] | null {
  if (!windows || !/\.(cmd|bat)$/i.test(exe)) return [exe, ...args];
  const target = npmTarget(exe);
  if (target) return [...target, ...args];
  return args.length ? null : [exe];
}

/** Start `argv` on the terminal and resolve with its exit code. */
function runChild(argv: string[], childEnv: Record<string, string>): Promise<number> {
  const cp = builtin("node:child_process");
  const os = builtin("node:os");
  if (!cp) throw new ConfigError("freelm claude needs Node.js (node:child_process)");
  const [file, ...args] = argv;
  // Node will not start a .cmd without a shell; claudeCommand lets one through
  // only with no arguments, so cmd.exe has nothing of the user's to re-read
  const viaShell = isWindows() && !args.length && /\.(cmd|bat)$/i.test(file);
  const child = viaShell
    ? cp.spawn(`"${file}"`, [], { stdio: "inherit", env: childEnv, shell: true })
    : cp.spawn(file, args, { stdio: "inherit", env: childEnv });
  // Ctrl+C is Claude Code's to handle; it received the same signal
  const ignore = () => {};
  // SIGTERM or SIGHUP for this process ends Claude Code too, or it would run on
  // against an endpoint that is gone
  const relay = (signal: string) => {
    try {
      child.kill(signal);
    } catch {
      /* already gone */
    }
  };
  const forwarded = ["SIGTERM", "SIGHUP"];
  process.on("SIGINT", ignore);
  for (const sig of forwarded) process.on(sig as NodeJS.Signals, relay);
  return new Promise<number>((resolve, reject) => {
    child.once("error", reject);
    child.once("close", (code: number | null, signal: string | null) =>
      resolve(code ?? 128 + (signal ? (os?.constants?.signals?.[signal] ?? 0) : 0)),
    );
  }).finally(() => {
    process.off("SIGINT", ignore);
    for (const sig of forwarded) process.off(sig as NodeJS.Signals, relay);
  });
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
}

/** Run Claude Code against a private freelm endpoint; resolves with its exit code. */
export async function runClaude(claudeArgs: string[] = [], opts: RunClaudeOptions = {}): Promise<number> {
  const { providers, model = null, fastModel = null, port = 0, logFile = null, executable = null, ...clientOpts } = opts;
  const exe = findClaude(executable);
  if (!exe) {
    process.stderr.write(INSTALL_HINT + "\n");
    return 127;
  }
  const argv = claudeCommand(exe, claudeArgs);
  if (!argv) {
    process.stderr.write(noSafeStart(exe) + "\n");
    return 2;
  }
  const fs = builtin("node:fs");
  const crypto = builtin("node:crypto");
  if (!fs || !crypto) throw new ConfigError("freelm claude needs Node.js (node:fs, node:crypto)");
  const provs = providers ?? providersFromEnv();
  const token: string = crypto.randomBytes(24).toString("base64url");
  const fd: number | null = logFile ? fs.openSync(logFile, "a") : null;
  // the terminal belongs to Claude Code: request lines go to the log file or nowhere
  const log = fd === null ? undefined : (line: string) => void fs.writeSync(fd, line + "\n");
  let server: Server | null = null;
  try {
    const srv = (server = createServer(new FreeLLM(provs, clientOpts), { apiKey: token, log }));
    await new Promise<void>((resolve, reject) => {
      srv.once("error", reject);
      srv.listen(port, "127.0.0.1", () => resolve());
    });
    const base = `http://127.0.0.1:${(srv.address() as any).port}`;
    const names = provs.map((p) => p.name).join(", ");
    process.stderr.write(`freelm ${VERSION}: Claude Code on free models (${names}) via ${base}\n`);
    return await runChild(argv, claudeEnv(process.env, base, token, { model, fastModel }));
  } finally {
    const srv = server;
    if (srv) {
      await new Promise<void>((resolve) => {
        srv.close(() => resolve());
        srv.closeAllConnections?.();
      });
    }
    if (fd !== null) fs.closeSync(fd);
  }
}

/** Drop the first `--`: it ends freelm's own options, wherever it stands. A
 * later one is Claude Code's. */
export function stripSeparator(args: string[]): string[] {
  const i = args.indexOf("--");
  return i < 0 ? args : [...args.slice(0, i), ...args.slice(i + 1)];
}
