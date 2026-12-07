/** What `freelm claude` and `freelm codex` share: find the tool, start it
 * safely, run it against a private endpoint, and pass on signals and its exit
 * code. Node built-ins are loaded at runtime (runtime.ts), like the server's. */
import type { Server } from "node:http";
import { FreeLLM, FreeLLMOptions } from "./client.js";
import { ConfigError } from "./errors.js";
import { Provider } from "./providers/base.js";
import { builtin, env } from "./runtime.js";
import { createServer } from "./server.js";
import { VERSION } from "./version.js";

export const isWindows = () => (globalThis as any).process?.platform === "win32";

function isFile(file: string): boolean {
  try {
    return Boolean(builtin("node:fs")?.statSync(file).isFile());
  } catch {
    return false;
  }
}

/** `name` on PATH, or null. On Windows a name without an extension is tried
 * with every PATHEXT one: the npm install of a tool is `<name>.cmd`. */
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

/** The binary to start: `explicit`, then the `envVar` variable, then PATH. */
export function findExecutable(name: string, explicit: string | null | undefined, envVar: string): string | null {
  const exe = explicit || env(envVar);
  if (exe) return exe;
  if (isWindows()) {
    // a real executable before npm's .cmd shim, see launchPrefix
    for (const ext of [".exe", ".com"]) {
      const hit = which(name + ext);
      if (hit) return hit;
    }
  }
  return which(name);
}

/** What npm's `.cmd` shim would start, read from the package beside it. */
export function npmTarget(shim: string, packageName: string, binName: string): string[] | null {
  const fs = builtin("node:fs");
  const path = builtin("node:path");
  if (!fs || !path) return null;
  const here = path.dirname(path.resolve(shim));
  const pkg = path.join(here, "node_modules", ...packageName.split("/"));
  let entry: unknown;
  try {
    entry = JSON.parse(fs.readFileSync(path.join(pkg, "package.json"), "utf-8"))?.bin;
  } catch {
    return null;
  }
  if (typeof entry === "object" && entry !== null) entry = (entry as any)[binName] || Object.values(entry)[0];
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

export interface LaunchPrefixOptions {
  /** The npm package behind a Windows shim, e.g. "@openai/codex". */
  packageName: string;
  /** Its `bin` entry, e.g. "codex". */
  binName: string;
  /** Whether arguments will follow. */
  withArgs: boolean;
  /** For tests; default: this platform. */
  windows?: boolean;
}

/** The start of the argv, or null when there is no safe way to pass arguments.
 *
 * On Windows a .cmd or .bat only runs through cmd.exe, which parses the whole
 * command line again: a quote, `&`, `|` or `%NAME%` inside an argument (a
 * prompt, say) is run or expanded, and no quoting rule covers all of it. So
 * the script npm's shim points at is started directly. */
export function launchPrefix(exe: string, { packageName, binName, withArgs, windows = isWindows() }: LaunchPrefixOptions): string[] | null {
  // Windows ignores dots and spaces at the end of a file name: "codex.cmd." is codex.cmd
  if (!windows || !/\.(cmd|bat)[. ]*$/i.test(exe)) return [exe];
  const target = npmTarget(exe, packageName, binName);
  if (target) return target;
  return withArgs ? null : [exe];
}

/** SIGTERM or SIGHUP for this process ends the child too, or it would run on
 * against an endpoint that is gone. Not SIGINT: Ctrl+C reaches the child from
 * the terminal already, so freelm only ignores it. Returns the function that
 * takes the handlers away again. */
export function forwardSignals(child: { kill: (signal: string) => unknown }): () => void {
  // Ctrl+C is the child's to handle; it received the same signal
  const ignore = () => {};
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
  return () => {
    process.off("SIGINT", ignore);
    for (const sig of forwarded) process.off(sig as NodeJS.Signals, relay);
  };
}

/** Start `argv` on the terminal and resolve with its exit code. */
function spawnChild(argv: string[], childEnv: Record<string, string>, what: string): Promise<number> {
  const cp = builtin("node:child_process");
  const os = builtin("node:os");
  if (!cp) throw new ConfigError(`freelm needs Node.js (node:child_process) to start ${what}`);
  const [file, ...args] = argv;
  // Node will not start a .cmd without a shell; launchPrefix lets one through
  // only with no arguments, so cmd.exe has nothing of the user's to re-read
  const viaShell = isWindows() && !args.length && /\.(cmd|bat)$/i.test(file);
  const child = viaShell
    ? cp.spawn(`"${file}"`, [], { stdio: "inherit", env: childEnv, shell: true })
    : cp.spawn(file, args, { stdio: "inherit", env: childEnv });
  const restore = forwardSignals(child);
  return new Promise<number>((resolve, reject) => {
    child.once("error", reject);
    // killed by signal N: the shell's 128 + N
    child.once("close", (code: number | null, signal: string | null) =>
      resolve(code ?? 128 + (signal ? (os?.constants?.signals?.[signal] ?? 0) : 0)),
    );
  }).finally(restore);
}

export interface RunChildOptions extends FreeLLMOptions {
  /** Who the child is, for the banner ("Claude Code", "Codex"). */
  what: string;
  /** Port of the private endpoint (default: a free one). */
  port?: number;
  /** Append one line per request here (the terminal belongs to the child). */
  logFile?: string | null;
}

/** Serve `providers` on a private local endpoint, run the command
 * `start(baseUrl, token)` returns as `[argv, environment]`, and resolve with
 * its exit code. The endpoint takes a one-time token and lives as long as the child. */
export async function runChild(
  start: (baseUrl: string, token: string) => [string[], Record<string, string>],
  providers: Provider[],
  opts: RunChildOptions,
): Promise<number> {
  const { what, port = 0, logFile = null, ...clientOpts } = opts;
  const fs = builtin("node:fs");
  const crypto = builtin("node:crypto");
  if (!fs || !crypto) throw new ConfigError(`freelm needs Node.js (node:fs, node:crypto) to start ${what}`);
  const token: string = crypto.randomBytes(24).toString("base64url");
  const fd: number | null = logFile ? fs.openSync(logFile, "a") : null;
  // the terminal belongs to the child: request lines go to the log file or nowhere
  const log = fd === null ? undefined : (line: string) => void fs.writeSync(fd, line + "\n");
  let server: Server | null = null;
  try {
    const srv = (server = createServer(new FreeLLM(providers, clientOpts), { apiKey: token, log }));
    await new Promise<void>((resolve, reject) => {
      srv.once("error", reject);
      srv.listen(port, "127.0.0.1", () => resolve());
    });
    const base = `http://127.0.0.1:${(srv.address() as any).port}`;
    const names = providers.map((p) => p.name).join(", ");
    process.stderr.write(`freelm ${VERSION}: ${what} on free models (${names}) via ${base}\n`);
    const [argv, childEnv] = start(base, token);
    return await spawnChild(argv, childEnv, what);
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
 * later one is the child's. */
export function stripSeparator(args: string[]): string[] {
  const i = args.indexOf("--");
  return i < 0 ? args : [...args.slice(0, i), ...args.slice(i + 1)];
}
