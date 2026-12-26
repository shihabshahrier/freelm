/** freelm CLI — chat / models / health / doctor / serve / claude / codex (npx freelm ...).
 *
 *   freelm chat "explain failover in one line" [--model auto] [--stream] [--strategy smart]
 *   freelm models [--provider openrouter]
 *   freelm health
 *   freelm doctor [--json] [--timeout S]      # live-check every key at once, with fixes
 *   freelm serve [--port 4000] [--api-key K]  # local OpenAI-compatible endpoint
 *   freelm claude [-p "explain this repo"]    # Claude Code on free models
 *   freelm codex [exec "explain this repo"]   # the Codex CLI on free models
 *   freelm --version
 *
 * Keys come from the environment (same vars as the library). Zero deps.
 */
import { parseArgs } from "node:util";
import { FreeLLM } from "./client.js";
import { KEYLESS, PROVIDER_ENV, buildProvider, envKeys, envVars, keylessMode, providersFromEnv } from "./config.js";
import { discover } from "./discovery.js";
import {
  AuthError,
  BadRequest,
  ConfigError,
  FreeLLMError,
  ModelNotFound,
  NoProvidersAvailable,
  ORG_RESTRICTED_HINTS,
  QuotaExhausted,
  RateLimited,
  Transient,
} from "./errors.js";
import { maskKey } from "./keys.js";
import { env } from "./runtime.js";
import { STRATEGIES, Strategy } from "./strategy.js";
import { VERSION } from "./version.js";

const HELP = `freelm ${VERSION}: free, always-up LLM client over free-tier providers.

usage:
  freelm chat <prompt> [--model <alias|id>] [--strategy <s>] [--stream] [--no-reasoning]
  freelm models [--provider <name>]
  freelm health                 per-key state of this process (no network)
  freelm doctor [--json]        live-check every configured key, with fixes
  freelm serve [--host 127.0.0.1] [--port 4000] [--api-key <k>] [--cors] [--no-fallback] [--quiet]
               [--no-reasoning]
                                local OpenAI-compatible endpoint (/v1/chat/completions, /v1/models)
  freelm claude [--model <alias|id>] [--fast-model <alias|id>] [--port 0] [--strategy <s>] [--log <file>]
               [--pass-keys] [--no-reasoning]
                                run Claude Code on free models (every other argument is passed to \`claude\`;
                                after \`--\`, all of them are)
  freelm codex [--model <alias|id>] [--port 0] [--strategy <s>] [--log <file>] [--pass-keys] [--no-reasoning]
                                run the Codex CLI on free models (every other argument is passed to \`codex\`;
                                after \`--\`, all of them are)
  freelm --version

strategies: ${STRATEGIES.join(" | ")}
--no-reasoning: ask models not to think, where the provider has a switch for it (env FREELM_REASONING=off)
`;

class UsageError extends Error {}

/** The CLI is for trying things: with no keys it falls back to the keyless
 * endpoints (with a notice) unless FREELM_KEYLESS says otherwise. */
const keyless = () => env("FREELM_KEYLESS") || "auto";

/** `--no-reasoning`, or FREELM_REASONING=off: the client's `reasoning` option. */
const noReasoningEnv = () => ["off", "0", "false", "no", "none"].includes((env("FREELM_REASONING") ?? "").trim().toLowerCase());
const reasoningOf = (flag: unknown): false | null => (flag || noReasoningEnv() ? false : null);

function strategyOf(v: unknown): Strategy {
  const s = String(v ?? "smart");
  if (!STRATEGIES.includes(s as Strategy)) throw new UsageError(`unknown strategy '${s}' (pick one of ${STRATEGIES.join(", ")})`);
  return s as Strategy;
}

async function cmdChat(argv: string[]): Promise<number> {
  const { values, positionals } = parseArgs({
    args: argv,
    allowPositionals: true,
    options: {
      model: { type: "string", default: "auto" },
      strategy: { type: "string" },
      stream: { type: "boolean", default: false },
      "no-reasoning": { type: "boolean", default: false },
    },
  });
  const prompt = positionals.join(" ").trim();
  if (!prompt) throw new UsageError("usage: freelm chat <prompt> [--model X] [--stream]");
  const llm = new FreeLLM(providersFromEnv(keyless()), {
    strategy: strategyOf(values.strategy),
    reasoning: reasoningOf(values["no-reasoning"]),
  });
  if (values.stream) {
    for await (const chunk of llm.stream(prompt, { model: values.model })) process.stdout.write(chunk);
    process.stdout.write("\n");
  } else {
    const r = await llm.chat(prompt, { model: values.model });
    process.stdout.write(r.text + "\n");
    process.stderr.write(`[${r.provider}/${r.model}]\n`);
  }
  return 0;
}

async function cmdModels(argv: string[]): Promise<number> {
  const { values } = parseArgs({ args: argv, options: { provider: { type: "string" } } });
  let provs = providersFromEnv(keyless());
  if (values.provider) {
    provs = provs.filter((p) => p.name === values.provider);
    if (!provs.length) {
      process.stderr.write(`no provider named '${values.provider}' configured\n`);
      return 2;
    }
  }
  for (const p of provs) {
    if (p.discover && !p._discovered) await discover(p);
    process.stdout.write(`${p.name}:\n`);
    for (const m of p.models) {
      const ctx = m.ctx ? ` ctx=${m.ctx}` : "";
      process.stdout.write(`  ${m.id}  [${m.tags.join(",")}]${ctx}\n`);
    }
  }
  return 0;
}

function cmdHealth(argv: string[]): number {
  parseArgs({ args: argv, options: {} });
  const llm = new FreeLLM(providersFromEnv(keyless()));
  for (const row of llm.health()) {
    const benched = Object.entries(row.benched as Record<string, number>)
      .map(([m, s]) => `${m} ${Math.ceil(s)}s`)
      .join(", ");
    process.stdout.write(
      `${String(row.provider).padEnd(11)} ${String(row.key).padEnd(18)} ready=${String(row.ready).padEnd(5)} ` +
        `breaker=${String(row.breaker).padEnd(9)} rpd=${row.rpdUsed}/${row.rpd ?? "-"} lastError=${row.lastError}` +
        `${benched ? ` benched=[${benched}]` : ""}\n`,
    );
  }
  process.stderr.write("(state of this process only; run `freelm doctor` to test the keys live)\n");
  return 0;
}

// -- doctor ----------------------------------------------------------------------

/** How long one check may take, in seconds. The checks run side by side, so this is also about the longest
 *  the whole command can take: a provider that hangs costs this much once, not once per provider. */
export const DOCTOR_TIMEOUT = 20;

/** The human part of a provider error body (JSON message/detail). */
function short(e: any): string {
  let msg: string = e?.detail ?? e?.message ?? String(e);
  try {
    let obj = JSON.parse(msg);
    if (Array.isArray(obj) && obj.length) obj = obj[0];
    // Cloudflare: {"errors": [{"code": ..., "message": ...}]}
    if (obj && Array.isArray(obj.errors) && obj.errors.length) obj = obj.errors[0];
    if (obj && typeof obj === "object") {
      const err = obj.error ?? obj;
      if (err && typeof err === "object") msg = err.message ?? err.detail ?? err.title ?? msg;
      else if (typeof err === "string") msg = err;
    }
  } catch {
    /* not JSON */
  }
  return String(msg).split(/\s+/).join(" ").slice(0, 110);
}

function diagnose(e: any, signup: string): [string, string, boolean] {
  if (!e) return ["FAIL", "no model could be tried (all retired or benched)", false];
  const code = e.status || "";
  const s = short(e);
  if (e instanceof AuthError) {
    if (e.provider === "groq" && ORG_RESTRICTED_HINTS.some((h) => (e.detail || "").toLowerCase().includes(h))) {
      // the account is locked, so another key from it gets the same answer
      return ["FAIL", `account restricted (${code}): ${s}; a new key will not help, contact the provider's support`, false];
    }
    return ["FAIL", `key rejected (${code}): ${s}; get a new free key: ${signup}`, false];
  }
  if (e instanceof QuotaExhausted) return ["FAIL", `no free quota/credits left (${code}): ${s}`, false];
  if (e instanceof RateLimited) return ["WARN", `key works but is rate-limited right now (${code})`, true];
  if (e instanceof ModelNotFound) return ["FAIL", `no usable model (${code}): ${s}`, false];
  if (e instanceof Transient) return ["WARN", `provider unreachable or overloaded (${code || "network"}): ${s}`, false];
  if (e instanceof BadRequest) return ["FAIL", `request rejected (${code}): ${s}`, false];
  return ["FAIL", s, false];
}

/** One tiny real request through `p` (a one-provider client). */
async function check(p: any, signup: string, timeout: number): Promise<Record<string, any>> {
  const row: Record<string, any> = { provider: p.name, key: p.keys[0].masked(), model: null, latency_ms: null };
  const llm = new FreeLLM([p], { maxAttempts: 4, timeout, persist: false }); // test the key, not saved state
  try {
    const r = await llm.chat("Reply with the single word: ok", { max_tokens: 16, temperature: 0 });
    Object.assign(row, { status: "OK", works: true, model: r.model, latency_ms: Math.round(r.latencyMs), detail: `${r.model} · ${Math.round(r.latencyMs)} ms` });
  } catch (e: any) {
    if (!(e instanceof FreeLLMError)) throw e;
    const last = e instanceof NoProvidersAvailable ? e.attempts[e.attempts.length - 1]?.[1] : e;
    const [status, detail, works] = diagnose(last, signup);
    Object.assign(row, { status, works, detail });
  }
  return row;
}

async function cmdDoctor(argv: string[]): Promise<number> {
  const { values } = parseArgs({ args: argv, options: { json: { type: "boolean", default: false }, timeout: { type: "string", default: String(DOCTOR_TIMEOUT) } } });
  const timeout = Number(values.timeout) || DOCTOR_TIMEOUT;
  const configured = PROVIDER_ENV.map((spec) => [spec, envKeys(spec)] as const);
  // paid-only providers (Cerebras, Mistral) are checked when a key is set, never suggested
  const missing = configured.filter(([s, k]) => !k.length && s.free !== false).map(([s]) => s);
  const haveKeys = configured.some(([, k]) => k.length);
  const checkKeyless = keylessMode(keyless()) !== "never";
  const missingJson = missing.map((s) => ({ provider: s.name, env: s.keyVars[0], signup: s.signupUrl }));
  const say = (line: string) => {
    if (!values.json) process.stdout.write(line + "\n");
  };

  if (haveKeys) say(`freelm ${VERSION} doctor: ${configured.reduce((a, [, k]) => a + k.length, 0)} key(s), one tiny request each\n`);
  else {
    say("no provider keys found in the environment. Free keys (no credit card needed for most):\n");
    for (const s of missing) say(`  ${s.name.padEnd(11)} export ${envVars(s).map((v) => `${v}=...`).join(" ")}   ${s.signupUrl}`);
    say("\nSet one or more, then run `freelm doctor` again.");
  }
  const line = (r: Record<string, any>) => `  ${r.provider.padEnd(11)} ${String(r.key).padEnd(16)} ${r.status.padEnd(4)}  ${r.detail}`;
  const keyRow = async (spec: (typeof PROVIDER_ENV)[number], key: string): Promise<Record<string, any>> => {
    try {
      return await check(buildProvider(spec, [key]), spec.signupUrl, timeout);
    } catch (e) {
      if (!(e instanceof ConfigError)) throw e;
      // e.g. a Cloudflare token without its account id
      return { provider: spec.name, key: maskKey(key), model: null, latency_ms: null, status: "FAIL", works: false, detail: e.message };
    }
  };
  // Every check is its own request to its own provider, so they all start at once. The run then takes as long as
  // the slowest provider, not the sum of them (one hung keyless endpoint used to add its whole timeout). Rows still
  // print in a fixed order, each as soon as it and the rows before it have an answer.
  const keyed = new Set(configured.filter(([, k]) => k.length).map(([s]) => s.name));
  const keylessJobs = checkKeyless ? KEYLESS.map((cls) => new (cls as any)()).filter((p: any) => !keyed.has(p.name)) : []; // keyed: checked above
  const keyRuns = configured.flatMap(([spec, keys]) => keys.map((key) => keyRow(spec, key)));
  const keylessRuns = keylessJobs.map((p: any) => check(p, "", timeout));
  // A run that fails while an earlier row is still awaited must not count as unhandled; the await below still throws it.
  for (const run of [...keyRuns, ...keylessRuns]) run.catch(() => {});
  const rows: Record<string, any>[] = [];
  for (const run of keyRuns) {
    const row = await run;
    rows.push(row);
    say(line(row));
  }
  const keylessRows: Record<string, any>[] = [];
  if (checkKeyless) {
    say("\nkeyless endpoints (no signup; low limits; free routes may log prompts):");
    for (const run of keylessRuns) {
      const row = await run;
      keylessRows.push(row);
      say(line(row));
    }
  }
  const working = rows.filter((r) => r.works);
  const keylessOk = keylessRows.filter((r) => r.works);
  if (values.json) process.stdout.write(JSON.stringify({ keys: rows, keyless: keylessRows, missing: missingJson }, null, 2) + "\n");
  else {
    if (haveKeys && missing.length) {
      say("\nnot configured (more free capacity, more failover):");
      for (const s of missing) say(`  ${s.name.padEnd(11)} ${envVars(s).join(" + ").padEnd(22)} ${s.signupUrl}`);
    }
    const ready = [...new Set([...working, ...keylessOk].map((r) => r.provider))].sort();
    const parts = [rows.length ? `${working.length} of ${rows.length} key(s) working` : "no keys configured"];
    if (keylessRows.length) parts.push(`${keylessOk.length} keyless endpoint(s) up`);
    say(`\n${parts.join(", ")}${ready.length ? `; ready: ${ready.join(", ")}` : ""}`);
  }
  if (working.length || keylessOk.length) return 0;
  return haveKeys ? 1 : 2;
}

async function cmdServe(argv: string[]): Promise<number> {
  const { values } = parseArgs({
    args: argv,
    options: {
      host: { type: "string", default: env("FREELM_HOST") ?? "127.0.0.1" },
      port: { type: "string", default: env("FREELM_PORT") ?? "4000" },
      "api-key": { type: "string", default: env("FREELM_SERVER_KEY") },
      strategy: { type: "string" },
      cors: { type: "boolean", default: false },
      "no-fallback": { type: "boolean", default: false },
      quiet: { type: "boolean", default: false },
      "no-reasoning": { type: "boolean", default: false },
    },
  });
  const port = Number(values.port);
  if (!Number.isInteger(port) || port < 0 || port > 65535) throw new UsageError(`invalid --port '${values.port}'`);
  const { serve } = await import("./server.js");
  const server = await serve({
    providers: providersFromEnv(keyless()),
    host: values.host,
    port,
    apiKey: values["api-key"] ?? null,
    cors: values.cors,
    fallbackModel: values["no-fallback"] ? null : "auto",
    quiet: values.quiet,
    strategy: strategyOf(values.strategy),
    reasoning: reasoningOf(values["no-reasoning"]),
  });
  await new Promise<void>((resolve) => {
    const stop = () => server.close(() => resolve());
    process.once("SIGINT", stop);
    process.once("SIGTERM", stop);
  });
  return 0;
}

const CLAUDE_OPTIONS = new Set(["--model", "--fast-model", "--port", "--strategy", "--log"]);
const CODEX_OPTIONS = new Set(["--model", "--port", "--strategy", "--log"]);
const TOOL_FLAGS = new Set(["--pass-keys", "--no-reasoning"]); // no value

/** Split `freelm claude` / `freelm codex` arguments into freelm's options and
 * the tool's, as argparse's parse_known_args does in the Python CLI: a known
 * option is taken from anywhere before `--`; everything else, `--` onwards
 * included, keeps its order and goes to the tool (stripSeparator then drops
 * that first `--`). */
function toolArgs(argv: string[], known: Set<string>): { values: Record<string, string>; rest: string[] } {
  const values: Record<string, string> = {};
  const rest: string[] = [];
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--") {
      rest.push(...argv.slice(i));
      break;
    }
    if (TOOL_FLAGS.has(arg)) {
      values[arg.slice(2)] = "1";
      continue;
    }
    if (arg.startsWith("--") && TOOL_FLAGS.has(arg.split("=")[0])) {
      // as argparse: a flag given a value is an error, not something to pass on to the tool
      throw new UsageError(`argument ${arg.split("=")[0]}: ignored explicit argument '${arg.slice(arg.indexOf("=") + 1)}'`);
    }
    const eq = arg.startsWith("--") ? arg.indexOf("=") : -1;
    const name = eq > 0 ? arg.slice(0, eq) : arg;
    if (!known.has(name)) {
      rest.push(arg);
      continue;
    }
    let value: string | undefined = eq > 0 ? arg.slice(eq + 1) : argv[i + 1];
    if (eq < 0) {
      // like argparse: a following option is not a value (a negative number or
      // anything with a space is)
      const optionLike = value !== undefined && value.length > 1 && value.startsWith("-") && !/^-\d+$|^-\d*\.\d+$/.test(value) && !value.includes(" ");
      if (value === undefined || optionLike) throw new UsageError(`argument ${name}: expected one argument`);
      i++;
    }
    values[name.slice(2)] = value!;
  }
  return { values, rest };
}

async function cmdClaude(argv: string[]): Promise<number> {
  const { values, rest } = toolArgs(argv, CLAUDE_OPTIONS);
  const port = Number(values.port ?? "0");
  if (!Number.isInteger(port) || port < 0 || port > 65535) throw new UsageError(`invalid --port '${values.port}'`);
  const strategy = strategyOf(values.strategy);
  const { runClaude, stripSeparator } = await import("./claude.js");
  return runClaude(stripSeparator(rest), {
    providers: providersFromEnv(keyless()),
    model: values.model ?? (env("FREELM_CLAUDE_MODEL") || null),
    fastModel: values["fast-model"] ?? (env("FREELM_CLAUDE_FAST_MODEL") || null),
    port,
    logFile: values.log ?? null,
    passKeys: values["pass-keys"] ? true : null,
    strategy,
    reasoning: reasoningOf(values["no-reasoning"]),
  });
}

async function cmdCodex(argv: string[]): Promise<number> {
  const { values, rest } = toolArgs(argv, CODEX_OPTIONS);
  const port = Number(values.port ?? "0");
  if (!Number.isInteger(port) || port < 0 || port > 65535) throw new UsageError(`invalid --port '${values.port}'`);
  const strategy = strategyOf(values.strategy);
  const { stripSeparator } = await import("./launch.js");
  const { runCodex } = await import("./codex.js");
  return runCodex(stripSeparator(rest), {
    providers: providersFromEnv(keyless()),
    model: values.model ?? (env("FREELM_CODEX_MODEL") || null),
    port,
    logFile: values.log ?? null,
    passKeys: values["pass-keys"] ? true : null,
    strategy,
    reasoning: reasoningOf(values["no-reasoning"]),
  });
}

const COMMANDS: Record<string, (argv: string[]) => Promise<number> | number> = {
  claude: cmdClaude,
  codex: cmdCodex,
  chat: cmdChat,
  models: cmdModels,
  health: cmdHealth,
  doctor: cmdDoctor,
  serve: cmdServe,
};

export async function main(argv: string[]): Promise<number> {
  const [cmd, ...rest] = argv;
  if (!cmd || cmd === "--help" || cmd === "-h" || cmd === "help") {
    process.stdout.write(HELP);
    return 0;
  }
  if (cmd === "--version" || cmd === "-V") {
    process.stdout.write(`freelm ${VERSION}\n`);
    return 0;
  }
  const run = COMMANDS[cmd];
  if (!run) {
    process.stderr.write(`unknown command '${cmd}'\n\n${HELP}`);
    return 2;
  }
  // after `--` a `--help` is an argument (for `claude` and `codex`, the tool's own)
  const options = rest.includes("--") ? rest.slice(0, rest.indexOf("--")) : rest;
  if (options.includes("--help") || options.includes("-h")) {
    process.stdout.write(HELP);
    return 0;
  }
  try {
    return await run(rest);
  } catch (e: any) {
    if (e instanceof UsageError || e?.code?.startsWith?.("ERR_PARSE_ARGS")) {
      process.stderr.write(`usage error: ${e.message}\n`);
      return 2;
    }
    if (e instanceof ConfigError) {
      process.stderr.write(`config error: ${e.message}\n`);
      return 2;
    }
    if (e instanceof FreeLLMError) {
      process.stderr.write(`error: ${e.message}\n`);
      return 1;
    }
    // an OS error (serve: port in use; claude/codex: a FREELM_CLAUDE_BIN or FREELM_CODEX_BIN that does not exist)
    if (e?.code === "EADDRINUSE" || e?.code === "EACCES" || typeof e?.syscall === "string") {
      process.stderr.write(`error: ${e.message}\n`);
      return 1;
    }
    throw e;
  }
}
