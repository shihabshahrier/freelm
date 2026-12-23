/** `freelm serve` — the router as a local OpenAI-compatible HTTP endpoint.
 *
 * Point any OpenAI-compatible tool at it (Cursor, Cline, Continue, Open WebUI,
 * n8n, LangChain, the Vercel AI SDK, the OpenAI SDKs, ...):
 *
 *   npx freelm serve                     # http://127.0.0.1:4000/v1
 *
 * Endpoints: POST /v1/chat/completions (JSON, or SSE with stream: true),
 * POST /v1/messages and /v1/messages/count_tokens (the Anthropic Messages API,
 * for Claude Code and the Anthropic SDKs; see anthropic.ts),
 * POST /v1/responses (the OpenAI Responses API, for the Codex CLI; see
 * responses.ts), GET /v1/models (virtual aliases + discovered models),
 * GET /health.
 * Zero dependencies: node:http is loaded at runtime (process.getBuiltinModule),
 * so importing this module never breaks edge/browser bundles. */
import type { IncomingMessage, Server, ServerResponse } from "node:http";
import {
  DEFAULT_MAX_OUTPUT,
  InvalidRequest,
  MessageStream,
  type StreamEvent,
  errorBody as anthropicError,
  errorFor,
  estimateTokens,
  messageFromResponse,
  toChatRequest,
} from "./anthropic.js";
import { FreeLLM, FreeLLMOptions } from "./client.js";
import { providersFromEnv } from "./config.js";
import { BadRequest, ConfigError, FreeLLMError, NoProvidersAvailable, ProviderError } from "./errors.js";
import { Provider } from "./providers/base.js";
import { isVirtual, virtualAliases } from "./registry.js";
import * as responses from "./responses.js";
import { builtin } from "./runtime.js";
import { chunkStamper, completionBody } from "./types.js";
import { VERSION } from "./version.js";

const MAX_BODY = 20 * 1024 * 1024; // generous for base64 images, bounded against abuse
// An oversized body is read and discarded up to this much, so the 413 reaches a
// client that is still uploading; beyond it the connection is just dropped.
const DRAIN_LIMIT = 4 * MAX_BODY;
const CHAT_PATHS = new Set(["/v1/chat/completions", "/chat/completions"]);
const MESSAGES_PATHS = new Set(["/v1/messages", "/messages"]);
const COUNT_PATHS = new Set(["/v1/messages/count_tokens", "/messages/count_tokens"]);
const RESPONSES_PATHS = new Set(["/v1/responses", "/responses"]);
// HTTP status -> Anthropic error type, for the errors raised before routing
const ANTHROPIC_TYPES: Record<number, string> = {
  401: "authentication_error",
  403: "permission_error",
  404: "not_found_error",
  413: "request_too_large",
};
const MODEL_PATHS = new Set(["/v1/models", "/models"]);
const HEALTH_PATHS = new Set(["/health", "/v1/health", "/healthz"]);
const LOOPBACK = new Set(["127.0.0.1", "localhost", "::1"]);
const DEFAULT_CORS_HEADERS = "Authorization, Content-Type, X-Api-Key, Anthropic-Version, Anthropic-Beta";

const isAnthropicPath = (path: string) => MESSAGES_PATHS.has(path) || COUNT_PATHS.has(path);

/** Host header -> bare hostname ("[::1]:4000" -> "::1"). */
function hostOnly(h: string): string {
  const v = h.trim().toLowerCase();
  if (v.startsWith("[")) return v.includes("]") ? v.slice(1, v.indexOf("]")) : v;
  return v.split(":").length === 2 ? v.split(":")[0] : v;
}

/** `http://host:port/v1`, IPv6 hosts bracketed. */
export function urlFor(host: string, port: number): string {
  return `http://${host.includes(":") && !host.startsWith("[") ? `[${host}]` : host}:${port}/v1`;
}

/** Health rows with snake_case fields — the HTTP API is identical across the
 * Python and TS servers. */
function snakeHealth(rows: Record<string, any>[]): Record<string, any>[] {
  return rows.map((r) => ({
    provider: r.provider, key: r.key, tier: r.tier, ready: r.ready, disabled: r.disabled, breaker: r.breaker,
    rpd_used: r.rpdUsed, rpd: r.rpd, last_error: r.lastError, benched: r.benched,
    ewma_latency_ms: r.ewmaLatencyMs,
  }));
}

export interface ServeOptions {
  host?: string;
  port?: number;
  /** Require `Authorization: Bearer <apiKey>` (or `x-api-key`) from clients. */
  apiKey?: string | null;
  /** Allow browser apps on other origins. */
  cors?: boolean;
  /** Serve concrete ids no provider lists (e.g. a tool's default "gpt-4o") with
   * this alias as a fallback; null disables. Default "auto". */
  fallbackModel?: string | null;
  /** Cap on `max_tokens` of a /v1/messages request (default 16384); null = no cap. */
  maxOutputTokens?: number | null;
  /** Per-request log sink (default: none). */
  log?: (line: string) => void;
}

const errorBody = (message: string, type: string, code: string | null = null) => ({
  error: { message, type, param: null, code },
});

function statusFor(e: unknown): [number, Record<string, any>] {
  if (e instanceof ConfigError) return [400, errorBody(e.message, "invalid_request_error", "config_error")];
  if (e instanceof BadRequest) {
    return [e.status >= 400 && e.status < 500 ? e.status : 400, errorBody(e.message, "invalid_request_error", "rejected_by_providers")];
  }
  if (e instanceof NoProvidersAvailable) return [503, errorBody(e.message, "service_unavailable", "no_providers_available")];
  if (e instanceof ProviderError) return [502, errorBody(e.message, "upstream_error", "provider_error")];
  if (e instanceof FreeLLMError) return [500, errorBody(e.message, "server_error")];
  return [500, errorBody(`internal error: ${(e as any)?.name ?? "Error"}`, "server_error")];
}

/** A failed call's reason, on one log line: it is the only place it explains itself. */
function reason(e: unknown): string {
  const message = String((e as any)?.message ?? e).split(/\s+/).filter(Boolean).join(" ");
  return `${(e as any)?.name ?? "Error"}: ${message.slice(0, 600)}`;
}

/** The model for a /v1/messages or /v1/responses call. Claude Code, Codex and
 * the vendor SDKs ask for ids no free provider has, so anything that is not an
 * alias or a listed model is served by a tool-capable model when the request
 * carries tools, else by `fallbackModel`. */
export function messagesModel(llm: FreeLLM, requested: unknown, tools: boolean, fallbackModel: string | null = "auto"): string {
  const name = typeof requested === "string" ? requested.trim() : "";
  const virtual = !!name && isVirtual(name);
  if (name && !virtual && llm.providers.some((p: Provider) => p.knowsModel(name))) return name;
  if (virtual && !(tools && ["auto", "chat", "default"].includes(name.toLowerCase()))) return name;
  if (!fallbackModel) return name || "auto"; // no fallback: the id is tried as it is
  if (tools) return "chat:tools";
  // Claude Code sends its small, frequent background calls (titles, summaries) to a Haiku id
  return name.toLowerCase().includes("haiku") ? "chat:fast" : fallbackModel;
}

function timingSafeEqual(a: string, b: string): boolean {
  const crypto = builtin("node:crypto");
  const ab = new TextEncoder().encode(a);
  const bb = new TextEncoder().encode(b);
  if (ab.length !== bb.length) return false;
  if (crypto?.timingSafeEqual) return crypto.timingSafeEqual(ab, bb);
  let diff = 0;
  for (let i = 0; i < ab.length; i++) diff |= ab[i] ^ bb[i];
  return diff === 0;
}

function readBody(req: IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    const parts: Buffer[] = [];
    let size = 0;
    let tooBig = false;
    const tooLarge = () => Object.assign(new Error(`request body larger than ${MAX_BODY / (1024 * 1024)} MB`), { status: 413 });
    req.on("data", (c: Buffer) => {
      size += c.length;
      if (size > DRAIN_LIMIT) {
        req.destroy(); // a client that won't stop sending: drop it
        return;
      }
      if (size > MAX_BODY) {
        tooBig = true;
        parts.length = 0; // keep draining (discarding) until the upload ends
      } else if (!tooBig) parts.push(c);
    });
    req.on("close", () => {
      if (tooBig) reject(tooLarge()); // no-op if already settled
    });
    req.on("end", () => {
      // answer only once the whole upload is consumed, or the client (still
      // writing) sees a connection reset instead of the 413
      if (tooBig) return reject(tooLarge());
      const text = Buffer.concat(parts).toString("utf-8");
      if (!text) reject(Object.assign(new Error("a JSON request body is required"), { status: 400 }));
      else resolve(text);
    });
    req.on("error", reject);
  });
}

/** Build (but don't start) a server for `llm`; call `.listen()` on it. */
export function createServer(llm: FreeLLM, opts: ServeOptions = {}): Server {
  const http = builtin("node:http");
  if (!http) throw new ConfigError("freelm serve needs Node.js (node:http), >= 20.16 / 22.3, or Bun");
  const fallback = opts.fallbackModel === undefined ? "auto" : opts.fallbackModel;
  const maxOutput = opts.maxOutputTokens === undefined ? DEFAULT_MAX_OUTPUT : opts.maxOutputTokens;
  const warned = new Set<string>();
  const log = opts.log;

  const modelChain = (requested: unknown): string | string[] => {
    if (typeof requested !== "string" || !requested.trim()) return fallback ?? "auto";
    if (isVirtual(requested) || !fallback) return requested;
    if (llm.providers.some((p: Provider) => p.knowsModel(requested))) return requested;
    if (!warned.has(requested) && log) {
      warned.add(requested);
      log(`note: no free provider lists model '${requested}'; trying it, then '${fallback}'`);
    }
    return [requested, fallback];
  };

  let loopbackOnly = false; // set from the bound address once listening
  const cors = (res: ServerResponse, req?: IncomingMessage) => {
    if (!opts.cors) return;
    res.setHeader("Access-Control-Allow-Origin", "*");
    // reflect what the browser asks for (openai-node sends x-stainless-* headers)
    const asked = req?.headers["access-control-request-headers"];
    res.setHeader("Access-Control-Allow-Headers", typeof asked === "string" && asked ? asked : DEFAULT_CORS_HEADERS);
    res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  };

  const sendJson = (res: ServerResponse, status: number, obj: unknown, headers: Record<string, string> = {}) => {
    const data = JSON.stringify(obj);
    cors(res);
    res.writeHead(status, { "Content-Type": "application/json", "Content-Length": Buffer.byteLength(data), ...headers });
    res.end(data);
  };

  /** A request-level error, in the dialect of the route that was called. */
  const fail = (res: ServerResponse, path: string, status: number, message: string, code: string | null = null) => {
    if (isAnthropicPath(path)) sendJson(res, status, anthropicError(ANTHROPIC_TYPES[status] ?? "invalid_request_error", message));
    else sendJson(res, status, errorBody(message, "invalid_request_error", code));
  };

  const authorized = (req: IncomingMessage, res: ServerResponse, path: string): boolean => {
    if (loopbackOnly && !LOOPBACK.has(hostOnly(String(req.headers.host ?? "")))) {
      // DNS rebinding: a page on evil.example resolving to 127.0.0.1
      fail(res, path, 403, "this freelm server only answers requests addressed to localhost", "forbidden_host");
      return false;
    }
    if (!opts.apiKey) return true;
    const auth = String(req.headers.authorization ?? "");
    const given = auth.toLowerCase().startsWith("bearer ") ? auth.slice(7).trim() : String(req.headers["x-api-key"] ?? "");
    if (given && timingSafeEqual(given, opts.apiKey)) return true;
    fail(res, path, 401, "missing or invalid API key for this freelm server", "invalid_api_key");
    return false;
  };

  const models = async () => {
    await (llm as any).ensureDiscovered?.().catch?.(() => {});
    const created = Math.floor(Date.now() / 1000);
    const data = virtualAliases().map((id) => ({ id, object: "model", created, owned_by: "freelm" }));
    const seen = new Set(data.map((d) => d.id));
    for (const p of llm.providers)
      for (const m of p.models)
        if (!seen.has(m.id)) {
          seen.add(m.id);
          data.push({ id: m.id, object: "model", created, owned_by: p.name });
        }
    return { object: "list", data };
  };

  const chat = async (req: IncomingMessage, res: ServerResponse, body: Record<string, any>) => {
    const t0 = performance.now();
    const { stream, stream_options: _so, messages, model: requested, ...rest } = body;
    const params: Record<string, any> = {};
    for (const [k, v] of Object.entries(rest)) if (v !== null && v !== undefined) params[k] = v;
    const model = modelChain(requested);
    const ac = new AbortController();
    res.on("close", () => {
      if (!res.writableFinished) ac.abort(); // the client went away: stop pulling tokens upstream
    });
    const done = (status: number, what: string) =>
      log?.(`${req.method} ${req.url?.split("?")[0]} ${status} ${what} ${Math.round(performance.now() - t0)}ms`);

    if (!stream) {
      try {
        const r = await llm.chat(messages, { ...params, model, signal: ac.signal });
        sendJson(res, 200, completionBody(r), { "X-FreeLLM-Provider": r.provider ?? "", "X-FreeLLM-Model": r.model ?? "" });
        done(200, `${r.provider}/${r.model}`);
      } catch (e) {
        if (ac.signal.aborted) return;
        const [status, err] = statusFor(e);
        sendJson(res, status, err);
        done(status, reason(e));
      }
      return;
    }

    const it = llm.streamChunks(messages, { ...params, model, signal: ac.signal })[Symbol.asyncIterator]();
    let first: IteratorResult<Record<string, any>>;
    try {
      first = await it.next(); // failover settles before we commit to a 200
    } catch (e) {
      if (ac.signal.aborted) return;
      const [status, err] = statusFor(e);
      sendJson(res, status, err);
      done(status, reason(e));
      return;
    }
    const stamp = chunkStamper();
    cors(res);
    res.writeHead(200, { "Content-Type": "text/event-stream", "Cache-Control": "no-cache", Connection: "keep-alive" });
    let served: string | null = null;
    const write = (c: Record<string, any>) => {
      served ??= c.model ?? null;
      res.write(`data: ${JSON.stringify(stamp(c))}\n\n`);
    };
    try {
      if (!first.done) write(first.value);
      for (let r = first; !r.done; ) {
        r = await it.next();
        if (!r.done) write(r.value);
      }
    } catch (e) {
      if (!ac.signal.aborted) res.write(`data: ${JSON.stringify(statusFor(e)[1])}\n\n`);
    }
    if (!ac.signal.aborted) {
      res.end("data: [DONE]\n\n");
      done(200, `stream/${served}`);
    }
  };

  /** POST /v1/messages: the Anthropic Messages API over the same router. */
  const messagesRoute = async (req: IncomingMessage, res: ServerResponse, body: Record<string, any>) => {
    const t0 = performance.now();
    const done = (status: number, what: string) =>
      log?.(`${req.method} ${req.url?.split("?")[0]} ${status} ${what} ${Math.round(performance.now() - t0)}ms`);
    const asked = typeof body.model === "string" && body.model ? body.model : "freelm";
    let messages: Record<string, any>[];
    let params: Record<string, any>;
    try {
      [messages, params] = toChatRequest(body, { maxOutput });
    } catch (e) {
      if (!(e instanceof InvalidRequest)) throw e;
      sendJson(res, 400, anthropicError("invalid_request_error", e.message));
      done(400, reason(e));
      return;
    }
    const model = messagesModel(llm, body.model, Boolean(params.tools), fallback);
    const estimate = estimateTokens(body);
    const ac = new AbortController();
    res.on("close", () => {
      if (!res.writableFinished) ac.abort(); // the client went away: stop pulling tokens upstream
    });

    if (!body.stream) {
      try {
        const r = await llm.chat(messages, { ...params, model, signal: ac.signal });
        sendJson(res, 200, messageFromResponse(r, asked, { inputEstimate: estimate }), {
          "X-FreeLLM-Provider": r.provider ?? "",
          "X-FreeLLM-Model": r.model ?? "",
        });
        done(200, `${r.provider}/${r.model}`);
      } catch (e) {
        if (ac.signal.aborted) return;
        const [status, err] = errorFor(e);
        sendJson(res, status, err);
        done(status, reason(e));
      }
      return;
    }

    const it = llm.streamChunks(messages, { ...params, model, signal: ac.signal })[Symbol.asyncIterator]();
    let first: IteratorResult<Record<string, any>>;
    try {
      first = await it.next();
    } catch (e) {
      // nothing was sent yet: a plain HTTP error the client can retry
      if (ac.signal.aborted) return;
      const [status, err] = errorFor(e);
      sendJson(res, status, err);
      done(status, reason(e));
      return;
    }
    const events = new MessageStream(asked, { inputEstimate: estimate });
    cors(res);
    res.writeHead(200, { "Content-Type": "text/event-stream", "Cache-Control": "no-cache", Connection: "keep-alive" });
    const emit = (batch: StreamEvent[]) => {
      for (const [name, data] of batch) res.write(`event: ${name}\ndata: ${JSON.stringify(data)}\n\n`);
    };
    let served: string | null = null;
    try {
      emit(events.start());
      for (let r = first; !r.done; r = await it.next()) {
        served ??= r.value.model ?? null;
        emit(events.feed(r.value));
      }
      emit(events.finish());
    } catch (e) {
      if (!ac.signal.aborted) emit(events.fail(e));
    }
    if (!ac.signal.aborted) {
      res.end();
      done(200, `stream/${served}`);
    }
  };

  /** POST /v1/responses: the OpenAI Responses API over the same router. */
  const responsesRoute = async (req: IncomingMessage, res: ServerResponse, body: Record<string, any>) => {
    const t0 = performance.now();
    const done = (status: number, what: string) =>
      log?.(`${req.method} ${req.url?.split("?")[0]} ${status} ${what} ${Math.round(performance.now() - t0)}ms`);
    const asked = typeof body.model === "string" && body.model ? body.model : "freelm";
    let messages: Record<string, any>[];
    let params: Record<string, any>;
    let table: responses.ToolTable;
    try {
      [messages, params, table] = responses.toChatRequest(body, { maxOutput });
    } catch (e) {
      if (!(e instanceof InvalidRequest)) throw e;
      sendJson(res, 400, responses.errorBody(e.message, "invalid_request_error"));
      done(400, reason(e));
      return;
    }
    const model = messagesModel(llm, body.model, Boolean(params.tools), fallback);
    const estimate = responses.estimateTokens(body);
    const ac = new AbortController();
    res.on("close", () => {
      if (!res.writableFinished) ac.abort(); // the client went away: stop pulling tokens upstream
    });

    if (!body.stream) {
      try {
        const r = await llm.chat(messages, { ...params, model, signal: ac.signal });
        sendJson(res, 200, responses.responseFromChat(r, body, asked, table, { inputEstimate: estimate }), {
          "X-FreeLLM-Provider": r.provider ?? "",
          "X-FreeLLM-Model": r.model ?? "",
        });
        done(200, `${r.provider}/${r.model}`);
      } catch (e) {
        if (ac.signal.aborted) return;
        const [status, err] = responses.errorFor(e);
        sendJson(res, status, err);
        done(status, reason(e));
      }
      return;
    }

    const it = llm.streamChunks(messages, { ...params, model, signal: ac.signal })[Symbol.asyncIterator]();
    let first: IteratorResult<Record<string, any>>;
    try {
      first = await it.next();
    } catch (e) {
      // nothing was sent yet: a plain HTTP error the client can retry
      if (ac.signal.aborted) return;
      const [status, err] = responses.errorFor(e);
      sendJson(res, status, err);
      done(status, reason(e));
      return;
    }
    const events = new responses.ResponseStream(body, asked, table, { inputEstimate: estimate });
    cors(res);
    res.writeHead(200, { "Content-Type": "text/event-stream", "Cache-Control": "no-cache", Connection: "keep-alive" });
    // every event names itself in `type`; the stream ends with its last event, no [DONE]
    const emit = (batch: responses.ResponseEvent[]) => {
      for (const event of batch) res.write(`event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`);
    };
    let served: string | null = null;
    try {
      emit(events.start());
      for (let r = first; !r.done; r = await it.next()) {
        served ??= r.value.model ?? null;
        emit(events.feed(r.value));
      }
      emit(events.finish());
    } catch (e) {
      if (!ac.signal.aborted) emit(events.fail(e));
    }
    if (!ac.signal.aborted) {
      res.end();
      done(200, `stream/${served}`);
    }
  };

  const server: Server = http.createServer(async (req: IncomingMessage, res: ServerResponse) => {
    const path = (req.url ?? "/").split("?")[0].replace(/\/+$/, "") || "/";
    try {
      if (req.method === "OPTIONS") {
        cors(res, req);
        res.writeHead(204, { "Content-Length": "0" });
        res.end();
        return;
      }
      if (req.method === "GET" && HEALTH_PATHS.has(path)) {
        sendJson(res, 200, { status: "ok", version: VERSION, keys: snakeHealth(llm.health()) });
        return;
      }
      if (!authorized(req, res, path)) return;
      if (req.method === "GET" && MODEL_PATHS.has(path)) {
        sendJson(res, 200, await models());
        return;
      }
      if (req.method === "GET" && (path === "/" || path === "/v1")) {
        sendJson(res, 200, {
          name: "freelm",
          version: VERSION,
          endpoints: ["/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses", "/v1/models", "/health"],
        });
        return;
      }
      if (req.method !== "POST" || !(CHAT_PATHS.has(path) || isAnthropicPath(path) || RESPONSES_PATHS.has(path))) {
        const message = `no route for ${req.method} ${path}`;
        fail(res, path, 404, message, "not_found");
        return;
      }
      if (String(req.headers["content-type"] ?? "").split(";")[0].trim().toLowerCase() !== "application/json") {
        // also what keeps arbitrary web pages out: a cross-origin JSON POST
        // needs a CORS preflight, which is refused unless --cors. The media
        // type itself is compared: "text/plain; charset=application/json"
        // needs no preflight and must not pass
        res.setHeader("Connection", "close");
        fail(res, path, 415, "Content-Type must be application/json");
        return;
      }
      let body: any;
      try {
        body = JSON.parse(await readBody(req));
        if (RESPONSES_PATHS.has(path)) {
          if (!body || typeof body !== "object" || !(typeof body.input === "string" || Array.isArray(body.input))) {
            throw new Error("body must be an object with an 'input' string or list");
          }
        } else if (!body || typeof body !== "object" || !Array.isArray(body.messages)) throw new Error("body must be an object with a 'messages' list");
      } catch (e: any) {
        if (e?.status) {
          res.setHeader("Connection", "close");
          fail(res, path, e.status, String(e.message));
        } else fail(res, path, 400, `invalid JSON body: ${e?.message ?? e}`);
        return;
      }
      if (COUNT_PATHS.has(path)) sendJson(res, 200, { input_tokens: estimateTokens(body) });
      else if (MESSAGES_PATHS.has(path)) await messagesRoute(req, res, body);
      else if (RESPONSES_PATHS.has(path)) await responsesRoute(req, res, body);
      else await chat(req, res, body);
    } catch (e) {
      if (!res.headersSent) {
        const [status, err] = isAnthropicPath(path) ? errorFor(e) : RESPONSES_PATHS.has(path) ? responses.errorFor(e) : statusFor(e);
        sendJson(res, status, err);
      } else res.end();
    }
  });
  server.on("listening", () => {
    const addr: any = server.address();
    loopbackOnly = !!addr && typeof addr === "object" && (addr.address === "127.0.0.1" || addr.address === "::1");
  });
  return server;
}

/** Run `freelm serve` in-process (providers default to the environment).
 * Resolves once listening; returns the node:http Server. */
export async function serve(
  opts: ServeOptions & FreeLLMOptions & { providers?: Provider[]; quiet?: boolean } = {},
): Promise<Server> {
  const { providers, host = "127.0.0.1", port = 4000, apiKey, cors, fallbackModel, maxOutputTokens, quiet, log, ...clientOpts } = opts;
  const provs = providers ?? providersFromEnv();
  const llm = new FreeLLM(provs, clientOpts);
  const out = (line: string) => {
    if (!quiet) process.stderr.write(line + "\n");
  };
  const server = createServer(llm, { apiKey, cors, fallbackModel, maxOutputTokens, log: log ?? out });
  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, host, () => resolve());
  });
  const addr: any = server.address();
  const url = urlFor(host, addr?.port ?? port);
  const names = provs.map((p) => p.name + (p.keys.length > 1 ? ` (${p.keys.length} keys)` : "")).join(", ");
  process.stderr.write(`freelm ${VERSION}: OpenAI-compatible endpoint on ${url}\n`);
  process.stderr.write(`providers: ${names} · strategy: ${llm.strategy}\n`);
  process.stderr.write(`use it:    baseURL=${url}  apiKey=${apiKey ? "<your --api-key>" : "anything"}  model=auto\n`);
  process.stderr.write(`Anthropic: ANTHROPIC_BASE_URL=${url.slice(0, -3)}  (POST /v1/messages; or just run \`freelm claude\`)\n`);
  process.stderr.write(`Responses: POST ${url}/responses  (the Codex CLI; or just run \`freelm codex\`)\n`);
  if (!LOOPBACK.has(host) && !apiKey) {
    process.stderr.write(
      "warning: listening beyond localhost without --api-key: anyone who can reach this port can spend your free quota\n",
    );
  }
  process.stderr.write("Ctrl+C to stop.\n");
  return server;
}
