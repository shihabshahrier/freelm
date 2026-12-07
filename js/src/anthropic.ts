/** The Anthropic Messages API on top of the router.
 *
 * `freelm serve` also answers `POST /v1/messages`, the wire format Claude Code
 * and the Anthropic SDKs speak. This module is the translation and nothing else:
 * an Anthropic request becomes the OpenAI chat request freelm routes, and the
 * answer (whole, or as a stream of chunks) becomes an Anthropic message. Pure
 * functions and one small state machine; no I/O, so both are easy to test.
 *
 * What a free model cannot do is dropped, not faked: server tools (web search,
 * code execution), thinking blocks, prompt caching and PDF documents. */
import { AuthError, BadRequest, ConfigError, FreeLLMError, NoProvidersAvailable, ProviderError } from "./errors.js";
import type { ChatResponse } from "./types.js";

/** One server-sent event: `[event name, data]`. */
export type StreamEvent = [string, Record<string, any>];

// A request sized for Claude (32K or 64K of output) is refused outright by many
// free models, so the output budget is capped before routing.
export const DEFAULT_MAX_OUTPUT = 16384;
// OpenAI finish_reason -> Anthropic stop_reason
const STOP = new Map([
  ["stop", "end_turn"],
  ["length", "max_tokens"],
  ["tool_calls", "tool_use"],
  ["function_call", "tool_use"],
]);
// While tool arguments or hidden reasoning arrive nothing reaches the client;
// a ping every this many silent chunks keeps it from deciding the stream died.
export const PING_EVERY = 25;
const IMAGE_TOKENS = 1500;
const NO_PDF = "[A PDF document was attached here. This endpoint cannot read PDF files: ask for the text instead.]";

/** The body is not a Messages request this endpoint can translate. */
export class InvalidRequest extends Error {
  constructor(message: string) {
    super(message);
    this.name = "InvalidRequest";
  }
}

function isObject(v: unknown): v is Record<string, any> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

// -- request: Anthropic -> OpenAI chat -------------------------------------------

/** A `system` value or a block list, as text. */
function plainText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .filter((b) => isObject(b) && b.type === "text" && typeof b.text === "string" && b.text)
    .map((b) => b.text)
    .join("\n\n");
}

function imagePart(block: Record<string, any>): Record<string, any> | null {
  const src = block.source;
  if (!isObject(src)) return null;
  let url: string;
  if (src.type === "base64" && typeof src.data === "string") url = `data:${src.media_type || "image/png"};base64,${src.data}`;
  else if (src.type === "url" && typeof src.url === "string") url = src.url;
  else return null; // a Files API reference: nothing here can resolve it
  return { type: "image_url", image_url: { url } };
}

function documentText(block: Record<string, any>): string {
  const src = block.source;
  if (isObject(src)) {
    if (src.type === "text" && typeof src.data === "string") return src.data;
    if (src.type === "content") return plainText(src.content);
  }
  return NO_PDF;
}

/** Text-only content goes out as a plain string: every provider takes that. */
function collapse(parts: Record<string, any>[]): string | Record<string, any>[] {
  return parts.every((p) => p.type === "text") ? parts.map((p) => p.text).join("\n\n") : parts;
}

/** One Anthropic user turn -> `tool` messages (they must directly follow the
 * assistant turn that called them), then what the user said. */
function userMessages(content: unknown): Record<string, any>[] {
  if (typeof content === "string") return [{ role: "user", content }];
  if (!Array.isArray(content)) throw new InvalidRequest("messages: content must be a string or a list of blocks");
  const out: Record<string, any>[] = [];
  const parts: Record<string, any>[] = [];
  for (const b of content) {
    if (!isObject(b)) continue;
    if (b.type === "text") {
      if (typeof b.text === "string" && b.text) parts.push({ type: "text", text: b.text });
    } else if (b.type === "image") {
      const img = imagePart(b);
      if (img) parts.push(img);
    } else if (b.type === "document") {
      parts.push({ type: "text", text: documentText(b) });
    } else if (b.type === "tool_result") {
      const inner = b.content;
      let text = plainText(inner);
      if (Array.isArray(inner)) {
        // a screenshot or a file read: the picture rides in the user turn
        for (const x of inner) {
          const img = isObject(x) && x.type === "image" ? imagePart(x) : null;
          if (img) parts.push(img);
        }
      }
      if (b.is_error) text = text ? `Error: ${text}` : "Error";
      out.push({ role: "tool", tool_call_id: String(b.tool_use_id || ""), content: text || "(no output)" });
    }
  }
  if (parts.length) out.push({ role: "user", content: collapse(parts) });
  return out;
}

function assistantMessage(content: unknown): Record<string, any> | null {
  if (typeof content === "string") return content ? { role: "assistant", content } : null;
  if (!Array.isArray(content)) throw new InvalidRequest("messages: content must be a string or a list of blocks");
  const calls = content
    .filter((b) => isObject(b) && b.type === "tool_use" && typeof b.name === "string")
    .map((b) => ({
      id: String(b.id || ""),
      type: "function",
      function: { name: b.name, arguments: JSON.stringify(isObject(b.input) ? b.input : {}) },
    }));
  const text = plainText(content); // thinking blocks are the other model's own: dropped
  if (!text && !calls.length) return null;
  const msg: Record<string, any> = { role: "assistant", content: text || null };
  if (calls.length) msg.tool_calls = calls;
  return msg;
}

function chatTools(tools: unknown): Record<string, any>[] {
  const out: Record<string, any>[] = [];
  for (const t of Array.isArray(tools) ? tools : []) {
    // only tools the client runs itself; a server tool (web_search_2026...,
    // code_execution_...) has a type and no schema, and nothing here to run it
    if (!isObject(t) || (t.type != null && t.type !== "custom") || typeof t.name !== "string") continue;
    const fn: Record<string, any> = {
      name: t.name,
      parameters: isObject(t.input_schema) ? t.input_schema : { type: "object", properties: {} },
    };
    if (typeof t.description === "string" && t.description) fn.description = t.description;
    out.push({ type: "function", function: fn });
  }
  return out;
}

/** -> [OpenAI tool_choice or null, parallel calls disabled?] */
function toolChoice(choice: unknown): [string | Record<string, any> | null, boolean] {
  if (!isObject(choice)) return [null, false];
  const kind = choice.type;
  const single = Boolean(choice.disable_parallel_tool_use);
  if (kind === "any") return ["required", single];
  if (kind === "none") return ["none", single];
  if (kind === "tool" && typeof choice.name === "string") return [{ type: "function", function: { name: choice.name } }, single];
  return [kind === "auto" ? "auto" : null, single];
}

function blocks(content: unknown): unknown[] {
  if (typeof content === "string") return content ? [{ type: "text", text: content }] : [];
  if (Array.isArray(content)) return content;
  throw new InvalidRequest("messages: content must be a string or a list of blocks");
}

/** Consecutive turns of one role as a single turn, which is how the Messages
 * API reads them. Left apart, a tool result in the second of two user turns
 * would land after the first one's text, and every OpenAI-style provider wants
 * tool results directly after the call. */
function merged(raw: unknown[]): { role: unknown; content: unknown }[] {
  const out: { role: unknown; content: unknown }[] = [];
  for (const m of raw) {
    if (!isObject(m)) throw new InvalidRequest("messages: every entry must be an object");
    const last = out[out.length - 1];
    if (last && last.role === m.role && (m.role === "user" || m.role === "assistant")) {
      last.content = [...blocks(last.content), ...blocks(m.content)];
    } else out.push({ role: m.role, content: m.content });
  }
  return out;
}

/** An Anthropic Messages body -> `[messages, params]` for `chat()`. `maxOutput`
 * caps `max_tokens` (null or 0: no cap). */
export function toChatRequest(
  body: Record<string, any>,
  { maxOutput = DEFAULT_MAX_OUTPUT }: { maxOutput?: number | null } = {},
): [Record<string, any>[], Record<string, any>] {
  const raw = body.messages;
  if (!Array.isArray(raw) || !raw.length) throw new InvalidRequest("messages: a non-empty list is required");
  const messages: Record<string, any>[] = [];
  const system = plainText(body.system);
  if (system) messages.push({ role: "system", content: system });
  for (const { role, content } of merged(raw)) {
    if (role === "user") messages.push(...userMessages(content));
    else if (role === "assistant") {
      const msg = assistantMessage(content);
      if (msg) messages.push(msg);
    } else if (role === "system") {
      // an operator note in the middle of the conversation; many chat
      // templates only take a system message first, so it goes in as a marked user turn
      const text = plainText(content);
      if (text) messages.push({ role: "user", content: `<system>\n${text}\n</system>` });
    } else throw new InvalidRequest(`messages: unknown role ${typeof role === "string" ? `'${role}'` : String(role)}`);
  }
  if (messages.length === (system ? 1 : 0)) throw new InvalidRequest("messages: no content to send");

  const params: Record<string, any> = {};
  const limit = body.max_tokens;
  if (Number.isInteger(limit) && limit > 0) params.max_tokens = maxOutput ? Math.min(limit, maxOutput) : limit;
  for (const k of ["temperature", "top_p"]) if (typeof body[k] === "number") params[k] = body[k];
  const stops = body.stop_sequences;
  const kept = Array.isArray(stops) ? stops.filter((s) => typeof s === "string" && s).slice(0, 4) : [];
  if (kept.length) params.stop = kept;
  const tools = chatTools(body.tools);
  if (tools.length) {
    params.tools = tools;
    const [choice, single] = toolChoice(body.tool_choice);
    if (choice !== null) params.tool_choice = choice;
    if (single) params.parallel_tool_calls = false;
  }
  return [messages, params];
}

/** A character-based estimate for `count_tokens`: no free tier exposes a
 * tokenizer for someone else's model, and the caller only needs the scale. */
export function estimateTokens(body: Record<string, any>): number {
  let chars = 0;
  let images = 0;
  const stack: unknown[] = [body.system, body.messages, body.tools];
  while (stack.length) {
    const v = stack.pop();
    if (typeof v === "string") chars += v.length;
    else if (Array.isArray(v)) for (const x of v) stack.push(x);
    else if (isObject(v)) {
      if (v.type === "image") {
        images += 1;
        continue; // base64 is not text
      }
      chars += 8; // block and key overhead
      for (const x of Object.values(v)) stack.push(x);
    }
  }
  return Math.max(1, Math.ceil(chars / 3.5) + images * IMAGE_TOKENS);
}

// -- response: OpenAI chat -> Anthropic --------------------------------------------

/** `bytes` random bytes as hex (responses.ts uses it for its ids too). */
export function randomHex(bytes: number): string {
  const b = new Uint8Array(bytes);
  if (globalThis.crypto?.getRandomValues) globalThis.crypto.getRandomValues(b);
  else for (let i = 0; i < bytes; i++) b[i] = Math.floor(Math.random() * 256);
  return Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
}

const messageId = () => "msg_" + randomHex(12);
const toolUseId = () => "toolu_" + randomHex(12);

/** `text` with every raw control character (below 0x20) that stands inside a
 * JSON string literal written as a `\u00XX` escape. Text outside strings, and
 * escapes already there, are left as they are. */
export function escapeControlInStrings(text: string): string {
  let out = "";
  let inString = false;
  let escaped = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    const code = text.charCodeAt(i);
    if (inString) {
      if (escaped) escaped = false;
      else if (c === "\\") escaped = true;
      else if (c === '"') inString = false;
      else if (code < 0x20) {
        out += "\\u" + code.toString(16).padStart(4, "0");
        continue;
      }
    } else if (c === '"') inString = true;
    out += c;
  }
  return out;
}

/** JSON.parse that reads a raw control character inside a string as written,
 * like Python's `json.loads(strict=False)`. Throws on anything else invalid. */
export function parseJsonLenient(text: string): unknown {
  const value = JSON.parse(/[\u0000-\u001f]/.test(text) ? escapeControlInStrings(text) : text);
  if (!shallow(value)) throw new SyntaxError("nested too deeply");
  return value;
}

const MAX_DEPTH = 100; // tool arguments are a few levels deep; far beyond that is noise or an attack

function shallow(value: unknown): boolean {
  const stack: [unknown, number][] = [[value, 1]];
  while (stack.length) {
    const [v, depth] = stack.pop()!;
    if (v === null || typeof v !== "object") continue;
    if (depth > MAX_DEPTH) return false;
    for (const child of Array.isArray(v) ? v : Object.values(v)) stack.push([child, depth + 1]);
  }
  return true;
}

/** Tool arguments as an object. A free model sometimes emits broken JSON; an
 * empty object makes the client's own validation tell the model what is missing.
 * A raw newline or tab inside a string is read as written: models write
 * multi-line commands and patches that way, and the text is intact. */
export function toolInput(args: unknown): Record<string, any> {
  if (isObject(args)) return args;
  if (typeof args !== "string" || !args.trim()) return {};
  try {
    const v = parseJsonLenient(args);
    return isObject(v) ? v : {};
  } catch {
    return {};
  }
}

function usage(inputTokens: number, outputTokens: number): Record<string, number> {
  return { input_tokens: inputTokens, output_tokens: outputTokens, cache_creation_input_tokens: 0, cache_read_input_tokens: 0 };
}

/** A finished chat response as an Anthropic `message`. `model` echoes what the
 * client asked for; the model that answered is in the response headers. */
export function messageFromResponse(
  resp: ChatResponse,
  model: string,
  { inputEstimate = 0 }: { inputEstimate?: number } = {},
): Record<string, any> {
  const choice = resp.choices[0];
  const msg = choice?.message;
  const content: Record<string, any>[] = [];
  if (msg && typeof msg.content === "string" && msg.content) content.push({ type: "text", text: msg.content });
  for (const tc of Array.isArray(msg?.tool_calls) ? msg.tool_calls : []) {
    const fn = isObject(tc) && isObject(tc.function) ? tc.function : {};
    if (typeof fn.name !== "string" || !fn.name) continue;
    content.push({ type: "tool_use", id: String(tc.id || toolUseId()), name: fn.name, input: toolInput(fn.arguments) });
  }
  const called = content.some((b) => b.type === "tool_use");
  let stop = called ? "tool_use" : (STOP.get(choice?.finish_reason || "") ?? "end_turn");
  if (stop === "tool_use" && !called) stop = "end_turn";
  return {
    id: messageId(),
    type: "message",
    role: "assistant",
    model,
    content,
    stop_reason: stop,
    stop_sequence: null,
    usage: usage(resp.usage?.prompt_tokens || inputEstimate, resp.usage?.completion_tokens || 0),
  };
}

/** OpenAI `chat.completion.chunk` objects in, Anthropic stream events out.
 *
 * Text is relayed as it arrives. A tool call is held until the stream ends and
 * then sent whole: free models break tool-argument JSON often enough that it is
 * worth checking before the client sees it, and providers disagree on how they
 * interleave the fragments of parallel calls. */
export class MessageStream {
  private input: number;
  private output: number | null = null;
  private chars = 0;
  private index = 0; // next content block index
  private textOpen = false;
  private calls = new Map<number, { id: string; name: string; arguments: string }>();
  private finishReason: any = null;
  private silent = 0;

  constructor(
    public model: string,
    { inputEstimate = 0 }: { inputEstimate?: number } = {},
  ) {
    this.input = inputEstimate;
  }

  start(): StreamEvent[] {
    const message = {
      id: messageId(),
      type: "message",
      role: "assistant",
      model: this.model,
      content: [],
      stop_reason: null,
      stop_sequence: null,
      usage: usage(this.input, 0),
    };
    return [
      ["message_start", { type: "message_start", message }],
      ["ping", { type: "ping" }],
    ];
  }

  feed(chunk: Record<string, any>): StreamEvent[] {
    const u = chunk?.usage;
    if (isObject(u)) {
      if (Number.isInteger(u.prompt_tokens) && u.prompt_tokens > 0) this.input = u.prompt_tokens;
      if (Number.isInteger(u.completion_tokens) && u.completion_tokens > 0) this.output = u.completion_tokens;
    }
    const choices = chunk?.choices;
    const choice: Record<string, any> = Array.isArray(choices) && choices.length && isObject(choices[0]) ? choices[0] : {};
    const delta: Record<string, any> = isObject(choice.delta) ? choice.delta : {};
    if (choice.finish_reason) this.finishReason = choice.finish_reason;
    const out: StreamEvent[] = [];
    const text = delta.content;
    if (typeof text === "string" && text) {
      if (!this.textOpen) {
        this.textOpen = true;
        out.push(["content_block_start", { type: "content_block_start", index: this.index, content_block: { type: "text", text: "" } }]);
      }
      this.chars += text.length;
      out.push(["content_block_delta", { type: "content_block_delta", index: this.index, delta: { type: "text_delta", text } }]);
    }
    for (const tc of Array.isArray(delta.tool_calls) ? delta.tool_calls : []) {
      if (!isObject(tc)) continue;
      const slot = Math.max(Number.isInteger(tc.index) ? tc.index : this.calls.size - (tc.id ? 0 : 1), 0);
      let call = this.calls.get(slot);
      if (!call) this.calls.set(slot, (call = { id: "", name: "", arguments: "" }));
      const fn: Record<string, any> = isObject(tc.function) ? tc.function : {};
      if (tc.id) call.id = String(tc.id);
      if (typeof fn.name === "string" && fn.name) call.name = fn.name;
      const args = fn.arguments;
      if (isObject(args)) call.arguments = JSON.stringify(args);
      else if (typeof args === "string") {
        call.arguments += args;
        this.chars += args.length;
      }
    }
    if (!out.length) {
      this.silent += 1;
      if (this.silent % PING_EVERY === 0) out.push(["ping", { type: "ping" }]);
    }
    return out;
  }

  private closeText(): StreamEvent[] {
    if (!this.textOpen) return [];
    this.textOpen = false;
    this.index += 1;
    return [["content_block_stop", { type: "content_block_stop", index: this.index - 1 }]];
  }

  finish(): StreamEvent[] {
    const out = this.closeText();
    let called = false;
    for (const slot of [...this.calls.keys()].sort((a, b) => a - b)) {
      const call = this.calls.get(slot)!;
      if (!call.name) continue;
      called = true;
      const block = { type: "tool_use", id: call.id || toolUseId(), name: call.name, input: {} };
      out.push(["content_block_start", { type: "content_block_start", index: this.index, content_block: block }]);
      out.push([
        "content_block_delta",
        {
          type: "content_block_delta",
          index: this.index,
          delta: { type: "input_json_delta", partial_json: JSON.stringify(toolInput(call.arguments)) },
        },
      ]);
      out.push(["content_block_stop", { type: "content_block_stop", index: this.index }]);
      this.index += 1;
    }
    let stop = called ? "tool_use" : (STOP.get(this.finishReason || "") ?? "end_turn");
    if (stop === "tool_use" && !called) stop = "end_turn";
    const output = this.output ?? Math.ceil(this.chars / 3.5);
    out.push([
      "message_delta",
      { type: "message_delta", delta: { stop_reason: stop, stop_sequence: null }, usage: usage(this.input, output) },
    ]);
    out.push(["message_stop", { type: "message_stop" }]);
    return out;
  }

  /** The upstream stream broke after output began: close what is open and say so. */
  fail(e: unknown): StreamEvent[] {
    const [, body] = errorFor(e);
    return [...this.closeText(), ["error", body]];
  }
}

// -- errors -------------------------------------------------------------------------

export function errorBody(type: string, message: string): Record<string, any> {
  return { type: "error", error: { type, message } };
}

// Provider errors that mean the prompt does not fit the model
const TOO_LONG = [
  "too long", "too large", "context length", "context window", "maximum context",
  "reduce the length", "tokens per minute",
];

const tooLong = (e: unknown) =>
  e instanceof ProviderError && (e.status === 413 || TOO_LONG.some((h) => e.message.toLowerCase().includes(h)));

/** Why every provider failed, when a retry cannot change it: "auth" (every key
 * refused) or "too_long" (the prompt is too long for every model that was
 * tried). null when a provider is merely cooling down, or the failures are
 * mixed: then waiting is worth it. */
export function exhaustedKind(e: NoProvidersAvailable): "auth" | "too_long" | null {
  const errors = e.attempts.map(([, x]) => x);
  // the wording of providerStatus() in engine.ts
  if (!errors.length || e.status.some((s) => s.includes("cooling down") || s.includes("no usable model"))) return null;
  if (errors.every((x) => x instanceof AuthError)) return "auth";
  if (errors.every(tooLong)) return "too_long";
  return null;
}

/** A freelm error as an Anthropic HTTP error. Every free provider being busy is
 * 529 `overloaded_error`, which Anthropic clients wait on and retry.
 *
 * Two failures are not worth that wait, because the same request fails the same
 * way (see `exhaustedKind`): every key refused (401), and a prompt too long for
 * every model that was tried (400 "prompt is too long", which Claude Code
 * answers by compacting). */
export function errorFor(e: unknown): [number, Record<string, any>] {
  if (e instanceof InvalidRequest || e instanceof ConfigError) return [400, errorBody("invalid_request_error", e.message)];
  if (e instanceof BadRequest) return [400, errorBody("invalid_request_error", e.message)];
  if (e instanceof NoProvidersAvailable) {
    const kind = exhaustedKind(e);
    if (kind === "auth") return [401, errorBody("authentication_error", e.message)];
    if (kind === "too_long") {
      return [400, errorBody("invalid_request_error", `prompt is too long for the free models available: ${e.message}`)];
    }
    return [529, errorBody("overloaded_error", e.message)];
  }
  if (e instanceof FreeLLMError) return [500, errorBody("api_error", e.message)];
  return [500, errorBody("api_error", `internal error: ${(e as any)?.name ?? "Error"}`)];
}
