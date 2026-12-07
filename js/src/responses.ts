/** The OpenAI Responses API on top of the router.
 *
 * `freelm serve` also answers `POST /v1/responses`, the wire format the Codex
 * CLI and the OpenAI SDKs' `responses.create` speak. Like anthropic.ts this
 * module is the translation and nothing else: a Responses request becomes the
 * chat request freelm routes, and the answer (whole, or as a stream of chunks)
 * becomes a `response` object. No I/O.
 *
 * The endpoint keeps no state, so `previous_response_id` is refused: send the
 * conversation in `input`, which is what Codex does. What a free model cannot
 * do is dropped, not faked: hosted tools (web search, file search, code
 * interpreter, image generation), reasoning items and files by id. */
import { DEFAULT_MAX_OUTPUT, InvalidRequest, PING_EVERY, exhaustedKind, parseJsonLenient, randomHex, toolInput } from "./anthropic.js";
import { BadRequest, ConfigError, FreeLLMError, NoProvidersAvailable, ProviderError } from "./errors.js";
import type { ChatResponse } from "./types.js";

export { DEFAULT_MAX_OUTPUT, InvalidRequest, PING_EVERY };

/** One stream event: its `type` is also the SSE event name. */
export type ResponseEvent = Record<string, any>;
/** One entry of the tool table: [item type the client expects back, its own name, namespace]. */
export type ToolEntry = [string, string, string | null];
/** chat tool name -> the item a call to it becomes */
export type ToolTable = Map<string, ToolEntry>;

type Part = Record<string, any>;

const NAME_MAX = 64; // the function-name limit most chat providers enforce
// a custom tool takes free text: offered as a function with this one string field
const freeform = () => ({
  type: "object",
  properties: { input: { type: "string", description: "The raw text input." } },
  required: ["input"],
});
export const NO_FILE = "[A file was attached here. This endpoint cannot read files: ask for the text instead.]";

function isObject(v: unknown): v is Record<string, any> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

/** Length in code points, as Python counts it. */
const codePoints = (s: string) => [...s].length;

// -- request: Responses -> OpenAI chat ----------------------------------------------

/** Message content (a string or a list of `input_text` / `output_text` /
 * `input_image` parts) as chat content parts. */
function parts(content: unknown): Part[] {
  if (typeof content === "string") return content ? [{ type: "text", text: content }] : [];
  const out: Part[] = [];
  for (const p of Array.isArray(content) ? content : []) {
    if (!isObject(p)) continue;
    const kind = p.type;
    if (kind === "input_text" || kind === "output_text" || kind === "text") {
      if (typeof p.text === "string" && p.text) out.push({ type: "text", text: p.text });
    } else if (kind === "refusal") {
      if (typeof p.refusal === "string" && p.refusal) out.push({ type: "text", text: p.refusal });
    } else if (kind === "input_image") {
      let url = p.image_url;
      if (isObject(url)) url = url.url; // the chat shape, which some clients send here too
      if (typeof url === "string" && url) out.push({ type: "image_url", image_url: { url } }); // an image by file_id has nothing here to resolve it
    } else if (kind === "input_file") {
      out.push({ type: "text", text: NO_FILE });
    }
  }
  return out;
}

const textOf = (ps: Part[]) =>
  ps
    .filter((p) => p.type === "text")
    .map((p) => p.text)
    .join("\n\n");

/** Text-only content goes out as a plain string: every provider takes that. */
const collapse = (ps: Part[]): string | Part[] => (ps.every((p) => p.type === "text") ? textOf(ps) : ps);

/** A tool output -> [text, pictures]. On the wire it is a string, or a list of
 * content parts when the tool returned an image. */
function toolOutput(output: unknown): [string, Part[]] {
  if (typeof output === "string") return [output, []];
  if (Array.isArray(output)) {
    const ps = parts(output);
    return [textOf(ps), ps.filter((p) => p.type === "image_url")];
  }
  if (isObject(output) && typeof output.content === "string") return [output.content, []]; // older Codex builds
  return [output === null || output === undefined ? "" : JSON.stringify(output), []];
}

function chatName(name: string, namespace: string | null, taken: ToolTable): string | null {
  const joined = namespace ? `${namespace}__${name}` : name;
  for (const candidate of [joined, name]) {
    if (codePoints(candidate) <= NAME_MAX && !taken.has(candidate)) return candidate;
  }
  return null;
}

/** Responses tools -> chat tools, and the table that turns a chat tool call
 * back into the item the client expects.
 *
 * A `namespace` (Codex groups its sub-agent and MCP tools that way) is
 * flattened to `namespace__name`. A `custom` tool takes free text instead of
 * JSON, so it is offered as a function with one string field, `input`. */
function chatTools(raw: unknown): [Record<string, any>[], ToolTable] {
  const out: Record<string, any>[] = [];
  const table: ToolTable = new Map();

  const add = (kind: string, t: Record<string, any>, namespace: string | null, schema: unknown, description: unknown) => {
    if (typeof t.name !== "string" || !t.name) return;
    for (const [k, n, ns] of table.values()) {
      if (k === kind && n === t.name && ns === namespace) return; // declared twice (in `tools` and again in an additional_tools item)
    }
    const name = chatName(t.name, namespace, table);
    if (name === null) return;
    const fn: Record<string, any> = { name, parameters: isObject(schema) ? schema : { type: "object", properties: {} } };
    if (typeof description === "string" && description) fn.description = description;
    table.set(name, [kind, t.name, namespace]);
    out.push({ type: "function", function: fn });
  };

  const walk = (tools: unknown, namespace: string | null) => {
    for (const t of Array.isArray(tools) ? tools : []) {
      if (!isObject(t)) continue;
      const kind = t.type;
      if (kind === "function") {
        const fn = isObject(t.function) ? t.function : t; // the chat shape is taken too
        add("function_call", fn, namespace, fn.parameters, fn.description);
      } else if (kind === "custom") {
        let description = typeof t.description === "string" ? t.description : "";
        const fmt = t.format;
        if (isObject(fmt) && typeof fmt.definition === "string") {
          description += `\n\nThe \`input\` string must follow this ${fmt.syntax || ""} grammar:\n${fmt.definition}`;
        }
        add("custom_tool_call", t, namespace, freeform(), description.trim());
      } else if (kind === "namespace" && namespace === null && typeof t.name === "string") {
        walk(t.tools, t.name);
      }
      // anything else is a hosted tool (web_search, file_search, ...): nothing here can run it
    }
  };

  walk(raw, null);
  return [out, table];
}

function chatToolChoice(choice: unknown, table: ToolTable): string | Record<string, any> | null {
  if (choice === "auto" || choice === "none" || choice === "required") return choice;
  if (isObject(choice) && (choice.type === "function" || choice.type === "custom")) {
    const inner: Record<string, any> = isObject(choice.function) ? choice.function : {}; // the chat shape
    const wanted = typeof choice.name === "string" ? choice.name : inner.name;
    for (const [chat, [, name, namespace]] of table) {
      if (name === wanted && namespace === (choice.namespace ?? null)) return { type: "function", function: { name: chat } };
    }
  }
  return null;
}

function responseFormat(text: unknown): Record<string, any> | null {
  const fmt = isObject(text) ? text.format : null;
  if (!isObject(fmt)) return null;
  if (fmt.type === "json_object") return { type: "json_object" };
  if (fmt.type === "json_schema" && isObject(fmt.schema)) {
    const spec: Record<string, any> = { name: typeof fmt.name === "string" && fmt.name ? fmt.name : "response", schema: fmt.schema };
    if (typeof fmt.strict === "boolean") spec.strict = fmt.strict;
    return { type: "json_schema", json_schema: spec };
  }
  return null;
}

/** A Responses body -> `[messages, params, tool table]` for `chat()`.
 * `maxOutput` caps `max_output_tokens` (null or 0: no cap). */
export function toChatRequest(
  body: Record<string, any>,
  { maxOutput = DEFAULT_MAX_OUTPUT }: { maxOutput?: number | null } = {},
): [Record<string, any>[], Record<string, any>, ToolTable] {
  if (body.previous_response_id) {
    throw new InvalidRequest("previous_response_id is not supported: this endpoint keeps no state, send the conversation in `input`");
  }
  let items: unknown = body.input;
  if (typeof items === "string") items = [{ type: "message", role: "user", content: items }];
  if (!Array.isArray(items) || !items.length) throw new InvalidRequest("input: a string or a non-empty list of items is required");

  const declared: unknown[] = Array.isArray(body.tools) ? [...body.tools] : [];
  for (const it of items) {
    // tools Codex declares part-way through a conversation
    // a loop, not push(...list): spreading a very long list overflows the call stack
    if (isObject(it) && it.type === "additional_tools" && Array.isArray(it.tools)) for (const t of it.tools) declared.push(t);
  }
  const [tools, table] = chatTools(declared);
  const key = (name: string, namespace: string | null) => JSON.stringify([name, namespace]);
  const names = new Map<string, string>();
  for (const [chat, [, name, namespace]] of table) names.set(key(name, namespace), chat);

  const system: string[] = typeof body.instructions === "string" && body.instructions ? [body.instructions] : [];
  const messages: Record<string, any>[] = [];
  const pictures: Part[] = []; // from tool outputs: they ride in a user turn after the results

  const flush = () => {
    if (pictures.length) messages.push({ role: "user", content: pictures.splice(0) });
  };

  const call = (item: Record<string, any>, args: string) => {
    const name = item.name;
    if (typeof name !== "string" || !name) return;
    const ns = typeof item.namespace === "string" ? item.namespace : null;
    const tc = { id: String(item.call_id || item.id || ""), type: "function", function: { name: names.get(key(name, ns)) || name, arguments: args } };
    const last = messages[messages.length - 1];
    if (last && last.role === "assistant") (last.tool_calls ??= []).push(tc);
    else messages.push({ role: "assistant", content: null, tool_calls: [tc] });
  };

  for (const it of items) {
    if (!isObject(it)) throw new InvalidRequest("input: every item must be an object");
    const kind = it.type || ("role" in it ? "message" : null);
    if (kind === "message") {
      const role = it.role;
      const ps = parts(it.content);
      if (!ps.length) continue;
      if (role === "system" || role === "developer") {
        if (!textOf(ps)) continue;
        if (!messages.length) system.push(textOf(ps));
        else {
          // a note in the middle of the conversation; many chat templates only
          // take a system message first, so it goes in as a marked user turn
          flush();
          messages.push({ role: "user", content: `<system>\n${textOf(ps)}\n</system>` });
        }
      } else if (role === "user") {
        flush();
        const last = messages[messages.length - 1];
        if (last && last.role === "user") {
          // Codex sends its context and the prompt as two turns
          const before: Part[] = Array.isArray(last.content) ? last.content : [{ type: "text", text: last.content }];
          last.content = collapse([...before, ...ps]);
        } else messages.push({ role: "user", content: collapse(ps) });
      } else if (role === "assistant") {
        const text = textOf(ps);
        if (!text) continue;
        flush();
        const last = messages[messages.length - 1];
        if (last && last.role === "assistant" && !last.tool_calls?.length) {
          last.content = last.content ? `${last.content}\n\n${text}` : text;
        } else messages.push({ role: "assistant", content: text });
      } else {
        throw new InvalidRequest(`input: unknown role ${typeof role === "string" ? `'${role}'` : String(role)}`);
      }
    } else if (kind === "function_call") {
      flush();
      const args = it.arguments;
      call(it, typeof args === "string" && args.trim() ? args : JSON.stringify(isObject(args) ? args : {}));
    } else if (kind === "custom_tool_call") {
      flush();
      call(it, JSON.stringify({ input: typeof it.input === "string" ? it.input : "" }));
    } else if (kind === "function_call_output" || kind === "custom_tool_call_output") {
      const [text, images] = toolOutput(it.output);
      for (const image of images) pictures.push(image);
      messages.push({ role: "tool", tool_call_id: String(it.call_id || ""), content: text || "(no output)" });
    }
    // reasoning, item_reference, hosted tool calls: the other model's own, or nothing to resolve them with
  }
  flush();
  if (!messages.length) throw new InvalidRequest("input: no content to send");
  if (system.length) messages.unshift({ role: "system", content: system.join("\n\n") });

  const params: Record<string, any> = {};
  const limit = body.max_output_tokens;
  if (Number.isInteger(limit) && limit > 0) params.max_tokens = maxOutput ? Math.min(limit, maxOutput) : limit;
  for (const k of ["temperature", "top_p"]) if (typeof body[k] === "number") params[k] = body[k];
  const fmt = responseFormat(body.text);
  if (fmt) params.response_format = fmt;
  if (tools.length) {
    params.tools = tools;
    const choice = chatToolChoice(body.tool_choice, table);
    if (choice !== null && choice !== "auto") params.tool_choice = choice;
    if (body.parallel_tool_calls === false) params.parallel_tool_calls = false;
  }
  return [messages, params, table];
}

/** A character-based estimate of the request, for usage when the provider reports none. */
export function estimateTokens(body: Record<string, any>): number {
  let chars = 0;
  const stack: unknown[] = [body.instructions, body.input, body.tools];
  while (stack.length) {
    const v = stack.pop();
    if (typeof v === "string") chars += v.length;
    else if (Array.isArray(v)) for (const x of v) stack.push(x);
    else if (isObject(v)) {
      if (v.type === "input_image") {
        chars += 5000; // base64 is not text
        continue;
      }
      chars += 8;
      for (const x of Object.values(v)) stack.push(x);
    }
  }
  return Math.max(1, Math.ceil(chars / 3.5));
}

// -- response: OpenAI chat -> Responses ----------------------------------------------

const newId = (prefix: string) => prefix + randomHex(12);

function usage(inputTokens: number, outputTokens: number): Record<string, any> {
  return {
    input_tokens: inputTokens,
    input_tokens_details: { cached_tokens: 0 },
    output_tokens: outputTokens,
    output_tokens_details: { reasoning_tokens: 0 },
    total_tokens: inputTokens + outputTokens,
  };
}

/** The response object before any output. `tools` is left empty: echoing
 * Codex's 40 KB of definitions back in three stream events helps nobody. */
function skeleton(body: Record<string, any>, model: string): Record<string, any> {
  return {
    id: newId("resp_"),
    object: "response",
    created_at: Math.floor(Date.now() / 1000),
    status: "in_progress",
    background: false,
    error: null,
    incomplete_details: null,
    instructions: typeof body.instructions === "string" ? body.instructions : null,
    max_output_tokens: body.max_output_tokens ?? null,
    model,
    output: [],
    parallel_tool_calls: body.parallel_tool_calls !== false,
    previous_response_id: null,
    reasoning: { effort: null, summary: null },
    store: false,
    temperature: body.temperature ?? null,
    text: isObject(body.text) ? body.text : { format: { type: "text" } },
    tool_choice: body.tool_choice || "auto",
    tools: [],
    top_p: body.top_p ?? null,
    truncation: "disabled",
    usage: null,
    metadata: isObject(body.metadata) ? body.metadata : {},
  };
}

function messageItem(text: string, status = "completed"): Record<string, any> {
  return {
    id: newId("msg_"),
    type: "message",
    role: "assistant",
    status,
    content: [{ type: "output_text", text, annotations: [], logprobs: [] }],
  };
}

/** Are these tool arguments a complete JSON object (or none at all)? */
function whole(args: unknown): boolean {
  if (isObject(args) || typeof args !== "string" || !args.trim()) return true;
  try {
    return isObject(parseJsonLenient(args));
  } catch {
    return false;
  }
}

/** A chat tool call as the item the client declared: a `function_call`
 * (arguments as a JSON string) or a `custom_tool_call` (free text). Broken JSON
 * from a free model becomes `{}`, so the client's own validation tells the
 * model what is missing. */
function callItem(table: ToolTable, callId: string, chatToolName: string, args: unknown): Record<string, any> {
  const [kind, name, namespace] = table.get(chatToolName) ?? ["function_call", chatToolName, null];
  const input = toolInput(args);
  let item: Record<string, any>;
  if (kind === "custom_tool_call") {
    let text = typeof input.input === "string" ? input.input : "";
    if (!text && typeof args === "string" && !args.trimStart().startsWith("{")) text = args; // the model wrote the free text itself, with no JSON around it
    item = { id: newId("ctc_"), type: kind, status: "completed", call_id: callId, name, input: text };
  } else {
    item = { id: newId("fc_"), type: kind, status: "completed", call_id: callId, name, arguments: JSON.stringify(input) };
  }
  if (namespace) item.namespace = namespace;
  return item;
}

type PendingCall = { id: string; name: string; arguments: unknown };

/** The calls worth sending. When the output limit ended the answer, a call
 * whose arguments are not whole was cut in the middle: passing it on as `{}`
 * would have the client run, or reject, something the model never finished.
 * So was a free-text call with no text at all: its input is never empty. */
function uncut<T extends PendingCall>(calls: T[], finishReason: unknown, table: ToolTable): T[] {
  if (finishReason !== "length") return calls;
  const cut = (c: T): boolean => {
    const blank = !isObject(c.arguments) && !String(c.arguments ?? "").trim();
    return !whole(c.arguments) || (blank && table.get(c.name)?.[0] === "custom_tool_call");
  };
  return calls.filter((c) => !cut(c));
}

/** The response once the model stopped. It is `incomplete` when the output
 * limit cut off the text, or a tool call (`lostCall`); calls that arrived whole
 * with nothing lost are a completed answer. */
function finished(
  response: Record<string, any>,
  output: Record<string, any>[],
  finishReason: unknown,
  inputTokens: number,
  outputTokens: number,
  { lostCall = false }: { lostCall?: boolean } = {},
): Record<string, any> {
  const cut = finishReason === "length" && (lostCall || !output.some((i) => i.type !== "message"));
  const done: Record<string, any> = { ...response, output, usage: usage(inputTokens, outputTokens), status: cut ? "incomplete" : "completed" };
  if (cut) {
    done.incomplete_details = { reason: "max_output_tokens" };
    for (const item of output) if (item.type === "message") item.status = "incomplete";
  }
  return done;
}

/** A finished chat response as a `response` object. `model` echoes what the
 * client asked for; the model that answered is in the response headers. */
export function responseFromChat(
  resp: ChatResponse,
  body: Record<string, any>,
  model: string,
  table: ToolTable,
  { inputEstimate = 0 }: { inputEstimate?: number } = {},
): Record<string, any> {
  const choice = resp.choices[0];
  const msg = choice?.message;
  const output: Record<string, any>[] = [];
  if (msg && typeof msg.content === "string" && msg.content) output.push(messageItem(msg.content));
  const finish = choice?.finish_reason ?? null;
  const calls: PendingCall[] = [];
  for (const tc of Array.isArray(msg?.tool_calls) ? msg.tool_calls : []) {
    // an entry that is not a call at all is skipped
    const fn = isObject(tc) && isObject(tc.function) ? tc.function : null;
    if (fn && typeof fn.name === "string" && fn.name) calls.push({ id: String(tc.id || ""), name: fn.name, arguments: fn.arguments });
  }
  const kept = uncut(calls, finish, table);
  for (const c of kept) output.push(callItem(table, c.id || newId("call_"), c.name, c.arguments));
  return finished(
    skeleton(body, model),
    output,
    finish,
    resp.usage?.prompt_tokens || inputEstimate,
    resp.usage?.completion_tokens || 0,
    { lostCall: kept.length < calls.length },
  );
}

/** OpenAI `chat.completion.chunk` objects in, Responses stream events out.
 *
 * Text is relayed as it arrives. A tool call is held until the stream ends and
 * then sent whole, for the reasons given in anthropic.ts's MessageStream. */
export class ResponseStream {
  private response: Record<string, any>;
  private input: number;
  private output: number | null = null;
  private chars = 0;
  private seq = 0;
  private items: Record<string, any>[] = []; // finished output items
  private message: Record<string, any> | null = null; // the text item being written
  private text = "";
  private calls = new Map<number, { id: string; name: string; arguments: string }>();
  private finishReason: any = null;
  private silent = 0;

  constructor(
    body: Record<string, any>,
    model: string,
    private table: ToolTable,
    { inputEstimate = 0 }: { inputEstimate?: number } = {},
  ) {
    this.response = skeleton(body, model);
    this.input = inputEstimate;
  }

  private event(type: string, fields: Record<string, any>): ResponseEvent {
    this.seq += 1;
    return { type, sequence_number: this.seq - 1, ...fields };
  }

  start(): ResponseEvent[] {
    return [this.event("response.created", { response: this.response }), this.event("response.in_progress", { response: this.response })];
  }

  feed(chunk: Record<string, any>): ResponseEvent[] {
    const u = chunk?.usage;
    if (isObject(u)) {
      if (Number.isInteger(u.prompt_tokens) && u.prompt_tokens > 0) this.input = u.prompt_tokens;
      if (Number.isInteger(u.completion_tokens) && u.completion_tokens > 0) this.output = u.completion_tokens;
    }
    const choices = chunk?.choices;
    const choice: Record<string, any> = Array.isArray(choices) && choices.length && isObject(choices[0]) ? choices[0] : {};
    const delta: Record<string, any> = isObject(choice.delta) ? choice.delta : {};
    if (choice.finish_reason) this.finishReason = choice.finish_reason;
    const out: ResponseEvent[] = [];
    const text = delta.content;
    if (typeof text === "string" && text) {
      const index = this.items.length;
      if (this.message === null) {
        const message = (this.message = messageItem("", "in_progress"));
        out.push(this.event("response.output_item.added", { output_index: index, item: { ...message, content: [] } }));
        out.push(
          this.event("response.content_part.added", { item_id: message.id, output_index: index, content_index: 0, part: { ...message.content[0] } }),
        );
      }
      this.text += text;
      this.chars += text.length;
      out.push(
        this.event("response.output_text.delta", { item_id: this.message.id, output_index: index, content_index: 0, delta: text, logprobs: [] }),
      );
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
      // tool arguments and hidden reasoning reach nobody while they arrive: say the
      // response is still in progress, or the client decides the stream died
      this.silent += 1;
      if (this.silent % PING_EVERY === 0) out.push(this.event("response.in_progress", { response: this.response }));
    }
    return out;
  }

  private closeText(status = "completed"): ResponseEvent[] {
    const item = this.message;
    if (item === null) return [];
    const index = this.items.length;
    this.message = null;
    item.status = status;
    item.content[0].text = this.text;
    this.items.push(item);
    return [
      this.event("response.output_text.done", { item_id: item.id, output_index: index, content_index: 0, text: this.text, logprobs: [] }),
      this.event("response.content_part.done", { item_id: item.id, output_index: index, content_index: 0, part: item.content[0] }),
      this.event("response.output_item.done", { output_index: index, item }),
    ];
  }

  finish(): ResponseEvent[] {
    const calls = [...this.calls.keys()]
      .sort((a, b) => a - b)
      .map((slot) => this.calls.get(slot)!)
      .filter((call) => call.name);
    const named = uncut(calls, this.finishReason, this.table);
    const lost = named.length < calls.length;
    const cut = this.finishReason === "length" && (lost || !named.length);
    const out = this.closeText(cut ? "incomplete" : "completed");
    for (const call of named) {
      const item = callItem(this.table, call.id || newId("call_"), call.name, call.arguments);
      const index = this.items.length;
      const payload = item.type === "custom_tool_call" ? "input" : "arguments";
      out.push(this.event("response.output_item.added", { output_index: index, item: { ...item, status: "in_progress", [payload]: "" } }));
      if (payload === "arguments") {
        out.push(this.event("response.function_call_arguments.delta", { item_id: item.id, output_index: index, delta: item.arguments }));
        out.push(
          this.event("response.function_call_arguments.done", { item_id: item.id, output_index: index, name: item.name, arguments: item.arguments }),
        );
      } else {
        out.push(this.event("response.custom_tool_call_input.delta", { item_id: item.id, output_index: index, delta: item.input }));
        out.push(this.event("response.custom_tool_call_input.done", { item_id: item.id, output_index: index, input: item.input }));
      }
      out.push(this.event("response.output_item.done", { output_index: index, item }));
      this.items.push(item);
    }
    const output = this.output ?? Math.ceil(this.chars / 3.5);
    const done = finished(this.response, this.items, this.finishReason, this.input, output, { lostCall: lost });
    out.push(this.event(done.status === "incomplete" ? "response.incomplete" : "response.completed", { response: done }));
    return out;
  }

  /** The upstream stream broke after output began: close what is open and say so. */
  fail(e: unknown): ResponseEvent[] {
    const err = errorFor(e)[1].error;
    const closed = this.closeText("incomplete");
    const failed = { ...this.response, status: "failed", output: this.items, error: { code: err.code || "server_error", message: err.message } };
    return [...closed, this.event("response.failed", { response: failed })];
  }
}

// -- errors ---------------------------------------------------------------------------

export function errorBody(message: string, type: string, code: string | null = null): Record<string, any> {
  return { error: { message, type, param: null, code } };
}

/** A freelm error as an OpenAI HTTP error.
 *
 * Every free provider being busy is 503 `server_is_overloaded`, which Codex and
 * the OpenAI SDKs retry. Two failures are not worth that wait (see
 * anthropic.ts's `exhaustedKind`): every key refused is 401, and a prompt too
 * long for every model tried is 400 `context_length_exceeded`, the code Codex
 * answers by compacting the conversation. */
export function errorFor(e: unknown): [number, Record<string, any>] {
  if (e instanceof InvalidRequest || e instanceof ConfigError) return [400, errorBody(e.message, "invalid_request_error")];
  if (e instanceof BadRequest) return [400, errorBody(e.message, "invalid_request_error", "rejected_by_providers")];
  if (e instanceof NoProvidersAvailable) {
    const kind = exhaustedKind(e);
    if (kind === "auth") return [401, errorBody(e.message, "invalid_request_error", "invalid_api_key")];
    if (kind === "too_long") {
      return [
        400,
        errorBody(`The input exceeds the context window of the free models available: ${e.message}`, "invalid_request_error", "context_length_exceeded"),
      ];
    }
    return [503, errorBody(e.message, "server_error", "server_is_overloaded")];
  }
  if (e instanceof ProviderError) return [502, errorBody(e.message, "server_error", "provider_error")];
  if (e instanceof FreeLLMError) return [500, errorBody(e.message, "server_error")];
  return [500, errorBody(`internal error: ${(e as any)?.name ?? "Error"}`, "server_error")];
}
