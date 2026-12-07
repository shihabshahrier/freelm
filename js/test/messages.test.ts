// The Anthropic Messages endpoint (POST /v1/messages) and `freelm claude`.
// Translation is tested as pure functions; the routes run on a real localhost
// socket with upstream fetch stubbed, as in server.test.ts. Mirrors
// tests/test_messages.py one test for one test.
import { chmodSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { request } from "node:http";
import type { Server } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import * as ac from "../src/anthropic.js";
import { claudeCommand, claudeEnv, runClaude, stripSeparator } from "../src/claude.js";
import { main } from "../src/cli.js";
import { codexEnv } from "../src/codex.js";
import { keysNote, passKeysDefault, secretVars, withoutKeys } from "../src/launch.js";
import { PROVIDER_ENV } from "../src/config.js";
import {
  AuthError,
  BadRequest,
  FreeLLM,
  GoogleAIStudio,
  Groq,
  ModelNotFound,
  NoProvidersAvailable,
  OpenRouter,
  ProviderError,
  RateLimited,
} from "../src/index.js";
import { createServer, messagesModel } from "../src/server.js";
import { ChatResponse, usageFrom } from "../src/types.js";
import { OK, mockFetch } from "./helpers.js";

// the CLI test replaces runClaude; every other test runs the real one
vi.mock("../src/claude.js", async (importOriginal) => {
  const real = await importOriginal<typeof import("../src/claude.js")>();
  return { ...real, runClaude: vi.fn(real.runClaude) };
});

const WRITE_TOOL = {
  name: "Write",
  description: "Write a file",
  input_schema: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
};

let savedEnv: Record<string, string | undefined>;
const servers: Server[] = [];

beforeEach(() => {
  savedEnv = { ...process.env };
});

afterEach(async () => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  await Promise.all(servers.splice(0).map((s) => new Promise((r) => s.close(r))));
  for (const k of Object.keys(process.env)) if (!(k in savedEnv)) delete process.env[k];
  Object.assign(process.env, savedEnv);
});

/** JSON tool arguments as values: JSON.stringify writes no spaces, Python's json.dumps does. */
const parsedCalls = (calls: any[]) => calls.map((c) => ({ ...c, function: { ...c.function, arguments: JSON.parse(c.function.arguments) } }));

// -- request translation -------------------------------------------------------------

describe("request translation", () => {
  it("system text and limits", () => {
    const [messages, kw] = ac.toChatRequest({
      model: "claude-opus-5-5",
      max_tokens: 64000,
      temperature: 0.2,
      top_p: 0.9,
      stop_sequences: ["a", "b", "c", "d", "e"],
      system: [{ type: "text", text: "Be brief." }, { type: "text", text: "Be kind." }],
      messages: [
        { role: "user", content: "hi" },
        { role: "assistant", content: [{ type: "thinking", thinking: "..." }, { type: "text", text: "hello" }] },
        { role: "user", content: [{ type: "text", text: "one" }, { type: "text", text: "two" }] },
      ],
    });
    expect(messages).toEqual([
      { role: "system", content: "Be brief.\n\nBe kind." },
      { role: "user", content: "hi" },
      { role: "assistant", content: "hello" }, // the thinking block is dropped
      { role: "user", content: "one\n\ntwo" },
    ]);
    expect(kw).toEqual({ max_tokens: ac.DEFAULT_MAX_OUTPUT, temperature: 0.2, top_p: 0.9, stop: ["a", "b", "c", "d"] });
    expect(ac.toChatRequest({ max_tokens: 64000, messages: [{ role: "user", content: "x" }] }, { maxOutput: null })[1].max_tokens).toBe(64000);
    expect(ac.toChatRequest({ stop_sequences: [5, ""], messages: [{ role: "user", content: "x" }] })[1]).not.toHaveProperty("stop");
  });

  it("tool round trip", () => {
    const png = { type: "image", source: { type: "base64", media_type: "image/png", data: "AAAA" } };
    const [messages, kw] = ac.toChatRequest({
      max_tokens: 100,
      tools: [WRITE_TOOL, { type: "web_search_20260318", name: "web_search" }],
      tool_choice: { type: "any", disable_parallel_tool_use: true },
      messages: [
        { role: "user", content: "make it" },
        {
          role: "assistant",
          content: [
            { type: "text", text: "ok" },
            { type: "tool_use", id: "t1", name: "Write", input: { path: "a" } },
            { type: "tool_use", id: "t2", name: "Shot", input: {} },
          ],
        },
        {
          role: "user",
          content: [
            { type: "tool_result", tool_use_id: "t1", content: "boom", is_error: true },
            { type: "tool_result", tool_use_id: "t2", content: [{ type: "text", text: "see" }, png] },
            { type: "text", text: "and now?" },
          ],
        },
        { role: "assistant", content: [{ type: "tool_use", id: "t3", name: "Write", input: { path: "b" } }] },
        { role: "user", content: [{ type: "tool_result", tool_use_id: "t3", content: "" }] },
      ],
    });
    expect({ ...messages[1], tool_calls: parsedCalls(messages[1].tool_calls) }).toEqual({
      role: "assistant",
      content: "ok",
      tool_calls: [
        { id: "t1", type: "function", function: { name: "Write", arguments: { path: "a" } } },
        { id: "t2", type: "function", function: { name: "Shot", arguments: {} } },
      ],
    });
    expect(messages[1].tool_calls[1].function.arguments).toBe("{}");
    // tool results come first, right after the assistant turn that asked for them
    expect(messages[2]).toEqual({ role: "tool", tool_call_id: "t1", content: "Error: boom" });
    expect(messages[3]).toEqual({ role: "tool", tool_call_id: "t2", content: "see" });
    expect(messages[4]).toEqual({
      role: "user",
      content: [{ type: "image_url", image_url: { url: "data:image/png;base64,AAAA" } }, { type: "text", text: "and now?" }],
    });
    expect(messages[5].content).toBeNull();
    expect(messages[5].tool_calls[0].id).toBe("t3");
    expect(messages[6]).toEqual({ role: "tool", tool_call_id: "t3", content: "(no output)" });
    // only the tool the client runs itself is offered; the server tool has nothing here to run it
    expect(kw.tools).toEqual([
      { type: "function", function: { name: "Write", description: "Write a file", parameters: WRITE_TOOL.input_schema } },
    ]);
    expect(kw.tool_choice).toBe("required");
    expect(kw.parallel_tool_calls).toBe(false);
  });

  it.each([
    [{ type: "auto" }, "auto"],
    [{ type: "none" }, "none"],
    [{ type: "tool", name: "Write" }, { type: "function", function: { name: "Write" } }],
  ])("tool_choice %j", (choice, want) => {
    const [, kw] = ac.toChatRequest({ tools: [WRITE_TOOL], tool_choice: choice, messages: [{ role: "user", content: "x" }] });
    expect(kw.tool_choice).toEqual(want);
    expect("parallel_tool_calls" in kw).toBe(false);
  });

  it("documents and a mid-conversation system message", () => {
    const [messages] = ac.toChatRequest({
      messages: [
        {
          role: "user",
          content: [
            { type: "document", source: { type: "text", media_type: "text/plain", data: "the notes" } },
            { type: "document", source: { type: "base64", media_type: "application/pdf", data: "JVBERi0=" } },
          ],
        },
        { role: "system", content: "The user switched folders." },
      ],
    });
    expect(messages[0].content.startsWith("the notes\n\n[A PDF document was attached here.")).toBe(true);
    expect(messages[1]).toEqual({ role: "user", content: "<system>\nThe user switched folders.\n</system>" });
  });

  it("merges consecutive turns of one role", () => {
    // the Messages API reads them as one turn; apart, result B would follow the user's text
    const [messages] = ac.toChatRequest({
      messages: [
        { role: "user", content: "go" },
        { role: "assistant", content: [{ type: "tool_use", id: "A", name: "f", input: {} }] },
        { role: "assistant", content: [{ type: "tool_use", id: "B", name: "g", input: {} }] },
        {
          role: "user",
          content: [
            { type: "tool_result", tool_use_id: "A", content: "a" },
            { type: "text", text: "and" },
          ],
        },
        { role: "user", content: [{ type: "tool_result", tool_use_id: "B", content: "b" }] },
        { role: "user", content: "then" },
      ],
    });
    expect(messages.map((m) => m.role)).toEqual(["user", "assistant", "tool", "tool", "user"]);
    expect(messages[1].tool_calls.map((c: any) => c.id)).toEqual(["A", "B"]);
    expect(messages.slice(2, 4).map((m) => m.tool_call_id)).toEqual(["A", "B"]);
    expect(messages[4].content).toBe("and\n\nthen");
  });

  it.each([
    {},
    { messages: [] },
    { messages: "hi" },
    { messages: ["hi"] },
    { messages: [{ role: "robot", content: "x" }] },
    { messages: [{ role: "user", content: 5 }] },
    { system: "only a system prompt", messages: [{ role: "assistant", content: "" }] },
  ])("rejects what it cannot translate: %j", (body) => {
    expect(() => ac.toChatRequest(body as any)).toThrow(ac.InvalidRequest);
  });

  it("estimateTokens ignores image bytes", () => {
    const text = { messages: [{ role: "user", content: "x".repeat(3500) }] };
    const image = {
      messages: [{ role: "user", content: [{ type: "image", source: { type: "base64", media_type: "image/png", data: "A".repeat(400000) } }] }],
    };
    expect(ac.estimateTokens(text)).toBeGreaterThanOrEqual(1000);
    expect(ac.estimateTokens(text)).toBeLessThanOrEqual(1100);
    expect(ac.estimateTokens(image)).toBeLessThan(2000);
    expect(ac.estimateTokens({})).toBe(1);
  });
});

// -- response translation ------------------------------------------------------------

const resp = (content: string | null = null, toolCalls: any[] | null = null, finish = "stop", usage: any = null) =>
  new ChatResponse("x", "m", "p", [{ index: 0, finish_reason: finish, message: { role: "assistant", content, tool_calls: toolCalls } }], usageFrom(usage), 1, {});

const chunk = (delta: any = null, finish: string | null = null, usage: any = null) => {
  const c: Record<string, any> = { choices: [{ index: 0, delta: delta ?? {}, finish_reason: finish }] };
  if (usage) c.usage = usage;
  return c;
};

describe("response translation", () => {
  it("messageFromResponse: text", () => {
    const out = ac.messageFromResponse(resp("hello", null, "stop", { prompt_tokens: 7, completion_tokens: 2 }), "claude-opus-5-5");
    expect(out.id.startsWith("msg_")).toBe(true);
    expect(out.type).toBe("message");
    expect(out.role).toBe("assistant");
    expect(out.model).toBe("claude-opus-5-5");
    expect(out.content).toEqual([{ type: "text", text: "hello" }]);
    expect(out.stop_reason).toBe("end_turn");
    expect(out.stop_sequence).toBeNull();
    expect(out.usage).toEqual({ input_tokens: 7, output_tokens: 2, cache_creation_input_tokens: 0, cache_read_input_tokens: 0 });
    expect(ac.messageFromResponse(resp("cut", null, "length"), "m").stop_reason).toBe("max_tokens");
    expect(ac.messageFromResponse(resp("x"), "m", { inputEstimate: 40 }).usage.input_tokens).toBe(40);
  });

  it("messageFromResponse: tool calls", () => {
    const calls = [
      { id: "call_1", type: "function", function: { name: "Write", arguments: '{"path": "a"}' } },
      { type: "function", function: { name: "Read", arguments: '{"path": ' } }, // broken JSON, no id
      { id: "call_3", type: "function", function: { name: "" } },
    ];
    const out = ac.messageFromResponse(resp(null, calls, "stop"), "m");
    expect(out.stop_reason).toBe("tool_use"); // whatever finish_reason the provider gave
    expect(out.content[0]).toEqual({ type: "tool_use", id: "call_1", name: "Write", input: { path: "a" } });
    expect(out.content[1].name).toBe("Read");
    expect(out.content[1].input).toEqual({});
    expect(out.content[1].id.startsWith("toolu_")).toBe(true);
    expect(out.content).toHaveLength(2);
    // a raw newline inside a JSON string is read as written; an entry that is no call at all is skipped
    const odd = [{ id: "c", type: "function", function: { name: "Bash", arguments: '{"command": "a\nb"}' } }, "junk"];
    expect(ac.messageFromResponse(resp(null, odd), "m").content).toEqual([{ type: "tool_use", id: "c", name: "Bash", input: { command: "a\nb" } }]);
    // a finish_reason of tool_calls with no usable call is an ordinary end of turn
    expect(ac.messageFromResponse(resp("hm", null, "tool_calls"), "m").stop_reason).toBe("end_turn");
  });

  // TS only: JSON.parse has no strict=False, so raw control characters inside
  // strings are escaped first (Python's json.loads does this itself)
  it("escapeControlInStrings touches only raw control characters inside strings", () => {
    const raw = '{"a": "x\ny\tz", "b": "esc \\n \\" \\\\"}\n\t';
    expect(ac.escapeControlInStrings(raw)).toBe('{"a": "x\\u000ay\\u0009z", "b": "esc \\n \\" \\\\"}\n\t');
    expect(ac.parseJsonLenient(raw)).toEqual({ a: "x\ny\tz", b: 'esc \n " \\' });
    // escapes already in the string come through unchanged; so does text outside strings
    const plain = '{"cmd": "echo \\"hi\\"\\nls", "n": [1, 2]}';
    expect(ac.escapeControlInStrings(plain)).toBe(plain);
    expect(ac.parseJsonLenient(plain)).toEqual(JSON.parse(plain));
    expect(() => ac.parseJsonLenient('{"a": 1')).toThrow(SyntaxError);
    expect(ac.toolInput('{"command": "a\u0001b"}')).toEqual({ command: "a\u0001b" });
    // a control character outside a string is not JSON whitespace, as in Python
    expect(ac.escapeControlInStrings('{\u0001"a": 1}')).toBe('{\u0001"a": 1}');
    expect(() => ac.parseJsonLenient('{\u0001"a": 1}')).toThrow(SyntaxError);
  });

  it("stream: text", () => {
    const s = new ac.MessageStream("claude-opus-5-5", { inputEstimate: 11 });
    const events = s.start();
    for (const c of [
      chunk({ role: "assistant" }),
      chunk({ content: "Hel" }),
      chunk({ content: "lo" }, "stop"),
      { choices: [], usage: { prompt_tokens: 9, completion_tokens: 4 } },
    ])
      events.push(...s.feed(c));
    events.push(...s.finish());
    expect(events.map(([n]) => n)).toEqual([
      "message_start", "ping", "content_block_start", "content_block_delta",
      "content_block_delta", "content_block_stop", "message_delta", "message_stop",
    ]);
    expect(events.every(([n, d]) => d.type === n)).toBe(true);
    const start = events[0][1].message;
    expect(start.model).toBe("claude-opus-5-5");
    expect(start.content).toEqual([]);
    expect(start.usage.input_tokens).toBe(11);
    expect(events.filter(([n]) => n === "content_block_delta").map(([, d]) => d.delta.text)).toEqual(["Hel", "lo"]);
    const delta = events[events.length - 2][1];
    expect(delta.delta).toEqual({ stop_reason: "end_turn", stop_sequence: null });
    expect(delta.usage.input_tokens).toBe(9);
    expect(delta.usage.output_tokens).toBe(4);
  });

  it("stream: tool calls are sent whole", () => {
    const s = new ac.MessageStream("m");
    s.start();
    let events = s.feed(chunk({ content: "Writing." }));
    events.push(...s.feed(chunk({ tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: "Write", arguments: '{"pa' } }] })));
    events.push(...s.feed(chunk({ tool_calls: [{ index: 1, id: "call_2", function: { name: "Read", arguments: "" } }] })));
    events.push(...s.feed(chunk({ tool_calls: [{ index: 0, function: { arguments: 'th": "a"}' } }] })));
    events.push(...s.feed(chunk({ tool_calls: [{ index: 1, function: { arguments: "{oops" } }] }, "tool_calls")));
    expect(events.map(([n]) => n)).toEqual(["content_block_start", "content_block_delta"]); // nothing of the calls yet
    events = s.finish();
    expect(events.map(([n]) => n)).toEqual([
      "content_block_stop",
      "content_block_start", "content_block_delta", "content_block_stop",
      "content_block_start", "content_block_delta", "content_block_stop",
      "message_delta", "message_stop",
    ]);
    const starts = events.filter(([n]) => n === "content_block_start").map(([, d]) => d);
    expect(starts.map((d) => d.index)).toEqual([1, 2]);
    const [first, second] = starts;
    expect(first.content_block).toEqual({ type: "tool_use", id: "call_1", name: "Write", input: {} });
    const args = events.filter(([n]) => n === "content_block_delta").map(([, d]) => d.delta);
    expect(args[0].type).toBe("input_json_delta");
    expect(JSON.parse(args[0].partial_json)).toEqual({ path: "a" });
    expect(args[1].partial_json).toBe("{}"); // broken JSON -> {}
    expect(second.content_block.name).toBe("Read");
    expect(events[events.length - 2][1].delta.stop_reason).toBe("tool_use");
    expect(events[events.length - 2][1].usage.output_tokens).toBeGreaterThan(0); // estimated: no usage chunk came
  });

  it("stream: pings while silent and reports a late failure", () => {
    const s = new ac.MessageStream("m");
    s.start();
    const quiet = Array.from({ length: ac.PING_EVERY * 2 }, () => s.feed(chunk({ reasoning_content: "hmm" }))).flat();
    expect(quiet.map(([n]) => n)).toEqual(["ping", "ping"]);
    s.feed(chunk({ content: "partial" }));
    const busy = new NoProvidersAvailable([]);
    const events = s.fail(busy);
    expect(events.map(([n]) => n)).toEqual(["content_block_stop", "error"]);
    expect(events[1][1]).toEqual({ type: "error", error: { type: "overloaded_error", message: busy.message } });
  });

  it("error mapping", () => {
    expect(ac.errorFor(new ac.InvalidRequest("bad"))[0]).toBe(400);
    let [status, body] = ac.errorFor(new BadRequest("p", 400, "nope"));
    expect(status).toBe(400);
    expect(body.error.type).toBe("invalid_request_error");
    const busy = new NoProvidersAvailable([], ["groq: cooling down"]);
    [status, body] = ac.errorFor(busy);
    expect(status).toBe(529);
    expect(body).toEqual({ type: "error", error: { type: "overloaded_error", message: busy.message } });
    expect(body.error.message).toContain("groq: cooling down");
    expect(ac.errorFor(new ProviderError("p", 500, "x"))[1].error.type).toBe("api_error");
    [status, body] = ac.errorFor(new TypeError("secret detail"));
    expect(status).toBe(500);
    expect(body.error.message).toBe("internal error: TypeError");
  });

  it("errors a retry cannot fix are not 529", () => {
    const cand = { provider: { name: "groq" }, model: "m" };
    // every key refused: waiting changes nothing
    const refused = new NoProvidersAvailable([[cand, new AuthError("groq", 401, "bad key")]], ["groq: disabled (auth 401)"]);
    let [status, body] = ac.errorFor(refused);
    expect(status).toBe(401);
    expect(body.error.type).toBe("authentication_error");
    // too long for every model tried (Groq's free tier and Claude Code's opening request)
    const big = new NoProvidersAvailable([
      [cand, new ModelNotFound("groq", 413, "Request too large ... tokens per minute")],
      [cand, new ModelNotFound("zai", 400, "maximum context length is 8192")],
    ]);
    [status, body] = ac.errorFor(big);
    expect(status).toBe(400);
    expect(body.error.type).toBe("invalid_request_error");
    expect(body.error.message.startsWith("prompt is too long")).toBe(true);
    // but while another provider is only cooling down, a retry can still land
    for (const attempts of [refused.attempts, big.attempts]) {
      expect(ac.errorFor(new NoProvidersAvailable(attempts, ["google: cooling down ~20s"]))[0]).toBe(529);
    }
    const mixed = new NoProvidersAvailable([...big.attempts, [cand, new RateLimited("google", 429, "slow down")]]);
    expect(ac.errorFor(mixed)[0]).toBe(529);
    [status, body] = ac.errorFor(new TypeError("secret detail"));
    expect(status).toBe(500);
    expect(body.error.message).toBe("internal error: TypeError");
  });
});

// -- the routes ------------------------------------------------------------------------

async function start(llm: FreeLLM, opts = {}): Promise<number> {
  const s = createServer(llm, opts);
  servers.push(s);
  await new Promise<void>((r) => s.listen(0, "127.0.0.1", () => r()));
  return (s.address() as any).port;
}

function call(port: number, path: string, body?: any, headers: Record<string, string> = {}, method = "POST") {
  return new Promise<{ status: number; headers: any; text: string }>((resolve, reject) => {
    const data = body === undefined ? undefined : JSON.stringify(body);
    const req = request(
      {
        host: "127.0.0.1",
        port,
        method,
        path,
        headers: { "Content-Type": "application/json", ...(data ? { "Content-Length": Buffer.byteLength(data) } : {}), ...headers },
      },
      (res) => {
        let text = "";
        res.on("data", (c) => (text += c));
        res.on("end", () => resolve({ status: res.statusCode!, headers: res.headers, text }));
      },
    );
    req.on("error", reject);
    if (data) req.write(data);
    req.end();
  });
}

function sseEvents(text: string): [string, any][] {
  return text
    .trim()
    .split("\n\n")
    .map((block) => {
      const lines = block.split("\n");
      expect(lines[0].startsWith("event: ") && lines[1].startsWith("data: ")).toBe(true);
      return [lines[0].slice(7), JSON.parse(lines[1].slice(6))] as [string, any];
    });
}

describe("the routes", () => {
  it("POST /v1/messages answers a whole message", async () => {
    const calls = mockFetch(() => new Response(OK("pong", "free-x"), { status: 200 }));
    const port = await start(new FreeLLM([new OpenRouter("k", { discover: false })]));
    const r = await call(port, "/v1/messages?beta=true", {
      model: "claude-opus-5-5",
      max_tokens: 32000,
      system: "Be brief.",
      messages: [{ role: "user", content: "ping" }],
    });
    const body = JSON.parse(r.text);
    expect(r.status).toBe(200);
    expect(body.type).toBe("message");
    expect(body.model).toBe("claude-opus-5-5");
    expect(body.content).toEqual([{ type: "text", text: "pong" }]);
    expect(body.stop_reason).toBe("end_turn");
    expect(body.usage.input_tokens).toBe(3);
    expect(body.usage.output_tokens).toBe(2);
    expect(r.headers["x-freellm-provider"]).toBe("openrouter");
    const sent = calls[calls.length - 1].body;
    expect(sent.messages).toEqual([{ role: "system", content: "Be brief." }, { role: "user", content: "ping" }]);
    expect(sent.max_tokens).toBe(ac.DEFAULT_MAX_OUTPUT);
    expect(sent.model.startsWith("claude")).toBe(false);
  });

  it("streams a tool call", async () => {
    const sse =
      'data: {"model":"free-x","choices":[{"index":0,"delta":{"role":"assistant","content":"On it."}}]}\n\n' +
      'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_9","type":"function",' +
      '"function":{"name":"Write","arguments":"{\\"path\\":"}}]}}]}\n\n' +
      'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"a\\"}"}}]},' +
      '"finish_reason":"tool_calls"}]}\n\n' +
      "data: [DONE]\n\n";
    mockFetch(() => new Response(sse, { status: 200 }));
    const port = await start(new FreeLLM([new OpenRouter("k", { discover: false })]));
    const r = await call(port, "/v1/messages", {
      model: "claude-sonnet-5-5",
      max_tokens: 1000,
      stream: true,
      tools: [WRITE_TOOL],
      messages: [{ role: "user", content: "write a" }],
    });
    expect(r.status).toBe(200);
    expect(r.headers["content-type"]).toBe("text/event-stream");
    const events = sseEvents(r.text);
    expect(events.map(([n]) => n)).toEqual([
      "message_start", "ping", "content_block_start", "content_block_delta", "content_block_stop",
      "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop",
    ]);
    expect(events[5][1].content_block).toEqual({ type: "tool_use", id: "call_9", name: "Write", input: {} });
    expect(JSON.parse(events[6][1].delta.partial_json)).toEqual({ path: "a" });
    expect(events[8][1].delta.stop_reason).toBe("tool_use");
  });

  it("errors speak Anthropic", async () => {
    mockFetch(() => new Response("slow down", { status: 429 }));
    const port = await start(new FreeLLM([new OpenRouter("k", { discover: false })]), { apiKey: "sekret" });
    const ok = { "x-api-key": "sekret" };
    const user = { messages: [{ role: "user", content: "hi" }] };

    let r = await call(port, "/v1/messages", user);
    expect(r.status).toBe(401);
    expect(JSON.parse(r.text).error.type).toBe("authentication_error");
    // every free provider busy: 529, which Anthropic clients wait on and retry
    for (const stream of [false, true]) {
      r = await call(port, "/v1/messages", { ...user, stream }, ok);
      expect(r.status).toBe(529);
      expect(JSON.parse(r.text)).toEqual({ type: "error", error: { type: "overloaded_error", message: expect.any(String) } });
    }
    r = await call(port, "/v1/messages", { messages: [] }, { Authorization: "Bearer sekret" });
    expect(r.status).toBe(400);
    expect(JSON.parse(r.text).error.type).toBe("invalid_request_error");
    r = await call(port, "/v1/messages", undefined, ok);
    expect(r.status).toBe(400);
    expect(JSON.parse(r.text).type).toBe("error");
    // a media type a browser sends cross-origin without a preflight must not get in
    const plain = { ...ok, "Content-Type": "text/plain; charset=application/json" };
    r = await call(port, "/v1/messages", user, plain);
    expect(r.status).toBe(415);
    expect(JSON.parse(r.text).type).toBe("error");
    expect((await call(port, "/v1/chat/completions", user, plain)).status).toBe(415);
    r = await call(port, "/v1/messages", undefined, ok, "GET");
    expect(r.status).toBe(404);
    expect(JSON.parse(r.text).error.type).toBe("not_found_error");
    // the OpenAI routes keep their own error shape
    r = await call(port, "/v1/chat/completions", user);
    expect(r.status).toBe(401);
    expect(JSON.parse(r.text).error.code).toBe("invalid_api_key");
  });

  it("a client gone before the first chunk stops the upstream call", async () => {
    const signals: AbortSignal[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(
        (_u: string, init: any) =>
          new Promise((_, reject) => {
            signals.push(init.signal);
            init.signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
          }),
      ),
    );
    const port = await start(new FreeLLM([new OpenRouter("k", { discover: false })], { hedge: false }));
    const until = async (done: () => boolean) => {
      for (let i = 0; i < 500 && !done(); i++) await new Promise((r) => setTimeout(r, 10));
      expect(done()).toBe(true);
    };
    for (const path of ["/v1/messages", "/v1/chat/completions"]) {
      const data = JSON.stringify({ model: "auto", stream: true, messages: [{ role: "user", content: "hi" }] });
      const seen = signals.length;
      const req = request({
        host: "127.0.0.1",
        port,
        method: "POST",
        path,
        headers: { "Content-Type": "application/json", "Content-Length": Buffer.byteLength(data) },
      });
      req.on("error", () => {});
      req.end(data);
      await until(() => signals.length > seen);
      req.destroy();
      await until(() => signals.slice(seen).every((s) => s.aborted));
    }
    expect((await call(port, "/health", undefined, {}, "GET")).status).toBe(200); // and the server is still up
  });

  it("count_tokens", async () => {
    const port = await start(new FreeLLM([new OpenRouter("k", { discover: false })]));
    const r = await call(port, "/v1/messages/count_tokens?beta=true", {
      model: "claude-opus-5-5",
      tools: [WRITE_TOOL],
      messages: [{ role: "user", content: "x".repeat(700) }],
    });
    expect(r.status).toBe(200);
    expect(Object.keys(JSON.parse(r.text))).toEqual(["input_tokens"]);
    expect(JSON.parse(r.text).input_tokens).toBeGreaterThanOrEqual(200);
    expect(JSON.parse(r.text).input_tokens).toBeLessThanOrEqual(400);
  });

  it("model mapping", () => {
    const llm = new FreeLLM([new Groq("k", { discover: false })]);
    const pick = (m: unknown, tools: boolean) => messagesModel(llm, m, tools);
    expect(pick("claude-opus-5-5", true)).toBe("chat:tools");
    expect(pick("claude-opus-5-5", false)).toBe("auto");
    expect(pick("claude-haiku-5-5", false)).toBe("chat:fast");
    expect(pick("claude-haiku-5-5", true)).toBe("chat:tools");
    expect(pick("chat:fast", true)).toBe("chat:fast"); // an alias the caller chose is kept
    expect(pick("auto", true)).toBe("chat:tools"); // but plain `auto` must be able to call tools
    expect(pick("vision", false)).toBe("vision");
    expect(pick("openai/gpt-oss-120b", true)).toBe("openai/gpt-oss-120b"); // a model a provider lists
    expect(pick(null, false)).toBe("auto");
    expect(messagesModel(llm, "claude-opus-5-5", true, null)).toBe("claude-opus-5-5");
  });
});

// -- Gemini: a tool call without its thought signature ---------------------------------

describe("Gemini thought signatures", () => {
  it("signs unsigned tool calls", () => {
    const signed = {
      id: "c0",
      type: "function",
      function: { name: "f", arguments: "{}" },
      extra_content: { google: { thought_signature: "REAL" } },
    };
    const plain = { id: "c1", type: "function", function: { name: "f", arguments: "{}" } };
    const second = { id: "c2", type: "function", function: { name: "g", arguments: "{}" } };
    const body = {
      model: "gemini-x",
      messages: [
        { role: "user", content: "go" },
        { role: "assistant", content: null, tool_calls: [signed] },
        { role: "tool", tool_call_id: "c0", content: "ok" },
        { role: "assistant", content: null, tool_calls: [plain, second] },
        { role: "tool", tool_call_id: "c1", content: "ok" },
      ],
    };
    const before = JSON.stringify(body);
    const out = new GoogleAIStudio("k").adaptPayload(body);
    expect(JSON.stringify(body)).toBe(before); // the caller's messages are not touched
    expect(out.messages[1].tool_calls).toEqual([signed]);
    const fixed = out.messages[3].tool_calls;
    expect(fixed[0].extra_content).toEqual({ google: { thought_signature: "skip_thought_signature_validator" } });
    expect(fixed[1]).toEqual(second); // only the first call of a turn carries one
    const untouched = { model: "gemini-x", messages: [{ role: "user", content: "hi" }] };
    expect(new GoogleAIStudio("k").adaptPayload(untouched)).toBe(untouched);
  });

  it("tool history reaches Gemini signed", async () => {
    const calls = mockFetch(() => new Response(OK("done", "gemini-x"), { status: 200 }));
    const port = await start(new FreeLLM([new GoogleAIStudio("k")]));
    const r = await call(port, "/v1/messages", {
      model: "claude-opus-5-5",
      tools: [WRITE_TOOL],
      messages: [
        { role: "user", content: "write a" },
        { role: "assistant", content: [{ type: "tool_use", id: "t1", name: "Write", input: { path: "a" } }] },
        { role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content: "written" }] },
      ],
    });
    expect(r.status).toBe(200);
    const toolCall = calls[calls.length - 1].body.messages[1].tool_calls[0];
    expect(toolCall.extra_content.google.thought_signature).toBe("skip_thought_signature_validator");
  });
});

// -- freelm claude -----------------------------------------------------------------------

// A stand-in for `claude`: one Messages call to the endpoint it was given, the
// reply written to FAKE_CLAUDE_OUT (its stdout is the terminal's, not ours to read).
const FAKE_CLAUDE = (node: string) => `#!${node}
const fs = require("node:fs");
fetch(process.env.ANTHROPIC_BASE_URL + "/v1/messages?beta=true", {
  method: "POST",
  headers: { Authorization: "Bearer " + process.env.ANTHROPIC_AUTH_TOKEN, "Content-Type": "application/json" },
  body: JSON.stringify({ model: "claude-opus-5-5", max_tokens: 50, messages: [{ role: "user", content: process.argv.slice(2).join(" ") }] }),
})
  .then((r) => r.json())
  .then((reply) => {
    fs.writeFileSync(process.env.FAKE_CLAUDE_OUT, "REPLY " + reply.content[0].text + " KEY " + (process.env.ANTHROPIC_API_KEY ?? "none") + " GROQ " + (process.env.GROQ_API_KEY ?? "none"));
    process.exit(7);
  })
  .catch((e) => {
    fs.writeFileSync(process.env.FAKE_CLAUDE_OUT, "FAILED " + e);
    process.exit(1);
  });
`;

const captureStderr = () => {
  const err: string[] = [];
  vi.spyOn(process.stderr, "write").mockImplementation(((s: any) => (err.push(String(s)), true)) as any);
  return err;
};

// every variable fromEnv() reads, so a developer's real env can't leak into a test
const KEY_VARS = PROVIDER_ENV.flatMap((s) => [...s.keyVars, ...Object.values(s.optionVars ?? {}).flat()]);

describe("freelm claude", () => {
  it("claudeEnv", () => {
    const parent = {
      PATH: "/bin",
      ANTHROPIC_API_KEY: "sk-ant-real",
      CLAUDE_CODE_USE_BEDROCK: "1",
      ANTHROPIC_MODEL: "opus",
      ANTHROPIC_DEFAULT_HAIKU_MODEL: "haiku",
      CLAUDE_CODE_MAX_OUTPUT_TOKENS: "4000",
    };
    const env = claudeEnv(parent, "http://127.0.0.1:9", "tok");
    expect(env.ANTHROPIC_BASE_URL).toBe("http://127.0.0.1:9");
    expect(env.ANTHROPIC_AUTH_TOKEN).toBe("tok");
    expect(env.PATH).toBe("/bin");
    for (const gone of ["ANTHROPIC_API_KEY", "CLAUDE_CODE_USE_BEDROCK", "ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL"]) {
      expect(gone in env).toBe(false);
    }
    expect(env.CLAUDE_CODE_MAX_OUTPUT_TOKENS).toBe("4000"); // the user's own value wins
    expect(env.CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC).toBe("1");
    expect(env.DISABLE_PROMPT_CACHING).toBe("1");
    expect(parent.ANTHROPIC_API_KEY).toBe("sk-ant-real"); // the parent's environment is left alone

    const pinned = claudeEnv({}, "http://x", "t", { model: "chat:tools" });
    expect(pinned.ANTHROPIC_MODEL).toBe("chat:tools");
    expect(pinned.ANTHROPIC_DEFAULT_OPUS_MODEL).toBe("chat:tools");
    expect(pinned.ANTHROPIC_DEFAULT_HAIKU_MODEL).toBe("chat:tools");
    expect(claudeEnv({}, "http://x", "t", { model: "a", fastModel: "b" }).ANTHROPIC_DEFAULT_HAIKU_MODEL).toBe("b");
    const fastOnly = claudeEnv({}, "http://x", "t", { fastModel: "b" });
    expect(fastOnly.ANTHROPIC_DEFAULT_HAIKU_MODEL).toBe("b");
    expect("ANTHROPIC_MODEL" in fastOnly).toBe(false);
  });

  it("the provider keys stay with freelm", () => {
    const parent = {
      PATH: "/bin",
      GEMINI_API_KEY: "g",
      FREELM_GROQ_KEYS: "a,b",
      CO_API_KEY: "c",
      FREELM_SERVER_KEY: "s",
      CLOUDFLARE_ACCOUNT_ID: "0".repeat(32),
      OPENAI_API_KEY: "sk-own",
      UNSET: undefined,
    };
    const kept = { PATH: "/bin", CLOUDFLARE_ACCOUNT_ID: "0".repeat(32), OPENAI_API_KEY: "sk-own" };
    expect(withoutKeys(parent)).toEqual(kept);
    expect(parent.GEMINI_API_KEY).toBe("g");
    expect(withoutKeys(parent, true)).toEqual({ ...kept, GEMINI_API_KEY: "g", FREELM_GROQ_KEYS: "a,b", CO_API_KEY: "c", FREELM_SERVER_KEY: "s" });
    for (const name of ["OPENROUTER_API_KEY", "NVIDIA_API_KEY", "ZAI_API_KEY", "REQUESTY_API_KEY", "KILO_API_KEY", "CLOUDFLARE_API_TOKEN"]) {
      expect(secretVars()).toContain(name);
    }
    const env = claudeEnv(parent, "http://x", "t");
    expect("GEMINI_API_KEY" in env || "FREELM_SERVER_KEY" in env).toBe(false);
    expect(env.OPENAI_API_KEY).toBe("sk-own");
    expect(claudeEnv(parent, "http://x", "t", { passKeys: true }).GEMINI_API_KEY).toBe("g");
    expect("CO_API_KEY" in codexEnv(parent, "t")).toBe(false);
    expect(codexEnv(parent, "t", { passKeys: true }).CO_API_KEY).toBe("c");
    expect(keysNote(parent)).toBe(
      "; kept out of its environment (--pass-keys hands them on): CO_API_KEY, FREELM_GROQ_KEYS, FREELM_SERVER_KEY, GEMINI_API_KEY",
    );
    // a blank variable (a copied .env.example) is removed too, and not announced
    expect(withoutKeys({ GROQ_API_KEY: "" })).toEqual({});
    expect(keysNote({ GROQ_API_KEY: "", PATH: "/bin" })).toBe("");
    // Windows variable names are case-insensitive
    const platform = Object.getOwnPropertyDescriptor(process, "platform")!;
    Object.defineProperty(process, "platform", { value: "win32" });
    try {
      expect(withoutKeys({ groq_api_key: "x", Path: "p" })).toEqual({ Path: "p" });
      expect(keysNote({ groq_api_key: "x" })).toContain(": groq_api_key");
    } finally {
      Object.defineProperty(process, "platform", platform);
    }
    expect(withoutKeys({ groq_api_key: "x" })).toEqual({ groq_api_key: "x" }); // elsewhere it is another variable
    expect(keysNote(parent, true)).toBe("");
    expect(keysNote({ PATH: "/bin" })).toBe("");
    delete process.env.FREELM_PASS_KEYS;
    expect(passKeysDefault()).toBe(false);
    process.env.FREELM_PASS_KEYS = "Yes";
    expect(passKeysDefault()).toBe(true);
  });

  // the stand-in for `claude` is a shebang script
  it.skipIf(process.platform === "win32")(
    "runClaude serves the child and returns its exit code",
    async () => {
      const calls = mockFetch(() => new Response(OK("pong", "free-x"), { status: 200 }));
      const dir = mkdtempSync(join(tmpdir(), "freelm-claude-"));
      const fake = join(dir, "claude");
      writeFileSync(fake, FAKE_CLAUDE(process.execPath));
      chmodSync(fake, 0o755);
      process.env.FAKE_CLAUDE_OUT = join(dir, "reply.txt");
      process.env.ANTHROPIC_API_KEY = "sk-ant-real";
      process.env.GROQ_API_KEY = "gsk-mine";
      delete process.env.FREELM_PASS_KEYS;
      const log = join(dir, "requests.log");
      const err = captureStderr();
      const sigint = process.listenerCount("SIGINT");
      const code = await runClaude(["-p", "hello there"], {
        providers: [new OpenRouter("k", { discover: false })],
        executable: fake,
        logFile: log,
      });
      // the provider key stayed with freelm
      expect(readFileSync(process.env.FAKE_CLAUDE_OUT, "utf-8")).toContain("REPLY pong KEY none GROQ none");
      expect(code).toBe(7);
      expect(err.join("")).toContain("Claude Code on free models (openrouter) via http://127.0.0.1:");
      expect(err.join("")).toContain("kept out of its environment (--pass-keys hands them on)");
      err.length = 0;
      const again = await runClaude(["-p", "hello there"], {
        providers: [new OpenRouter("k", { discover: false })],
        executable: fake,
        passKeys: true,
      });
      expect(again).toBe(7);
      expect(readFileSync(process.env.FAKE_CLAUDE_OUT, "utf-8")).toContain("KEY none GROQ gsk-mine");
      expect(err.join("")).not.toContain("kept out");
      expect(calls[calls.length - 1].body.messages.at(-1).content).toBe("-p hello there");
      expect(readFileSync(log, "utf-8")).toContain("POST /v1/messages 200");
      expect(process.listenerCount("SIGINT")).toBe(sigint); // Ctrl+C goes back to freelm once the child is gone
    },
    20_000,
  );

  it("runClaude without Claude Code", async () => {
    process.env.PATH = mkdtempSync(join(tmpdir(), "freelm-empty-path-"));
    delete process.env.FREELM_CLAUDE_BIN;
    const err = captureStderr();
    expect(await runClaude([], { providers: [new OpenRouter("k", { discover: false })] })).toBe(127);
    expect(err.join("")).toContain("Claude Code is not installed");
  });

  it.skipIf(process.platform === "win32")(
    "runClaude passes SIGTERM to the child",
    async () => {
      const dir = mkdtempSync(join(tmpdir(), "freelm-claude-"));
      const fake = join(dir, "claude");
      writeFileSync(fake, `#!${process.execPath}\nsetTimeout(() => {}, 60_000);\n`);
      chmodSync(fake, 0o755);
      captureStderr();
      const before = process.listenerCount("SIGTERM");
      const running = runClaude([], { providers: [new OpenRouter("k", { discover: false })], executable: fake });
      // the signal goes out only once the relay is in place: without it this worker would die
      while (process.listenerCount("SIGTERM") === before) await new Promise((r) => setTimeout(r, 10));
      process.kill(process.pid, "SIGTERM");
      expect(await running).toBe(143); // the child was ended, not left running against a dead endpoint
      expect(process.listenerCount("SIGTERM")).toBe(before);
    },
    20_000,
  );

  it("a Windows .cmd shim is never given arguments", () => {
    const dir = mkdtempSync(join(tmpdir(), "freelm-shim-"));
    const shim = join(dir, "claude.cmd");
    writeFileSync(shim, "@echo off");
    const risky = ["-p", 'fix "a & b" %PATH%'];
    expect(claudeCommand("/usr/bin/claude", risky, { windows: false })).toEqual(["/usr/bin/claude", ...risky]);
    expect(claudeCommand("C:\\bin\\claude.exe", risky, { windows: true })).toEqual(["C:\\bin\\claude.exe", ...risky]);
    // a shim with nothing known behind it: fine bare, refused with arguments
    expect(claudeCommand(shim, [], { windows: true })).toEqual([shim]);
    expect(claudeCommand(shim, risky, { windows: true })).toBeNull();
    // npm's shim: the script it points at is started with node, no cmd.exe in between
    const pkg = join(dir, "node_modules", "@anthropic-ai", "claude-code");
    mkdirSync(pkg, { recursive: true });
    writeFileSync(join(pkg, "cli.js"), "// entry");
    writeFileSync(join(pkg, "package.json"), JSON.stringify({ bin: { claude: "cli.js" } }));
    writeFileSync(join(dir, "node.exe"), "");
    expect(claudeCommand(shim, risky, { windows: true })).toEqual([join(dir, "node.exe"), join(pkg, "cli.js"), ...risky]);
    rmSync(join(dir, "node.exe")); // no node.exe beside the shim: the node running freelm
    expect(claudeCommand(shim, risky, { windows: true })).toEqual([process.execPath, join(pkg, "cli.js"), ...risky]);
    writeFileSync(join(pkg, "package.json"), JSON.stringify({ bin: "missing.js" }));
    expect(claudeCommand(shim, risky, { windows: true })).toBeNull();
  });

  it("the separator is dropped wherever it stands", () => {
    expect(stripSeparator(["--", "--model", "opus"])).toEqual(["--model", "opus"]);
    expect(stripSeparator(["-p", "hi", "--", "--model", "x"])).toEqual(["-p", "hi", "--model", "x"]);
    expect(stripSeparator(["--", "-p", "--", "-odd prompt"])).toEqual(["-p", "--", "-odd prompt"]);
    expect(stripSeparator(["-p", "hi"])).toEqual(["-p", "hi"]);
  });

  it("the CLI passes unknown arguments to claude", async () => {
    const seen: Record<string, any> = {};
    const fake = async (args: string[] = [], opts: any = {}) => {
      Object.assign(seen, { args, providers: opts.providers.map((p: any) => p.name), model: opts.model, fastModel: opts.fastModel });
      return 3;
    };
    vi.mocked(runClaude).mockImplementation(fake);
    try {
      captureStderr();
      vi.spyOn(process.stdout, "write").mockImplementation((() => true) as any);
      for (const v of [...KEY_VARS, "FREELM_CLAUDE_MODEL", "FREELM_CLAUDE_FAST_MODEL"]) delete process.env[v];
      process.env.FREELM_KEYLESS = "0";
      process.env.GROQ_API_KEY = "k";
      expect(await main(["claude", "--model", "chat:tools", "-p", "explain this", "--max-turns", "3"])).toBe(3);
      expect(seen.args).toEqual(["-p", "explain this", "--max-turns", "3"]);
      expect(seen.model).toBe("chat:tools");
      expect(seen.fastModel).toBeNull();
      expect(seen.providers).toEqual(["groq"]);
      expect(await main(["claude", "--", "--model", "opus"])).toBe(3);
      expect(seen.args).toEqual(["--model", "opus"]);
      // argparse's forms, which the TS parser reproduces by hand
      expect(await main(["claude", "-p", "--fast-model=fast", "hi", "--", "--port", "1"])).toBe(3);
      expect(seen.args).toEqual(["-p", "hi", "--port", "1"]);
      expect(seen.fastModel).toBe("fast");
      expect(await main(["claude", "--model"])).toBe(2);
      expect(await main(["claude", "--pass-keys=1"])).toBe(2); // a flag takes no value, as in the Python CLI
      expect(await main(["health", "--bogus"])).toBe(2);
    } finally {
      vi.mocked(runClaude).mockReset();
    }
  });
});
