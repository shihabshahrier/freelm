// The OpenAI Responses endpoint (POST /v1/responses) and `freelm codex`.
// Translation is tested as pure functions; the routes run on a real localhost
// socket with upstream fetch stubbed, as in messages.test.ts. Mirrors
// tests/test_responses.py one test for one test.
import { chmodSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { request } from "node:http";
import type { Server } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { main } from "../src/cli.js";
import { TOKEN_VAR, codexConfig, codexEnv, runCodex } from "../src/codex.js";
import { PROVIDER_ENV } from "../src/config.js";
import {
  AuthError,
  BadRequest,
  FreeLLM,
  Groq,
  ModelNotFound,
  NoProvidersAvailable,
  OpenRouter,
  ProviderError,
  RateLimited,
} from "../src/index.js";
import { launchPrefix } from "../src/launch.js";
import * as rc from "../src/responses.js";
import { createServer } from "../src/server.js";
import { ChatResponse, usageFrom } from "../src/types.js";
import { OK, mockFetch } from "./helpers.js";

// the CLI test replaces runCodex; every other test runs the real one
vi.mock("../src/codex.js", async (importOriginal) => {
  const real = await importOriginal<typeof import("../src/codex.js")>();
  return { ...real, runCodex: vi.fn(real.runCodex) };
});

const EXEC = {
  type: "function",
  name: "exec_command",
  description: "Run a command",
  strict: false,
  parameters: { type: "object", properties: { cmd: { type: "string" } }, required: ["cmd"] },
};
const AGENTS = {
  type: "namespace",
  name: "multi_agent_v1",
  description: "Sub-agents.",
  tools: [
    { type: "function", name: "spawn_agent", description: "Start one", parameters: { type: "object" } },
    { type: "function", name: "exec_command", description: "A clash with the top-level name", parameters: { type: "object" } },
  ],
};
const PATCH = {
  type: "custom",
  name: "apply_patch",
  description: "Edit files.",
  format: { type: "grammar", syntax: "lark", definition: "start: begin_patch hunk+ end_patch" },
};

const user = (text: string) => ({ type: "message", role: "user", content: [{ type: "input_text", text }] });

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

// -- request translation ------------------------------------------------------------

describe("request translation", () => {
  it("a plain string", () => {
    const [messages, kw, table] = rc.toChatRequest({
      model: "gpt-5",
      input: "ping",
      instructions: "Be brief.",
      max_output_tokens: 64000,
      temperature: 0.2,
      top_p: 0.9,
      reasoning: { effort: "high" },
      store: false,
    });
    expect(messages).toEqual([{ role: "system", content: "Be brief." }, { role: "user", content: "ping" }]);
    expect(kw).toEqual({ max_tokens: rc.DEFAULT_MAX_OUTPUT, temperature: 0.2, top_p: 0.9 });
    expect(table.size).toBe(0);
    expect(rc.toChatRequest({ input: "x", max_output_tokens: 50 })[1]).toEqual({ max_tokens: 50 });
    expect(rc.toChatRequest({ input: "x", max_output_tokens: 64000 }, { maxOutput: null })[1]).toEqual({ max_tokens: 64000 });
  });

  it("the way Codex opens a conversation", () => {
    // two developer messages, then its context and the prompt as two user turns
    const input: Record<string, any>[] = [
      { type: "message", role: "developer", content: [{ type: "input_text", text: "You are Codex." }] },
      { type: "message", role: "developer", content: [{ type: "input_text", text: "Skills: none." }] },
      user("<environment_context>cwd</environment_context>"),
      user("say ok"),
      { type: "reasoning", summary: [], encrypted_content: "gAAAA" },
      { type: "message", role: "assistant", content: [{ type: "output_text", text: "ok" }] },
      { type: "message", role: "developer", content: [{ type: "input_text", text: "Approvals changed." }] },
      { role: "user", content: "and again" },
    ];
    const picture = [{ type: "input_image", image_url: "data:image/png;base64,AAAA" }];
    // an item with nothing a chat model can be sent leaves no empty message behind
    input.unshift({ type: "message", role: "developer", content: picture });
    input.splice(6, 0, { type: "message", role: "assistant", content: picture });
    const [messages, kw] = rc.toChatRequest({ input });
    expect(messages).toEqual([
      { role: "system", content: "You are Codex.\n\nSkills: none." },
      { role: "user", content: "<environment_context>cwd</environment_context>\n\nsay ok" },
      { role: "assistant", content: "ok" },
      // many chat templates take a system message only first
      { role: "user", content: "<system>\nApprovals changed.\n</system>\n\nand again" },
    ]);
    expect(kw).toEqual({});
  });

  it("tool round trip", () => {
    const [messages, kw, table] = rc.toChatRequest({
      tools: [EXEC, AGENTS, PATCH, { type: "web_search", external_web_access: false }],
      tool_choice: "auto",
      parallel_tool_calls: true,
      input: [
        user("go"),
        { type: "message", role: "assistant", content: [{ type: "output_text", text: "On it." }] },
        { type: "function_call", call_id: "c1", name: "exec_command", arguments: '{"cmd": "ls"}' },
        { type: "function_call", call_id: "c2", name: "spawn_agent", namespace: "multi_agent_v1", arguments: "" },
        { type: "function_call_output", call_id: "c1", output: "a.txt" },
        {
          type: "function_call_output",
          call_id: "c2",
          output: [
            { type: "input_text", text: "started" },
            { type: "input_image", image_url: "data:image/png;base64,AAAA" },
          ],
        },
        { type: "custom_tool_call", call_id: "c3", name: "apply_patch", input: "*** Begin Patch" },
        { type: "custom_tool_call_output", call_id: "c3", output: "" },
      ],
    });
    expect(kw.tools.map((t: any) => t.function.name)).toEqual([
      "exec_command", "multi_agent_v1__spawn_agent", "multi_agent_v1__exec_command", "apply_patch",
    ]);
    expect(table.get("multi_agent_v1__spawn_agent")).toEqual(["function_call", "spawn_agent", "multi_agent_v1"]);
    expect(table.get("apply_patch")).toEqual(["custom_tool_call", "apply_patch", null]);
    const patch = kw.tools[3].function;
    expect(patch.parameters.required).toEqual(["input"]);
    expect(patch.description).toContain("start: begin_patch");
    // the defaults are not sent upstream
    expect("tool_choice" in kw).toBe(false);
    expect("parallel_tool_calls" in kw).toBe(false);
    expect(messages[1]).toEqual({
      role: "assistant",
      content: "On it.",
      tool_calls: [
        { id: "c1", type: "function", function: { name: "exec_command", arguments: '{"cmd": "ls"}' } },
        { id: "c2", type: "function", function: { name: "multi_agent_v1__spawn_agent", arguments: "{}" } },
      ],
    });
    expect(messages[2]).toEqual({ role: "tool", tool_call_id: "c1", content: "a.txt" });
    expect(messages[3]).toEqual({ role: "tool", tool_call_id: "c2", content: "started" });
    // the picture a tool returned rides in a user turn, after the results it must not split
    expect(messages[4]).toEqual({ role: "user", content: [{ type: "image_url", image_url: { url: "data:image/png;base64,AAAA" } }] });
    expect({ ...messages[5], tool_calls: parsedCalls(messages[5].tool_calls) }).toEqual({
      role: "assistant",
      content: null,
      tool_calls: [{ id: "c3", type: "function", function: { name: "apply_patch", arguments: { input: "*** Begin Patch" } } }],
    });
    expect(messages[6]).toEqual({ role: "tool", tool_call_id: "c3", content: "(no output)" });
  });

  it("tools declared later and in the chat shape", () => {
    const [messages, kw] = rc.toChatRequest({
      tools: [{ type: "function", function: { name: "a", parameters: { type: "object" } } }],
      input: [user("x"), { type: "additional_tools", role: "developer", tools: [EXEC] }],
    });
    expect(kw.tools.map((t: any) => t.function.name)).toEqual(["a", "exec_command"]);
    expect(messages).toHaveLength(1);
    // the same tool declared in both places is offered once
    const twice = { tools: [AGENTS], input: [user("x"), { type: "additional_tools", tools: [AGENTS, EXEC] }] };
    expect(rc.toChatRequest(twice)[1].tools.map((t: any) => t.function.name)).toEqual([
      "multi_agent_v1__spawn_agent", "multi_agent_v1__exec_command", "exec_command",
    ]);
    const long = { type: "namespace", name: "n".repeat(60), tools: [{ type: "function", name: "tool" }] };
    expect(rc.toChatRequest({ input: "x", tools: [long] })[1].tools.map((t: any) => t.function.name)).toEqual(["tool"]);
  });

  it.each([
    ["required", "required"],
    ["none", "none"],
    ["auto", null],
    [{ type: "function", name: "exec_command" }, { type: "function", function: { name: "exec_command" } }],
    [{ type: "function", name: "spawn_agent", namespace: "multi_agent_v1" }, { type: "function", function: { name: "multi_agent_v1__spawn_agent" } }],
    [{ type: "custom", name: "apply_patch" }, { type: "function", function: { name: "apply_patch" } }],
    [{ type: "function", function: { name: "exec_command" } }, { type: "function", function: { name: "exec_command" } }],
    [{ type: "function", name: "nope" }, null],
    [{ type: "web_search" }, null],
  ])("tool_choice %j", (choice, want) => {
    const kw = rc.toChatRequest({ input: "x", tools: [EXEC, AGENTS, PATCH], tool_choice: choice, parallel_tool_calls: false })[1];
    expect(kw.tool_choice ?? null).toEqual(want);
    expect(kw.parallel_tool_calls).toBe(false);
  });

  it("structured output and attachments", () => {
    const schema = { type: "object", properties: { ok: { type: "boolean" } } };
    const kw = rc.toChatRequest({ input: "x", text: { format: { type: "json_schema", name: "verdict", schema, strict: true } } })[1];
    expect(kw.response_format).toEqual({ type: "json_schema", json_schema: { name: "verdict", schema, strict: true } });
    expect(rc.toChatRequest({ input: "x", text: { format: { type: "json_object" } } })[1].response_format).toEqual({ type: "json_object" });
    expect("response_format" in rc.toChatRequest({ input: "x", text: { format: { type: "text" } } })[1]).toBe(false);
    const [messages] = rc.toChatRequest({
      input: [
        {
          role: "user",
          content: [
            { type: "input_text", text: "see" },
            { type: "input_image", image_url: "https://x/y.png" },
            { type: "input_image", file_id: "file_1" },
            { type: "input_file", file_id: "file_2" },
          ],
        },
      ],
    });
    expect(messages[0].content).toEqual([
      { type: "text", text: "see" },
      { type: "image_url", image_url: { url: "https://x/y.png" } },
      { type: "text", text: rc.NO_FILE },
    ]);
  });

  it.each([
    {},
    { input: [] },
    { input: 5 },
    { input: ["text"] },
    { input: [{ role: "robot", content: "x" }] },
    { input: [{ type: "reasoning", summary: [] }] },
    { input: "hi", previous_response_id: "resp_1" },
  ])("rejects what it cannot translate: %j", (body) => {
    expect(() => rc.toChatRequest(body as any)).toThrow(rc.InvalidRequest);
  });

  it("estimateTokens ignores image bytes", () => {
    const small = rc.estimateTokens({ input: "x".repeat(350) });
    expect(small).toBeGreaterThanOrEqual(90);
    expect(small).toBeLessThanOrEqual(110);
    const image = { input: [{ role: "user", content: [{ type: "input_image", image_url: "A".repeat(400000) }] }] };
    expect(rc.estimateTokens(image)).toBeLessThan(2000);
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

const CAND = { provider: { name: "groq" }, model: "m" };

describe("response translation", () => {
  it("responseFromChat: text", () => {
    const body = { model: "gpt-5", input: "x", instructions: "Be brief.", tools: [EXEC], metadata: { k: "v" } };
    const out = rc.responseFromChat(resp("hello", null, "stop", { prompt_tokens: 7, completion_tokens: 2 }), body, "gpt-5", new Map());
    expect(out.id.startsWith("resp_")).toBe(true);
    expect(out.object).toBe("response");
    expect(out.status).toBe("completed");
    expect(out.model).toBe("gpt-5");
    expect(out.instructions).toBe("Be brief.");
    expect(out.metadata).toEqual({ k: "v" });
    expect(out.tools).toEqual([]);
    expect(out.error).toBeNull();
    expect(out.incomplete_details).toBeNull();
    expect(out.output).toHaveLength(1);
    const [item] = out.output;
    expect(item.id.startsWith("msg_")).toBe(true);
    expect(item.role).toBe("assistant");
    expect(item.status).toBe("completed");
    expect(item.content).toEqual([{ type: "output_text", text: "hello", annotations: [], logprobs: [] }]);
    expect(out.usage).toEqual({
      input_tokens: 7,
      input_tokens_details: { cached_tokens: 0 },
      output_tokens: 2,
      output_tokens_details: { reasoning_tokens: 0 },
      total_tokens: 9,
    });
    expect(rc.responseFromChat(resp("x"), body, "m", new Map(), { inputEstimate: 40 }).usage.input_tokens).toBe(40);
    const cut = rc.responseFromChat(resp("half a sen", null, "length"), body, "m", new Map());
    expect(cut.status).toBe("incomplete");
    expect(cut.incomplete_details).toEqual({ reason: "max_output_tokens" });
    expect(cut.output[0].status).toBe("incomplete");
  });

  it("responseFromChat: tool calls", () => {
    const table = rc.toChatRequest({ input: "x", tools: [EXEC, AGENTS, PATCH] })[2];
    const calls = [
      { id: "call_1", type: "function", function: { name: "exec_command", arguments: '{"cmd": "ls"}' } },
      { type: "function", function: { name: "multi_agent_v1__spawn_agent", arguments: '{"task": ' } },
      { id: "call_3", type: "function", function: { name: "apply_patch", arguments: '{"input": "*** Begin Patch"}' } },
      { id: "call_4", type: "function", function: { name: "" } },
    ];
    const out = rc.responseFromChat(resp("Running.", [...calls, "not a call"], "tool_calls"), { input: "x" }, "m", table);
    expect(out.output).toHaveLength(4);
    const [message, run, spawn, patch] = out.output;
    expect(out.status).toBe("completed");
    expect(message.type).toBe("message");
    expect(run.type).toBe("function_call");
    expect(run.id.startsWith("fc_")).toBe(true);
    expect(run.call_id).toBe("call_1");
    expect(run.name).toBe("exec_command");
    expect(JSON.parse(run.arguments)).toEqual({ cmd: "ls" });
    expect("namespace" in run).toBe(false);
    // broken JSON from the model becomes {}; the namespace Codex declared comes back with the bare name
    expect(spawn.name).toBe("spawn_agent");
    expect(spawn.namespace).toBe("multi_agent_v1");
    expect(spawn.arguments).toBe("{}");
    expect(spawn.call_id.startsWith("call_")).toBe(true);
    expect(patch).toEqual({ id: patch.id, type: "custom_tool_call", status: "completed", call_id: "call_3", name: "apply_patch", input: "*** Begin Patch" });
  });

  it("a call cut off by the output limit is not passed on", () => {
    const table = rc.toChatRequest({ input: "x", tools: [EXEC, PATCH] })[2];
    const whole = { id: "c1", type: "function", function: { name: "exec_command", arguments: '{"cmd": "ls"}' } };
    const half = { id: "c2", type: "function", function: { name: "apply_patch", arguments: '{"input": "*** Beg' } };
    // every call arrived whole: the limit cost nothing
    let out = rc.responseFromChat(resp("Running.", [whole], "length"), { input: "x" }, "m", table);
    expect(out.status).toBe("completed");
    expect(out.output.map((i: any) => i.type)).toEqual(["message", "function_call"]);
    // the last one did not: sending it as {} would have the client run what the model never finished
    out = rc.responseFromChat(resp("Running.", [whole, half], "length"), { input: "x" }, "m", table);
    expect(out.status).toBe("incomplete");
    expect(out.incomplete_details).toEqual({ reason: "max_output_tokens" });
    expect(out.output.map((i: any) => [i.type, i.status])).toEqual([
      ["message", "incomplete"],
      ["function_call", "completed"],
    ]);
    const s = new rc.ResponseStream({ input: "x" }, "m", table);
    s.start();
    s.feed(chunk({ tool_calls: [{ index: 0, id: "c2", function: { name: "apply_patch", arguments: '{"input": "*** Beg' } }] }, "length"));
    const events = s.finish();
    expect(events).toHaveLength(1);
    expect(events[0].type).toBe("response.incomplete");
    expect(events[0].response.output).toEqual([]);
    // the same broken arguments on an ordinary stop are the model's mistake: {} lets the client say so
    // cut before a free-text call's first character: its input is never empty, so it is lost too
    for (const [name, status] of [["apply_patch", "incomplete"], ["exec_command", "completed"]]) {
      const bare = { id: "c3", type: "function", function: { name, arguments: "" } };
      expect(rc.responseFromChat(resp(null, [bare], "length"), { input: "x" }, "m", table).status).toBe(status);
    }
    out = rc.responseFromChat(resp(null, [half], "tool_calls"), { input: "x" }, "m", table);
    expect(out.output[0].input).toBe(""); // broken JSON is not the free text the model meant
    expect(out.status).toBe("completed");
    expect(out.output[0].type).toBe("custom_tool_call");
  });

  it("free text and multi-line arguments survive", () => {
    const table = rc.toChatRequest({ input: "x", tools: [EXEC, PATCH] })[2];
    const item = (name: string, args: string) =>
      rc.responseFromChat(resp(null, [{ id: "c", type: "function", function: { name, arguments: args } }], "tool_calls"), { input: "x" }, "m", table)
        .output[0];
    // a real newline inside a JSON string: read as written, not thrown away
    expect(JSON.parse(item("exec_command", '{"cmd": "echo a\necho b"}').arguments)).toEqual({ cmd: "echo a\necho b" });
    expect(item("apply_patch", '{"input": "*** Begin Patch\n*** End Patch"}').input).toBe("*** Begin Patch\n*** End Patch");
    // the model wrote the patch itself, with no JSON around it
    expect(item("apply_patch", "*** Begin Patch\n*** End Patch").input).toBe("*** Begin Patch\n*** End Patch");
    expect(item("apply_patch", '{"other": 1}').input).toBe("");
  });

  it("stream: text", () => {
    const s = new rc.ResponseStream({ input: "x" }, "gpt-5", new Map(), { inputEstimate: 11 });
    const events = s.start();
    for (const c of [chunk({ role: "assistant" }), chunk({ content: "Hel" }), chunk({ content: "lo" }, "stop"), { choices: [], usage: { completion_tokens: 4 } }]) {
      events.push(...s.feed(c));
    }
    events.push(...s.finish());
    expect(events.map((e) => e.type)).toEqual([
      "response.created", "response.in_progress", "response.output_item.added", "response.content_part.added",
      "response.output_text.delta", "response.output_text.delta", "response.output_text.done",
      "response.content_part.done", "response.output_item.done", "response.completed",
    ]);
    expect(events.map((e) => e.sequence_number)).toEqual([...Array(10).keys()]);
    expect(events[0].response.status).toBe("in_progress");
    expect(events[0].response.output).toEqual([]);
    const itemId = events[2].item.id;
    expect(events[2].item.content).toEqual([]);
    expect(events[2].output_index).toBe(0);
    expect(events.slice(3, 8).every((e) => e.item_id === itemId)).toBe(true);
    expect(events.slice(4, 6).map((e) => e.delta)).toEqual(["Hel", "lo"]);
    expect(events[6].text).toBe("Hello");
    const done = events[events.length - 1].response;
    expect(done.status).toBe("completed");
    expect(done.id).toBe(events[0].response.id);
    expect(done.output).toEqual([events[8].item]);
    expect(done.output[0].content[0].text).toBe("Hello");
    expect(done.usage.input_tokens).toBe(11);
    expect(done.usage.output_tokens).toBe(4);

    const cut = new rc.ResponseStream({ input: "x" }, "m", new Map());
    const last = [...cut.start(), ...cut.feed(chunk({ content: "half" }, "length")), ...cut.finish()].at(-1)!;
    expect(last.type).toBe("response.incomplete");
    expect(last.response.output[0].status).toBe("incomplete");
    expect(last.response.incomplete_details).toEqual({ reason: "max_output_tokens" });
  });

  it("stream: tool calls are sent whole", () => {
    const table = rc.toChatRequest({ input: "x", tools: [EXEC, PATCH] })[2];
    const s = new rc.ResponseStream({ input: "x" }, "m", table);
    const events = [...s.start(), ...s.feed(chunk({ content: "On it." }))];
    const held = s.feed(chunk({ tool_calls: [{ index: 0, id: "call_9", function: { name: "exec_command", arguments: '{"cmd":' } }] }));
    held.push(
      ...s.feed(
        chunk(
          {
            tool_calls: [
              { index: 0, function: { arguments: '"ls"}' } },
              { index: 1, id: "call_10", function: { name: "apply_patch", arguments: '{"input": "*** Begin"}' } },
            ],
          },
          "tool_calls",
        ),
      ),
    );
    expect(held).toEqual([]); // nothing reaches the client until the arguments are whole
    events.push(...s.finish());
    expect(events.slice(5).map((e) => e.type)).toEqual([
      "response.output_text.done", "response.content_part.done", "response.output_item.done",
      "response.output_item.added", "response.function_call_arguments.delta",
      "response.function_call_arguments.done", "response.output_item.done",
      "response.output_item.added", "response.custom_tool_call_input.delta",
      "response.custom_tool_call_input.done", "response.output_item.done", "response.completed",
    ]);
    const [added, done] = [events[8], events[11]];
    expect(added.output_index).toBe(1);
    expect(added.item.arguments).toBe("");
    expect(added.item.status).toBe("in_progress");
    expect(done.item.call_id).toBe("call_9");
    expect(JSON.parse(done.item.arguments)).toEqual({ cmd: "ls" });
    expect(events[15].item.type).toBe("custom_tool_call");
    expect(events[15].item.input).toBe("*** Begin");
    expect(events[events.length - 1].response.output.map((i: any) => i.type)).toEqual(["message", "function_call", "custom_tool_call"]);
  });

  it("stream: says it is alive while nothing can be shown", () => {
    const s = new rc.ResponseStream({ input: "x" }, "m", new Map());
    s.start();
    const quiet = Array.from({ length: rc.PING_EVERY * 2 }, () => s.feed(chunk({ reasoning_content: "hmm" }))).flat();
    expect(quiet.map((e) => e.type)).toEqual(["response.in_progress", "response.in_progress"]);
    expect(quiet[0].response.status).toBe("in_progress");
    expect(quiet.map((e) => e.sequence_number)).toEqual([2, 3]);
  });

  it("stream: reports a late failure", () => {
    const s = new rc.ResponseStream({ input: "x" }, "m", new Map());
    const events = [...s.start(), ...s.feed(chunk({ content: "par" })), ...s.fail(new ProviderError("groq", 502, "upstream died"))];
    expect(events.map((e) => e.type).slice(-4)).toEqual([
      "response.output_text.done", "response.content_part.done", "response.output_item.done", "response.failed",
    ]);
    const failed = events[events.length - 1].response;
    expect(failed.status).toBe("failed");
    expect(failed.error.code).toBe("provider_error");
    expect(failed.error.message).toContain("upstream died");
  });

  it("error mapping", () => {
    const code = (e: unknown) => {
      const [status, body] = rc.errorFor(e);
      return [status, body.error.type, body.error.code];
    };
    expect(code(new rc.InvalidRequest("bad"))).toEqual([400, "invalid_request_error", null]);
    expect(code(new BadRequest("p", 422, "nope"))).toEqual([400, "invalid_request_error", "rejected_by_providers"]);
    // every free provider busy: the code Codex waits on and retries
    expect(code(new NoProvidersAvailable([], ["groq: cooling down"]))).toEqual([503, "server_error", "server_is_overloaded"]);
    expect(code(new NoProvidersAvailable([[CAND, new RateLimited("groq", 429, "slow")]]))).toEqual([503, "server_error", "server_is_overloaded"]);
    expect(code(new ProviderError("p", 500, "boom"))).toEqual([502, "server_error", "provider_error"]);
    const [status, body] = rc.errorFor(new TypeError("secret detail"));
    expect(status).toBe(500);
    expect(body.error.message).toBe("internal error: TypeError");
  });

  it("errors a retry cannot fix are not 503", () => {
    const refused = new NoProvidersAvailable([[CAND, new AuthError("groq", 401, "bad key")]], ["groq: disabled (auth 401)"]);
    expect(rc.errorFor(refused)[0]).toBe(401);
    expect(rc.errorFor(refused)[1].error.code).toBe("invalid_api_key");
    const big = new NoProvidersAvailable([
      [CAND, new ModelNotFound("groq", 413, "Request too large ... tokens per minute")],
      [CAND, new ModelNotFound("zai", 400, "maximum context length is 8192")],
    ]);
    const [status, body] = rc.errorFor(big);
    // the code Codex answers by compacting the conversation, or by saying the thread is full
    expect(status).toBe(400);
    expect(body.error.code).toBe("context_length_exceeded");
    for (const attempts of [refused.attempts, big.attempts]) {
      expect(rc.errorFor(new NoProvidersAvailable(attempts, ["google: cooling down ~20s"]))[0]).toBe(503);
    }
    const mixed = new NoProvidersAvailable([...big.attempts, [CAND, new RateLimited("google", 429, "slow down")]]);
    expect(rc.errorFor(mixed)[0]).toBe(503);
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

/** A Responses SSE body as its events; every event's name is its own `type`. */
function events(text: string): any[] {
  return text
    .trim()
    .split("\n\n")
    .map((block) => {
      const lines = block.split("\n");
      expect(lines[0].startsWith("event: ") && lines[1].startsWith("data: ")).toBe(true);
      const data = JSON.parse(lines[1].slice(6));
      expect(data.type).toBe(lines[0].slice(7));
      return data;
    });
}

describe("the routes", () => {
  it("POST /v1/responses answers JSON", async () => {
    const calls = mockFetch(() => new Response(OK("pong", "free-x"), { status: 200 }));
    const port = await start(new FreeLLM([new OpenRouter("k", { discover: false })]));
    const r = await call(port, "/v1/responses", { model: "gpt-5.5", instructions: "Be brief.", input: "ping", max_output_tokens: 128000 });
    const body = JSON.parse(r.text);
    expect(r.status).toBe(200);
    expect(body.object).toBe("response");
    expect(body.model).toBe("gpt-5.5");
    expect(body.status).toBe("completed");
    expect(body.output[0].content[0].text).toBe("pong");
    expect(body.usage.input_tokens).toBe(3);
    expect(body.usage.total_tokens).toBe(5);
    expect(r.headers["x-freellm-provider"]).toBe("openrouter");
    const sent = calls[calls.length - 1].body;
    expect(sent.messages).toEqual([{ role: "system", content: "Be brief." }, { role: "user", content: "ping" }]);
    expect(sent.max_tokens).toBe(rc.DEFAULT_MAX_OUTPUT);
    expect(sent.model.startsWith("gpt")).toBe(false);
    expect(JSON.parse((await call(port, "/v1", undefined, {}, "GET")).text).endpoints).toContain("/v1/responses");
  });

  it("streams with a tool call", async () => {
    const sse =
      'data: {"model":"free-x","choices":[{"index":0,"delta":{"role":"assistant","content":"On it."}}]}\n\n' +
      'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_9","type":"function",' +
      '"function":{"name":"multi_agent_v1__spawn_agent","arguments":"{\\"task\\":"}}]}}]}\n\n' +
      'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"a\\"}"}}]},' +
      '"finish_reason":"tool_calls"}]}\n\n' +
      "data: [DONE]\n\n";
    const calls = mockFetch(() => new Response(sse, { status: 200 }));
    const port = await start(new FreeLLM([new OpenRouter("k", { discover: false })]));
    const r = await call(port, "/v1/responses", { model: "auto", stream: true, tools: [EXEC, AGENTS], tool_choice: "auto", input: [user("start one")] });
    expect(r.status).toBe(200);
    expect(r.headers["content-type"]).toBe("text/event-stream");
    const got = events(r.text);
    expect(got.map((e) => e.type)).toEqual([
      "response.created", "response.in_progress", "response.output_item.added", "response.content_part.added",
      "response.output_text.delta", "response.output_text.done", "response.content_part.done",
      "response.output_item.done", "response.output_item.added", "response.function_call_arguments.delta",
      "response.function_call_arguments.done", "response.output_item.done", "response.completed",
    ]);
    const item = got[11].item;
    expect(item.type).toBe("function_call");
    expect(item.call_id).toBe("call_9");
    expect(item.name).toBe("spawn_agent");
    expect(item.namespace).toBe("multi_agent_v1");
    expect(JSON.parse(item.arguments)).toEqual({ task: "a" });
    expect(got[got.length - 1].response.status).toBe("completed");
    expect(got[got.length - 1].response.output).toHaveLength(2);
    expect(r.text).not.toContain("[DONE]"); // the Responses stream ends with its last event
    const sent = calls[calls.length - 1].body;
    expect(sent.tools.map((t: any) => t.function.name)[1]).toBe("multi_agent_v1__spawn_agent");
  });

  it("errors speak OpenAI", async () => {
    mockFetch(() => new Response("slow down", { status: 429 }));
    const port = await start(new FreeLLM([new OpenRouter("k", { discover: false })]), { apiKey: "sekret" });
    const ok = { Authorization: "Bearer sekret" };

    let r = await call(port, "/v1/responses", { input: "hi" });
    expect(r.status).toBe(401);
    expect(JSON.parse(r.text).error.code).toBe("invalid_api_key");
    // every free provider busy: 503 with the code Codex retries on, before any stream begins
    for (const stream of [false, true]) {
      r = await call(port, "/v1/responses", { input: "hi", stream }, ok);
      expect(r.status).toBe(503);
      expect(JSON.parse(r.text).error.code).toBe("server_is_overloaded");
    }
    for (const bad of [{ messages: [{ role: "user", content: "hi" }] }, { input: 5 }, { input: [] }, { input: "hi", previous_response_id: "resp_1" }]) {
      r = await call(port, "/v1/responses", bad, ok);
      expect(r.status).toBe(400);
      expect(JSON.parse(r.text).error.type).toBe("invalid_request_error");
    }
    r = await call(port, "/v1/responses", { input: "hi" }, { ...ok, "Content-Type": "text/plain" });
    expect(r.status).toBe(415);
    r = await call(port, "/v1/responses/resp_123", undefined, ok, "GET"); // nothing is stored
    expect(r.status).toBe(404);
    expect(JSON.parse(r.text).error.code).toBe("not_found");
  });

  it("with tools go to a tool model", async () => {
    const calls = mockFetch((url) => {
      expect(url).toBe("https://api.groq.com/openai/v1/chat/completions");
      return new Response(OK("ok", "tool-m"), { status: 200 });
    });
    const port = await start(new FreeLLM([new Groq("k", { discover: false })]));
    for (const model of ["gpt-5.5-codex", "auto"]) {
      expect((await call(port, "/v1/responses", { model, input: "x", tools: [EXEC] })).status).toBe(200);
    }
    const toolIds = new Set(new Groq("k", { discover: false }).models.filter((m) => m.tags.includes("tools")).map((m) => m.id));
    expect(toolIds.size).toBeGreaterThan(0);
    expect(calls.length).toBeGreaterThan(0);
    expect(calls.every((c) => toolIds.has(c.body.model))).toBe(true);
  });
});

// -- freelm codex ----------------------------------------------------------------------

// A stand-in for `codex`: one Responses call to the endpoint its arguments name,
// what it saw written to FAKE_CODEX_OUT (its stdout is the terminal's, not ours to read).
const FAKE_CODEX = (node: string) => `#!${node}
const fs = require("node:fs");
const args = process.argv.slice(2);
const token = process.env.FREELM_CODEX_TOKEN;
const base = /base_url="([^"]+)"/.exec(args.join(" "))[1];
fetch(base + "/responses", {
  method: "POST",
  headers: { Authorization: "Bearer " + token, "Content-Type": "application/json" },
  body: JSON.stringify({ model: "auto", input: args[args.length - 1] }),
})
  .then((r) => r.json())
  .then((reply) => {
    fs.writeFileSync(process.env.FAKE_CODEX_OUT, JSON.stringify({ reply: reply.output[0].content[0].text, tokenInArgs: args.some((a) => a.includes(token)), args }));
    process.exit(7);
  })
  .catch((e) => {
    fs.writeFileSync(process.env.FAKE_CODEX_OUT, JSON.stringify({ failed: String(e) }));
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

describe("freelm codex", () => {
  it("codexConfig and codexEnv", () => {
    const args = codexConfig("http://127.0.0.1:9", { model: "chat:tools" });
    expect(args.filter((_, i) => i % 2 === 0)).toEqual(["-c", "-c", "-c", "-c"]);
    const values = args.filter((_, i) => i % 2 === 1);
    expect(values[0]).toBe('model_provider="freelm"');
    expect(values[2]).toBe('model="chat:tools"');
    expect(values[1]).toBe(`model_providers.freelm={name="freelm", base_url="http://127.0.0.1:9/v1", wire_api="responses", env_key="${TOKEN_VAR}"}`);
    expect(values[3]).toBe("model_context_window=100000");
    expect(codexConfig("http://x", { contextWindow: null })).toHaveLength(6);
    expect(codexConfig("http://x")[5]).toBe('model="auto"');
    // TOML strings are written the way Python's json.dumps writes them, byte for byte
    expect(codexConfig("http://x", { model: 'é "q"\n' })[5]).toBe('model="\\u00e9 \\"q\\"\\n"');
    const parent: Record<string, string> = { PATH: "/bin", OPENAI_API_KEY: "sk-real" };
    const env = codexEnv(parent, "tok");
    expect(env).toEqual({ PATH: "/bin", OPENAI_API_KEY: "sk-real", [TOKEN_VAR]: "tok" });
    expect(TOKEN_VAR in parent).toBe(false);
  });

  // the stand-in for `codex` is a shebang script
  it.skipIf(process.platform === "win32")(
    "runCodex serves the child and returns its exit code",
    async () => {
      const calls = mockFetch(() => new Response(OK("pong", "free-x"), { status: 200 }));
      const dir = mkdtempSync(join(tmpdir(), "freelm-codex-"));
      const fake = join(dir, "codex");
      writeFileSync(fake, FAKE_CODEX(process.execPath));
      chmodSync(fake, 0o755);
      process.env.FAKE_CODEX_OUT = join(dir, "seen.json");
      const log = join(dir, "requests.log");
      const err = captureStderr();
      const code = await runCodex(["exec", "hello there"], {
        providers: [new OpenRouter("k", { discover: false })],
        executable: fake,
        model: "chat:fast",
        logFile: log,
      });
      const seen = JSON.parse(readFileSync(process.env.FAKE_CODEX_OUT, "utf-8"));
      expect(code).toBe(7);
      expect(seen.reply).toBe("pong");
      expect(seen.tokenInArgs).toBe(false);
      expect(err.join("")).toContain("Codex on free models (openrouter) via http://127.0.0.1:");
      // freelm's overrides come first, so the user's own -c or -m after them wins
      expect(seen.args.slice(0, 2)).toEqual(["-c", 'model_provider="freelm"']);
      expect(seen.args.slice(-2)).toEqual(["exec", "hello there"]);
      expect(seen.args).toContain('model="chat:fast"');
      expect(calls[calls.length - 1].body.messages.at(-1).content).toBe("hello there");
      expect(readFileSync(log, "utf-8")).toContain("POST /v1/responses 200");
    },
    20_000,
  );

  it("runCodex without Codex", async () => {
    process.env.PATH = mkdtempSync(join(tmpdir(), "freelm-empty-path-"));
    delete process.env.FREELM_CODEX_BIN;
    const err = captureStderr();
    expect(await runCodex([], { providers: [new OpenRouter("k", { discover: false })] })).toBe(127);
    expect(err.join("")).toContain("Codex is not installed");
  });

  it("a Windows codex shim is started without cmd", () => {
    const dir = mkdtempSync(join(tmpdir(), "freelm-shim-"));
    const shim = join(dir, "codex.cmd");
    writeFileSync(shim, "@echo off");
    const kw = { packageName: "@openai/codex", binName: "codex", windows: true };
    // the provider overrides are arguments, and a bare .cmd cannot take them safely
    expect(launchPrefix(shim, { ...kw, withArgs: true })).toBeNull();
    const pkg = join(dir, "node_modules", "@openai", "codex");
    mkdirSync(join(pkg, "bin"), { recursive: true });
    writeFileSync(join(pkg, "bin", "codex.js"), "// entry");
    writeFileSync(join(pkg, "package.json"), JSON.stringify({ bin: { codex: "bin/codex.js" } }));
    writeFileSync(join(dir, "node.exe"), "");
    expect(launchPrefix(shim, { ...kw, withArgs: true })).toEqual([join(dir, "node.exe"), join(pkg, "bin", "codex.js")]);
    expect(launchPrefix("C:\\bin\\codex.exe", { ...kw, withArgs: true })).toEqual(["C:\\bin\\codex.exe"]);
    // Windows drops a trailing dot or space from a file name, so this is still a .cmd
    expect(launchPrefix("C:\\bin\\other.cmd. ", { ...kw, withArgs: true })).toBeNull();
  });

  it("the CLI passes unknown arguments to codex", async () => {
    const seen: Record<string, any> = {};
    const fake = async (args: string[] = [], opts: any = {}) => {
      Object.assign(seen, { args, providers: opts.providers.map((p: any) => p.name), model: opts.model, logFile: opts.logFile });
      return 3;
    };
    vi.mocked(runCodex).mockImplementation(fake);
    try {
      captureStderr();
      vi.spyOn(process.stdout, "write").mockImplementation((() => true) as any);
      for (const v of [...KEY_VARS, "FREELM_CODEX_MODEL"]) delete process.env[v];
      process.env.FREELM_KEYLESS = "0";
      process.env.GROQ_API_KEY = "k";
      expect(await main(["codex", "--model", "chat:tools", "exec", "explain this", "-m", "theirs", "--sandbox", "read-only"])).toBe(3);
      expect(seen.args).toEqual(["exec", "explain this", "-m", "theirs", "--sandbox", "read-only"]);
      expect(seen.model).toBe("chat:tools");
      expect(seen.providers).toEqual(["groq"]);
      expect(seen.logFile).toBeNull();
      expect(await main(["codex", "--", "--model", "gpt-5"])).toBe(3);
      expect(seen.args).toEqual(["--model", "gpt-5"]);
    } finally {
      vi.mocked(runCodex).mockReset();
    }
  });
});

describe("replies and requests that are not what they should be", () => {
  it("skips what is no tool call and refuses NaN in arguments", () => {
    const table = rc.toChatRequest({ input: "x", tools: [EXEC] })[2];
    const args = (text: string) =>
      rc.responseFromChat(resp(null, [{ id: "c", type: "function", function: { name: "exec_command", arguments: text } }], "tool_calls"), { input: "x" }, "m", table)
        .output[0].arguments;
    expect(rc.responseFromChat(resp("hi", 5 as any), { input: "x" }, "m", table).output.map((i: any) => i.type)).toEqual(["message"]);
    expect(args('{"x": NaN, "y": Infinity}')).toBe("{}");
    // nested deeper than any tool's arguments are
    expect(args(`{"a": ${"[".repeat(5000)}${"]".repeat(5000)}}`)).toBe("{}");
    expect(args(`{"a": ${"[".repeat(50)}${"]".repeat(50)}}`)).not.toBe("{}");
  });

  it("takes a very long tool list without overflowing the stack", () => {
    const body = { input: [{ role: "user", content: "x" }, { type: "additional_tools", tools: new Array(300000).fill(0) }] };
    expect(rc.toChatRequest(body)[0]).toEqual([{ role: "user", content: "x" }]);
  });
});
