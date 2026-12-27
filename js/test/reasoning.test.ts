// `reasoning: false`: ask the model not to think. Each provider says it in its
// own request fields; a model that refuses them is asked again without.
import { request } from "node:http";
import type { Server } from "node:http";
import { afterEach, expect, it, vi } from "vitest";
import { main } from "../src/cli.js";
import { runClaude } from "../src/claude.js";
import { runCodex } from "../src/codex.js";
import * as engine from "../src/engine.js";
import {
  BadRequest,
  Cohere,
  ConfigError,
  FreeLLM,
  FreeLLMError,
  GoogleAIStudio,
  Groq,
  Kilo,
  modelSpec,
  NIM,
  OpenRouter,
  Provider,
  Requesty,
  toSpecs,
  ZAI,
} from "../src/index.js";
import { createServer, serve } from "../src/server.js";
import { buildPayload, buildRequest } from "../src/types.js";
import { collect, mockFetch, OK, sse } from "./helpers.js";

vi.mock("../src/claude.js", async (importOriginal) => ({ ...(await importOriginal<any>()), runClaude: vi.fn(async () => 0) }));
vi.mock("../src/codex.js", async (importOriginal) => ({ ...(await importOriginal<any>()), runCodex: vi.fn(async () => 0) }));
vi.mock("../src/server.js", async (importOriginal) => ({
  ...(await importOriginal<any>()),
  serve: vi.fn(async () => ({ close: (done: () => void) => done() })),
}));

const servers: Server[] = [];
afterEach(async () => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  delete process.env.FREELM_REASONING;
  delete process.env.OPENROUTER_API_KEY;
  delete process.env.FREELM_KEYLESS;
  await Promise.all(servers.splice(0).map((s) => new Promise((r) => s.close(r))));
});

const OFF = { reasoning_effort: "none" };
const LOW = { reasoning_effort: "low" };
const MANDATORY = () =>
  new Response(JSON.stringify({ error: { message: "Reasoning is mandatory for this endpoint and cannot be disabled." } }), { status: 400 });
const SSE_OK = 'data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n';
const ok = (content = "ok") => new Response(OK(content), { status: 200 });

/** A provider with a thinking-off switch and a fallback for it. */
class Switchable extends Provider {
  options: Record<string, any>[] = [OFF, LOW];
  reasoningOff(_modelId: string): Record<string, any>[] {
    return [...this.options];
  }
}

const opts = (name: string) => ({ name, baseUrl: `https://${name}.test/v1`, models: [modelSpec("m", ["chat", "reasoning"])], rpm: null });
const prov = (name = "sw") => new Switchable(`k-${name}`, opts(name));
const plain = (name = "plain") => new Provider(`k-${name}`, opts(name));

/** Answers in order; the last one repeats. */
function answers(...list: Array<() => Response>) {
  let i = 0;
  return mockFetch(() => list[Math.min(i++, list.length - 1)]());
}

// -- the request ----------------------------------------------------------------------

it("reasoning: false is a switch and never goes upstream as a boolean", () => {
  const req = buildRequest("hi", "auto", { reasoning: false });
  expect(req.reasoningOff).toBe(true);
  expect("reasoning" in req.params).toBe(false);
  expect("reasoning" in buildPayload(req, "m")).toBe(false);
  const on = buildRequest("hi", "auto", { reasoning: true }); // true = let it think: the default, nothing to send
  expect(on.reasoningOff).toBe(false);
  expect("reasoning" in on.params).toBe(false);
});

it("the client default applies unless the call says otherwise", () => {
  expect(buildRequest("hi", "auto", {}, false).reasoningOff).toBe(true);
  expect(buildRequest("hi", "auto", {}, null).reasoningOff).toBe(false);
  expect(buildRequest("hi", "auto", {}).reasoningOff).toBe(false);
  expect(buildRequest("hi", "auto", {}, true).reasoningOff).toBe(false);
  expect(buildRequest("hi", "auto", { reasoning: true }, false).reasoningOff).toBe(false); // this call thinks
  expect(buildRequest("hi", "auto", { reasoning: false }, true).reasoningOff).toBe(true);
  // an option left undefined is not a field the caller set
  expect(buildRequest("hi", "auto", { reasoning_effort: undefined, thinking: null }, false).reasoningOff).toBe(true);
});

it("a call that steers reasoning by hand is sent as written", () => {
  const own: Record<string, any>[] = [
    { reasoning_effort: "high" },
    { reasoning: { effort: "high" } },
    { thinking: { type: "enabled", budget_tokens: 2000 } },
    { include_reasoning: true },
  ];
  for (const o of own) {
    const withSwitch = "reasoning" in o ? { ...o } : { ...o, reasoning: false };
    for (const [params, dflt] of [[{ ...o }, false], [withSwitch, null]] as Array<[Record<string, any>, boolean | null]>) {
      const req = buildRequest("hi", "auto", params, dflt);
      expect(req.reasoningOff).toBe(false);
      const body = buildPayload(req, "m");
      for (const [k, v] of Object.entries(o)) expect(body[k]).toEqual(v);
    }
  }
});

it("the switch leaves the small-cap tiebreak alone", () => {
  expect(engine.avoidReasoning(buildRequest("hi", "auto", { reasoning: false, max_tokens: 100 }))).toBe(true);
  expect(engine.avoidReasoning(buildRequest("hi", "auto", { reasoning: false }))).toBe(false);
  expect(engine.avoidReasoning(buildRequest("hi", "auto", { reasoning: { effort: "low" }, max_tokens: 100 }))).toBe(false);
});

it("the client option is validated", () => {
  expect(() => new FreeLLM([prov()], { reasoning: "off" as any })).toThrow(ConfigError);
  expect(new FreeLLM([prov()], { reasoning: false }).reasoning).toBe(false);
  expect(new FreeLLM([prov()]).reasoning).toBeNull();
});

// -- what each provider sends (every entry was seen working against the live API, 2026-12-27) ---

it("the base provider knows no switch", () => {
  const p = plain();
  expect(p.reasoningOff("m")).toEqual([]);
  expect(p.offFields("m")).toEqual({});
});

it("OpenRouter disables, and knows models that cannot stop", () => {
  const p = new OpenRouter("k", { discover: false });
  expect(p.offFields("nvidia/nemotron-3.5-lightning:free")).toEqual({ reasoning: { enabled: false } });
  expect(p.offFields("openrouter/free")).toEqual({ reasoning: { enabled: false } });
  expect(p.offFields("some/unlisted-model:free")).toEqual({ reasoning: { enabled: false } });
  // flint is marked mandatory in the catalog: `enabled: false` is a 400 there
  expect(p.offFields("recursive/flint-v1.1:free")).toEqual({ reasoning: { effort: "low" } });
  expect(p.reasoningOff("nvidia/nemotron-3.5-lightning:free")[1]).toEqual({ reasoning: { effort: "low" } });
});

it("discovery marks models whose reasoning is mandatory", () => {
  const free = { prompt: "0", completion: "0" };
  const data = [
    { id: "a/locked:free", context_length: 8192, supported_parameters: ["reasoning"], pricing: free, reasoning: { mandatory: true } },
    { id: "a/open:free", context_length: 8192, supported_parameters: ["reasoning"], pricing: free, reasoning: { mandatory: false } },
    { id: "a/silent:free", context_length: 8192, pricing: free },
  ];
  const specs = toSpecs(data, true);
  const tags = Object.fromEntries(specs.map((s) => [s.id, s.tags]));
  expect(tags["a/locked:free"]).toContain("always-reasoning");
  expect(tags["a/open:free"]).not.toContain("always-reasoning");
  expect(tags["a/silent:free"]).not.toContain("always-reasoning");
  const p = new OpenRouter("k", { discover: false, models: specs });
  expect(p.offFields("a/locked:free")).toEqual({ reasoning: { effort: "low" } });
  expect(p.offFields("a/open:free")).toEqual({ reasoning: { enabled: false } });
});

it("the other providers", () => {
  expect(new Kilo().offFields("nvidia/nemotron-3.5-lightning:free")).toEqual({ reasoning: { enabled: false } });
  expect(new Requesty("k", { discover: false }).offFields("nvidia/nemotron-3.5-lightning-30b-a3b")).toEqual(OFF);
  const z = new ZAI("k");
  for (const m of z.models) expect(z.offFields(m.id)).toEqual({ thinking: { type: "disabled" } }); // tagged or not: all think
  const g = new Groq("k", { discover: false });
  expect(g.offFields("openai/gpt-oss-120b")).toEqual(LOW); // cannot stop
  expect(g.offFields("openai/gpt-oss-20b")).toEqual(LOW);
  expect(g.offFields("qwen/qwen3.8-27b")).toEqual({}); // does not think unless asked; "low" would turn it on
  const c = new Cohere("k");
  expect(c.offFields("command-a-reasoning-08-2025")).toEqual(OFF);
  expect(c.offFields("command-a-plus-05-2026")).toEqual({});
  expect(c.offFields("command-r7b-12-2024")).toEqual({});
  const n = new NIM("k");
  expect(n.offFields("nvidia/nemotron-3.5-super-vl-120b-a12b")).toEqual(OFF);
  expect(n.offFields("nvidia/nemotron-3.5-bolt-e4b")).toEqual({}); // not a thinker
  expect(n.offFields("minimaxai/minimax-m3.1-flash")).toEqual({}); // a thinker nothing is known about
  const go = new GoogleAIStudio("k");
  expect(go.reasoningOff("gemini-3.5-flash")).toEqual([OFF, LOW]);
  expect(go.offFields("gemini-3.5-flash-lite")).toEqual({});
  expect(go.offFields("models/gemini-3.5-flash")).toEqual(go.offFields("gemini-3.5-flash"));
  expect(go.offFields("models/gemini-3.5-flash")).not.toEqual({});
  expect(go.offFields("gemma-3-27b-it")).toEqual({});
});

// -- on the wire ----------------------------------------------------------------------

it("the fields are sent only when asked", async () => {
  const calls = answers(() => ok());
  const llm = new FreeLLM([prov()], { hedge: false });
  await llm.chat("hi");
  expect("reasoning_effort" in calls.at(-1)!.body || "reasoning" in calls.at(-1)!.body).toBe(false);
  await llm.chat("hi", { reasoning: false });
  expect(calls.at(-1)!.body.reasoning_effort).toBe("none");
  expect("reasoning" in calls.at(-1)!.body).toBe(false);
  await llm.chat("hi", { reasoning: true });
  expect("reasoning_effort" in calls.at(-1)!.body || "reasoning" in calls.at(-1)!.body).toBe(false);
  await llm.chat("hi", { reasoning: false, reasoning_effort: "high" }); // steering by hand wins
  expect(calls.at(-1)!.body.reasoning_effort).toBe("high");
});

it("client default and per-call override", async () => {
  const calls = answers(() => ok());
  const llm = new FreeLLM([prov()], { hedge: false, reasoning: false });
  await llm.chat("hi");
  expect(calls.at(-1)!.body.reasoning_effort).toBe("none");
  await llm.chat("hi", { reasoning: true });
  expect("reasoning_effort" in calls.at(-1)!.body).toBe(false);
  await llm.chat("hi", { reasoning: { effort: "high" } }); // an object is the caller's own field: passed through
  expect(calls.at(-1)!.body.reasoning).toEqual({ effort: "high" });
  expect("reasoning_effort" in calls.at(-1)!.body).toBe(false);
});

it("a provider with no switch gets the request unchanged", async () => {
  const calls = answers(() => ok());
  await new FreeLLM([plain()], { hedge: false }).chat("hi", { reasoning: false, max_tokens: 50 });
  expect(calls[0].body).toEqual({ model: "m", messages: [{ role: "user", content: "hi" }], max_tokens: 50 });
});

// -- a model that refuses the switch --------------------------------------------------

it("a refused switch is retried with the next option and remembered", async () => {
  const calls = answers(MANDATORY, () => ok());
  const p = prov();
  const events: string[] = [];
  const llm = new FreeLLM([p], { hedge: false, onEvent: (e) => events.push(e.kind) });
  expect(await llm.text("hi", { reasoning: false })).toBe("ok");
  expect([calls[0].body.reasoning_effort, calls[1].body.reasoning_effort]).toEqual(["none", "low"]);
  // nothing about it counts against the key or the model: the request was ours
  const k = p.keys[0];
  expect(k.lastError).toBeNull();
  expect(k.cooldownUntil).toBe(0);
  expect(k.disabled).toBe(false);
  expect(p.modelReady("m", 0)).toBe(true);
  expect(events).not.toContain("error");
  expect(await llm.text("hi", { reasoning: false })).toBe("ok");
  expect(calls.length).toBe(3);
  expect(calls[2].body.reasoning_effort).toBe("low"); // asked the working way at once
});

it("a model that refuses every option is asked without one", async () => {
  const refusal = () =>
    new Response(JSON.stringify({ error: { message: "reasoning_effort 'none' is not supported for this model." } }), { status: 422 });
  const calls = answers(refusal, refusal, () => ok());
  const p = prov();
  expect(await new FreeLLM([p], { hedge: false }).text("hi", { reasoning: false })).toBe("ok");
  expect(calls.length).toBe(3);
  expect("reasoning_effort" in calls[2].body).toBe(false);
  // "not supported" reads like a missing capability, which benches a model for an hour
  expect(p.modelReady("m", 0)).toBe(true);
  expect(p.offFields("m")).toEqual({});
});

it("a 400 about something else is still the caller's", async () => {
  const calls = answers(() => new Response(JSON.stringify({ error: { message: "messages: field required" } }), { status: 400 }));
  const p = prov();
  await expect(new FreeLLM([p], { hedge: false }).text("hi", { reasoning: false })).rejects.toBeInstanceOf(BadRequest);
  // asked once more as the caller wrote it (the words were not about our field), then given up
  expect(calls.length).toBe(2);
  expect("reasoning_effort" in calls[1].body).toBe(false);
  expect(p.offFields("m")).toEqual(OFF); // nothing learned from it
  expect(p._offRefused.size).toBe(0);
});

it.each([
  "Invalid schema for function 'save_reasoning': 'strict' is not a boolean", // the caller's tool
  "invalid request: temperature must be between 0 and 1 (command-a-reasoning-08-2025)", // the model's own name
])("a bad request that happens to say reasoning teaches nothing: %s", async (words) => {
  let good = false;
  const calls = mockFetch(() => (good ? ok() : new Response(JSON.stringify({ error: { message: words } }), { status: 400 })));
  const p = prov();
  const llm = new FreeLLM([p], { hedge: false });
  await expect(llm.text("hi", { reasoning: false })).rejects.toBeInstanceOf(BadRequest);
  expect(calls.length).toBe(3); // each option, then without
  expect("reasoning_effort" in calls[2].body).toBe(false);
  expect(p._offRefused.size).toBe(0);
  expect(p.offFields("m")).toEqual(OFF);
  good = true;
  expect(await llm.text("hi", { reasoning: false })).toBe("ok");
  expect(calls[3].body.reasoning_effort).toBe("none"); // the switch still works for the next caller
});

it("a refusal in words we do not know goes straight to the caller's request", async () => {
  // refuses the field, whichever value, in words that name nothing
  const calls = mockFetch((_u, body) =>
    "reasoning_effort" in body ? new Response(JSON.stringify({ error: { message: "Unsupported parameter combination." } }), { status: 400 }) : ok(),
  );
  const p = prov();
  const llm = new FreeLLM([p], { hedge: false });
  expect(await llm.text("hi", { reasoning: false })).toBe("ok");
  expect(calls.length).toBe(2); // not on to the next option
  expect("reasoning_effort" in calls[1].body).toBe(false);
  expect(p.offFields("m")).toEqual(LOW); // the one that was sent is learned
  expect(p.keys[0].lastError).toBeNull();
  for (let i = 0; i < 4; i++) expect(await llm.text("hi", { reasoning: false })).toBe("ok");
  // the second option went the same way once; after that the model costs no extra request
  expect(calls.map((c) => c.body.reasoning_effort ?? null)).toEqual(["none", null, "low", null, null, null, null]);
});

it.each([
  // Groq: the model wrote a tool call that could not be accepted, and the body quotes the model
  {
    error: {
      message: "Failed to call a function. Please adjust your prompt.",
      type: "invalid_request_error",
      code: "tool_use_failed",
      failed_generation: "I was thinking we should call save()",
    },
  },
  { error: { message: "Failed to generate JSON.", code: "json_validate_failed", failed_generation: '{"reasoning": "let me think' } },
])("the model's own failure is not a refusal: $error.code", async (body) => {
  const calls = answers(() => new Response(JSON.stringify(body), { status: 400 }), () => ok());
  const p = prov();
  await expect(new FreeLLM([p], { hedge: false, maxAttempts: 1 }).text("hi", { reasoning: false })).rejects.toBeInstanceOf(FreeLLMError);
  expect(calls.length).toBe(1);
  expect(p._offRefused.size).toBe(0);
  expect(p.offFields("m")).toEqual(OFF);
});

it.each([undefined, "400", "invalid_request_error"])("a refusal inside 200 needs no numeric code: %s", async (code) => {
  const err: Record<string, any> = { message: "Reasoning is mandatory for this endpoint and cannot be disabled." };
  if (code !== undefined) err.code = code;
  const calls = answers(
    () => new Response(JSON.stringify({ error: err }), { status: 200 }),
    () => ok(),
    () => sse(`data: ${JSON.stringify({ error: err })}\n\n`),
    () => sse(SSE_OK),
  );
  const p = prov();
  expect(await new FreeLLM([p], { hedge: false }).text("hi", { reasoning: false })).toBe("ok");
  expect(calls[1].body.reasoning_effort).toBe("low");
  expect(p.keys[0].lastError).toBeNull();
  const q = prov();
  expect((await collect(new FreeLLM([q], { hedge: false }).stream("hi", { reasoning: false }))).join("")).toBe("hi");
  expect(calls.length).toBe(4);
  expect(calls[3].body.reasoning_effort).toBe("low");
  expect(q.keys[0].lastError).toBeNull();
});

it.each([
  { message: "upstream connect error" }, // no code, and not about reasoning: an upstream failure, as before
  { code: 429, message: "reasoning quota exceeded" }, // a code that says what it is
  { code: 503, message: "the thinking backend is down" },
  { code: "429", message: "Rate limit reached for command-a-reasoning" }, // a status written as a string
])("other errors inside 200 are left alone: $message", async (err) => {
  const calls = answers(() => new Response(JSON.stringify({ error: err }), { status: 200 }));
  const p = prov();
  await expect(new FreeLLM([p], { hedge: false, maxAttempts: 1 }).text("hi", { reasoning: false })).rejects.toBeInstanceOf(FreeLLMError);
  expect(calls.length).toBe(1);
  expect(p._offRefused.size).toBe(0);
});

it("what was learned is kept for an hour, not for ever", async () => {
  const p = prov();
  p.offLearned("m", [OFF], 100);
  expect(p.offOptions("m", 100 + 3599)).toEqual([LOW]);
  expect(p.offOptions("m", 100 + 3601)).toEqual([OFF, LOW]);
  p.offLearned("m", [OFF, LOW], 5000);
  expect(p.offFields("m", 5001)).toEqual({});
  expect(p.offFields("m", 9000)).toEqual(OFF);

  const calls = answers(MANDATORY, () => ok());
  const q = prov();
  q.offMemory = 0.05;
  const llm = new FreeLLM([q], { hedge: false });
  await llm.text("hi", { reasoning: false });
  expect(q.offFields("m")).toEqual(LOW);
  await new Promise((r) => setTimeout(r, 80));
  await llm.text("hi", { reasoning: false });
  expect(calls[2].body.reasoning_effort).toBe("none"); // asked again: it may have been chance
});

it("a null from the caller does not go upstream next to the switch", async () => {
  const calls = answers(() => ok());
  await new FreeLLM([prov()], { hedge: false, reasoning: false }).text("hi", { reasoning: null, thinking: null, include_reasoning: undefined } as any);
  expect(calls[0].body.reasoning_effort).toBe("none");
  for (const k of ["reasoning", "thinking", "include_reasoning"]) expect(k in calls[0].body).toBe(false);
  // without the switch a null is the caller's business, as before
  await new FreeLLM([prov()], { hedge: false }).text("hi", { thinking: null } as any);
  expect(calls[1].body.thinking).toBeNull();
  expect("reasoning_effort" in calls[1].body).toBe(false);
});

it("a provider's own field never replaces the caller's value", async () => {
  // a custom endpoint whose switch is a field freelm does not treat as reasoning
  class Template extends Provider {
    reasoningOff(_modelId: string): Record<string, any>[] {
      return [{ chat_template_kwargs: { enable_thinking: false } }];
    }
  }
  const calls = answers(() => ok());
  const llm = new FreeLLM([new Template("k", opts("sw"))], { hedge: false, reasoning: false });
  await llm.text("hi");
  expect(calls[0].body.chat_template_kwargs).toEqual({ enable_thinking: false });
  await llm.text("hi", { chat_template_kwargs: { foo: 1 } } as any);
  expect(calls[1].body.chat_template_kwargs).toEqual({ foo: 1 });
});

it("a field the caller set is not ours to be refused", async () => {
  class Template extends Provider {
    reasoningOff(_modelId: string): Record<string, any>[] {
      return [{ chat_template_kwargs: { enable_thinking: false } }];
    }
  }
  const calls = answers(() => new Response(JSON.stringify({ error: { message: "messages: field required" } }), { status: 400 }), () => ok());
  const p = new Template("k", opts("sw"));
  const llm = new FreeLLM([p], { hedge: false, maxAttempts: 1, reasoning: false });
  await expect(llm.text("hi", { chat_template_kwargs: { foo: 1 } } as any)).rejects.toBeInstanceOf(BadRequest);
  // our field was never in the body: nothing to take out and send again, nothing to learn
  expect(calls.length).toBe(1);
  expect(calls[0].body.chat_template_kwargs).toEqual({ foo: 1 });
  expect(p._offRefused.size).toBe(0);
  const sw = new engine.OffSwitch(p, buildRequest("hi", "m", { chat_template_kwargs: null }, false), "m");
  expect(sw.fields).toEqual({ chat_template_kwargs: { enable_thinking: false } }); // a null is not a value
});

it.each(["\u00b2", "\uff14\uff12\uff19", "9".repeat(5000)])("an odd code inside 200 is an error like any other: %#", async (code) => {
  mockFetch((url) => (url.includes("b.test") ? ok("from b") : new Response(JSON.stringify({ error: { code, message: "x" } }), { status: 200 })));
  for (const o of [{}, { reasoning: false }]) {
    expect(await new FreeLLM([prov(), prov("b")], { hedge: false, strategy: "priority" }).text("hi", o)).toBe("from b");
  }
});

it("the clock restarts only when a stream is really sent again", async () => {
  const calls = answers(() => sse(SSE_OK), MANDATORY, () => sse(SSE_OK));
  const p = prov();
  const llm = new FreeLLM([p], { hedge: false }) as any;
  const req = buildRequest("hi", "m", {}, false);
  const once: any = { provider: p, key: p.keys[0], model: "m" };
  await (await llm.openStream(once, req, false, new AbortController().signal)).gen.return(undefined);
  expect(once.sentAt).toBeUndefined(); // sent once: every number as it was before the option existed
  const twice: any = { provider: p, key: p.keys[0], model: "m" };
  await (await llm.openStream(twice, req, false, new AbortController().signal)).gen.return(undefined);
  expect(twice.sentAt).toBeGreaterThan(0);
  expect(calls.length).toBe(3);
});

it("a refusal delivered with HTTP 200 is a refusal", async () => {
  const wrapped = () =>
    new Response(
      JSON.stringify({
        // the words sit past where an error message is cut
        error: { code: 400, metadata: { raw: "x".repeat(400) }, message: "Reasoning is mandatory for this endpoint and cannot be disabled." },
      }),
      { status: 200 },
    );
  const calls = answers(wrapped, () => ok());
  const p = prov();
  expect(await new FreeLLM([p], { hedge: false }).text("hi", { reasoning: false })).toBe("ok");
  expect(calls[1].body.reasoning_effort).toBe("low");
  expect(p.offFields("m")).toEqual(LOW);
  expect(p.keys[0].lastError).toBeNull();
});

it("a refusal as the first frame of a stream is a refusal", async () => {
  const frame = 'data: {"error":{"code":400,"message":"Thinking level MINIMAL is not supported for this model."}}\n\n';
  const calls = answers(() => sse(frame), () => sse(SSE_OK));
  const p = prov();
  expect((await collect(new FreeLLM([p], { hedge: false }).stream("hi", { reasoning: false }))).join("")).toBe("hi");
  expect([calls[0].body.reasoning_effort, calls[1].body.reasoning_effort]).toEqual(["none", "low"]);
  expect(p.offFields("m")).toEqual(LOW);
  expect(p.keys[0].lastError).toBeNull();
});

it("an error frame after output is not asked again", async () => {
  const cut =
    'data: {"choices":[{"index":0,"delta":{"content":"par"}}]}\n\n' +
    'data: {"error":{"code":400,"message":"reasoning backend closed the stream"}}\n\n';
  const calls = answers(() => sse(cut));
  const p = prov();
  const got: string[] = [];
  await expect(
    (async () => {
      for await (const t of new FreeLLM([p], { hedge: false }).stream("hi", { reasoning: false })) got.push(t);
    })(),
  ).rejects.toBeInstanceOf(FreeLLMError);
  expect(got).toEqual(["par"]);
  expect(calls.length).toBe(1);
  expect(p._offRefused.size).toBe(0);
});

it("a field passed as null or undefined does not block the switch", async () => {
  const calls = answers(() => ok(), () => ok(), () => sse(SSE_OK));
  const llm = new FreeLLM([prov()], { hedge: false });
  await llm.text("hi", { reasoning: false, reasoning_effort: undefined });
  await llm.text("hi", { reasoning: false, reasoning_effort: null });
  await collect(llm.stream("hi", { reasoning: false, reasoning_effort: null }));
  expect(calls.map((c) => c.body.reasoning_effort)).toEqual(["none", "none", "none"]);
});

it("what was learned is forgotten on reset and survives a changed list", async () => {
  const calls = answers(MANDATORY, () => ok());
  const p = prov();
  const llm = new FreeLLM([p], { hedge: false });
  await llm.text("hi", { reasoning: false });
  expect(p.offOptions("m")).toEqual([LOW]);
  p.options = [LOW]; // discovery now knows the model cannot stop: the list got shorter
  expect(p.offFields("m")).toEqual(LOW);
  p.options = [OFF]; // or lost the option that worked
  expect(p.offFields("m")).toEqual({});
  p.options = [OFF, LOW];
  llm.resetKeys();
  expect(p.offFields("m")).toEqual(OFF);
  expect(calls.length).toBe(2);
});

it("learning is per option and never for a router", () => {
  const p = prov();
  p.offLearned("m", [OFF]);
  p.offLearned("m", [OFF]); // the hedge learned the same thing
  expect([...p._offRefused.get("m")!.keys()]).toEqual([JSON.stringify(OFF)]);
  expect(p.offFields("m")).toEqual(LOW);
  expect(p.offFields("other")).toEqual(OFF);
  const routers: Array<[Provider, string]> = [
    [new OpenRouter("k", { discover: false }), "openrouter/free"],
    [new Kilo(), "kilo-auto/free"],
    [new Kilo(), "openrouter/free"],
  ];
  for (const [r, id] of routers) {
    const before = r.offFields(id);
    r.offLearned(id, [before]); // whichever model it reached refused; the next one may not
    expect(r.offFields(id)).toEqual(before);
    expect(r._offRefused.size).toBe(0);
  }
});

it("a stream sent again is timed from the send that answered", async () => {
  let n = 0;
  mockFetch(async () => {
    if (n++ > 0) return sse(SSE_OK);
    await new Promise((r) => setTimeout(r, 300));
    return MANDATORY();
  });
  const took: number[] = [];
  const llm = new FreeLLM([prov()], { hedge: false, onEvent: (e) => e.kind === "success" && took.push(e.latencyMs ?? -1) });
  expect((await collect(llm.stream("hi", { reasoning: false }))).join("")).toBe("hi");
  expect(took.length).toBe(1);
  expect(took[0]).toBeLessThan(250); // the refused send is not the model's speed
});

/** A fetch that never answers: it ends when the request is aborted. */
const hangs = (init: any) =>
  new Promise<Response>((_, reject) => init.signal.addEventListener("abort", () => reject(new Error("aborted")), { once: true }));

it("a second send ends with the call: its deadline, the caller's abort, a hedge that won", async () => {
  // the call's deadline
  let calls = mockFetch((_u, _b, init) => (calls.length === 1 ? MANDATORY() : hangs(init)));
  let p = prov();
  await expect(new FreeLLM([p], { hedge: false, timeout: 0.2, maxAttempts: 1 }).text("hi", { reasoning: false })).rejects.toBeInstanceOf(FreeLLMError);
  expect(calls.length).toBe(2);
  expect(p._offRefused.size).toBe(0); // refused, but never seen to answer without

  // the caller's abort
  calls = mockFetch((_u, _b, init) => (calls.length === 1 ? MANDATORY() : hangs(init)));
  p = prov();
  const ac = new AbortController();
  setTimeout(() => ac.abort(), 50);
  await expect(collect(new FreeLLM([p], { hedge: false }).stream("hi", { reasoning: false, signal: ac.signal }))).rejects.toThrow();
  expect(calls.length).toBe(2);
  expect(p._offRefused.size).toBe(0);

  // a hedge that answers while the first provider is being asked again
  const a = prov("a");
  const b = prov("b");
  let toA = 0;
  calls = mockFetch((url, _b, init) => {
    if (url.includes("b.test")) return ok("from b");
    return toA++ === 0 ? MANDATORY() : hangs(init);
  });
  expect(await new FreeLLM([a, b], { hedge: 0.05, strategy: "priority" }).text("hi", { reasoning: false })).toBe("from b");
  await new Promise((r) => setTimeout(r, 30));
  expect(toA).toBe(2); // the loser was stopped, not sent a third time
  expect(a._offRefused.size).toBe(0);
});

it("a hedge that lost is timed from its first send", async () => {
  const a = prov("a");
  const b = prov("b");
  let toA = 0;
  mockFetch(async (url, _b, init) => {
    if (url.includes("b.test")) {
      await new Promise((r) => setTimeout(r, 300));
      return sse(SSE_OK);
    }
    if (toA++ > 0) return hangs(init); // sent again, and still waiting when b wins
    await new Promise((r) => setTimeout(r, 200));
    return MANDATORY();
  });
  const llm = new FreeLLM([a, b], { hedge: 0.05, strategy: "priority" });
  expect((await collect(llm.stream("hi", { reasoning: false }))).join("")).toBe("hi");
  expect(toA).toBe(2);
  // about 350 ms since a was first sent; 150 since its second send, which is not how slow it was
  expect(a.keys[0].ewmaLatency).toBeGreaterThan(300);
});

it("a 400 about reasoning without the switch is not retried", async () => {
  const calls = answers(MANDATORY);
  await expect(new FreeLLM([prov()], { hedge: false }).text("hi", { reasoning_effort: "none" })).rejects.toBeInstanceOf(BadRequest);
  expect(calls.length).toBe(1);
});

it.each([
  [400, "Reasoning is mandatory for this endpoint", true, true, LOW],
  [422, "reasoning_effort 'none' is not supported for this model.", true, true, LOW],
  [400, "Thinking level MINIMAL is not supported for this model.", true, true, LOW],
  [400, "messages: field required", true, true, {}], // not our words: as the caller wrote it
  [400, "", true, true, {}],
  [429, "reasoning quota exceeded", true, false, OFF],
  [500, "reasoning backend down", true, false, OFF],
  [0, "Reasoning is mandatory for this endpoint", false, true, LOW], // inside a 200, no usable code
  [0, "upstream connect error", false, false, OFF],
  [400, '{"error":{"code":"tool_use_failed","message":"Failed to call a function","failed_generation":"thinking"}}', true, false, OFF],
  [400, "tool call validation failed: reasoning is not a parameter of save()", true, false, OFF],
] as Array<[number, string, boolean, boolean, Record<string, any>]>)("what an answer does to the attempt: %i %s", (status, body, coded, again, then) => {
  const sw = new engine.OffSwitch(prov(), buildRequest("hi", "m", {}, false), "m");
  expect(sw.fields).toEqual(OFF);
  expect(sw.resent).toBe(false);
  expect(sw.again(status, body, coded)).toBe(again);
  expect(sw.fields).toEqual(then);
  expect(sw.resent).toBe(again); // with the next option, or as written: either way it goes out again
  const plainSw = new engine.OffSwitch(prov(), buildRequest("hi", "m", {}), "m"); // the switch was not asked for
  expect(plainSw.fields).toEqual({});
  expect(plainSw.again(status, body, coded)).toBe(false);
});

// -- streams ---------------------------------------------------------------------------

it("a stream sends the fields and survives a refusal", async () => {
  const calls = answers(MANDATORY, () => sse(SSE_OK));
  const p = prov();
  const llm = new FreeLLM([p], { hedge: false });
  expect((await collect(llm.stream("hi", { reasoning: false }))).join("")).toBe("hi");
  expect([calls[0].body.reasoning_effort, calls[1].body.reasoning_effort]).toEqual(["none", "low"]);
  expect(calls[0].body.stream).toBe(true);
  expect(calls[1].body.stream).toBe(true);
  expect(p.keys[0].lastError).toBeNull();
  const chunks = await collect(llm.streamChunks("hi", { reasoning: false }));
  expect(chunks.map((c) => c.choices[0].delta.content)).toEqual(["hi"]);
  expect(calls.length).toBe(3);
  expect(calls[2].body.reasoning_effort).toBe("low");
});

it("a stream whose model refuses every option is asked without one", async () => {
  const calls = answers(MANDATORY, MANDATORY, () => sse(SSE_OK));
  const llm = new FreeLLM([prov()], { hedge: false, reasoning: false });
  expect((await collect(llm.stream("hi"))).join("")).toBe("hi");
  expect(calls.length).toBe(3);
  expect("reasoning_effort" in calls[2].body).toBe(false);
});

// -- failover keeps asking each provider its own way ----------------------------------

it("failover translates for each provider", async () => {
  const calls = mockFetch((url) => (url.includes("openrouter") ? new Response("down", { status: 503 }) : ok()));
  const llm = new FreeLLM([new OpenRouter("k", { discover: false }), new ZAI("k2")], { hedge: false, strategy: "priority" });
  expect(await llm.text("hi", { reasoning: false })).toBe("ok");
  const a = calls.find((c) => c.url.includes("openrouter"))!.body;
  const b = calls.find((c) => c.url.includes("z.ai"))!.body;
  expect(a.reasoning).toEqual({ enabled: false });
  expect("thinking" in a).toBe(false);
  expect(b.thinking).toEqual({ type: "disabled" });
  expect("reasoning" in b).toBe(false);
});

// -- gateway and CLI -------------------------------------------------------------------

async function start(llm: FreeLLM): Promise<number> {
  const s = createServer(llm, {});
  servers.push(s);
  await new Promise<void>((r) => s.listen(0, "127.0.0.1", () => r()));
  return (s.address() as any).port;
}

function post(port: number, path: string, body: any) {
  return new Promise<number>((resolve, reject) => {
    const data = JSON.stringify(body);
    const req = request(
      { host: "127.0.0.1", port, method: "POST", path, headers: { "Content-Type": "application/json", "Content-Length": Buffer.byteLength(data) } },
      (res) => {
        res.resume();
        res.on("end", () => resolve(res.statusCode!));
      },
    );
    req.on("error", reject);
    req.write(data);
    req.end();
  });
}

it("the gateway takes the switch in the body or as its default", async () => {
  const calls = answers(() => ok());
  const messages = [{ role: "user", content: "hi" }];
  const port = await start(new FreeLLM([prov()], { hedge: false }));
  expect(await post(port, "/v1/chat/completions", { model: "auto", messages, reasoning: false })).toBe(200);
  expect(calls.at(-1)!.body.reasoning_effort).toBe("none");
  expect("reasoning" in calls.at(-1)!.body).toBe(false);
  await post(port, "/v1/chat/completions", { model: "auto", messages });
  expect("reasoning_effort" in calls.at(-1)!.body).toBe(false);
  const quiet = await start(new FreeLLM([prov()], { hedge: false, reasoning: false })); // what `serve --no-reasoning` builds
  await post(quiet, "/v1/chat/completions", { model: "auto", messages });
  expect(calls.at(-1)!.body.reasoning_effort).toBe("none");
  await post(quiet, "/v1/messages", { model: "auto", max_tokens: 64, messages });
  expect(calls.at(-1)!.body.reasoning_effort).toBe("none");
  await post(quiet, "/v1/responses", { model: "auto", input: "hi" });
  expect(calls.at(-1)!.body.reasoning_effort).toBe("none");
});

it("the CLI flag and FREELM_REASONING reach the client", async () => {
  vi.spyOn(process.stdout, "write").mockImplementation((() => true) as any);
  vi.spyOn(process.stderr, "write").mockImplementation((() => true) as any);
  process.env.FREELM_KEYLESS = "0";
  process.env.OPENROUTER_API_KEY = "sk-or-test";
  const calls = mockFetch((url) => (url.includes("/models") ? new Response("nope", { status: 500 }) : ok("pong")));
  const chat = () => calls.filter((c) => c.url.includes("/chat/completions")).at(-1)!.body;
  expect(await main(["chat", "ping"])).toBe(0);
  expect("reasoning" in chat()).toBe(false);
  expect(await main(["chat", "ping", "--no-reasoning"])).toBe(0);
  expect(chat().reasoning).toEqual({ enabled: false });
  process.env.FREELM_REASONING = "off";
  expect(await main(["chat", "ping"])).toBe(0);
  expect(chat().reasoning).toEqual({ enabled: false });
  process.env.FREELM_REASONING = "on";
  expect(await main(["chat", "ping"])).toBe(0);
  expect("reasoning" in chat()).toBe(false);
  delete process.env.FREELM_REASONING;

  // the launchers take the flag themselves: it is not handed on to the tool
  for (const [name, run] of [["claude", runClaude], ["codex", runCodex]] as const) {
    const fake = vi.mocked(run as any);
    fake.mockClear();
    expect(await main([name, "-p", "hi"])).toBe(0);
    expect(fake.mock.calls[0][1].reasoning).toBeNull();
    expect(await main([name, "--no-reasoning", "-p", "hi"])).toBe(0);
    expect(fake.mock.calls[1][0]).toEqual(["-p", "hi"]);
    expect(fake.mock.calls[1][1].reasoning).toBe(false);
    expect(await main([name, "--no-reasoning=1"])).toBe(2); // a flag takes no value
  }
});

it("serve hands the flag to the gateway's client", async () => {
  process.env.OPENROUTER_API_KEY = "k";
  const fake = vi.mocked(serve as any);
  for (const [args, want] of [[["serve"], null], [["serve", "--no-reasoning"], false]] as const) {
    fake.mockClear();
    const done = main([...args, "--quiet"]);
    await vi.waitFor(() => expect(fake).toHaveBeenCalledTimes(1));
    expect(fake.mock.calls[0][0].reasoning).toBe(want);
    await new Promise((r) => setTimeout(r, 10)); // let it reach its wait for a signal
    process.emit("SIGTERM");
    expect(await done).toBe(0);
  }
  process.removeAllListeners("SIGINT");
});
