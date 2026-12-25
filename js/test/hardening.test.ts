// Mirrors tests/test_hardening.py, plus TS-only regressions (stream timers,
// AbortSignal, key masking in inspect/JSON).
import { mkdtempSync, readdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { inspect } from "node:util";
import { afterEach, describe, expect, it, vi } from "vitest";
import { load as cacheLoad } from "../src/cache.js";
import { sizeTags } from "../src/discovery.js";
import { applyError, providerStatus } from "../src/engine.js";
import { KEY_LIMIT_MAX_REST, KEY_LIMIT_MIN_REST, QuotaExhausted } from "../src/errors.js";
import { keyId } from "../src/state.js";
import { nowS } from "../src/time.js";
import {
  AuthError,
  BadRequest,
  Cerebras,
  ConfigError,
  FreeLLM,
  GoogleAIStudio,
  Groq,
  ModelNotFound,
  NoProvidersAvailable,
  OpenRouter,
  RateLimited,
  Requesty,
  StateStore,
  Transient,
  classify,
  modelSpec,
  resolveModels,
  toSpecs,
} from "../src/index.js";
import { OK, collect, mockFetch, sse } from "./helpers.js";

afterEach(() => vi.unstubAllGlobals());

const isGoogle = (u: string) => u.includes("googleapis");
const isOR = (u: string) => u.includes("openrouter");

describe("error taxonomy", () => {
  it.each([
    [520, "cloudflare unknown error", Transient],
    [524, "a timeout occurred", Transient],
    [501, "not implemented", Transient],
    [400, '{"error":{"message":"API key not valid. Please pass a valid API key.","details":[{"reason":"API_KEY_INVALID"}]}}', AuthError],
    [400, '{"error":{"message":"User location is not supported for the API use."}}', AuthError],
    [403, '{"error":{"message":"Your input was flagged by moderation"}}', BadRequest],
    [413, "Request too large for model `llama` on tokens per minute (TPM): Limit 6000", ModelNotFound],
    [400, "Please reduce the length of the messages or completion", ModelNotFound],
    [451, "unavailable for legal reasons", BadRequest],
    [418, "teapot", BadRequest],
  ])("%i -> %o", (status, body, cls) => {
    expect(classify(status as number, {}, body as string, "p").constructor).toBe(cls);
  });

  it("a capability 404 does not bench the model", () => {
    expect((classify(404, {}, '{"error":{"message":"No endpoints found that support tool use."}}', "openrouter") as ModelNotFound).gone).toBe(false);
    expect((classify(404, {}, '{"error":{"message":"No endpoints found for x/y:free."}}', "openrouter") as ModelNotFound).gone).toBe(true);
  });

  it("Groq 413 (TPM) fails over instead of raising", async () => {
    mockFetch((u) => (u.includes("groq") ? new Response("Request too large ... tokens per minute (TPM)", { status: 413 }) : new Response(OK("g"), { status: 200 })));
    const groq = new Groq("gsk_test", { models: [modelSpec("m", ["chat"])] });
    const llm = new FreeLLM([groq, new GoogleAIStudio("k")]);
    expect((await llm.chat("long prompt")).provider).toBe("google");
    expect(groq.keys[0].disabled).toBe(false);
  });

  it("a moderation 403 does not disable the key", async () => {
    mockFetch((u) => (isOR(u) ? new Response('{"error":{"message":"input was flagged"}}', { status: 403 }) : new Response(OK("g"), { status: 200 })));
    const llm = new FreeLLM([new OpenRouter("k", { discover: false }), new GoogleAIStudio("k2")]);
    expect((await llm.chat("hi")).provider).toBe("google");
    expect(llm.providers[0].keys[0].disabled).toBe(false);
  });

  it("a 402 naming the model benches the model, not the key", async () => {
    const calls = mockFetch((_u, body) =>
      body.model === "gpt-oss-120b"
        ? new Response('{"message":"Payment required to use gpt-oss-120b on the free tier"}', { status: 402 })
        : new Response(OK("free-model"), { status: 200 }),
    );
    const c = new Cerebras("csk-test", { models: [modelSpec("gpt-oss-120b", ["chat"]), modelSpec("qwen", ["chat"])] });
    const llm = new FreeLLM([c]);
    expect((await llm.chat("hi")).text).toBe("free-model");
    expect((await llm.chat("hi")).text).toBe("free-model");
    expect(c.keys[0].disabled).toBe(false);
    expect(calls.map((x) => x.model)).toEqual(["gpt-oss-120b", "qwen", "qwen"]);
  });

  it("a Cerebras 429 benches the model, not the key", async () => {
    // gpt-oss-120b allows 5 requests a minute on the trial and qwen-3.8-27b 300:
    // the first one running out must not take the key's other models with it
    const calls = mockFetch((_u, body) =>
      body.model === "gpt-oss-120b"
        ? new Response('{"message":"Requests per minute limit exceeded"}', { status: 429, headers: { "retry-after": "12" } })
        : new Response(OK("other-model"), { status: 200 }),
    );
    const c = new Cerebras("csk-test", { models: [modelSpec("gpt-oss-120b", ["chat"]), modelSpec("qwen", ["chat"])] });
    expect(c.rateLimitScope("")).toBe("model");
    const llm = new FreeLLM([c]);
    expect((await llm.chat("hi")).text).toBe("other-model");
    expect((await llm.chat("hi")).text).toBe("other-model");
    expect(c.keys[0].disabled).toBe(false);
    expect(calls.map((x) => x.model)).toEqual(["gpt-oss-120b", "qwen", "qwen"]);
  });

  it("Groq keeps no key-wide daily cap", () => {
    // 10 requests a minute and 100 a day per model on 2026-12-22. Both are per
    // model: the key is paced at the three built-in chat models' 10 each and
    // carries no daily cap of its own (it counted 1,000, which no model allows).
    const g = new Groq("gsk_test", { discover: false });
    expect([g.rpm, g.rpd]).toEqual([30, null]);
    expect(g.keys[0].bucket?.ratePerMin).toBe(30);
    expect(g.keys[0].rpd).toBeNull();
    expect(g.rateLimitScope("")).toBe("model"); // what makes a per-model limit safe to meet
    expect(new Groq("gsk_test", { discover: false, rpm: 10 }).rpm).toBe(10); // your own figure still wins
  });

  it("an account-wide 402 still disables the key", async () => {
    mockFetch(() => new Response('{"message":"Payment required"}', { status: 402 }));
    const c = new Cerebras("csk-test", { discover: false });
    await expect(new FreeLLM([c]).chat("hi")).rejects.toBeInstanceOf(NoProvidersAvailable);
    expect(c.keys[0].disabled).toBe(true);
  });

  it("Retry-After: 0 means retry now", () => {
    expect((classify(429, { "retry-after": "0" }, "slow", "p") as RateLimited).retryAfter).toBe(0);
  });

  it("bad request rejected by two providers is raised; by one it fails over", async () => {
    const calls = mockFetch(() => new Response("invalid temperature", { status: 400 }));
    const llm = new FreeLLM([new OpenRouter("k1", { discover: false }), new GoogleAIStudio("k2")]);
    const err = await llm.chat("hello").catch((e) => e);
    expect(err).toBeInstanceOf(BadRequest);
    expect(calls.length).toBe(2);
    expect(llm.providers[0].keys[0].breaker.failures).toBe(0);

    mockFetch((u) => (isOR(u) ? new Response("unsupported parameter: seed", { status: 400 }) : new Response(OK("g"), { status: 200 })));
    const llm2 = new FreeLLM([new OpenRouter("k1", { discover: false }), new GoogleAIStudio("k2")]);
    expect((await llm2.chat("hello", { seed: 1 })).provider).toBe("google");
  });

  it("a single provider's rejection is raised as-is after one call", async () => {
    const calls = mockFetch(() => new Response("invalid temperature", { status: 400 }));
    await expect(new FreeLLM([new OpenRouter("k1", { discover: false })]).chat("hello")).rejects.toBeInstanceOf(BadRequest);
    expect(calls.length).toBe(1);
  });

  it("chat() rejects stream: true", async () => {
    await expect(new FreeLLM([new OpenRouter("k", { discover: false })]).chat("hi", { stream: true })).rejects.toBeInstanceOf(ConfigError);
  });
});

describe("secrets", () => {
  it("inspect / JSON / error messages never contain raw keys", async () => {
    const secret = "sk-or-v1-THIS-IS-A-VERY-SECRET-KEY-123456";
    mockFetch(() => new Response("no", { status: 401 }));
    const llm = new FreeLLM([new OpenRouter(secret, { discover: false })]);
    const err = await llm.chat("hi").catch((e) => e);
    const dumps = [inspect(err.attempts, { depth: 4 }), String(err), JSON.stringify(llm.providers[0].keys), inspect(llm.providers[0].keys)];
    for (const d of dumps) expect(d).not.toContain("VERY-SECRET");
  });
});

describe("AbortSignal", () => {
  it("the caller's signal cancels the call without penalising the key", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(
        (_u: string, init: any) =>
          new Promise((_, reject) => init.signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")))),
      ) as any,
    );
    const llm = new FreeLLM([new OpenRouter("k", { discover: false })]);
    const ac = new AbortController();
    setTimeout(() => ac.abort(), 30);
    const err = await llm.chat("hi", { signal: ac.signal }).catch((e) => e);
    expect(err.name).toBe("AbortError");
    const k = llm.providers[0].keys[0];
    expect(k.breaker.failures).toBe(0);
    expect(k.cooldownUntil).toBe(0);
  });

  it("signal never reaches the request body", async () => {
    const calls = mockFetch(() => new Response(OK(), { status: 200 }));
    await new FreeLLM([new OpenRouter("k", { discover: false })]).chat("hi", { signal: new AbortController().signal });
    expect("signal" in calls[0].body).toBe(false);
  });
});

describe("stream timers", () => {
  const streamOf = (parts: string[], close: boolean) =>
    new Response(
      new ReadableStream({
        start(c) {
          for (const p of parts) c.enqueue(new TextEncoder().encode(p));
          if (close) c.close();
        },
      }),
      { status: 200 },
    );

  it("a consumer slower than `timeout` neither hangs nor times out", async () => {
    mockFetch(() =>
      streamOf(['data: {"choices":[{"delta":{"content":"a"}}]}\n\n', 'data: {"choices":[{"delta":{"content":"b"}}]}\n\n', "data: [DONE]\n\n"], true),
    );
    const llm = new FreeLLM([new OpenRouter("k", { discover: false })], { timeout: 0.15 });
    const got: string[] = [];
    for await (const c of llm.stream("hi")) {
      got.push(c);
      await new Promise((r) => setTimeout(r, 300)); // longer than the timeout
    }
    expect(got).toEqual(["a", "b"]);
  });

  it("[DONE] ends the stream even if the server keeps the connection open", async () => {
    mockFetch(() => streamOf(['data: {"choices":[{"delta":{"content":"x"}}]}\n\n', "data: [DONE]\n\n"], false));
    const llm = new FreeLLM([new OpenRouter("k", { discover: false })], { timeout: 5 });
    const t0 = performance.now();
    expect((await collect(llm.stream("hi"))).join("")).toBe("x");
    expect(performance.now() - t0).toBeLessThan(1000);
  });

  it("a stalled stream errors out promptly instead of hanging", async () => {
    mockFetch(() => streamOf([], false)); // headers arrive, then nothing ever
    const llm = new FreeLLM([new OpenRouter("k", { discover: false })], { timeout: 0.1 });
    const t0 = performance.now();
    const err = await collect(llm.stream("hi")).catch((e) => e);
    expect(err).toBeInstanceOf(NoProvidersAvailable);
    expect(err.attempts[0][1]).toBeInstanceOf(Transient);
    expect(performance.now() - t0).toBeLessThan(1000);
  });
});

describe("persistence", () => {
  const tmp = () => mkdtempSync(join(tmpdir(), "freelm-state-"));

  it("an expired daily window resets the counter", () => {
    const store = new StateStore(join(tmp(), "state.json"));
    // Requesty: a 24-hour window (OpenRouter follows the UTC day, see state.test.ts)
    const p = new Requesty("rq-abc", { discover: false });
    p.keys[0].rpdUsed = 50;
    p.keys[0].rpdReset = 10;
    store.save([p], 20);
    const p2 = new Requesty("rq-abc", { discover: false });
    store.loadInto([p2], 0);
    expect(p2.keys[0].rpdUsed).toBe(0);
  });

  it("tolerates bad field types and expires old disables", () => {
    const f = join(tmp(), "state.json");
    const id = keyId("openrouter", "k")!;
    writeFileSync(f, JSON.stringify({ [id]: { rpd_used: "n/a", rpd_reset_wall: "x", disabled: true, disabled_since_wall: Date.now() / 1000 - 90000 } }));
    const p = new OpenRouter("k", { discover: false });
    new StateStore(f).loadInto([p], 0);
    expect(p.keys[0].rpdUsed).toBe(0);
    expect(p.keys[0].disabled).toBe(false);
  });

  it("saving leaves no temp files behind", () => {
    const dir = tmp();
    const store = new StateStore(join(dir, "state.json"));
    const p = new OpenRouter("k", { discover: false });
    for (let i = 0; i < 5; i++) store.save([p], 0);
    expect(readdirSync(dir)).toEqual(["state.json"]);
  });

  it("resetKeys gives a clean slate", async () => {
    mockFetch(() => new Response("bad", { status: 401 }));
    const llm = new FreeLLM([new OpenRouter("k", { discover: false })]);
    await expect(llm.chat("hi")).rejects.toBeInstanceOf(NoProvidersAvailable);
    llm.resetKeys();
    expect(llm.health()[0].ready).toBe(true);
  });
});

describe("discovery & model lists", () => {
  it.each([
    ["gemini-2.5-flash", []],
    ["minimax-m2", []],
    ["gpt-4o-mini", ["small", "fast"]],
    ["gemini-2.5-flash-lite", ["small", "fast"]],
    ["nemotron-3-super-120b-a12b", ["large"]],
    ["llama-3.1-405b-instruct", ["large"]],
    ["llama-3.1-8b-instant", ["small", "fast"]],
  ])("sizeTags(%s) = %o", (id, tags) => {
    expect(sizeTags(id as string)).toEqual(tags);
  });

  it("reads Groq/Mistral metadata, strips Google's prefix, drops classifiers", () => {
    const specs = toSpecs(
      [
        { id: "llama-3.3-70b-versatile", context_window: 131072 },
        { id: "mistral-small-latest", max_context_length: 32000, capabilities: { completion_chat: true, function_calling: true, vision: true } },
        { id: "mistral-embed", capabilities: { completion_chat: false } },
        { id: "models/gemini-3.1-flash-lite" },
        { id: "nvidia/nemotron-3.5-content-safety" },
      ],
      false,
    );
    const by = Object.fromEntries(specs.map((s) => [s.id, s]));
    expect(Object.keys(by).sort()).toEqual(["gemini-3.1-flash-lite", "llama-3.3-70b-versatile", "mistral-small-latest"]);
    expect(by["llama-3.3-70b-versatile"].ctx).toBe(131072);
    expect(by["mistral-small-latest"].tags).toEqual(expect.arrayContaining(["tools", "vision"]));
  });

  it("capability aliases don't fall back to incapable models", () => {
    const models = [modelSpec("plain", ["chat"])];
    expect(resolveModels(models, "chat:tools")).toEqual([]);
    expect(resolveModels(models, "vision")).toEqual([]);
    expect(resolveModels(models, "reasoning")).toEqual(["plain"]);
  });

  it("an explicit models list is not overwritten by discovery", () => {
    expect(new OpenRouter("k", { models: [modelSpec("mine:free", ["chat"])] }).discover).toBe(false);
    expect(new Groq("gsk", { models: [modelSpec("m", ["chat"])] }).discover).toBe(false);
    expect(new OpenRouter("k").discover).toBe(true);
  });

  it("discovery skips a dead first key", async () => {
    let models = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init: any) => {
        if (url.endsWith("/models")) {
          models++;
          return init.headers.Authorization === "Bearer dead"
            ? new Response("", { status: 401 })
            : new Response(JSON.stringify({ data: [{ id: "fresh/model", context_window: 1000 }] }), { status: 200 });
        }
        return new Response(OK(), { status: 200 });
      }) as any,
    );
    const llm = new FreeLLM([new Groq(["dead", "alive"])]);
    await llm.chat("hi");
    expect(llm.providers[0].models.map((m) => m.id)).toEqual(["fresh/model"]);
    expect(models).toBe(2);
  });

  it("refreshModels bypasses the disk cache; concurrent first calls discover once", async () => {
    let models = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.endsWith("/models")) {
          models++;
          return new Response(JSON.stringify({ data: [{ id: "a/b:free" }] }), { status: 200 });
        }
        return new Response(OK(), { status: 200 });
      }) as any,
    );
    const llm = new FreeLLM([new OpenRouter("k")]);
    await Promise.all(Array.from({ length: 10 }, () => llm.chat("hi")));
    expect(models).toBe(1);
    llm.refreshModels();
    await llm.chat("hi");
    expect(models).toBe(2);
  });

  it("a cache file with the wrong shape is ignored", () => {
    const dir = process.env.FREELM_CACHE_DIR!;
    writeFileSync(join(dir, "models-openrouter.json"), JSON.stringify(["not", "a", "dict"]));
    expect(cacheLoad("openrouter")).toBeNull();
    writeFileSync(join(dir, "models-openrouter.json"), JSON.stringify({ data: "nope", expires_at: 9e12 }));
    expect(cacheLoad("openrouter")).toBeNull();
  });

  it("free-only aliases never resolve to a discovered paid model", async () => {
    const calls = mockFetch((url) =>
      url.endsWith("/models")
        ? new Response(
            JSON.stringify({
              data: [
                { id: "openai/gpt-4o", pricing: { prompt: "0.0000025", completion: "0.00001" } },
                { id: "vendor/free-model:free", pricing: { prompt: "0", completion: "0" } },
              ],
            }),
            { status: 200 },
          )
        : new Response("", { status: 503 }),
    );
    const llm = new FreeLLM([new OpenRouter("k", { discoverFreeOnly: false })]);
    await expect(llm.chat("hi")).rejects.toBeInstanceOf(NoProvidersAvailable);
    expect(new Set(calls.filter((c) => c.model).map((c) => c.model))).toEqual(new Set(["vendor/free-model:free"]));
  });
});

it("Google ids route correctly next to OpenRouter (README example)", async () => {
  mockFetch((u) => new Response(OK(isGoogle(u) ? "g" : "or"), { status: 200 }));
  const llm = new FreeLLM([new OpenRouter("k", { discover: false }), new GoogleAIStudio("k2")]);
  expect((await llm.chat("hi", { model: ["llama-3.3-70b-versatile", "chat:fast"] })).text).toBeTruthy();
  expect(await collect(llm.stream("hi", { model: "gemini-2.5-flash" })).catch((e) => e)).toBeDefined();
});

it("discovery skips audio generators and partially priced entries", () => {
  const specs = toSpecs(
    [
      { id: "google/lyria-3-pro-preview", pricing: { prompt: "0", completion: "0" }, architecture: { output_modalities: ["text", "audio"] } },
      { id: "vendor/img-fee", pricing: { prompt: "0", completion: "0", image: "0.002" } },
      { id: "inclusionai/ling-3.1-flash", pricing: { prompt: "0", completion: "0" }, architecture: { output_modalities: ["text"] } },
      { id: "openrouter/auto", pricing: { prompt: "-1", completion: "-1" } },
    ],
    true,
  );
  expect(specs.map((s) => s.id)).toEqual(["inclusionai/ling-3.1-flash"]);
});

// -- 0.7.6: a restricted Groq organization, a capped OpenRouter key ------------
describe("0.7.6: restricted account, capped key", () => {
  // Groq's body as public reports logged it in December 2026.
  const GROQ_RESTRICTED =
    '{"error":{"message":"Organization has been restricted. Please reach out to support if you believe this was in error.","type":"invalid_request_error","code":"organization_restricted"}}';
  const THREE_DAYS = 3 * 86400;
  // The message as a public report logged it on 2026-12-16. The JSON around it
  // follows OpenRouter's usual error shape; it is not a captured body.
  const keyLimit = (kind: string, tail: string) =>
    `{"error":{"code":403,"message":"Key limit exceeded (${kind} limit). Manage it using https://openrouter.ai/workspaces/default/keys/abc $80.60 of $80.00 used; ${tail} Limit: Per-API key limit."}}`;
  const resetsIn = (seconds: number) => `resets ${new Date(Date.now() + seconds * 1000).toISOString()}.`;

  it("a restricted Groq organization disables the key", async () => {
    expect(classify(400, {}, GROQ_RESTRICTED, "groq")).toBeInstanceOf(AuthError);
    const calls = mockFetch((u) => (u.includes("groq") ? new Response(GROQ_RESTRICTED, { status: 400 }) : new Response(OK("g"), { status: 200 })));
    const groq = new Groq("gsk_test", { discover: false, models: [modelSpec("m", ["chat"])] });
    const llm = new FreeLLM([groq, new GoogleAIStudio("k")]);
    expect((await llm.chat("hi")).provider).toBe("google");
    expect((await llm.chat("hi")).provider).toBe("google");
    expect(groq.keys[0].disabled).toBe(true);
    expect(groq.keys[0].lastError).toBe("auth:400");
    expect(calls.filter((c) => c.url.includes("groq")).length).toBe(1); // the second call does not ask Groq again
  });

  it("an OpenRouter key limit is a spent allowance, not a rejected key", () => {
    const err = classify(403, {}, keyLimit("weekly", resetsIn(600)), "openrouter");
    expect(err).toBeInstanceOf(QuotaExhausted);
    expect(err.retryAfter!).toBeGreaterThan(480);
    expect(err.retryAfter!).toBeLessThanOrEqual(600);
    // a reset days away is looked at again within the hour: the rest is a
    // monotonic deadline, which runs late on a machine that sleeps
    expect(classify(403, {}, keyLimit("weekly", resetsIn(THREE_DAYS)), "openrouter").retryAfter).toBe(KEY_LIMIT_MAX_REST);
    // a lifetime cap names no reset time: there is nothing to wait for
    const total = classify(403, {}, keyLimit("total", "does not reset."), "openrouter");
    expect(total).toBeInstanceOf(QuotaExhausted);
    expect(total.retryAfter).toBeNull();
    // a reset time already past on this clock still rests the key for a minute
    expect(classify(403, {}, keyLimit("daily", "resets 2020-01-01T00:00:00.000Z."), "openrouter").retryAfter).toBe(KEY_LIMIT_MIN_REST);
    // OpenRouter's limits page lists the cap under 402 as well
    const as402 = classify(402, {}, keyLimit("weekly", resetsIn(THREE_DAYS)), "openrouter");
    expect(as402).toBeInstanceOf(QuotaExhausted);
    expect(as402.retryAfter).toBe(KEY_LIMIT_MAX_REST);
    // a date that does not exist names no reset
    expect(classify(403, {}, keyLimit("weekly", "resets 2027-02-30T00:00:00.000Z."), "openrouter").retryAfter).toBeNull();
    // both readings belong to the provider the body was seen from: the same
    // words from another provider keep the class they had
    expect(classify(403, {}, keyLimit("weekly", resetsIn(600)), "requesty")).toBeInstanceOf(AuthError);
    expect(classify(400, {}, GROQ_RESTRICTED, "openrouter")).toBeInstanceOf(BadRequest);
    // a plain 402 names no reset and still disables; any other 403 is a rejected key
    expect(classify(402, {}, "Payment required", "openrouter").retryAfter).toBeNull();
    expect(classify(403, {}, '{"error":{"message":"Forbidden"}}', "openrouter")).toBeInstanceOf(AuthError);
  });

  it("an OpenRouter key limit with a reset rests the key until then", async () => {
    const body = keyLimit("weekly", resetsIn(THREE_DAYS));
    const calls = mockFetch((u) => (isOR(u) ? new Response(body, { status: 403 }) : new Response(OK("g"), { status: 200 })));
    const llm = new FreeLLM([new OpenRouter("k", { discover: false }), new GoogleAIStudio("k2")]);
    expect((await llm.chat("hi")).provider).toBe("google");
    expect((await llm.chat("hi")).provider).toBe("google");
    const k = llm.providers[0].keys[0];
    expect(k.disabled).toBe(false);
    expect(k.lastError).toBe("quota:403");
    const wait = k.waitTime(nowS())!;
    expect(wait).toBeGreaterThan(KEY_LIMIT_MAX_REST - 120);
    expect(wait).toBeLessThanOrEqual(KEY_LIMIT_MAX_REST);
    expect(calls.filter((c) => isOR(c.url)).length).toBe(1); // resting: the second call does not ask OpenRouter
    llm.resetKeys(); // what to call after raising the limit
    expect(k.cooldownUntil).toBe(0);
    expect(k.lastError).toBeNull();
  });

  it("a lifetime OpenRouter key limit reads as out of quota", async () => {
    mockFetch(() => new Response(keyLimit("total", "does not reset."), { status: 403 }));
    const llm = new FreeLLM([new OpenRouter("k", { discover: false })]);
    const e = await llm.chat("hi").catch((x) => x);
    expect(e).toBeInstanceOf(NoProvidersAvailable);
    const k = llm.providers[0].keys[0];
    expect(k.disabled).toBe(true);
    expect(k.lastError).toBe("quota:403");
    // it was "auth:403, key invalid/expired?" with advice to run the doctor
    expect(String(e.message)).toContain("out of credits/quota");
    expect(String(e.message)).not.toContain("freelm doctor");
  });
});

// -- 0.7.7: a rest that is not cut short, a status line that says why -----------
describe("0.7.7: a rest that is not cut short", () => {
  const THREE_DAYS = 3 * 86400;
  const keyLimit = (kind: string, tail: string) =>
    `{"error":{"code":403,"message":"Key limit exceeded (${kind} limit). Manage it using https://openrouter.ai/workspaces/default/keys/abc $80.60 of $80.00 used; ${tail} Limit: Per-API key limit."}}`;
  const resetsIn = (seconds: number) => `resets ${new Date(Date.now() + seconds * 1000).toISOString()}.`;

  it("a shorter answer does not cut a longer rest short", () => {
    const p = new OpenRouter("k", { discover: false });
    const k = p.keys[0];
    const cand = { provider: p, key: k, model: p.models[0].id };
    const now = nowS();
    applyError(cand, new QuotaExhausted("openrouter", 403, "Key limit exceeded", 3600), now);
    // two more attempts were already in flight on the same key (a hedge, another call)
    applyError(cand, new Transient("openrouter", 503, "busy"), now + 1); // before 0.7.7: awake in 30 s at most
    applyError(cand, new RateLimited("openrouter", 429, "slow down", 5), now + 2); // was: in 5 s
    expect(k.cooldownUntil).toBe(now + 3600);
    expect(k.lastError).toBe("quota:403");
    // a longer rest still replaces a shorter one, and brings its own reason
    applyError(cand, new RateLimited("openrouter", 429, "slow down", 7200), now + 3);
    expect(k.cooldownUntil).toBe(now + 3 + 7200);
    expect(k.lastError).toBe("rate_limited");
    // once a rest is over, the next answer sets its own
    const later = now + 3 + 7200 + 1;
    applyError(cand, new RateLimited("openrouter", 429, "slow down", 5), later);
    expect(k.cooldownUntil).toBe(later + 5);
    expect(k.lastError).toBe("rate_limited");
  });

  it("a resting capped key says why in the status line", async () => {
    mockFetch(() => new Response(keyLimit("weekly", resetsIn(THREE_DAYS)), { status: 403 }));
    const llm = new FreeLLM([new OpenRouter("k", { discover: false })]);
    const e = await llm.chat("hi").catch((x) => x);
    expect(e).toBeInstanceOf(NoProvidersAvailable);
    // it was "cooling down ~3600s (quota:403)", which reads like a rate limit
    expect(String(e.message)).toMatch(/openrouter: cooling down ~3\d{3}s \(quota:403, key spending limit reached\)/);

    const now = nowS();
    // a key that is only rate limited gets no such words
    let p = new OpenRouter("k", { discover: false });
    p.keys[0].cooldownUntil = now + 30;
    p.keys[0].lastError = "rate_limited";
    expect(providerStatus([p], now)).toEqual(["openrouter: cooling down ~30s (rate_limited)"]);
    // nor does a rate-limited key beside a disabled one that ran out of credits:
    // the words describe a key that is resting, and that one is not
    p = new OpenRouter(["a", "b"], { discover: false });
    p.keys[0].disabled = true;
    p.keys[0].lastError = "quota:402";
    p.keys[1].cooldownUntil = now + 40;
    p.keys[1].lastError = "rate_limited";
    expect(providerStatus([p], now)).toEqual(["openrouter: cooling down ~40s (quota:402, rate_limited)"]);
    // nor does one paid model noted on a key that rests for another reason
    p = new OpenRouter("k", { discover: false });
    p.keys[0].cooldownUntil = now + 30;
    p.keys[0].lastError = "quota:402:model";
    expect(providerStatus([p], now)).toEqual(["openrouter: cooling down ~30s (quota:402:model)"]);
  });

  it("a Groq JSON-mode failure stays a rejection on purpose", async () => {
    // Received with a free key on 2026-12-24: the output ran out of tokens.
    const body = `{"error":{"message":"Failed to generate JSON. Please adjust your prompt. See 'failed_generation' for more details.","type":"invalid_request_error","code":"json_validate_failed","failed_generation":"max completion tokens reached before generating a valid document"}}`;
    expect(classify(400, {}, body, "groq")).toBeInstanceOf(BadRequest);
    const calls = mockFetch(() => new Response(body, { status: 400 }));
    const e = await new FreeLLM([new Groq("gk", { discover: false })]).chat("Reply in JSON.").catch((x) => x);
    // one request, and Groq's own words reach the caller. "Next model" (as for
    // a broken tool call) would ask every Groq model and hide the message: see
    // the note beside TOOL_GENERATION_HINTS before changing this.
    expect(e).toBeInstanceOf(BadRequest);
    expect(calls.length).toBe(1);
    expect(String(e.message)).toContain("Failed to generate JSON");
  });
});
