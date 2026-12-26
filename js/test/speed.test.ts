// Failover speed: hedged attempts and smart (latency-aware) routing.
import { afterEach, expect, it, vi } from "vitest";
import * as engine from "../src/engine.js";
import { classify, CONCURRENCY_RETRY, CONCURRENCY_STUCK_RETRY, CONCURRENCY_STUCK_WINDOW, RateLimited } from "../src/errors.js";
import { BadRequest, FreeLLM, modelSpec, NoProvidersAvailable, Provider } from "../src/index.js";
import { LATENCY_PRIOR_MS, LATENCY_TTL } from "../src/providers/base.js";
import { buildRequest } from "../src/types.js";
import { orderCandidates } from "../src/strategy.js";
import { collect, mockFetch, OK, sse } from "./helpers.js";

afterEach(() => {
  vi.unstubAllGlobals();
});

const prov = (name: string, opts: Record<string, any> = {}) =>
  new Provider(`k-${name}`, { name, baseUrl: `https://${name}.test/v1`, models: [modelSpec("m", ["chat"])], rpm: null, ...opts });

const SSE_OK = 'data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n';

/** A response after `ms`, or an AbortError as soon as the request is aborted. */
function later(ms: number, init: any, res: () => Response, aborted?: () => void): Promise<Response> {
  return new Promise((resolve, reject) => {
    const t = setTimeout(() => resolve(res()), ms);
    init?.signal?.addEventListener(
      "abort",
      () => {
        clearTimeout(t);
        aborted?.();
        reject(new DOMException("aborted", "AbortError"));
      },
      { once: true },
    );
  });
}

// -- pure helpers ---------------------------------------------------------------------

it("hedge delay adapts to measured latency", () => {
  const p = prov("a");
  const cand = { provider: p, key: p.keys[0], model: "m" };
  expect(engine.hedgeDelay(cand, false, false)).toBeNull();
  expect(engine.hedgeDelay(cand, 0, false)).toBeNull();
  expect(engine.hedgeDelay(cand, 2.5, false)).toBe(2.5); // fixed
  const [floor, cap, unmeasured] = engine.HEDGE_CHAT;
  expect(engine.hedgeDelay(cand, true, false)).toBe(unmeasured);
  expect(engine.hedgeDelay(cand, true, true)).toBe(engine.HEDGE_STREAM[2]); // streams hedge sooner
  p.keys[0].ewmaLatency = 100; // fast key: never below the floor
  expect(engine.hedgeDelay(cand, true, false)).toBe(floor);
  p.keys[0].ewmaLatency = 2000; // 3x its usual latency
  expect(engine.hedgeDelay(cand, true, false)).toBe(6);
  p.keys[0].ewmaLatency = 60000;
  expect(engine.hedgeDelay(cand, true, false)).toBe(cap);
});

it("smart order prefers fast, tries unknown, forgets old samples", () => {
  const fast = prov("fast");
  const slow = prov("slow");
  const fresh = prov("new");
  const now = 1000;
  fast.keys[0].ewmaLatency = 300;
  fast.keys[0].latencyAt = now;
  slow.keys[0].ewmaLatency = 9000;
  slow.keys[0].latencyAt = now;
  const names = () => orderCandidates([slow, fresh, fast], "auto", now, "smart", { p: 0 }).map((c) => c.provider.name);
  expect(names()).toEqual(["fast", "new", "slow"]); // unknown = typical (LATENCY_PRIOR_MS)
  expect(fresh.expectedLatency(now)).toBe(LATENCY_PRIOR_MS);
  slow.keys[0].latencyAt = now - LATENCY_TTL - 1; // stale: slow gets another chance
  expect(names()).toEqual(["fast", "slow", "new"]); // ties keep the given order
  fast.priority = 1; // priority tiers still come first
  expect(names().at(-1)).toBe("fast");
});

// -- the race ---------------------------------------------------------------------------

it("a slow provider is hedged, aborted and remembered", async () => {
  let aborted = false;
  const calls = mockFetch((url, _body, init) =>
    url.startsWith("https://a.test")
      ? later(5000, init, () => new Response(OK("slow")), () => (aborted = true))
      : new Response(OK("fast")),
  );
  const a = prov("a");
  const events: string[] = [];
  const llm = new FreeLLM([a, prov("b")], { hedge: 0.05, onEvent: (e) => events.push(`${e.kind}:${e.provider}`) });
  const t0 = performance.now();
  expect((await llm.chat("hi")).text).toBe("fast");
  expect(performance.now() - t0).toBeLessThan(500); // didn't wait for the slow one
  expect(events.slice(0, 2)).toEqual(["attempt:a", "hedge:b"]);
  expect(aborted).toBe(true);
  expect(a.keys[0].ewmaLatency).toBeGreaterThanOrEqual(50); // marked slow ...
  events.length = 0;
  expect((await llm.chat("again")).text).toBe("fast"); // ... so smart routing goes to b first
  expect(events.filter((e) => e.startsWith("attempt"))).toEqual(["attempt:b"]);
  expect(calls.length).toBe(3);
});

it("hedging off waits for the running attempt", async () => {
  const calls = mockFetch((url, _body, init) =>
    url.startsWith("https://a.test") ? later(200, init, () => new Response(OK("slow"))) : new Response(OK("fast")),
  );
  const events: string[] = [];
  const llm = new FreeLLM([prov("a"), prov("b")], { hedge: false, onEvent: (e) => events.push(e.kind) });
  expect((await llm.chat("hi")).text).toBe("slow");
  expect(calls.length).toBe(1);
  expect(events).not.toContain("hedge");
});

it("a hedge failing fast keeps waiting for the original", async () => {
  mockFetch((url, _body, init) =>
    url.startsWith("https://a.test")
      ? later(300, init, () => new Response(OK("slow")))
      : new Response("limit", { status: 429 }),
  );
  const llm = new FreeLLM([prov("a"), prov("b")], { hedge: 0.05 });
  expect((await llm.chat("hi")).text).toBe("slow");
});

it("a stalled stream is hedged before the first token", async () => {
  mockFetch((url, _body, init) =>
    url.startsWith("https://a.test") ? later(5000, init, () => sse(SSE_OK, "data: [DONE]\n\n")) : sse(SSE_OK, "data: [DONE]\n\n"),
  );
  const llm = new FreeLLM([prov("a"), prov("b")], { hedge: 0.05 });
  const t0 = performance.now();
  expect((await collect(llm.stream("hi"))).join("")).toBe("hi");
  expect(performance.now() - t0).toBeLessThan(500);
  const chunks = await collect(llm.streamChunks("hi"));
  expect(chunks.map((c) => c.choices[0].delta.content)).toEqual(["hi"]);
});

it("an attempt that outlives the deadline is recorded as a timeout", async () => {
  mockFetch((_url, _body, init) => later(5000, init, () => new Response(OK())));
  const a = prov("a");
  const llm = new FreeLLM([a], { timeout: 0.2 });
  const t0 = performance.now();
  await expect(llm.chat("hi")).rejects.toBeInstanceOf(NoProvidersAvailable);
  expect(performance.now() - t0).toBeLessThan(600);
  expect(a.keys[0].lastError).toBe("transient:0"); // cooled: the next call skips it
});

it("aborting the call aborts every running attempt", async () => {
  let abortedAttempts = 0;
  mockFetch((_url, _body, init) => later(5000, init, () => new Response(OK()), () => abortedAttempts++));
  const ac = new AbortController();
  const llm = new FreeLLM([prov("a"), prov("b")], { hedge: 0.05 });
  setTimeout(() => ac.abort(), 150); // after the hedge started
  await expect(llm.chat("hi", { signal: ac.signal })).rejects.toMatchObject({ name: "AbortError" });
  expect(abortedAttempts).toBe(2);
});

// -- thinking models and one-at-a-time free tiers (0.7.8) ------------------------------

const THINK = 'data: {"choices":[{"index":0,"delta":{"reasoning":"hm"}}]}\n\n';
const DONE = "data: [DONE]\n\n";
const BUSY =
  '{"error": {"origin": "router", "message": "Your organization reached its limit of concurrent requests. ' +
  "The limit scales with your organization's balance.\"}}";

/** An SSE response that arrives piece by piece: [msBefore, text] pairs. */
function slowSse(parts: Array<[number, string]>, init?: any): Response {
  const enc = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    async start(controller) {
      for (const [gap, text] of parts) {
        await new Promise((r) => setTimeout(r, gap));
        if (init?.signal?.aborted) break;
        controller.enqueue(enc.encode(text));
      }
      try {
        controller.close();
      } catch {
        /* cancelled by the reader */
      }
    },
  });
  return new Response(body, { status: 200, headers: { "content-type": "text/event-stream" } });
}

/** A stream that reasons out loud for `ms`, then answers "answer". */
const thinking = (ms: number): Array<[number, string]> => [
  ...Array.from({ length: Math.round(ms / 50) }, (): [number, string] => [50, THINK]),
  [50, SSE_OK.replace("hi", "answer")],
  [0, DONE],
];
const goesQuiet = (): Array<[number, string]> => [[20, THINK], [20, THINK], [800, SSE_OK.replace("hi", "late")], [0, DONE]];
const thinkerProv = (name = "think") =>
  new Provider(`k-${name}`, { name, baseUrl: `https://${name}.test/v1`, rpm: null, models: [modelSpec("t", ["chat", "reasoning"])] });
const plainProv = (name: string, n: number) =>
  new Provider(`k-${name}`, {
    name, baseUrl: `https://${name}.test/v1`, rpm: null,
    models: Array.from({ length: n }, (_, i) => modelSpec(`p${i}`, ["chat"])),
  });

it("which requests ask for non-thinking models first", () => {
  const req = (model: string | string[] = "auto", opts: Record<string, any> = {}) => buildRequest("hi", model, opts);
  expect(engine.avoidReasoning(req("auto", { max_tokens: 64 }))).toBe(true);
  expect(engine.avoidReasoning(req("chat:tools", { max_completion_tokens: 200 }))).toBe(true);
  expect(engine.avoidReasoning(req("vision", { max_tokens: 64 }))).toBe(true);
  expect(engine.avoidReasoning(req())).toBe(false); // no cap
  expect(engine.avoidReasoning(req("auto", { max_tokens: engine.THINKING_ROOM }))).toBe(false); // room to think
  expect(engine.avoidReasoning(req("reasoning", { max_tokens: 64 }))).toBe(false); // asked for thinking
  expect(engine.avoidReasoning(req("chat:reasoning", { max_tokens: 64 }))).toBe(false);
  expect(engine.avoidReasoning(req("chat:fast", { max_tokens: 64 }))).toBe(false); // a size is the caller's preference
  expect(engine.avoidReasoning(req("large", { max_tokens: 64 }))).toBe(false);
  expect(engine.avoidReasoning(req("some/model", { max_tokens: 64 }))).toBe(false); // the caller's model
  expect(engine.avoidReasoning(req(["auto", "large"], { max_tokens: 64 }))).toBe(false); // the caller's chain
  expect(engine.avoidReasoning(req("auto", { max_tokens: 64, reasoning_effort: "low" }))).toBe(false);
});

it("a thinking-led provider goes second only on a tie", () => {
  const pair = () => {
    const think = new Provider("k-t", {
      name: "think", baseUrl: "https://think.test/v1", rpm: null,
      models: [modelSpec("t1", ["chat", "reasoning"]), modelSpec("t2", ["chat", "reasoning"])],
    });
    const mixed = new Provider("k-m", {
      name: "mixed", baseUrl: "https://mixed.test/v1", rpm: null,
      models: [modelSpec("p1", ["chat"]), modelSpec("t3", ["chat", "reasoning"]), modelSpec("p2", ["chat"])],
    });
    return [think, mixed] as const;
  };
  const order = (provs: readonly Provider[], avoid = true, strategy = "smart") =>
    orderCandidates([...provs], "auto", 1000, strategy, { p: 0 }, avoid).map((c) => c.model);

  const usual = ["t1", "p1", "t2", "t3", "p2"]; // the given order, breadth-first
  expect(order(pair(), false)).toEqual(usual);
  // nothing separates the two: the one that leads with a plain model goes first.
  // Each provider's own order and the interleave are untouched.
  expect(order(pair())).toEqual(["p1", "t1", "t3", "t2", "p2"]);
  for (const strategy of ["priority", "latency", "quota_aware"]) {
    expect(order(pair(), true, strategy)).toEqual(usual); // only the default strategy has the tiebreak
  }
  let [think, mixed] = pair();
  mixed.priority = 1; // a priority tier is not a tie
  expect(order([think, mixed])).toEqual(usual);
  [think, mixed] = pair();
  mixed.keys[0].ewmaLatency = 9000; // nor is a slow sample
  mixed.keys[0].latencyAt = 1000;
  expect(order([think, mixed])).toEqual(usual);
  [think, mixed] = pair();
  think.prefer = ["t2"]; // nor a model the caller put first through prefer
  expect(order([think, mixed])).toEqual(["t2", "p1", "t1", "t3", "p2"]);
});

it("a capped request on a fresh pool starts on a model that does not think", async () => {
  const calls = mockFetch((url) => new Response(OK(url.startsWith("https://think.test") ? "thought" : "plain")));
  const fresh = () => new FreeLLM([thinkerProv(), prov("b")]);
  expect(await fresh().text("hi", { max_tokens: 64 })).toBe("plain");
  expect(calls.filter((c) => c.url.startsWith("https://think.test")).length).toBe(0);
  expect(await fresh().text("hi")).toBe("thought"); // no cap: the given order
  expect(await fresh().text("hi", { model: "reasoning", max_tokens: 64 })).toBe("thought");
  expect(await new FreeLLM([thinkerProv()]).text("hi", { max_tokens: 64 })).toBe("thought"); // nothing else to try
});

it("capped requests still learn to leave a hung provider", async () => {
  const calls = mockFetch((url, _body, init) =>
    url.startsWith("https://plain.test") ? later(600, init, () => new Response(OK("late"))) : new Response(OK("thought")),
  );
  const llm = new FreeLLM([thinkerProv(), plainProv("plain", 3)], { hedge: 0.1 });
  const t0 = performance.now();
  // the tie puts the plain provider first; it hangs; the hedge goes to the
  // other provider, not to the hung one's second model
  expect(await llm.text("hi", { max_tokens: 64 })).toBe("thought");
  expect(performance.now() - t0).toBeLessThan(500);
  for (let i = 0; i < 3; i++) {
    // ... and it is now known to be slow: no longer a tie
    expect(await llm.text("hi", { max_tokens: 64 })).toBe("thought");
  }
  expect(calls.filter((c) => c.url.startsWith("https://plain.test")).length).toBe(1);
});

it("a capped request reaches the next provider before a second dead model", async () => {
  const calls = mockFetch((url) =>
    url.startsWith("https://dead.test")
      ? new Response('{"error": {"message": "model not found"}}', { status: 404 })
      : new Response(OK("thought")),
  );
  const llm = new FreeLLM([thinkerProv(), plainProv("dead", 14)], { hedge: false });
  expect(await llm.text("hi", { max_tokens: 64 })).toBe("thought");
  expect(calls.filter((c) => c.url.startsWith("https://dead.test")).length).toBe(1); // not twelve attempts on one provider
});

const twoKeys = () =>
  new Provider(["k-1", "k-2"], { name: "a", baseUrl: "https://a.test/v1", rpm: null, models: [modelSpec("m", ["chat"])] });

it("a hedge goes to another provider, not to the hung one's next key", async () => {
  const calls = mockFetch((url, _body, init) =>
    url.startsWith("https://a.test") ? later(2000, init, () => new Response(OK("late"))) : new Response(OK("fast")),
  );
  const llm = new FreeLLM([twoKeys(), prov("b")], { hedge: 0.1 });
  const t0 = performance.now();
  expect(await llm.text("hi")).toBe("fast"); // keys rotate between picks: the hedge used to go to k-2
  expect(performance.now() - t0).toBeLessThan(1500);
  expect(calls.filter((c) => c.url.startsWith("https://a.test")).length).toBe(1);
});

it("with one provider the hedge still goes to its next key", async () => {
  let n = 0;
  const calls = mockFetch((_url, _body, init) => (++n === 1 ? later(2000, init, () => new Response(OK("late"))) : new Response(OK("fast"))));
  const llm = new FreeLLM([twoKeys()], { hedge: 0.1 });
  const t0 = performance.now();
  expect(await llm.text("hi")).toBe("fast");
  expect(performance.now() - t0).toBeLessThan(1500);
  expect(new Set(calls.map((c) => c.headers.Authorization ?? c.headers.authorization)).size).toBe(2); // nowhere else to go
});

const rejected = () => new Response(JSON.stringify({ error: { message: "unsupported parameter: response_format" } }), { status: 400 });
const host = (url: string) => new URL(url).hostname.split(".")[0];

it("two rejections do not abandon an attempt that is still running", async () => {
  const calls = mockFetch((url, _body, init) => {
    if (host(url) === "a") return later(500, init, () => new Response(OK("from a")));
    return host(url) === "d" ? new Response(OK("from d")) : rejected();
  });
  const llm = new FreeLLM([prov("a"), prov("b"), prov("c"), prov("d")], { hedge: 0.1 });
  // a took the request and is working on it; b and c refuse it. That used to
  // throw BadRequest on the spot and throw a's answer away.
  expect(await llm.text("hi")).toBe("from a");
  expect(calls.map((c) => host(c.url)).sort()).toEqual(["a", "b", "c"]); // nothing new once it was refused twice
});

it("two rejections still throw when the running attempt fails too", async () => {
  const calls = mockFetch((url, _body, init) => {
    if (host(url) === "a") return later(400, init, () => new Response("overloaded", { status: 503 }));
    return host(url) === "d" ? new Response(OK("from d")) : rejected();
  });
  const llm = new FreeLLM([prov("a"), prov("b"), prov("c"), prov("d")], { hedge: 0.1 });
  const t0 = performance.now();
  await expect(llm.text("hi")).rejects.toBeInstanceOf(BadRequest);
  expect(performance.now() - t0).toBeGreaterThanOrEqual(350); // it waited for a, and no longer
  expect(calls.some((c) => host(c.url) === "d")).toBe(false);
});

it("two rejections throw at the deadline when the running attempt hangs", async () => {
  mockFetch((url, _body, init) => (host(url) === "a" ? later(2000, init, () => new Response(OK("late"))) : rejected()));
  const llm = new FreeLLM([prov("a"), prov("b"), prov("c")], { hedge: 0.1, timeout: 0.6 });
  const t0 = performance.now();
  await expect(llm.text("hi")).rejects.toBeInstanceOf(BadRequest); // the rejection, not "no providers available"
  const took = performance.now() - t0;
  expect(took).toBeGreaterThanOrEqual(500); // at the deadline: not at once, not when a returns
  expect(took).toBeLessThan(1500);
});

it("with no timeout, two rejections wait a bounded time", async () => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "performance", "Date"] });
  try {
    mockFetch((url, _body, init) => (host(url) === "a" ? later(3_600_000, init, () => new Response(OK("late"))) : rejected()));
    const llm = new FreeLLM([prov("a"), prov("b"), prov("c")], { hedge: 0.1, timeout: 0 });
    let settled = false;
    const call = llm.text("hi").then(
      () => ((settled = true), null),
      (e) => ((settled = true), e),
    );
    await vi.advanceTimersByTimeAsync((engine.REJECTED_PATIENCE - 5) * 1000);
    expect(settled).toBe(false); // refused twice, and still waiting for a
    await vi.advanceTimersByTimeAsync(10_000);
    expect(settled).toBe(true); // no deadline to end the wait, and still it ends
    expect(await call).toBeInstanceOf(BadRequest);
  } finally {
    vi.useRealTimers();
  }
});

it("hedge time gives a thinking stream bounded patience", () => {
  const d = 3;
  expect(engine.hedgeTime(100, 0, d, null)).toBe(103); // nothing heard: the plain delay
  expect(engine.hedgeTime(100, 104, d, null)).toBe(107); // heard at 104: one delay of silence from there
  expect(engine.hedgeTime(100, 111.5, d, null)).toBe(100 + engine.THINKING_PATIENCE * d); // ... with an end
  expect(engine.hedgeTime(100, 104, d, 118)).toBe(106); // no later than a third of the way to the deadline
  expect(engine.hedgeTime(100, 100.5, d, 102)).toBe(103); // and never sooner than the plain delay
});

it("a stream that is thinking is not hedged", async () => {
  const calls = mockFetch((url, _body, init) =>
    url.startsWith("https://a.test") ? slowSse(thinking(750), init) : sse(SSE_OK, DONE),
  );
  const events: string[] = [];
  const llm = new FreeLLM([prov("a"), prov("b")], { hedge: 0.3, onEvent: (e) => events.push(e.kind) });
  // 0.75 s of reasoning: longer than the delay, inside the patience (1.2 s)
  expect((await collect(llm.stream("hi"))).join("")).toBe("answer");
  expect(calls.length).toBe(1);
  expect(events).not.toContain("hedge");
});

it("a stream that thinks too long is hedged", async () => {
  mockFetch((url, _body, init) => (url.startsWith("https://a.test") ? slowSse(thinking(2000), init) : sse(SSE_OK, DONE)));
  const llm = new FreeLLM([prov("a"), prov("b")], { hedge: 0.1 });
  const t0 = performance.now();
  expect((await collect(llm.stream("hi"))).join("")).toBe("hi"); // the patience ends 0.4 s in
  const took = performance.now() - t0;
  expect(took).toBeGreaterThan(300);
  expect(took).toBeLessThan(1500);
});

it("a thinking stream is hedged in time for a short deadline", async () => {
  mockFetch((url, _body, init) => (url.startsWith("https://a.test") ? slowSse(thinking(2000), init) : sse(SSE_OK, DONE)));
  const llm = new FreeLLM([prov("a"), prov("b")], { hedge: 0.3, timeout: 1 });
  expect((await collect(llm.stream("hi"))).join("")).toBe("hi"); // hedged a third of the way to the deadline, not 1.2 s in
});

it("a stream that goes quiet after thinking is still hedged", async () => {
  mockFetch((url, _body, init) => (url.startsWith("https://a.test") ? slowSse(goesQuiet(), init) : sse(SSE_OK, DONE)));
  const llm = new FreeLLM([prov("a"), prov("b")], { hedge: 0.1 });
  const t0 = performance.now();
  expect((await collect(llm.stream("hi"))).join("")).toBe("hi");
  expect(performance.now() - t0).toBeLessThan(600);
});

it("a concurrency limit rests the key for a moment, not a minute", () => {
  const exc = classify(429, {}, BUSY, "requesty") as RateLimited;
  expect(exc).toBeInstanceOf(RateLimited);
  expect([exc.busy, exc.retryAfter]).toEqual([true, null]);
  const timed = classify(429, { "retry-after": "7" }, BUSY, "requesty") as RateLimited;
  expect([timed.busy, timed.retryAfter]).toEqual([false, 7]); // the provider's own time wins
  expect((classify(429, {}, '{"error": {"message": "Rate limit exceeded"}}', "requesty") as RateLimited).busy).toBe(false);

  const p = prov("a");
  const k = p.keys[0];
  const cand = { provider: p, key: k, model: "m" };
  engine.applyError(cand, exc, 100);
  expect([k.cooldownUntil, k.lastError]).toEqual([100 + CONCURRENCY_RETRY, "rate_limited:busy"]);
  engine.applyError(cand, exc, 100.05); // a second attempt that was already on its way: not a stuck slot
  expect(k.cooldownUntil).toBe(100.05 + CONCURRENCY_RETRY);
  engine.applyError(cand, exc, 103); // refused again after resting: the provider still counts something
  expect(k.cooldownUntil).toBe(103 + CONCURRENCY_STUCK_RETRY);
  engine.applySuccess(cand, 50, 140);
  engine.applyError(cand, exc, 141); // a success in between starts over
  expect(k.cooldownUntil).toBe(141 + CONCURRENCY_RETRY);
  const muchLater = k.cooldownUntil + CONCURRENCY_STUCK_WINDOW + 1;
  engine.applyError(cand, exc, muchLater); // and so does a long time
  expect(k.cooldownUntil).toBe(muchLater + CONCURRENCY_RETRY);

  const fresh = prov("f"); // a marker restored from saved state, its rest long over (cooldown 0)
  fresh.keys[0].lastError = "rate_limited:busy";
  engine.applyError({ provider: fresh, key: fresh.keys[0], model: "m" }, exc, 5);
  expect(fresh.keys[0].cooldownUntil).toBe(5 + CONCURRENCY_RETRY);

  const q = prov("q"); // a provider that scopes its 429s to the model keeps its usual bench
  exc.scope = "upstream";
  engine.applyError({ provider: q, key: q.keys[0], model: "m" }, exc, 100);
  expect(q.modelWait("m", 100)).toBe(engine.MODEL_THROTTLE_TTL);
  expect(q.keys[0].cooldownUntil).toBe(0);
});

it("a hedge refused for concurrency does not bench the only key", async () => {
  let seen = 0;
  mockFetch((_url, _body, init) => {
    seen++;
    return seen > 1 ? new Response(BUSY, { status: 429 }) : later(300, init, () => new Response(OK("done")));
  });
  const a = plainProv("a", 2);
  const llm = new FreeLLM([a], { hedge: 0.05 });
  expect(await llm.text("hi")).toBe("done");
  expect(seen).toBe(2); // the hedge went out on the busy key and was refused
  expect(a.keys[0].cooldownUntil - performance.now() / 1000).toBeLessThan(CONCURRENCY_RETRY);
});
