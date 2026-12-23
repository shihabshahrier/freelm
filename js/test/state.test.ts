import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import { providerStatus } from "../src/engine.js";
import { FreeLLM, Groq, OpenRouter, Requesty, StateStore } from "../src/index.js";
import { modelSpec } from "../src/registry.js";
import { keyId } from "../src/state.js";

const OK = JSON.stringify({
  id: "x",
  model: "m",
  choices: [{ index: 0, message: { role: "assistant", content: "hi" }, finish_reason: "stop" }],
  usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
});

afterEach(() => {
  vi.unstubAllGlobals();
  delete process.env.FREELM_CACHE_DIR;
});

it("roundtrips quota/cooldown/disable across 'restarts'", () => {
  const dir = mkdtempSync(join(tmpdir(), "freelm-state-"));
  const store = new StateStore(join(dir, "state.json"));
  const p = new OpenRouter("sk-or-abc", { discover: false });
  const k = p.keys[0];
  const now = 100;
  k.rpdUsed = 7;
  k.rpdReset = now + 1000;
  k.cooldownUntil = now + 30;
  k.disabled = true;
  k.lastError = "auth:401";
  store.save([p], now);

  const p2 = new OpenRouter("sk-or-abc", { discover: false });
  store.loadInto([p2], 5); // fresh process: different monotonic origin
  const k2 = p2.keys[0];
  expect(k2.rpdUsed).toBe(7);
  expect(k2.disabled).toBe(true);
  expect(k2.lastError).toBe("auth:401");
  expect(k2.cooldownUntil).toBeGreaterThan(5);
  expect(k2.rpdReset).toBeGreaterThan(5);
});

it("never writes raw keys", () => {
  const dir = mkdtempSync(join(tmpdir(), "freelm-state-"));
  const store = new StateStore(join(dir, "state.json"));
  store.save([new OpenRouter("sk-or-supersecret-key", { discover: false })], 0);
  expect(readFileSync(join(dir, "state.json"), "utf-8")).not.toContain("supersecret");
});

it("ignores a corrupt file", () => {
  const dir = mkdtempSync(join(tmpdir(), "freelm-state-"));
  const f = join(dir, "state.json");
  writeFileSync(f, "{not json");
  const store = new StateStore(f);
  const p = new OpenRouter("k", { discover: false });
  store.loadInto([p], 0); // must not throw
  expect(p.keys[0].rpdUsed).toBe(0);
  store.save([p], 0);
  expect(() => JSON.parse(readFileSync(f, "utf-8"))).not.toThrow();
});

it("client persist=true survives a restart", async () => {
  process.env.FREELM_CACHE_DIR = mkdtempSync(join(tmpdir(), "freelm-state-"));
  vi.stubGlobal("fetch", vi.fn(async () => new Response(OK, { status: 200 })));
  const llm = new FreeLLM([new OpenRouter("sk-or-x", { discover: false })], { persist: true });
  await llm.chat("hello");
  const used = llm.providers[0].keys[0].rpdUsed;
  expect(used).toBe(1);

  const llm2 = new FreeLLM([new OpenRouter("sk-or-x", { discover: false })], { persist: true });
  expect(llm2.providers[0].keys[0].rpdUsed).toBe(used);
});

// -- 0.7.5: the daily count follows the provider's own day ---------------------
const MIDNIGHT = 1_800_000_000 - (1_800_000_000 % 86400) + 86400; // a 00:00 UTC

/** A wall clock the test moves by hand (seconds). */
function fakeWall(t: number) {
  const w = { t };
  const spy = vi.spyOn(Date, "now").mockImplementation(() => w.t * 1000);
  return { w, restore: () => spy.mockRestore() };
}

function stateFile(rpdResetWall: number): StateStore {
  const f = join(mkdtempSync(join(tmpdir(), "freelm-state-")), "state.json");
  writeFileSync(f, JSON.stringify({ [keyId("openrouter", "sk-or-abc")!]: { rpd_used: 50, rpd_reset_wall: rpdResetWall } }));
  return new StateStore(f);
}

it("OpenRouter's daily count starts over at 00:00 UTC", () => {
  const { w, restore } = fakeWall(MIDNIGHT - 1800);
  try {
    const k = new OpenRouter("sk-or-abc", { discover: false }).keys[0];
    expect(k.dailyReset).toBe("utc");
    const now = 1000;
    expect(k.ready(now)).toBe(true);
    k.rpdUsed = k.rpd!; // the day's 50 are spent, half an hour before 00:00 UTC
    expect(k.ready(now)).toBe(false);
    expect(k.waitTime(now)).toBeCloseTo(1800, 3);
    w.t += 1799;
    expect(k.ready(now + 1799)).toBe(false);
    w.t += 2;
    expect(k.ready(now + 1801)).toBe(true); // 00:00 UTC has passed, not 24 hours
    expect(k.rpdUsed).toBe(0);
    k.rpdUsed = k.rpd!; // the new day's count lasts until the next 00:00 UTC
    expect(k.waitTime(now + 1801)).toBeCloseTo(86399, 3);
  } finally {
    restore();
  }
});

it("the UTC count follows the wall clock through a sleep", () => {
  // a suspended machine: the monotonic clock stood still, the wall clock did not
  const { w, restore } = fakeWall(MIDNIGHT - 1800);
  try {
    const k = new OpenRouter("sk-or-abc", { discover: false }).keys[0];
    const now = 1000;
    expect(k.ready(now)).toBe(true);
    k.rpdUsed = k.rpd!;
    expect(k.ready(now)).toBe(false);
    w.t = MIDNIGHT + 8 * 3600;
    expect(k.ready(now + 60)).toBe(true);
    expect(k.rpdUsed).toBe(0);
  } finally {
    restore();
  }
});

it("other daily caps still run 24 hours from first use", () => {
  const { w, restore } = fakeWall(MIDNIGHT - 1800);
  try {
    const k = new Requesty("rq-abc", { discover: false }).keys[0];
    expect(k.dailyReset).toBe("rolling");
    const now = 1000;
    expect(k.ready(now)).toBe(true);
    k.rpdUsed = k.rpd!;
    expect(k.waitTime(now)).toBeCloseTo(86400, 3);
    w.t += 1801;
    expect(k.ready(now + 1801)).toBe(false);
  } finally {
    restore();
  }
});

it("a saved count from yesterday's UTC day is dropped", () => {
  // a 0.7.4 state file: 24 hours from first use, begun at 22:00 UTC yesterday
  const { restore } = fakeWall(MIDNIGHT + 3600);
  try {
    const p = new OpenRouter("sk-or-abc", { discover: false });
    stateFile(MIDNIGHT + 22 * 3600).loadInto([p], 5);
    expect(p.keys[0].rpdUsed).toBe(0);
    expect(p.keys[0].ready(5)).toBe(true);
  } finally {
    restore();
  }
});

it("a saved count from today is kept until 00:00 UTC", () => {
  // a 0.7.4 state file whose 24 hours began at 00:30 UTC today
  const { restore } = fakeWall(MIDNIGHT + 3600);
  try {
    const p = new OpenRouter("sk-or-abc", { discover: false });
    stateFile(MIDNIGHT + 1800 + 86400).loadInto([p], 5);
    const k = p.keys[0];
    expect(k.rpdUsed).toBe(50);
    expect(k.ready(5)).toBe(false);
    expect(k.waitTime(5)).toBeCloseTo(23 * 3600, 3); // 00:00 UTC, not 00:30
  } finally {
    restore();
  }
});

it("a UTC count roundtrips within the day only", () => {
  const { w, restore } = fakeWall(MIDNIGHT + 3600);
  try {
    const f = join(mkdtempSync(join(tmpdir(), "freelm-state-")), "state.json");
    const store = new StateStore(f);
    const p = new OpenRouter("sk-or-abc", { discover: false });
    expect(p.keys[0].ready(100)).toBe(true);
    p.keys[0].rpdUsed = 7;
    store.save([p], 100);
    const saved = JSON.parse(readFileSync(f, "utf8"));
    expect(Object.values(saved).map((e: any) => e.rpd_reset_wall)).toEqual([MIDNIGHT + 86400]);

    w.t += 3600; // later the same UTC day
    const p2 = new OpenRouter("sk-or-abc", { discover: false });
    store.loadInto([p2], 5);
    expect(p2.keys[0].rpdUsed).toBe(7);

    w.t = MIDNIGHT + 86400 + 60; // the next UTC day
    const p3 = new OpenRouter("sk-or-abc", { discover: false });
    store.loadInto([p3], 5);
    expect(p3.keys[0].rpdUsed).toBe(0);
  } finally {
    restore();
  }
});

// -- 0.7.5: a key whose models are all benched says so, with a time -----------
it("all models benched: the status line says when one returns", () => {
  const p = new Groq("gsk-abc", { models: [modelSpec("m-a", ["chat"]), modelSpec("m-b", ["chat"])], discover: false });
  const k = p.keys[0];
  const now = 100;
  k.benchModel("m-a", now + 45);
  k.benchModel("m-b", now + 300);
  expect(providerStatus([p], now)).toEqual(["groq: no usable model (all benched) ~45s"]);
});

it("health() lists benched models", () => {
  const p = new Groq("gsk-abc", { models: [modelSpec("m-a", ["chat"]), modelSpec("m-b", ["chat"])], discover: false });
  p.keys[0].benchModel("m-a", performance.now() / 1000 + 45);
  const row = new FreeLLM([p]).health()[0];
  expect(row.ready).toBe(true); // the key itself is fine
  expect(Object.keys(row.benched)).toEqual(["m-a"]);
  expect(row.benched["m-a"]).toBeGreaterThan(40);
  expect(row.benched["m-a"]).toBeLessThanOrEqual(45);
});
