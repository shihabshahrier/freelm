import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { save } from "../src/cache.js";
import { discover, toSpecs } from "../src/discovery.js";
import { Groq } from "../src/providers/groq.js";
import { Mistral } from "../src/providers/mistral.js";
import { OpenRouter } from "../src/providers/openrouter.js";
import { resolveModels } from "../src/registry.js";

describe("toSpecs", () => {
  it("detects reasoning by name and orders it last", () => {
    const specs = toSpecs(
      [
        { id: "vendor/gpt-oss-120b", context_length: 8192 },
        { id: "vendor/llama-3.3-70b", context_length: 8192 },
      ],
      false,
    );
    expect(specs[0].id).toBe("vendor/llama-3.3-70b");
    expect(specs[specs.length - 1].id).toBe("vendor/gpt-oss-120b");
    expect(specs[specs.length - 1].tags).toContain("reasoning");
  });

  it("filters non-chat models", () => {
    const ids = toSpecs(
      [
        { id: "vendor/chat-70b", context_length: 8192 },
        { id: "whisper-large-v3" },
        { id: "vendor/text-embedding-3" },
        { id: "playai-tts" },
        { id: "vendor/llama-guard-8b", context_length: 8192 },
      ],
      false,
    ).map((s) => s.id);
    expect(ids).toEqual(["vendor/chat-70b"]);
  });

  it("free_only filter + order (large, small, reasoning)", () => {
    const ids = toSpecs(
      [
        { id: "vendor/big-70b:free", context_length: 131072, supported_parameters: ["tools"] },
        { id: "vendor/small-8b:free", context_length: 8192 },
        { id: "vendor/think-70b:free", context_length: 200000, supported_parameters: ["tools", "reasoning"] },
        { id: "vendor/paid-70b", context_length: 1000 },
      ],
      true,
    ).map((s) => s.id);
    expect(ids).toEqual(["vendor/big-70b:free", "vendor/small-8b:free", "vendor/think-70b:free"]);
  });
});

describe("discover", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    delete process.env.FREELM_CACHE_DIR;
  });

  it("refetches live when the cached list yields no usable specs", async () => {
    process.env.FREELM_CACHE_DIR = mkdtempSync(join(tmpdir(), "freelm-test-"));
    save("openrouter", [{ id: "whisper-large-v3" }]); // filters down to nothing
    const live = { data: [{ id: "vendor/big-70b:free", context_length: 131072 }] };
    const fetchMock = vi.fn(async () => new Response(JSON.stringify(live), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);

    const p = new OpenRouter("k");
    expect(await discover(p)).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(1); // stale-empty cache did not block the live fetch
    expect(p.models.map((m) => m.id)).toEqual(["vendor/big-70b:free"]);
  });
});

// Groq's catalog as it answered on 2026-12-07: ids and context only, no capability fields
const GROQ_JSON = {
  data: [
    { id: "allam-2-7b", context_window: 4096 },
    { id: "openai/gpt-oss-120b", context_window: 131072 },
    { id: "qwen/qwen3.8-27b", context_window: 131072 },
    { id: "whisper-large-v3", context_window: 448 },
  ],
};

describe("discover: catalogs that say nothing about capabilities", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    delete process.env.FREELM_CACHE_DIR;
  });
  const stub = (payload: unknown) => {
    process.env.FREELM_CACHE_DIR = mkdtempSync(join(tmpdir(), "freelm-test-"));
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(payload), { status: 200 })));
  };

  it("keeps the built-in tools tag, so chat:tools still reaches the provider", async () => {
    stub(GROQ_JSON);
    const p = new Groq("k");
    expect(await discover(p)).toBe(true);
    const byId = new Map(p.models.map((m) => [m.id, m]));
    expect(byId.get("qwen/qwen3.8-27b")!.tags).toContain("tools");
    expect(byId.get("openai/gpt-oss-120b")!.tags).toContain("tools");
    expect(byId.get("allam-2-7b")!.tags).not.toContain("tools"); // not built in: nothing is invented
    expect(resolveModels(p.models, "chat:tools")).toEqual(["qwen/qwen3.8-27b", "openai/gpt-oss-120b"]);
  });

  it("ranks a tiny-context model last for auto", async () => {
    stub(GROQ_JSON);
    const p = new Groq("k");
    await discover(p);
    expect(p.models.map((m) => m.id)).toEqual(["qwen/qwen3.8-27b", "openai/gpt-oss-120b", "allam-2-7b"]);
  });

  it("lets a catalog that does describe capabilities overrule the built-in list", async () => {
    const p = new Mistral("k");
    expect(p.models[0].tags).toContain("tools");
    stub({ data: [{ id: p.models[0].id, capabilities: { completion_chat: true, function_calling: false } }] });
    expect(await discover(p)).toBe(true);
    expect(p.models[0].tags).not.toContain("tools");
  });
});

describe("toSpecs: catalog shapes met on 2026-12-07", () => {
  it("drops a tool-only decoder: it is not a chat model", () => {
    // OpenRouter's entry for scaledown/toolcall:free; plain chat got HTTP 400 from it
    const data = [
      { id: "scaledown/toolcall:free", context_length: 1000000, supported_parameters: ["tool_choice", "tools"] },
      { id: "vendor/chat-70b:free", context_length: 131072, supported_parameters: ["max_tokens", "temperature", "tool_choice", "tools"] },
    ];
    expect(toSpecs(data, true).map((s) => s.id)).toEqual(["vendor/chat-70b:free"]);
  });

  it("reads Requesty's top-level prices and supports_* flags", () => {
    const raw = [
      { id: "nvidia/free-30b", api: "chat", input_price: 0, output_price: 0, cached_price: 0,
        pricing: [{ prompt_tokens_threshold: 0, input_price: 0, output_price: 0 }], context_window: 1048576,
        supports_tool_calling: true, supports_vision: false, supports_reasoning: true },
      { id: "vendor/paid-70b", api: "chat", input_price: 1.54e-6, output_price: 4.84e-6, supports_tool_calling: true },
      { id: "vendor/free-image", input_price: 0, output_price: 0, supports_output_text: false },
    ];
    const specs = toSpecs(raw, true);
    expect(specs.map((s) => s.id)).toEqual(["nvidia/free-30b"]); // paid and image-only entries dropped
    expect(specs[0].tags).toEqual(expect.arrayContaining(["tools", "reasoning"]));
    expect(specs[0].tags).not.toContain("vision");
    expect([specs[0].ctx, specs[0].free]).toEqual([1048576, true]);
    expect(Object.fromEntries(toSpecs(raw.slice(0, 2), false).map((s) => [s.id, s.free]))).toEqual({ "nvidia/free-30b": true, "vendor/paid-70b": false });
  });
});
