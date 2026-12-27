<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/shihabshahrier/freelm/main/assets/freelm-logo-dark.png">
    <img src="https://raw.githubusercontent.com/shihabshahrier/freelm/main/assets/freelm-logo-light.png" alt="freelm: free LLM API for Node.js and TypeScript" width="340">
  </picture>
</p>

# freelm — free LLM API for Node.js & TypeScript (OpenAI-compatible, auto-failover)

[![npm](https://img.shields.io/npm/v/freelm?label=npm)](https://www.npmjs.com/package/freelm)
[![CI](https://github.com/shihabshahrier/freelm/actions/workflows/js-ci.yml/badge.svg)](https://github.com/shihabshahrier/freelm/actions/workflows/js-ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/shihabshahrier/freelm/blob/main/LICENSE)
[![npm downloads](https://img.shields.io/npm/dm/freelm?label=npm%20downloads)](https://www.npmjs.com/package/freelm)

[Quick start](#start-in-60-seconds) · [Claude Code](#claude-code-on-free-models) · [Codex CLI](#codex-cli-on-free-models) ·
[Providers](#providers--environment) · [FAQ](#faq) ·
[Docs](https://shahriarlabs.com/products/freelm/docs/) · [Free-tier limits](https://shahriarlabs.com/products/freelm/free-tiers/) · [Error reference](https://shahriarlabs.com/products/freelm/errors/)

**freelm turns the free tiers of Google Gemini, Groq, OpenRouter, Cloudflare Workers AI, Z.ai, Cohere, Requesty and
NVIDIA NIM into one OpenAI-compatible LLM — in your TypeScript code, or as a local `/v1` endpoint for any tool (`npx freelm serve`).**
A free-only, lightweight alternative to LiteLLM or an OpenRouter account: it rotates your keys, falls back across
providers on rate limits, outages and retired models, races a slow provider against the next one (a hung provider
costs ~6 s, not a 60 s failure), and discovers which models are free today. A library, not a server to babysit: zero
dependencies, ESM + CommonJS, runs in Node, Workers and browsers, and your own keys go straight to each provider (no
relay, dashboard or admin port).

> Also on PyPI with the same engine: [`pip install freelm`](https://pypi.org/project/freelm/).

```bash
npm install freelm        # Node >= 20
```

```ts
import { FreeLLM } from "freelm";

const llm = FreeLLM.fromEnv();     // reads GEMINI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY, ...
console.log(await llm.text("Explain failover in one sentence."));
```

## Start in 60 seconds

**Zero keys?** `npx freelm chat "hello"` already works: with no keys set, the CLI falls back to keyless public
endpoints (Kilo Gateway free routes, OVHcloud anonymous) and says so — low limits, free routes may log prompts. In
code that's opt-in: `FreeLLM.fromEnv({ keyless: "auto" })` or `FREELM_KEYLESS=1`.

1. Get one free key (no card): [Google AI Studio](https://aistudio.google.com/apikey); add
   [Groq](https://console.groq.com/keys) / [OpenRouter](https://openrouter.ai/keys) for failover.
2. `export GEMINI_API_KEY=...`
3. `npx freelm doctor` — one tiny request per key; says exactly what's wrong and where to get a new key.

## Local OpenAI-compatible endpoint

```bash
npx freelm serve          # → http://127.0.0.1:4000/v1  (/v1/chat/completions with SSE, /v1/models, /health)
```

Point the OpenAI SDK, LangChain, LlamaIndex, Continue, Cline, Aider, Open WebUI or n8n at
`http://127.0.0.1:4000/v1` with any API key and model `auto`. With the Vercel AI SDK:

```ts
import { createOpenAICompatible } from "@ai-sdk/openai-compatible";
import { generateText } from "ai";

const freelm = createOpenAICompatible({ name: "freelm", baseURL: "http://127.0.0.1:4000/v1" });
const { text } = await generateText({ model: freelm("auto"), prompt: "hi" });
```

Embed it instead of using the CLI: `import { serve } from "freelm"; await serve({ port: 4000 });`. It binds to
localhost; set `apiKey` / `--api-key` before exposing it.

## Claude Code on free models

```bash
npx freelm claude                          # Claude Code, answered by your free keys
npx freelm claude -p "explain this repo"   # every other argument goes to `claude`
```

Starts the router on a private local port with a one-time token and runs
[Claude Code](https://claude.com/claude-code) pointed at it, for that one process: nothing is written to its settings
and your Claude login is left as it was. Calls with tools go to a free model that can call tools, small background
calls to a fast one; `--model large` pins every call and `--log FILE` records which model served each request.

`npx freelm serve` answers the same Anthropic Messages API (`POST /v1/messages`, streaming and tool use included, and
`/v1/messages/count_tokens`): set `ANTHROPIC_BASE_URL=http://127.0.0.1:4000` (no `/v1`) and any
`ANTHROPIC_AUTH_TOKEN`. Free models are not Claude, and web search, extended thinking, PDF input and prompt caching
are not available there: the [main README](https://github.com/shihabshahrier/freelm#claude-code-on-free-models) lists
what was tested and what to expect. freelm is not affiliated with Anthropic.

## Codex CLI on free models

```bash
npx freelm codex                           # Codex, answered by your free keys
npx freelm codex exec "explain this repo"  # every other argument goes to `codex`
```

Starts the router on a private local port with a one-time token and runs the
[Codex CLI](https://developers.openai.com/codex/cli) with a model provider that points at it, for that one command:
nothing is written to `~/.codex/config.toml` and your ChatGPT login is left as it was. `--model large` pins every
call and `--log FILE` records which model served each request.

`npx freelm serve` answers the same OpenAI Responses API (`POST /v1/responses`, streaming and tools included) for the
OpenAI SDKs' `responses.create`. It keeps no state, so send the conversation in `input`. Web search and other hosted
tools are not available there: the [main README](https://github.com/shihabshahrier/freelm#codex-cli-on-free-models)
lists what was tested and what to expect. freelm is not affiliated with OpenAI.

## Usage

```ts
import { FreeLLM, GoogleAIStudio, Groq, OpenRouter } from "freelm";

const llm = new FreeLLM(
  [new GoogleAIStudio("AIza..."), new Groq("gsk_..."), new OpenRouter("sk-or-...")],
  { strategy: "smart" },   // smart (default) | priority | round_robin | quota_aware | latency
);

const r = await llm.chat([{ role: "user", content: "Write a haiku about failover." }], { model: "chat:fast" });
console.log(r.text, "via", r.provider, r.model);

// streaming — fails over before the first token; cancel with an AbortSignal
for await (const chunk of llm.stream("Count to five.", { signal: AbortSignal.timeout(30_000) })) process.stdout.write(chunk);

// raw chat.completion.chunk objects (tool-call deltas, finish_reason, usage)
for await (const c of llm.streamChunks(msgs, { tools })) console.log(c.choices[0].delta);

// tools / JSON mode pass straight through
const t = await llm.chat(msgs, { model: "chat:tools", tools, tool_choice: "auto" });
t.toolCalls;
```

**Drop-in for the OpenAI SDK:**

```ts
// import OpenAI from "openai";
import { OpenAI } from "freelm/compat";

const client = new OpenAI();   // { apiKey, baseURL, ... } accepted and ignored; keys come from the environment
const r = await client.chat.completions.create({ model: "auto", messages: [{ role: "user", content: "hi" }] });
const stream = await client.chat.completions.create({ model: "auto", messages, stream: true }, { signal });
for await (const chunk of stream) process.stdout.write(chunk.choices[0].delta.content ?? "");
```

## Providers & environment

| Provider | Free key | Variable (comma-separate for several keys) |
|----------|----------|------------------------------------------|
| Google AI Studio | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) | `GEMINI_API_KEY` / `GOOGLE_API_KEY` / `FREELM_GOOGLE_KEYS` |
| Groq | [console.groq.com/keys](https://console.groq.com/keys) | `GROQ_API_KEY` / `FREELM_GROQ_KEYS` |
| OpenRouter (`:free` models) | [openrouter.ai/keys](https://openrouter.ai/keys) | `OPENROUTER_API_KEY` / `FREELM_OPENROUTER_KEYS` |
| Cloudflare Workers AI (10,000 Neurons/day) | [dash.cloudflare.com](https://dash.cloudflare.com/profile/api-tokens) | `CLOUDFLARE_API_TOKEN` / `FREELM_CLOUDFLARE_KEYS` **+** `CLOUDFLARE_ACCOUNT_ID` |
| Z.ai (free GLM Flash models only, guarded) | [z.ai](https://z.ai/manage-apikey/apikey-list) | `ZAI_API_KEY` / `FREELM_ZAI_KEYS` |
| Cohere (trial key: free, non-commercial) | [dashboard.cohere.com](https://dashboard.cohere.com/api-keys) | `COHERE_API_KEY` / `CO_API_KEY` / `FREELM_COHERE_KEYS` |
| Requesty (zero-priced models only, guarded) | [app.requesty.ai](https://app.requesty.ai) | `REQUESTY_API_KEY` / `FREELM_REQUESTY_KEYS` |
| Kilo Gateway (works keyless) | [app.kilo.ai](https://app.kilo.ai) | `KILO_API_KEY` / `FREELM_KILO_KEYS` (optional) |
| OVHcloud AI Endpoints | none — anonymous only | — |
| Cerebras (trial credits, no longer permanently free) | [cloud.cerebras.ai](https://cloud.cerebras.ai) | `CEREBRAS_API_KEY` / `FREELM_CEREBRAS_KEYS` |
| Mistral (no longer free: the API needs a subscription) | [console.mistral.ai](https://console.mistral.ai/api-keys) | `MISTRAL_API_KEY` / `FREELM_MISTRAL_KEYS` |
| NVIDIA NIM | [build.nvidia.com](https://build.nvidia.com/settings/api-keys) | `NVIDIA_API_KEY` / `NIM_API_KEY` / `FREELM_NIM_KEYS` |

Any other OpenAI-compatible endpoint: `new Provider("key", { name: "myhost", baseUrl: "https://.../v1", models: [modelSpec("id", ["chat"])] })`.

## Models

`"auto"` / `"chat"` (best available, non-thinking first), `"chat:fast"`, `"chat:large"`, `"chat:small"`,
`"chat:tools"` / `"vision"` (only capable models), `"reasoning"`, a concrete id (routed only to providers that list
it), or an ordered fallback list `["vendor/id", "chat:fast"]`. Bias discovered lists with `prefer: [...]`; rank
providers with `priority` (lower = first). Free model ids churn, so freelm discovers them live and benches retired or
overloaded models on the first 404/410/503 instead of retrying them.

Turn thinking off with `reasoning: false`: `llm.text("...", { reasoning: false })` for one call,
`new FreeLLM(providers, { reasoning: false })` for every call (a call can still pass `reasoning: true`),
`freelm serve --no-reasoning` (`FREELM_REASONING=off`) for everything the gateway serves, or `"reasoning": false` in
the body of one `/v1/chat/completions` request. Each provider has its own field for it and freelm sends the right
one, so the option survives a failover. It is a request, not a guarantee: a model that cannot stop gets the lowest
effort it accepts, and where no switch is known the request goes out unchanged. A model that rejects the field is
asked again without it in the same attempt, so its objection to the field normally
does not fail the call. A call
that sets `reasoning_effort`, `thinking` or a `reasoning` object itself is sent as written.

## Reliability, observability, persistence

- A slow or hung provider doesn't hold the call: after a few seconds (3× its usual latency, clamped; ~3 s for a
  stream's first token) the next provider starts in parallel and the first answer wins — the slow request is aborted
  and remembered. `{ hedge: false }` = one attempt at a time; `{ hedge: 2 }` = fixed 2 s.
- Smart routing (default `strategy`): providers ranked by measured latency; unknown ones count as typical so they get
  tried; measurements expire after 10 minutes.
- Every failure fails over: 429 → rotate key (or bench just the model where quotas are per-model); 5xx/timeouts →
  breaker + backoff; 401/402 → disable key; retired model → bench it; one provider rejecting a request → next
  provider (raised only if two providers reject it). Breadth-first across providers, so none can stall a call.
- `new FreeLLM(provs, { onEvent: (e) => console.log(e.kind, e.provider, e.model, e.status) })` — keys always masked.
- `{ persist: true }` (or `FREELM_PERSIST=1`) keeps quota/cooldown/disabled-key state across restarts
  (`~/.cache/freelm/state.json`, 0600, key hashes only). `llm.health()`, `llm.resetKeys()`.
- No `node:` imports in the library: it bundles for edge functions, Workers and browsers (disk cache/persistence
  switch on only where Node built-ins exist).

## CLI

```bash
npx freelm chat "explain failover in one line" --model chat:fast --stream
npx freelm doctor [--json]
npx freelm serve [--port 4000] [--api-key KEY] [--cors] [--no-fallback] [--no-reasoning]
npx freelm claude [--model MODEL] [--log FILE] [--pass-keys] [claude arguments...]
npx freelm codex [--model MODEL] [--log FILE] [--pass-keys] [codex arguments...]
npx freelm models --provider groq
npx freelm health
```

## FAQ

**What is the best free LLM API for Node.js?** Google AI Studio (Gemini) has the most generous free tier, Groq is
the fastest, OpenRouter has the most `:free` models — and each has outages and limits. freelm uses them together
behind one OpenAI-compatible call, so you get whichever is up and fast right now.

**How fast is failover?** An error (429, 5xx, bad key, retired model) moves to the next provider immediately — one
extra round trip. A provider that hangs or answers slowly is raced: after a few seconds the next one starts in
parallel and the first answer wins (a hung provider costs ~6 s once, a stalled stream ~3 s); smart routing then
sends later calls to the fast provider first.

**Can I use it without an API key?** Yes, for trying it out: `npx freelm chat "hello"` falls back to keyless public
endpoints (Kilo Gateway, OVHcloud) and says so. One free Gemini or Groq key is far more capable.

**When can freelm cost money?** It is free-only by default: OpenRouter, Requesty, Kilo and Z.ai paid models are blocked unless
you pass `freeOnly: false`. Your own account's plan decides the rest (Gemini with billing enabled, Cohere production
keys, Cloudflare's Workers Paid plan past the daily free Neurons).

**Is freelm the same as FreeLLMAPI?** No. freelm is this npm and PyPI library, imported into your own code;
[FreeLLMAPI](https://github.com/tashfeenahmed/freellmapi) is a separate project, a server you host.

**freelm vs LiteLLM or OpenRouter?** LiteLLM covers 100+ paid and free providers; freelm is free-only, zero-dependency
and focused on surviving free-tier limits (per-key quotas, model benching, live free-model discovery). OpenRouter is
one aggregator — freelm uses it as one pool and fails over to Gemini, Groq, Cloudflare and others directly.

**What does a free-tier error mean?** The [error reference](https://shahriarlabs.com/products/freelm/errors/) explains the common ones (Gemini 429 and
location errors, OpenRouter free-model limits, Groq, Mistral, Z.ai, empty replies from thinking models) with the fix
for each.

Full docs and a comparison with other free-LLM gateways: the
[main README](https://github.com/shihabshahrier/freelm#readme) ·
[Changelog](https://github.com/shihabshahrier/freelm/blob/main/CHANGELOG.md).

MIT © Shahriar Labs
