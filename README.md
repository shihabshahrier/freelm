<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/shihabshahrier/freelm/main/assets/freelm-logo-dark.png">
    <img src="https://raw.githubusercontent.com/shihabshahrier/freelm/main/assets/freelm-logo-light.png" alt="freelm: free LLM API for Python and Node.js" width="340">
  </picture>
</p>

# freelm — free LLM API for Python & Node.js (OpenAI-compatible, auto-failover)

[![PyPI](https://img.shields.io/pypi/v/freelm?label=PyPI)](https://pypi.org/project/freelm/)
[![npm](https://img.shields.io/npm/v/freelm?label=npm)](https://www.npmjs.com/package/freelm)
[![CI](https://github.com/shihabshahrier/freelm/actions/workflows/ci.yml/badge.svg)](https://github.com/shihabshahrier/freelm/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/shihabshahrier/freelm/blob/main/LICENSE)
[![Python versions](https://img.shields.io/pypi/pyversions/freelm?label=Python)](https://pypi.org/project/freelm/)
[![PyPI downloads](https://img.shields.io/pypi/dm/freelm?label=PyPI%20downloads)](https://pypistats.org/packages/freelm)
[![npm downloads](https://img.shields.io/npm/dm/freelm?label=npm%20downloads)](https://www.npmjs.com/package/freelm)

[Quick start](#start-in-60-seconds) · [Any OpenAI-compatible tool](#use-free-llms-in-any-openai-compatible-tool) ·
[Claude Code](#claude-code-on-free-models) · [Codex CLI](#codex-cli-on-free-models) ·
[Providers](#free-providers) · [Models](#choosing-models) · [FAQ](#faq) ·
[Docs](https://shahriarlabs.com/products/freelm/docs/) · [Free-tier limits](https://shahriarlabs.com/products/freelm/free-tiers/) · [Error reference](https://shahriarlabs.com/products/freelm/errors/)

**freelm turns the free tiers of Google Gemini, Groq, OpenRouter, Cloudflare Workers AI, NVIDIA NIM, Z.ai,
Cohere, Requesty and Kilo into one OpenAI-compatible LLM — in your Python or TypeScript code, or as a local `/v1` endpoint for any tool.**

A free-only, lightweight alternative to LiteLLM or an OpenRouter account:

- **Rotates your keys** and falls back across providers on rate limits, outages and retired models.
- **Races a slow provider against the next one**: a hung provider costs ~6 s, not a 60 s failure
  ([measured](https://github.com/shihabshahrier/freelm/tree/main/benchmarks)).
- **Discovers which models are free today.**
- **A library, not a server to babysit**: your own free keys go straight to each provider. No relay, dashboard or
  admin port, one runtime dependency in Python and none in Node.
- **No keys needed to try it**: the CLI even works with **no keys at all**.

**New: Claude Code and Codex CLI on free models.** `freelm claude` and `freelm codex` start the real tools against
your free keys, with one command and nothing written to their config
([Claude Code](#claude-code-on-free-models) · [Codex](#codex-cli-on-free-models)).

<p align="center">
  <img src="https://raw.githubusercontent.com/shihabshahrier/freelm/main/assets/demo.gif" alt="freelm claude: Claude Code writing a file, answered by free models" width="760">
  <br><sub>A real run, recorded 2026-12-08: about 11 seconds and five requests, all answered by a free model.</sub>
</p>

```bash
pip install freelm          # Python >= 3.9   ·   npm install freelm  (Node >= 20, zero dependencies)
```

```python
import freelm

llm = freelm.FreeLLM.from_env()      # reads GEMINI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY, ...
print(llm.text("Explain failover in one sentence."))
```

## Start in 60 seconds

**Zero keys?** `pip install freelm && freelm chat "hello"` already works (or, with nothing installed,
`uvx freelm chat "hello"` / `npx freelm chat "hello"`): with no keys configured, the CLI falls
back to keyless public endpoints ([Kilo Gateway](https://kilo.ai) free routes, [OVHcloud AI Endpoints](https://endpoints.ai.cloud.ovh.net)
anonymous tier) and says so. Their limits are low and free routes may log prompts, so for real use:

1. **Get one free key** (no credit card): [Google AI Studio](https://aistudio.google.com/apikey) is the most
   generous; add [Groq](https://console.groq.com/keys) and [OpenRouter](https://openrouter.ai/keys) for failover.
2. `export GEMINI_API_KEY=...` (and any others — see [providers](#free-providers)).
3. **Check what works:** `freelm doctor` sends one tiny request per key and tells you exactly what's wrong and how
   to fix it:

   ```text
   $ freelm doctor
     openrouter  sk-or-...a1b2    FAIL  key rejected (401): User not found.; get a new free key: https://openrouter.ai/keys
     google      AIzaSy...x9yz    OK    gemini-3.5-flash-lite · 1131 ms
     groq        gsk_ab...cd12    FAIL  key rejected (401): Invalid API Key; get a new free key: https://console.groq.com/keys
   1 of 3 key(s) working; ready: google
   ```
4. Call it from code (above), the terminal (`freelm chat "hi"`), or any OpenAI-compatible tool (`freelm serve`, below).

## Use free LLMs in any OpenAI-compatible tool

`freelm serve` runs the same router as a local OpenAI-compatible API — streaming, tool calls and failover included:

```bash
freelm serve                 # → http://127.0.0.1:4000/v1   (npx freelm serve works too)
```

Then point your tool at `http://127.0.0.1:4000/v1` with any API key and model `auto` (or `chat:fast`, `large`,
`tools`, or a concrete id):

| Tool | Setting |
|------|---------|
| **OpenAI SDK** (Python / Node) | `OpenAI(base_url="http://127.0.0.1:4000/v1", api_key="freelm")` |
| **LangChain** | `ChatOpenAI(base_url="http://127.0.0.1:4000/v1", api_key="freelm", model="auto")` |
| **LlamaIndex** | `OpenAILike(api_base="http://127.0.0.1:4000/v1", api_key="freelm", model="auto", is_chat_model=True)` |
| **Vercel AI SDK** | `createOpenAICompatible({ name: "freelm", baseURL: "http://127.0.0.1:4000/v1" })("auto")` |
| **Continue** (VS Code / JetBrains) | model with `provider: openai`, `apiBase: http://127.0.0.1:4000/v1`, `model: auto` |
| **Cline / Roo Code** | API provider "OpenAI Compatible", base URL `http://127.0.0.1:4000/v1`, model `auto` |
| **OpenCode** | `opencode.json` → `"provider": {"freelm": {"npm": "@ai-sdk/openai-compatible", "options": {"baseURL": "http://127.0.0.1:4000/v1"}, "models": {"auto": {}}}}` ([docs](https://opencode.ai/docs/providers/)) |
| **OpenClaw** | `models.providers.freelm`: `baseUrl: "http://127.0.0.1:4000/v1"`, `api: "openai-completions"`, `models: [{ id: "auto" }]`, then allow `freelm/auto` in `agents.defaults.models` ([docs](https://docs.openclaw.ai/gateway/config-tools/custom-providers)) |
| **Hermes Agent** | `hermes model` → Custom endpoint → base URL `http://127.0.0.1:4000/v1`, model `auto` (needs a long-context model: pin one with `large` or a concrete id) |
| **Aider** | `aider --openai-api-base http://127.0.0.1:4000/v1 --openai-api-key freelm --model openai/auto` |
| **Open WebUI** | Admin → Connections → OpenAI API: `http://host.docker.internal:4000/v1` |
| **n8n** | OpenAI credential → Base URL `http://127.0.0.1:4000/v1` |

Or with Docker (image built on each release):

```bash
docker run --rm -p 4000:4000 -e GEMINI_API_KEY=... -e FREELM_SERVER_KEY=change-me ghcr.io/shihabshahrier/freelm
```

`GET /v1/models` lists the aliases plus every discovered free model; `GET /health` shows key state; `POST /v1/messages`
is the same router in Anthropic's format ([below](#claude-code-on-free-models)) and `POST /v1/responses` in OpenAI's
Responses format ([below](#codex-cli-on-free-models)). A model id no
free provider offers (a tool's default `gpt-4o`) is tried, then served by `auto` (`--no-fallback` to disable). Bound
to localhost by default — if you expose it (`--host 0.0.0.0`, Docker on Linux), set `--api-key` so nobody else spends
your quota. In code: `freelm.serve()` (Python) / `serve()` (JS).

## Claude Code on free models

```bash
freelm claude                          # Claude Code, answered by your free keys   (npx freelm claude works too)
freelm claude -p "explain this repo"   # every other argument goes to `claude`
```

`freelm claude` starts the router on a private local port with a one-time token and runs
[Claude Code](https://claude.com/claude-code) pointed at it. The redirect is a few environment variables on that one
process: nothing is written to Claude Code's settings, and your Claude login is left as it was. Your provider keys
are left out of Claude Code's environment, so an `env` or a crash dump inside the session does not carry them into
a prompt, and the start-up line names the variables held back (`--pass-keys` hands them on when your own scripts
need one). That is tidiness, not a sandbox: anything running as you can still find them. A call that carries
tools goes to a free model that can call tools, the small background calls (titles, summaries) go to a fast one, and
failover works as everywhere else. `--model large` (or any alias or id) pins every call; `--log FILE` records which
model served each request.

The same endpoint is part of `freelm serve`, for the Anthropic SDKs and any tool that speaks the Messages API:

```bash
freelm serve
export ANTHROPIC_BASE_URL=http://127.0.0.1:4000   # no /v1
export ANTHROPIC_AUTH_TOKEN=freelm                # any value, or your --api-key
```

It answers `POST /v1/messages` (streaming and tool use included) and `POST /v1/messages/count_tokens`.

**What to expect.** Free models are not Claude: they are slower to finish multi-step work and make more mistakes
with tools. Checked on 2026-12-07 with Claude Code 2.1.332, each provider on its own, a task that writes a file and
reads it back worked on Gemini, NVIDIA NIM, Z.ai, Cohere, OpenRouter and Requesty. Groq's free tier cannot serve
Claude Code's main loop (its instructions and tool list are about 17,000 tokens before you type a word, more than a
free Groq account may send per minute), and the Cloudflare model wrote its tool call out as text. With several keys
set, freelm moves past both. Not available on this endpoint: web search and other server-side tools, extended
thinking, PDF input and prompt caching; token counts are estimates. Free daily quotas are small, so a long session
will walk through your providers, and when every one is busy Claude Code shows "overloaded" and retries. freelm is
not affiliated with Anthropic.

## Codex CLI on free models

```bash
freelm codex                           # Codex, answered by your free keys   (npx freelm codex works too)
freelm codex exec "explain this repo"  # every other argument goes to `codex`
```

`freelm codex` starts the router on a private local port with a one-time token and runs the
[Codex CLI](https://developers.openai.com/codex/cli) with a model provider that points at it. The provider is a few
`-c` overrides on that one command: nothing is written to `~/.codex/config.toml`, your ChatGPT login is left as it
was, and the token travels in an environment variable, not in the arguments. Your provider keys are kept out of
Codex's environment, as with `freelm claude` (`--pass-keys` hands them on). Calls go to a free model that can call
tools, with failover as everywhere else. `--model large` (or any alias or id) pins every call; `--log FILE` records
which model served each request.

The same endpoint is part of `freelm serve`, for the OpenAI SDKs' `responses.create` and any tool that speaks the
Responses API. To use it from your own Codex config:

```toml
# ~/.codex/config.toml, with `freelm serve` running
model = "auto"
model_provider = "freelm"

[model_providers.freelm]
name = "freelm"
base_url = "http://127.0.0.1:4000/v1"
wire_api = "responses"
# env_key = "FREELM_SERVER_KEY"   # only when serve runs with --api-key: the variable that holds it
```

It answers `POST /v1/responses` (streaming, function tools, Codex's namespaced and free-text tools, images,
structured output). It keeps no state: send the conversation in `input`, as Codex does; `previous_response_id` is
refused.

**What to expect.** Checked on 2026-12-08 with Codex CLI 0.174.0, each provider on its own, a task that writes a
file and reads it back worked on Gemini, NVIDIA NIM, Z.ai, Cohere, OpenRouter and Requesty, and a longer one (write
a script, run it, change it, run it again) on NVIDIA NIM. Groq's free tier answered the first request and refused
the second as too large for a free account's tokens per minute, which Codex reports as a full context window; the
Cloudflare model wrote its tool call out as text. With several keys set, freelm moves past both. Codex prints
"Model metadata for `auto` not found" once per run: it has no table entry for a free model, and `freelm codex` tells
it to assume a 100,000-token window. Not available on this endpoint: web search and other hosted tools, reasoning
summaries and stored responses; token counts are estimates when a provider reports none. freelm is not affiliated
with OpenAI.

## Python

```python
from freelm import FreeLLM, GoogleAIStudio, Groq, OpenRouter

llm = FreeLLM(
    [GoogleAIStudio("AIza..."), Groq("gsk_..."), OpenRouter("sk-or-...")],   # or FreeLLM.from_env()
    strategy="smart",         # smart (default) | priority | round_robin | quota_aware | latency
)

r = llm.chat([{"role": "user", "content": "Write a haiku about failover."}], model="chat:fast")
print(r.text, "via", r.provider, r.model)

for chunk in llm.stream("Count to five."):          # token streaming, failover before the first token
    print(chunk, end="", flush=True)

r = llm.chat(msgs, model="chat:tools", tools=[...], tool_choice="auto")   # function calling
r.tool_calls

llm.chat(msgs, response_format={"type": "json_object"})                    # JSON mode
```

Async is symmetric (`AsyncFreeLLM`, `await llm.chat(...)`, `async for c in llm.astream(...)`). For raw OpenAI
`chat.completion.chunk` objects — tool-call deltas, finish reasons, usage — use `stream_chunks()` /
`astream_chunks()`.

**Drop-in for the OpenAI SDK** — change one import:

```python
# from openai import OpenAI
from freelm.compat import OpenAI

client = OpenAI()   # api_key / base_url / ... are accepted and ignored; keys come from the environment
r = client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "hi"}])
print(r.choices[0].message.content)
```

Responses behave like the SDK's (`r.choices[0].message.tool_calls[0].function.arguments`, `model_dump()`,
`stream=True` chunks, `with` blocks, `client.models.list()`).

## JavaScript / TypeScript

```ts
import { FreeLLM } from "freelm";

const llm = FreeLLM.fromEnv();
console.log(await llm.text("Explain failover in one sentence."));
for await (const chunk of llm.stream("Count to five.", { signal: AbortSignal.timeout(30_000) })) process.stdout.write(chunk);
```

Same engine, same providers, zero dependencies; ESM + CommonJS. No `node:` imports in the library, so it also
bundles for edge functions, Workers and browsers (disk cache/persistence switch on only where Node built-ins exist).
See the
[JS README](https://github.com/shihabshahrier/freelm/tree/main/js#readme).

## Free providers

| Provider | Get a free key | Environment variable | Notes |
|----------|---------------|----------------------|-------|
| Google AI Studio (Gemini) | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) | `GEMINI_API_KEY` | Most generous free tier; per-model limits. Pro, Omni, Carbon and Neon have no free quota. |
| Groq | [console.groq.com/keys](https://console.groq.com/keys) | `GROQ_API_KEY` | Very fast; per model 10 req/min, 100 req/day (checked 2026-12-22). Not xAI's "Grok" (that one is paid). |
| OpenRouter | [openrouter.ai/keys](https://openrouter.ai/keys) | `OPENROUTER_API_KEY` | `:free` models + the `openrouter/free` router only (guarded); 20 req/min, 50 req/day (1000/day after $10 of lifetime credit). |
| Cloudflare Workers AI | [dash.cloudflare.com](https://dash.cloudflare.com/profile/api-tokens) | `CLOUDFLARE_API_TOKEN` + `CLOUDFLARE_ACCOUNT_ID` | 10,000 Neurons/day free on every account (a few hundred chats); Llama 4 Scout, gpt-oss, Qwen 3.8, Gemma 4, GLM-4.7-Flash. The token needs two permissions: Workers AI Read and Workers AI Edit. |
| Z.ai (GLM) | [z.ai](https://z.ai/manage-apikey/apikey-list) | `ZAI_API_KEY` | GLM-4.7-Flash, GLM-4.5-Flash and GLM-4.6V-Flash (vision) are free; other GLM models are paid, so they're blocked (guarded). |
| Cohere | [dashboard.cohere.com](https://dashboard.cohere.com/api-keys) | `COHERE_API_KEY` | Command A / A+ on a free **trial** key: 20 req/min per model, 1,000 calls/month, non-commercial use. |
| Requesty | [app.requesty.ai](https://app.requesty.ai) | `REQUESTY_API_KEY` | Zero-priced models only (guarded): four on 2026-12-07, Gemma 4 31B and three Nemotron models, all with tool calling. A new account gets 200 req/day and 20 req/min across them. The catalog flags which routes train on prompts. |
| NVIDIA NIM | [build.nvidia.com](https://build.nvidia.com/settings/api-keys) | `NVIDIA_API_KEY` | No-cost trial with an NVIDIA Developer Program account. NVIDIA's trial terms allow testing and evaluation, not production. Models are retired often; freelm's list was rebuilt on 2026-12-07. |
| Kilo Gateway | [app.kilo.ai](https://app.kilo.ai) (optional) | `KILO_API_KEY` | Free routes (`:free`, `kilo-auto/free`) work **without a key** (~200 req/hour per IP); a free account lifts that. Free-only guard on. |
| OVHcloud AI Endpoints | none — anonymous | — | Keyless, 2 req/min per IP per model; last-resort fallback. (An OVH key is pay-as-you-go, so freelm doesn't use one.) |
| Cerebras | [cloud.cerebras.ai](https://cloud.cerebras.ai) | `CEREBRAS_API_KEY` | ⚠️ No longer permanently free (trial credits, card required) — supported if you already have a key. |
| Mistral | [console.mistral.ai](https://console.mistral.ai/api-keys) | `MISTRAL_API_KEY` | ⚠️ No longer free: the free plan stopped covering the API (HTTP 402 "You need a subscription", reported since 2026-11-25, re-checked 2026-12-22). Supported if your account pays. |

Every provider above except Cerebras was checked with a live key on 2026-12-07 — `freelm doctor` tells you if yours works today.
Several keys per provider: comma-separate them or use `FREELM_<PROVIDER>_KEYS`. The library never uses the
keyless endpoints unless asked — `FreeLLM.from_env(keyless=True)` (always, as last resorts), `keyless="auto"`
(only when no keys are set — the CLI's default) or `FREELM_KEYLESS=1|auto|0`. Any other OpenAI-compatible endpoint
works too: `Provider("key", name="myhost", base_url="https://.../v1", models=[ModelSpec("model-id", ("chat",))])`.

Free tiers change constantly — models get retired, limits move, keys expire. freelm is built for that: it discovers
models live (OpenRouter, Groq, Requesty, Mistral, Kilo, OVHcloud, Cerebras), benches retired or overloaded models instead of retrying them,
and `freelm doctor` tells you what works right now. The built-in model lists were re-checked on 2026-12-07: every id sent a chat, a tool call where it claims tools and an image where it claims vision.

## How it stays up

- **A slow or hung provider doesn't hold the call.** When an attempt is still running after a few seconds (3× that
  provider's usual latency, clamped; ~3 s for a stream's first token, ~6 s for a whole answer when it's unknown), the
  next provider starts in parallel and the first answer wins — the slow one is cancelled and remembered.
- **Smart routing (default):** providers are ranked by measured latency, so a fast one serves first and a slow one
  drops back; an unknown provider counts as typical so it gets tried, and old measurements expire after 10 minutes.
- **Every failure fails over.** 429 → rotate the key (or just bench the model, where quotas are per-model: Gemini,
  Groq, Cerebras, Z.ai, Cohere; a key whose daily or monthly quota is spent rests instead of being retried every minute);
  5xx / timeouts → circuit breaker + backoff; 401/402 → disable that key; a retired model (404/410) → bench it
  for an hour; one provider rejecting a request (unsupported parameter, moderation) → try the next provider. Only a
  request that several providers reject is reported as your bug.
- **Breadth-first failover:** the best model of *every* provider is tried before any provider's second model, so a
  provider full of throttled or dead models can't stall the call.
- **Quota guard:** per-key requests/minute bucket + daily counter; keys predicted to be exhausted are skipped.
- **Errors that explain themselves:** when everything fails, `NoProvidersAvailable` says why per provider
  (`openrouter: disabled (auth:401, key invalid/expired?) | google: cooling down ~30s ...`).

## Choosing models

| Alias | Meaning |
|-------|---------|
| `auto` / `chat` | best available chat model (non-thinking models first) |
| `chat:fast` · `chat:large` · `chat:small` | by size/speed |
| `chat:tools` · `vision` | only models that support function calling / images |
| `reasoning` | prefer thinking models |
| `vendor/model-id` | exactly this model, routed only to providers that list it |
| `["vendor/id", "chat:fast"]` | an ordered per-call fallback chain |

Bias selection with `prefer=["gemini-3.6-flash", "gpt-oss"]` (exact id or substring), order a static list with
`ModelSpec(priority=)`, or rank providers with `priority=` (lower = first).

> **Thinking models** (gemini-3.6-flash, gpt-oss, nemotron, ...) spend output tokens on hidden reasoning before
> they answer, so a small `max_tokens` can run out and return empty text. Give them 1,024 tokens or more, or leave
> `max_tokens` unset. With a smaller cap, a new client using `auto` (or one idle for ten minutes) normally starts
> with a provider whose first model does not think; once providers have been measured, the fastest leads as always.
> Most free models of OpenRouter and Requesty think (checked December 2026).

**Turn thinking off** with `reasoning=False`: `llm.text("...", reasoning=False)` for one call,
`FreeLLM.from_env(reasoning=False)` for every call (a call can still pass `reasoning=True`),
`freelm serve --no-reasoning` (`FREELM_REASONING=off`) for everything the gateway serves, or `"reasoning": false` in
the body of one `/v1/chat/completions` request. Each provider has its own field
for it and freelm sends the right one, so the option survives a failover: `reasoning.enabled` for OpenRouter and
Kilo, `reasoning_effort` for Requesty, NVIDIA NIM, Cohere and Gemini, `thinking` for Z.ai. On a one-number answer
(December 2026) Z.ai glm-4.5-flash went from 21 seconds and 540 output tokens to 1 second and 3 tokens. It is a
request, not a guarantee: a model that cannot stop (Groq gpt-oss, some Gemini and OpenRouter models) gets the lowest
effort it accepts, and where no switch is known (Cerebras, OVHcloud, Cloudflare, custom endpoints) the request goes
out unchanged. A model that rejects the field is asked again without it in the same attempt, so its objection to
the field normally does not fail the call. A call that sets `reasoning_effort`, `thinking` or a `reasoning` object
itself is sent as written.

## Configuration

| `FreeLLM(...)` option | Default | |
|---|---|---|
| `strategy` | `"smart"` | `smart` (priority tiers, then fastest measured) · `priority` · `round_robin` · `quota_aware` · `latency` |
| `hedge` | `True` | race a slow attempt against the next provider: `True` = adaptive delay, seconds = fixed, `False` = one at a time |
| `max_attempts` | `12` | cap on tries across providers/keys/models per call |
| `timeout` | `60` | seconds; also the overall deadline for one call |
| `wait` / `max_wait` | `False` / `20` | sleep until a key frees up instead of failing |
| `on_event` | — | callback for `attempt` / `hedge` / `success` / `error` / `wait` / `discovery` events (keys masked) |
| `reasoning` | unset | `False` = ask models not to think, where the provider has a switch for it (see [Choosing models](#choosing-models)) |
| `persist` | `False` (`FREELM_PERSIST=1`) | keep quota/cooldown/disabled-key state across restarts (`~/.cache/freelm/state.json`, 0600, key hashes only) |

Provider options: `tier`, `priority`, `prefer`, `models`, `rpm`/`rpd`, `discover`, `free_only` (OpenRouter defaults
to `True`: paid ids raise `ConfigError` instead of billing you), `cache_ttl`. `llm.health()` shows per-key state;
`llm.reset_keys()` gives every key a fresh start.

## CLI

```bash
freelm chat "explain failover in one line" --model chat:fast --stream
freelm doctor [--json]          # live-check every key, with fixes
freelm serve [--port 4000] [--api-key KEY] [--cors] [--no-reasoning]
freelm claude [--model MODEL] [--log FILE] [--pass-keys] [claude arguments...]   # Claude Code on free models
freelm codex [--model MODEL] [--log FILE] [--pass-keys] [codex arguments...]     # the Codex CLI on free models
freelm models --provider groq   # live model list
freelm health                   # this process's key state
```

## When can freelm cost money?

Free-only by default and by guard: OpenRouter, Requesty, Kilo and Z.ai paid models are blocked unless you pass
`free_only=False`; Google is free unless *you* pick `tier="tier1"` (billing enabled); NIM is a no-cost trial for developer accounts (testing and evaluation only, by NVIDIA's terms)
and Cerebras runs on trial credits (requests fail when they run out, and nothing is billed through freelm); a free Groq
account only has free models; Mistral is paid (a key works only on an account with a subscription, billed by Mistral); OVHcloud is used anonymously only. Your account's plan decides the rest: Cohere
bills only production (non-trial) keys, and Cloudflare only on the Workers Paid plan (past the daily free Neurons —
the Free plan just stops).

## How freelm compares

Most free-LLM tools of 2026 are **servers you run** — many with a dashboard, most aimed at coding agents. freelm is
the **library** for your own code, with the server optional:

| Project | What it is | How freelm differs |
|---------|------------|--------------------|
| [OmniRoute](https://github.com/diegosouzapw/OmniRoute), [9Router](https://github.com/decolua/9router), [FreeLLMAPI](https://github.com/tashfeenahmed/freellmapi), [free-claude-code](https://github.com/Alishahryar1/free-claude-code) | Self-hosted gateways (dashboards, desktop apps) that pool free providers, mostly for coding agents | `pip`/`npm install` and call it from your code; nothing to host, no admin port or database to secure. `freelm serve` gives a local `/v1` endpoint when you want one, and `freelm claude` / `freelm codex` run Claude Code or the Codex CLI on it with nothing left running afterwards |
| [freellmpool](https://github.com/0xzr/freellmpool) | Python library + proxy over free providers | freelm also ships a zero-dependency TypeScript package with the same behaviour (Node, Workers, browsers) |
| [LiteLLM](https://github.com/BerriAI/litellm) | SDK + proxy for 100+ providers, paid and free | Better for paid production traffic. freelm is free-only, one dependency, with per-key quota state, free-model discovery and failover tuned to how free tiers break |
| [any-llm](https://github.com/mozilla-ai/any-llm), [aisuite](https://github.com/andrewyng/aisuite), [llm](https://github.com/simonw/llm) | Unified interfaces across providers | They unify the API; freelm also pools keys, tracks free quotas and fails over when a free tier gives out |
| [OpenRouter](https://openrouter.ai) | One hosted aggregator | One of freelm's pools — when its free models are throttled, freelm moves to Gemini, Groq, Cloudflare, Z.ai, Cohere, Requesty or NIM directly |
| [gpt4free](https://github.com/xtekky/gpt4free) | Reverse-engineered chat endpoints | freelm only uses providers' official free tiers with your own keys |
| LangChain / LlamaIndex | Orchestration frameworks | Use freelm under them via `freelm serve` or the OpenAI-compatible shim |

## FAQ

### What is the best free LLM API in 2026?
Google AI Studio (Gemini) has the most generous free tier; Groq is the fastest; OpenRouter has the widest choice of
`:free` models. Each has its own limits and outages, so the most reliable option is to use several at once —
freelm pools them behind one OpenAI-compatible call and fails over automatically.

### Is there a free alternative to the OpenAI API?
Yes. `freelm.compat.OpenAI` is a drop-in for the OpenAI SDK, and `freelm serve` exposes a local
`/v1/chat/completions` endpoint, both backed by free tiers (Gemini, Groq, OpenRouter, Cloudflare Workers AI, Z.ai,
Cohere, Requesty, NVIDIA NIM)
with streaming, tool calling and automatic failover.

### Is freelm the same as FreeLLMAPI?
No. They are separate projects with similar names. **freelm** (this repository, `pip install freelm` or
`npm install freelm`, by Shahriar Labs) is a library you import into Python or TypeScript code, with an optional
local endpoint (`freelm serve`). [FreeLLMAPI](https://github.com/tashfeenahmed/freellmapi) is a server you host
that puts free providers behind one `/v1` endpoint. Pick freelm when you want failover inside your own code with
nothing to run; see [How freelm compares](#how-freelm-compares).

### How many free LLM requests a day can I get?
It depends on which free keys you add. Limits the providers publish, as checked on 2026-12-07: Groq 100 requests
a day per model on three free chat models (re-checked 2026-12-22); OpenRouter 50 a day, counted per UTC day (1,000 after $10 of lifetime credit); Requesty 200
a day; Cloudflare Workers AI 10,000 Neurons a day (a few hundred chats); Cohere 1,000 calls a month on a trial key;
Google Gemini's per-model daily limits on top. With no key at all, Kilo Gateway's free routes allow about 200
requests an hour per IP. freelm paces each key and moves to the next model or provider when one runs out.

### How do I use free LLMs in OpenCode, OpenClaw, Hermes, Cline, Continue, Open WebUI or n8n?
Run `freelm serve` and set the tool's OpenAI base URL to `http://127.0.0.1:4000/v1` with model `auto` — see the
[table above](#use-free-llms-in-any-openai-compatible-tool). Tools that call the endpoint from their own servers need
a public URL (for example a tunnel) plus `--api-key`.

### Can I use Claude Code with free models?
Yes: `pip install freelm`, set one or more free keys, and run `freelm claude`. It starts a local endpoint that speaks
Anthropic's Messages API, points Claude Code at it for that one process, and serves each request from the free tiers
of Gemini, NVIDIA NIM, Z.ai, Cohere, OpenRouter and the rest, with failover between them. Free models are weaker than
Claude and their daily quotas are small; see [what to expect](#claude-code-on-free-models).

### Can I use the Codex CLI with free models?
Yes: `pip install freelm` (or `npx freelm`), set one or more free keys, and run `freelm codex`. It starts a local
endpoint that speaks OpenAI's Responses API, the only wire format current Codex versions accept, and runs Codex
against it for that one process with no change to `~/.codex/config.toml`. Each request is served from the free tiers
of Gemini, NVIDIA NIM, Z.ai, Cohere, OpenRouter and the rest, with failover between them; see
[what to expect](#codex-cli-on-free-models).

### How do I use free LLMs in Python or JavaScript?
`pip install freelm` or `npm install freelm`, set one free key (e.g. `GEMINI_API_KEY`), then
`freelm.FreeLLM.from_env().text("...")` / `await FreeLLM.fromEnv().text("...")`.

### Can I use an LLM API with no API key at all?
Yes, for trying things out: `freelm chat "hello"` (or `npx freelm chat "hello"`) works with no keys by using
documented keyless endpoints — Kilo Gateway's free routes (~200 requests/hour per IP) and OVHcloud AI Endpoints'
anonymous tier. Limits are low and free routes may log prompts; one free Gemini or Groq key is far more capable.

### Why did my free model stop working?
Free model ids are retired constantly (NVIDIA retired its Llama 3.x endpoints on 2026-08-26; Groq retired Llama 3.3 70B
on 2026-08-16). freelm discovers current models live, benches retired ones on the first 404/410 and fails over, so
your code keeps working; `freelm doctor` shows which keys and models work today.

### Is the Mistral API still free?
No. Public reports date the change to 2026-11-25, and on 2026-12-22 a key from a free Mistral account still answered
every API request with HTTP 402 "You need a subscription to access this API". freelm still accepts a Mistral key for accounts that pay, but no longer counts Mistral as free
capacity, and `freelm doctor` no longer suggests signing up for it.

### How fast is failover?
An error (429, 5xx, bad key, retired model) fails over immediately — the cost is one extra round trip, usually well
under a second. A provider that hangs or answers slowly is raced: after a few seconds the next provider starts in
parallel and the first answer wins (measured: a hung provider ahead of a healthy one answers in ~6 s, a stalled
stream in ~3 s). After that, smart routing sends calls to the fast provider first, so later calls don't wait at all.
The numbers come from a reproducible simulation: [`benchmarks/`](https://github.com/shihabshahrier/freelm/tree/main/benchmarks).
A host that won't accept a connection fails within 10 s.

### Is there a lightweight LiteLLM alternative?
For free tiers, yes: freelm is one dependency in Python (`httpx`) and zero in Node, with no proxy to run. LiteLLM is
the better tool for paid production traffic across 100+ providers, budgets and teams; freelm is narrower — free-only,
with per-key quota and model state, free-model discovery and failover tuned to how free tiers break.

### Is there a free OpenRouter alternative?
Use the free tiers at the source: Google AI Studio, Groq, Cloudflare Workers AI, NVIDIA NIM, Z.ai and Cohere
all serve real models at no cost. freelm calls them directly with your own keys and keeps OpenRouter as one more pool,
so when OpenRouter's free models are throttled the call moves on instead of failing.

### How do I add LLM fallback or failover in Python or Node.js?
`FreeLLM.from_env()` (or `FreeLLM.fromEnv()`) already falls back across every provider you have a key for: errors move
on in one round trip, slow providers are raced, and `model=["vendor/id", "chat:fast"]` gives an explicit per-call
fallback chain. No `try/except` needed.

### How do I rotate API keys across free LLM tiers?
Comma-separate several keys per provider (`GROQ_API_KEY=key1,key2`) or pass a list: freelm paces each key, rotates on
429, cools or disables keys individually and, with `persist=True`, remembers quota state across restarts.

### What does this free-tier error mean?
Each common one has a guide with the exact error body, the causes, the fix on the provider itself and what freelm does
about it: [Gemini 429 RESOURCE_EXHAUSTED](https://shahriarlabs.com/products/freelm/errors/gemini-429-resource-exhausted/),
[Gemini "User location is not supported"](https://shahriarlabs.com/products/freelm/errors/gemini-user-location-not-supported/),
[Gemini "API key not valid"](https://shahriarlabs.com/products/freelm/errors/gemini-api-key-not-valid/),
[Gemini 503 overloaded](https://shahriarlabs.com/products/freelm/errors/gemini-503-model-overloaded/),
[OpenRouter free-models-per-day](https://shahriarlabs.com/products/freelm/errors/openrouter-rate-limit-free-models-per-day/),
[OpenRouter "No endpoints found that support tool use"](https://shahriarlabs.com/products/freelm/errors/openrouter-no-endpoints-tool-use/),
[Groq rate limits](https://shahriarlabs.com/products/freelm/errors/groq-rate-limit-reached/), [Mistral 429](https://shahriarlabs.com/products/freelm/errors/mistral-requests-rate-limit-exceeded/),
[Z.ai 1302](https://shahriarlabs.com/products/freelm/errors/zai-rate-limit-1302/) and [empty replies from thinking models](https://shahriarlabs.com/products/freelm/errors/empty-response-thinking-models/)
— all in the [error reference](https://shahriarlabs.com/products/freelm/errors/).

### How do I avoid free-tier rate limits (429)?
Add more providers and keys: freelm paces each key, rotates on 429, benches per-model quotas (Gemini, Groq) and
spreads load with `strategy="quota_aware"`.

### Is freelm really free? Does it see my prompts?
freelm is MIT-licensed and runs in your process (or on your machine with `freelm serve`); requests go straight from
you to the providers whose keys you configure. It has no telemetry. Usage limits are those of each provider's free
tier.

## Links

[Changelog](https://github.com/shihabshahrier/freelm/blob/main/CHANGELOG.md) ·
[Contributing](https://github.com/shihabshahrier/freelm/blob/main/CONTRIBUTING.md) ·
[Security](https://github.com/shihabshahrier/freelm/blob/main/SECURITY.md) ·
[Website](https://shahriarlabs.com/products/freelm/) · [Docs](https://shahriarlabs.com/products/freelm/docs/) · [Free-tier limits](https://shahriarlabs.com/products/freelm/free-tiers/) · [Error reference](https://shahriarlabs.com/products/freelm/errors/) ·
[PyPI](https://pypi.org/project/freelm/) · [npm](https://www.npmjs.com/package/freelm)

MIT © Shahriar Labs
