# freelm — agent guide

Free, always-up LLM client + gateway pooling free-tier providers (OpenRouter,
Google AI Studio, NVIDIA NIM, Groq, Cerebras, Mistral, Z.ai, Cohere, Cloudflare
Workers AI, Requesty; keyless Kilo/OVHcloud on request) behind one
OpenAI-compatible API with key rotation, cross-provider failover, circuit
breaking, quota-aware routing, and live model discovery.

**Dual implementation, one repo:**
- Python package `freelm` → `src/freelm/` (PyPI), tests in `tests/`
- TypeScript package `freelm` → `js/src/` (npm), tests in `js/test/`

## The parity rule (most important)

The TS port mirrors the Python implementation file-for-file and
behavior-for-behavior. **Any behavior change must land in BOTH languages in the
same commit, with tests in both.** File mapping is 1:1:

| Python (`src/freelm/`)  | TypeScript (`js/src/`) |
|-------------------------|------------------------|
| `client.py` (sync+async)| `client.ts` (async only) |
| `_engine.py`            | `engine.ts`            |
| `strategy.py`           | `strategy.ts`          |
| `_keys.py`              | `keys.ts`              |
| `_breaker.py` / `_ratelimit.py` / `_backoff.py` | `breaker.ts` / `ratelimit.ts` / `backoff.ts` |
| `errors.py`             | `errors.ts`            |
| `registry.py`           | `registry.ts`          |
| `discovery.py` / `_cache.py` | `discovery.ts` / `cache.ts` |
| `config.py`             | `config.ts`            |
| `providers/*.py`        | `providers/*.ts`       |
| `compat/openai.py` + `types_compat.py` | `compat/openai.ts` |
| `_state.py`             | `state.ts`             |
| `_cli.py` + `__main__.py` | `cli.ts` (+ `bin/freelm.mjs`) |
| `server.py`             | `server.ts`            |
| `anthropic_compat.py`   | `anthropic.ts`         |
| `claude_code.py`        | `claude.ts`            |
| `responses_compat.py`   | `responses.ts`         |
| `codex_cli.py`          | `codex.ts`             |
| `_launch.py`            | `launch.ts`            |
| `_version.py`           | `version.ts`           |
| —                       | `runtime.ts` (TS-only: env / Node built-ins without static `node:` imports) |

## Commands

```bash
# Python (venv at .venv, Python >= 3.9)
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -q                      # tests
.venv/bin/ruff check src tests examples  # lint (CI-enforced)

# TypeScript (Node >= 20)
cd js && npm ci
npm test            # vitest
npm run typecheck   # tsc --noEmit
npm run build       # tsup -> dist/ (esm+cjs+dts)
```

Live smoke test (needs real keys in env, never hardcoded): run `freelm doctor`
first (which keys work today), then `examples/e2e_smoke.py` /
`js/examples/e2e.mjs`.

## Architecture (both languages)

- **Layering:** `engine` + `strategy` are pure (no I/O, time injected as
  monotonic seconds) — all orchestration decisions live there so the sync and
  async Python clients and the TS client share identical logic. Only
  `client.*` performs HTTP (httpx in Python, built-in `fetch` in TS).
- **Candidate loop:** a candidate is one (provider, key, model). Per call:
  order candidates by strategy, interleave breadth-first across providers
  (rank 0 of every provider before any rank 1), skip `tried`, `reserve()` a
  token, fire, classify the outcome, repeat up to `max_attempts` within a
  `timeout` deadline. The loop is a **race** (`_race`/`race`): one attempt at a
  time, plus at most one parallel *hedge* when the running attempt outlives
  `engine.hedge_delay` (3x the key's latency EWMA, clamped; `HEDGE_STREAM` /
  `HEDGE_CHAT`), on a provider that has no attempt of this call running
  when one is ready (`select_candidate(busy=)`: keys rotate between picks,
  so the plain order raced a hung provider against its own next key); first
  success wins, losers are cancelled (async task /
  AbortController; sync: daemon thread, result released when it lands) and an
  earlier-started loser is marked slow (`apply_slow`). All key/engine state
  changes happen on the caller's thread/task — workers only do HTTP (one
  exception, attempt-local: a text stream's worker stamps `Candidate.alive_at`
  / `aliveAt` on every chunk that carries reasoning, and `engine.hedge_time`
  counts the hedge delay from that stamp, at most `THINKING_PATIENCE` delays
  after the start and no later than a third of the way to the deadline; a quiet stream
  is hedged after one delay). A stream
  races to its first emittable item (`_open`/`openStream`), then the winner's
  generator continues on the caller. Attempts still running at the deadline are
  recorded as `Transient` timeouts (so the key cools). Default strategy is
  `smart`: (priority, `expected_latency`) where an unmeasured/stale (>10 min)
  provider counts as `LATENCY_PRIOR_MS`.
- **Error taxonomy** (`classify()`) — *no status aborts a call on its own*:
  401/403 (and 400 "API key not valid"/location errors) `AuthError` and 402
  (or a 429 saying the quota is gone "/ month") `QuotaExhausted` → disable
  key, fail over (a 402 naming the model benches the model instead; a 403
  saying the model needs a paid plan is `ModelNotFound(gone=True)`; Groq's
  400 `organization_restricted` is an `AuthError`; OpenRouter's "Key limit
  exceeded" 402/403 is a `QuotaExhausted` that rests the key until the reset
  time its message names (`KEY_LIMIT_MAX_REST` at most at a stretch) and
  disables it when it names none; both are read only from that provider); 429
  `RateLimited` → cool key (an hour when the body says the *daily* quota is
  spent and no retry time is given — `DAILY_QUOTA_RETRY`), or if model-scoped per
  `rate_limit_scope` (Gemini, Groq, Cerebras, Z.ai, Cohere: per-model quotas) bench just the model;
  408/409/425/any 5xx `Transient` → breaker + backoff, or if model-scoped per
  `transient_scope` (Gemini "high demand") bench the model; 404/410 and
  400/422 "decommissioned/no longer..." `ModelNotFound(gone=True)` → bench the
  model for an hour (capability 404s like "no endpoints support tool use" are
  `gone=False`); 413 / "context too long" / a tool call the model got wrong (Groq
  `tool_use_failed`) / other 400s mentioning "model" →
  `ModelNotFound(gone=False)`, next model; any other 4xx (incl. OpenRouter
  moderation 403) → `BadRequest`: skip that *provider*, no breaker penalty,
  and raise only once 2 distinct providers rejected the request (or every
  attempt was a rejection). While another attempt of the call is still
  running, that raise waits for it (`verdict` in `_race` / `race`): its
  answer wins, nothing new starts, and the rejection is raised if it fails
  or the deadline passes (a call with no deadline gets `REJECTED_PATIENCE`,
  60 s). `{"error": ...}` bodies/SSE frames delivered with
  HTTP 200 are classified like the status they carry. Exhaustion raises
  `NoProvidersAvailable(attempts, status)` with one explanation line per
  provider. A key's cooldown deadline is set only through `_rest` (`rest` in
  Node), which never shortens a rest already set. Groq's JSON-mode 400
  `json_validate_failed` is a `BadRequest` on purpose (see the note beside
  `_TOOL_GENERATION_HINTS`). A 429 that says "concurrent requests" (Requesty's
  free tier runs one request at a time) is `RateLimited.busy`: a key-scoped
  one rests the key `CONCURRENCY_RETRY` seconds, or `CONCURRENCY_STUCK_RETRY`
  when refused again soon after that rest ended. `engine.avoid_reasoning(req)`
  is true for `auto` / `chat` (alone or with `tools` / `vision`) with an output
  cap under `THINKING_ROOM`. Under `smart` it adds one tiebreak in
  `order_candidates`: of two providers with the same priority and expected
  latency, the one that leads with a model tagged `reasoning` goes second.
  Keep it a tiebreak. Two wider versions were withdrawn in review: sorting
  all plain models first undid the breadth-first interleave (a hung provider
  was hedged with its own second model), and sorting inside each rank
  overrode the latency samples, so `smart` never left a hung provider.
- **Model benching** has two levels: provider-wide (`Provider.bench_model`,
  for causes that hit everyone — retired 410/"end of life", OpenRouter
  `rate_limit_scope == "upstream"`, model-scoped overload 5xx) and per key
  (`KeyState.bench_model`, for that account's per-model quota — scope
  `"model"` 429s on Gemini/Groq/Cerebras/Z.ai/Cohere/OVH — "no access" 404s and 402s naming the
  model). Benched candidates keep their rank slot in `order_candidates` and
  are skipped in `select_candidate` — dropping them would let a provider full
  of dead models monopolise rank 0 and starve the interleave. `soonest_wait`
  works over candidates (key wait vs. both bench levels) so `wait=True` also
  waits out per-model quotas.
- **Concrete-id routing**: a non-virtual id goes only to providers whose model
  list contains it; an id nobody lists passes through to all. The free guard
  skips its provider (ConfigError only if nothing else can serve).
- **Virtual models** (`registry`): `auto`/`chat`/`large`/`fast`/`small` plus
  capability tags `tools`/`vision`/`reasoning` (+ `chat:<tag>`); anything whose
  base isn't a known alias passes through verbatim — including ids with `:`
  suffixes like OpenRouter's `:free`. Don't reintroduce fan-out for unknown ids.
  Resolution order = `ModelSpec.priority` (stable), then provider `prefer=`
  patterns; `Provider.resolve_models` also accepts a *list* of aliases (per-call
  fallback chain, deduped in order).
- **Free guard**: providers with `free_only=True` (OpenRouter, Requesty, Kilo, Z.ai) reject a
  concrete id unless it is `:free` or listed free (`ModelSpec.free`, from
  discovery: `:free`, Kilo `isFree`, zero pricing, or Requesty's zero
  `input_price`/`output_price`). Aliases never resolve to
  a paid model there. Z.ai has no discovery: its explicit list holds only the
  free Flash models, so every other GLM id is refused. Other providers keep
  `free_only=False` (whole account is free-tier).
- **Keyless providers** (`Kilo`, `OVHcloud`; `keyless = True`, placeholder key
  `ANONYMOUS` → no Authorization header, masked as `(keyless)`): the library
  adds them only on request (`keyless=True|"auto"`, `FREELM_KEYLESS`); the CLI
  defaults to `auto` (only when no keys are set) and prints a notice. Never
  route prompts to them silently. OVHcloud never takes a key (paid there).
- **Events**: clients accept `on_event`/`onEvent`; emit kinds
  `attempt|hedge|success|error|wait|discovery`, masked keys only, and swallow callback
  exceptions.
- **Persistence** (`_state.py`/`state.ts`): opt-in (`persist=`/`FREELM_PERSIST`),
  one JSON schema shared by both languages (`provider:sha256(key)[:12]` →
  rpd/cooldown/disabled with wall-clock timestamps). Never write raw keys.
- **CLI** (`_cli.py`/`cli.ts`): stdlib/zero-dep only (argparse /
  `util.parseArgs`); commands `chat|models|health|doctor|serve|claude|codex`; config/usage
  errors exit 2, other freelm errors exit 1. `doctor` sends one tiny chat per
  key (`/models` returns 200 for dead keys on several providers, so it can't be
  trusted) and prints a fix + signup link per failure; the provider table
  (`PROVIDER_ENV`) lives in `config`. `ProviderEnv.free` is False for providers
  with no free tier today (Cerebras, Mistral): a configured key is still used
  and checked, but setup hints and the no-keys error never suggest them. `option_vars`/`optionVars` feed extra
  constructor options from the env (Cloudflare's `CLOUDFLARE_ACCOUNT_ID`, which
  is part of its URL) through `build_provider`/`buildProvider` — used by both
  `from_env` and `doctor`; a missing required option skips that provider with a
  stderr notice (doctor: a FAIL row), never a crash.
- **Discovery:** providers with `discover=True` (all except Google, NIM, Z.ai,
  Cohere and Cloudflare; an explicit `models=[...]` turns it off)
  fetch `GET /models` on first use; resolution is live → disk cache
  (`~/.cache/freelm`, TTL 1 h, 0600) → hardcoded `DEFAULT_MODELS` fallback. A
  cached list yielding zero usable specs must fall through to a live fetch.
  Where a catalog says nothing about capabilities (Groq, Cerebras, OVHcloud), a
  discovered model keeps the `tools`/`vision` tags of the built-in entry with
  the same id (`_inherit_known_capabilities`/`inheritKnownCapabilities`): without
  that, `chat:tools` skipped Groq entirely until 0.5.3. A catalog that does
  describe capabilities wins. An entry accepting exactly `tools` + `tool_choice`
  is a tool-call decoder, not a chat model, and is dropped; a model with a
  context under 8K ranks last.
- **Streaming:** one SSE decoder per language (`_SSE` / `SSE`: comments,
  multi-line `data:`, CR/LF/CRLF, `[DONE]` ends the stream). The core yields
  raw `chat.completion.chunk` dicts (`stream_chunks`/`astream_chunks`/
  `streamChunks`); `stream()` maps them to text. Failover only before the
  first output (raw mode holds role-only preambles back); success records
  time-to-first-token into the latency EWMA. `apply_success` ignores latency
  samples <= 0 — keep it that way. A numeric `delta.content` (Workers AI
  streams some tokens as JSON numbers) is repaired to text before anything
  else sees the chunk (`_repair_chunk`/`repairChunk`).
- **Provider quirks** go in provider hooks, not the client: `rate_limit_scope`/
  `transient_scope` (who a 429/5xx throttles) and `adapt_payload` (last look at
  the request body — Cloudflare adds `max_tokens`, since many Workers AI models
  stop at 256 tokens by default).
- **Thinking off** (`reasoning=False` / `reasoning: false`, client option or
  per call). `build_request`/`buildRequest` turns the boolean into
  `ChatRequest.reasoning_off`/`reasoningOff`; a boolean is never sent
  upstream, and a call that carries its own reasoning field (not None) keeps
  the switch off (a field passed as None/null is overwritten). Each
  provider's `reasoning_off(model)` lists its options best first, and ONLY
  ones seen working against the live API (the comment carries the date and
  what was measured): do not add one from documentation. One attempt owns an
  `engine.OffSwitch`: `_body`/`attemptBody` merges its current `fields` into
  the body, and a 400/422 to a body that carried them does not end the
  attempt (exceptions below). `again()` moves to the next option when
  the answer mentions reasoning or thinking, else straight to the request
  as written,
  and the SAME attempt is sent again before `classify` sees the response (a
  "not supported" body would bench the model for an hour, and a 400 counts
  toward `REJECTIONS_TO_RAISE`). Same for an error object inside a 200 and
  for an error as a stream's first frame; such an object often has no
  HTTP status in `code` (a number, or its three digits as a string), and
  then its words alone decide (`_refused_in_200`/`refusedIn200`; the error
  itself is still named by `_error_frame`/`errorFrame`, which reads a
  number only). An option naming a field the caller set is dropped when
  the attempt starts: it is never sent, so it cannot be refused. A body with `failed_generation` or a
  tool-generation hint is the MODEL's failure (Groq quotes what the model
  wrote, and models write "thinking"): never a refusal. NOTHING is saved on
  a refusal alone: the words also appear in unrelated errors (a tool named
  `save_reasoning`, a model id), and a saved guess would switch the option
  off for every caller of a shared gateway. `answered()` saves the refused
  options (`Provider.off_learned`) only after a later send of the same
  attempt got an answer, known words or not, and never for
  `ROUTER_IDS`/`routerIds`. The memory is per provider instance, lasts
  `OFF_MEMORY`/`offMemory` (one hour: the first 400 may have been chance,
  or true only together with tools) and is cleared by `reset_keys`. Python
  checks `Candidate.dropped` and the deadline before a second send (a sync
  hedge loser cannot be cancelled); Node relies on its abort signals.
  `Candidate.sent_at`/`sentAt` is set ONLY when a stream is sent a second
  time and restarts its first-token clock, so a caller without the option
  keeps every number it had. A hedge loser is still timed from its first
  send: it never answered, nothing was learned, and the next call pays for
  the refusal again. `_body`/`attemptBody` fills a field only where the
  caller left none, so a custom provider's own field cannot replace a
  caller's value. Known gaps, on purpose: an error frame after any chunk
  (a role-only one included) and a JSON error body answering a stream with
  200 are not read as refusals; a refusal that lands after the deadline is
  a timeout and is charged to the key like one; a Python stream with
  `hedge=False` sent again just before the deadline still gets a full read
  timeout. The
  repeated request is not counted by the key's limiter. Routing never reads
  the flag: `avoid_reasoning` still looks only at the cap.
- **`serve`**: zero-dep OpenAI-compatible endpoint. Python: stdlib
  `ThreadingHTTPServer`, every request handed to one `AsyncFreeLLM` on a
  private loop thread (single-loop safety). TS: `node:http` loaded via
  `runtime.builtin()`; client disconnects abort upstream through `signal`.
- **Anthropic Messages** (`anthropic_compat.py`/`anthropic.ts`): `serve` also
  answers `POST /v1/messages` and `/v1/messages/count_tokens`. The module is
  translation only (request -> chat request, response or chunks -> message or
  SSE events), no I/O. Rules that came from live runs with Claude Code: tool
  calls are buffered and sent whole at the end of a stream (free models break
  argument JSON; broken JSON becomes `{}` so the client's own validation
  answers the model); `max_tokens` is capped (16384) because a budget sized for
  Claude is refused by many free models; every provider busy is 529
  `overloaded_error`, which Anthropic clients retry (every key refused is 401
  and too long for every model is 400 "prompt is too long", but only when no
  provider is merely cooling down); consecutive turns of one role are merged
  first, or tool results end up after user text; a Claude model id with
  tools maps to `chat:tools`, a Haiku id without tools to `chat:fast`; server
  tools, thinking blocks and PDFs are dropped, never faked. Errors on these
  routes use Anthropic's error shape, including auth and body errors.
- **`claude`** (`claude_code.py`/`claude.ts`): private endpoint on 127.0.0.1
  with a one-time token, then the `claude` binary as a child with
  `ANTHROPIC_BASE_URL` (no `/v1`) and `ANTHROPIC_AUTH_TOKEN`. Never write to
  Claude Code's config. Both launchers take the provider keys (every
  `key_vars` name in `config.py`, plus `FREELM_SERVER_KEY`) out of the child's
  environment unless `--pass-keys` / `FREELM_PASS_KEYS=1`: a new provider's
  key variable is covered as soon as it is in `PROVIDER_ENV`. No model variables are set unless `--model` is given
  (a made-up id makes Claude Code print an unrecognized-model warning).
  SIGTERM/SIGHUP are passed to the child, SIGINT is not (the terminal already
  delivers Ctrl+C to it). On Windows, arguments must never reach a `cmd.exe`
  command line (`%NAME%` and quotes in a prompt are run or expanded): a
  `.cmd` shim is resolved to the script behind it, or refused with arguments.
  Before a release that touches either, run a real `freelm claude -p` task that
  writes and reads a file with each provider ALONE (temp `CLAUDE_CONFIG_DIR`):
  failover hides a provider that cannot serve it. That is how the Gemini
  thought-signature 400 was found (see `providers/google.py`).
- **OpenAI Responses** (`responses_compat.py`/`responses.ts`): `serve` also
  answers `POST /v1/responses`, the only wire format current Codex versions
  speak. Translation only, like the Anthropic module, and it shares that
  module's rules (tool calls sent whole, broken JSON becomes `{}`, output
  capped, hosted tools and reasoning dropped). Its own: stateless, so
  `previous_response_id` is refused; leading `developer`/`system` items join
  the system message and a later one becomes a marked user turn; consecutive
  user items are merged (Codex sends its context and the prompt as two); a
  `namespace` tool group is flattened to `namespace__name` and the answer
  carries `name` + `namespace` again; a `custom` (free-text) tool is a
  function with one string field `input` and comes back as a
  `custom_tool_call`; the echoed response has `tools: []` (Codex sends 40 KB
  of them); every event carries `sequence_number`; there is no `[DONE]`
  line. Errors are chosen for what Codex does with them: 503
  `server_is_overloaded` is retried, 400 `context_length_exceeded` makes it
  compact or stop, a 429 would NOT be retried. Text cut by the output limit
  is `response.incomplete`, which Codex treats as final for that request; so
  is a tool call cut by it (finish `length`, arguments not whole JSON), which
  is dropped, never sent as `{}`. A silent stretch (tool arguments, hidden
  reasoning) repeats `response.in_progress` every 25 chunks: Codex drops a
  stream that is idle for 300 s. Tool arguments are parsed leniently in both
  endpoints (a raw newline inside a JSON string is kept), and a free-text
  tool whose arguments are not JSON at all gets them as its `input`.
- **`codex`** (`codex_cli.py`/`codex.ts`): same private endpoint as `claude`
  (both sit on `_launch.py`/`launch.ts`), then the `codex` binary with `-c`
  overrides (`model_provider`, `model_providers.freelm`, `model`,
  `model_context_window`) placed BEFORE the user's arguments so theirs win.
  Never write to `~/.codex/config.toml`; the token goes in
  `FREELM_CODEX_TOKEN` (the provider's `env_key`), never in argv. The
  overrides are always arguments, so a Windows `.cmd` shim must resolve to
  the script behind it or the launch is refused. Before a release that
  touches either, run a real `freelm codex exec` task that writes and reads
  a file with each provider ALONE and a temp `CODEX_HOME`. Codex's Linux
  sandbox needs user namespaces; where they are blocked, run the test in a
  throwaway container, never with the sandbox switched off on a real machine.
- **TS timeouts:** `fetch` doesn't bound body reads. Non-stream: one timer
  spans headers *and* body, bounded by the call's remaining deadline. Streams:
  a headers timer, then each `reader.read()` raced against an inactivity timer
  that runs **only while waiting on the network** — never while the consumer
  holds a yielded chunk (that hung forever before 0.4). Timers are `unref`'d.
  Discovery uses `AbortSignal.timeout(10_000)`. Caller `signal` is linked into
  every fetch and surfaces as an AbortError without penalising the key.
- **TS runtime portability:** no static `node:` imports in library code —
  `runtime.ts` reads `process.env` and Node built-ins via
  `process.getBuiltinModule`, so the package bundles for Workers/edge/browsers
  (disk cache + persistence silently off there). Only `cli.ts` imports `node:`
  modules directly.

## Conventions

- Dependencies: Python runtime dep is httpx only; TS has **zero** runtime deps.
  Don't add any without strong reason.
- Lint: ruff's rule set is pinned in `pyproject.toml` (`select = E4,E7,E9,F,I`)
  — ruff 0.16 widened its defaults and broke CI without a code change.
- Free-only policy: paid-only providers are out of scope (xAI Grok explicitly
  rejected; Groq `gsk_…` is the supported one).
- Secrets: keys come from env (see `.env.example`); never logged or committed.
  `KeyState.masked()` for any key display. Cache files are chmod 0600.
- Versions are single-sourced: `src/freelm/_version.py` (hatchling reads it;
  UA derives from it) and `js/src/version.ts` (must match `js/package.json`,
  enforced by a vitest case). Bump version + CHANGELOG.md together.
- Built-in model lists go stale fast (four of six NIM ids were retired in two
  months): before a release, send every id a chat, a tool call where it is
  tagged `tools` and an image where it is tagged `vision`, with real keys.
- Provider tier limits (rpm/rpd) are dated heuristics — when touching them,
  update the "verified YYYY-MM" comments.
- Tests: respx (Python) / `vi.stubGlobal("fetch", ...)` (TS). No real network
  in unit tests. Discovery tests must isolate `FREELM_CACHE_DIR` to a tmp dir.
- Concurrency: sync `FreeLLM` mutates key state without locks (documented:
  one client per thread); the async clients are single-event-loop safe.

## Release

- Versions are aligned since 0.4.0 (Python and npm ship the same number).
- Python: bump `_version.py`, update CHANGELOG, publish a GitHub Release
  (tag `v*`) → `release.yml` tests then uploads to PyPI. Auth: PyPI Trusted
  Publishing (OIDC, environment `pypi`) once configured on pypi.org; until
  then the `PYPI_API_TOKEN` secret.
- JS: bump `js/package.json` **and** `js/src/version.ts`, push tag `js-v*`
  → `npm-release.yml` builds, tests, publishes with provenance. Auth: npm
  Trusted Publishing (OIDC, npm >= 11.5.1) once configured on npmjs.com; the
  `NPM_TOKEN` fallback must be rotated (npm write tokens expire <= 90 days).
- Docker: `docker.yml` builds `ghcr.io/shihabshahrier/freelm` (`freelm serve`,
  amd64+arm64) on `v*` tags with the built-in `GITHUB_TOKEN`.
- CI: `ci.yml` (Python 3.9–3.14, ruff + pytest), `js-ci.yml` (Node 20/22/24,
  tsc + vitest + build + ESM/CJS/CLI smoke; path-filtered to `js/**`).
