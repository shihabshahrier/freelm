# Changelog

All notable changes to `freelm` are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/); versioning is [SemVer](https://semver.org/).

## [0.8.0] - 2026-12-27

### Added
- **`reasoning=False` asks the model not to think.** Most free models now
  think before they answer, which costs seconds and output tokens on
  requests that need neither. Every provider has its own request field for
  switching it off, so until now there was no way to say it once for a
  pool. Now there is:
  - one call: `llm.text("...", reasoning=False)` (Node:
    `llm.text("...", { reasoning: false })`);
  - every call of a client: `FreeLLM.from_env(reasoning=False)` (Node:
    `new FreeLLM(providers, { reasoning: false })`). A call can still pass
    `reasoning=True` to let that one think;
  - the gateway: `freelm serve --no-reasoning` (env `FREELM_REASONING=off`)
    for every request on all three endpoints, or `"reasoning": false` in the
    body of one `/v1/chat/completions` request (the Anthropic and Responses
    endpoints have no such body field). `freelm chat`, `freelm claude` and
    `freelm codex` take the same flag.

  freelm sends each provider its own field, so the option survives a
  failover: `reasoning.enabled` for OpenRouter and Kilo, `reasoning_effort`
  for Requesty, NVIDIA NIM (the nemotron models), Cohere
  (command-a-reasoning) and Gemini, `thinking` for Z.ai. Measured on
  2026-12-27 with a one-number answer: Z.ai glm-4.5-flash went from 21
  seconds and 540 output tokens to 1 second and 3 tokens, Requesty's
  nemotron from 242 reasoning tokens to none, Cohere command-a-reasoning
  from 92 to none.

  What it cannot do. Some models cannot stop: Groq's gpt-oss, OpenRouter
  models whose catalog entry says reasoning is mandatory, and Gemini 3.8
  Flash, Flash latest and 4 Hydrogen. They get the lowest effort they
  accept (gpt-oss: 67 reasoning tokens down to 12). Not everything could
  be asked that day: OpenRouter's gemma and particle routes were
  rate-limited upstream, and Gemini 3.8 Flash and Flash latest did not
  answer at all, with or without the field. Two models take the
  field and think anyway (Requesty's gemma-4-31b-it, Kilo's
  kilo-auto/free). Where no switch was seen working (Cerebras, OVHcloud,
  Cloudflare, Mistral, a custom endpoint, and the NIM and Cohere models not
  named above) the request goes out unchanged. So the option is a request,
  not a guarantee.

  It is built not to cost a call. A model that answers 400 or 422 to the
  field is asked again at once: with its next option when the answer talks
  about reasoning or thinking, otherwise exactly as the caller wrote the
  request. The same goes for an error object delivered with HTTP 200 and
  for an error that is the first frame of a stream. So a provider's
  objection to the field normally does not fail a call, and it is not
  counted against the key or the model, or as one of the two rejections
  that end a call. It costs one or two extra requests. Once the model has answered
  without a field it objected to, freelm stops sending it that field for an
  hour (or until `reset_keys()`), then asks again: "refused, then answered
  without" can also be chance, or true of one kind of request only. Nothing
  is remembered for the router ids (`openrouter/free`, `kilo-auto/free`),
  which reach a different model each time, or from a request that fails
  either way, so a request that is simply wrong cannot switch the option
  off for other callers. The cost of that caution: such a request is sent
  up to two more times before its error is reported.

  Not covered: a refusal that arrives in a stream after a first chunk, and
  a stream answered with a plain JSON error body under HTTP 200. Those are
  handled like any other error from that provider. A refusal that arrives
  after the call's deadline is not asked again and counts as a timeout. In
  Python with `hedge=False`, a stream sent again shortly before the
  deadline is not cut off at the deadline: it gets a read timeout of its
  own.

  A call that steers reasoning itself (`reasoning_effort`, `thinking`, a
  `reasoning` object or `include_reasoning`) is sent as written, and the
  option stays out of its way. Routing is unchanged: the option does not
  move any provider or model up or down. Python and Node.
- Models that OpenRouter's catalog marks `reasoning.mandatory` carry the
  tag `always-reasoning` after discovery (and `recursive/flint-v1.1:free`
  in the built-in list), so they are sent the lowest effort directly.

### Changed
- README: the note on thinking models said the free models of OpenRouter
  and Requesty all think. OpenRouter's catalog lists two (the Gemma 4
  models) as not thinking by default, so it now says most do.

## [0.7.8] - 2026-12-26

Found by running the released 0.7.7 against the live free tiers, one
provider at a time.

### Fixed
- **A stream that is thinking gets time to finish.** A thinking model
  streams its reasoning before its answer. A text stream (`stream()`,
  `astream()`) counted only answer text as a sign of life, so once the
  hedge delay passed (3 seconds on a key with no history) it started a
  second request on the next model while the first was still working.
  Every such call spent two requests. On a free tier that runs one request
  at a time (Requesty) the second one was refused with a 429, which put
  the only key away for a minute, and the calls that followed failed with
  "none ready". Now each chunk of reasoning restarts the hedge delay. The
  patience has two bounds: four hedge delays from the start, and a third
  of the way to the call's `timeout`. After that the stream is raced as
  before, so a long think still gets a second attempt with time to answer. A stream
  that goes quiet is hedged after one delay, as before. The cost: where a
  second provider would have answered sooner, the first text now arrives
  when the thinking model finishes or its patience ends, not one hedge
  delay in. Raw streams (`stream_chunks()`, the gateway) are unchanged:
  they already treat reasoning as output. Python and Node.
- **A "concurrent requests" 429 rests the key for 2 seconds, not 60.** The
  key is free again the moment the running request ends. If it is refused
  again right after that rest, the provider is still counting a request
  nobody is waiting for (seen live on Requesty, where it cleared after
  about two minutes), and the key rests 30 seconds at a time. A retry
  time sent by the provider still wins, and a provider that scopes its
  429s to one model (OpenRouter's shared pool, Gemini, Groq, Z.ai) is
  handled as before. Python and Node.
- **A hedge goes to another provider.** Keys rotate between picks, so
  when a provider with two or more keys hung, its hedge went to that same
  provider's next key, both attempts hung, and the call failed at its
  `timeout` (60 seconds by default) with other providers idle. A hedge now
  goes to a provider that has no attempt of this call running, when one is
  ready. That can be a provider with a lower `priority`, or a later model
  in a fallback chain; the first attempt keeps running, and whichever
  answers first wins. With a single provider the hedge goes to the next
  key or model, as before. This one is older than 0.7.7. Python and Node.
- **Two rejections no longer throw away an attempt that is still
  running.** When two providers answer 400 for the same request, freelm
  raises the error: the request is taken to be the caller's mistake. It
  did that even while an earlier attempt was still working on a provider
  that had accepted the request (a parameter only that provider supports,
  say), and its answer was lost. Now that attempt is allowed to finish.
  Its answer is returned; the error is raised only if it fails too, or
  when the call's `timeout` passes (after a minute, for a client with no
  `timeout`). Nothing new is started meanwhile. Also older than 0.7.7.
  Python and Node.
- **The first capped request of a session starts on a model that does not
  think.** With a cap under 1,024 tokens a thinking model can spend all of
  it on reasoning and return empty text with `finish_reason: "length"`. A
  new client tries providers in the order given, and `from_env` lists
  OpenRouter first, where every free model thinks (checked 2026-12-26; the
  same holds for Requesty). So a first call with a small `max_tokens`
  could come back empty. Now, under the default `smart` strategy, when two
  providers have the same `priority` and no latency sample tells them
  apart, the one whose first model is tagged `reasoning` goes second. It
  is a tiebreak and nothing more: a latency sample, a `priority`, a
  `prefer` match and every other strategy keep their say, a provider's own
  model order is untouched, and failover is unchanged. It applies to `auto`
  and `chat`, alone or with `tools` or `vision`; a concrete model id, a
  fallback chain (an unlisted id sent to `/v1/chat/completions` becomes
  one), a size such as `chat:fast`, the `reasoning` alias and a request
  that sets `reasoning`, `reasoning_effort` or `thinking` are left alone.
  A thinking model put first with `ModelSpec(priority=)` is not exempt
  the way a `prefer` match is. Once providers have been measured the
  fastest goes first as before, thinking or not; a sample is kept for ten
  minutes, so after that long without a call the tie is back. If the
  plain provider's first model is benched or its key is resting, the
  thinking model still answers, and if every model in the pool thinks
  nothing changes. There, leave `max_tokens` unset or give it 1,024 or
  more. Python and Node.

### Changed
- README: the note on thinking models said `auto` avoids empty replies and
  that 128 tokens are enough. Neither held across providers; it now says
  what the router does and when a cap is still too small. The top of the
  README is a list, with links to the docs, the free-tier limits and the
  error reference. PyPI's Documentation link points at the docs page.

## [0.7.7] - 2026-12-26

### Fixed
- **A longer rest is no longer cut short.** Several attempts can be in
  flight on one key: concurrent calls, or one call and its hedge (hedging
  is on by default). Their answers arrive in any order. A key put away for
  an hour (a capped OpenRouter key, a spent daily quota) was woken early
  when a later answer on the same key was a 5xx (30 seconds at most) or a
  429 with a shorter wait: the last answer replaced the deadline. A rest
  is now only ever extended, and an answer that does not move the deadline
  does not replace the reason shown for it. One consequence: a 429 that
  says "retry now" no longer shortens a longer rest an earlier answer set
  on the same key. Python and Node.

### Changed
- The status line of a key resting on its own spending limit says so:
  `cooling down ~3600s (quota:403, key spending limit reached)`, where
  0.7.6 printed `cooling down ~3600s (quota:403)`, which reads like a rate
  limit. The words are added only for a key that is enabled and resting;
  "cooling down" itself is unchanged. If another attempt already in flight
  on that key succeeds, it clears the reason and the line shows the wait
  alone, as before.

## [0.7.6] - 2026-12-25

### Fixed
- **A restricted Groq organization is a dead key.** Groq answers a locked
  account with a 400 and the code `organization_restricted`. freelm read
  that as a request Groq had rejected: the key stayed enabled, every call
  asked Groq again, and one more provider refusing the same request raised
  it as the caller's error. The key is now disabled like any rejected key
  (`auth:400`), so later calls skip that key. `freelm doctor` reports
  `account restricted (400)` and says a new key will not help, where it
  used to say `request rejected (400)`. Python and Node.
- **A capped OpenRouter key is out of budget, not rejected.** OpenRouter
  answers a key that has spent its own credit limit with "Key limit
  exceeded" (403). freelm disabled it as an invalid key (`auth:403, key
  invalid/expired?`) and suggested `freelm doctor`. It is now a
  `QuotaExhausted` (`quota:403`). When the message names the time the
  limit resets, the key rests and returns on its own: until that time, or
  for an hour when it is further off, after which one request finds out.
  The status line then reads `cooling down ~3600s (quota:403)`. When the
  message names no time, as a lifetime limit does not, the key is disabled
  as `quota:403, out of credits/quota`, the way a 402 disables one. The
  same message on a 402 is handled the same way. Call `reset_keys()` after
  raising a limit to use the key at once. We have not reproduced this
  error with a key of our own: the wording freelm reads is the one a
  public report shows, for a weekly limit. Python and Node.

### Changed
- **`QuotaExhausted` can carry a wait.** It takes an optional
  `retry_after` (`retryAfter` in Node), set only for an OpenRouter key
  limit with a reset time. Every other `QuotaExhausted` has none and
  disables the key as before. Python and Node.

## [0.7.5] - 2026-12-23

### Fixed
- **OpenRouter's daily count starts over at 00:00 UTC.** freelm counted a
  day as 24 hours from the first request, so a key that spent its 50 free
  requests late in the UTC day stayed out of use for most of the next one,
  after OpenRouter had already given the quota back. The count now follows
  the UTC day, the reset time OpenRouter's own 429 names, and reads the
  wall clock on every check, so it stays right after the machine sleeps.
  A count saved by an earlier version (`persist=True`) is kept only if it
  began in the current UTC day. Requesty, the other provider with a daily
  count, keeps the 24-hour window: we have not confirmed when its day
  starts. Python and Node.
- **A provider with every model benched says when one returns.** After
  per-model 429s (Groq, Gemini, Cerebras) the error text read "no usable
  model (all benched)" with no time; it now ends with the seconds until
  the first model is back, as the "cooling down" line already did. Python
  and Node.

### Added
- **`health()` lists benched models.** Each row has a new `benched` field:
  model id to seconds left, for the models that key cannot use right now.
  `ready` still describes the key alone, so a key can be ready with models
  benched. `freelm health` prints the list, and `GET /health` on
  `freelm serve` returns it. Python and Node.

### Changed
- **Printed text.** `freelm doctor`, `freelm health`, `freelm serve` and a
  few error messages used a long dash as a separator; they now use a colon,
  a semicolon, a comma or a full stop. If you match on this text, the
  affected lines are: the doctor header and summary (`...; ready: google`);
  `key rejected (401): ...; get a new free key: ...`; the provider status
  `disabled (auth:401, key invalid/expired?)` and its `out of credits/quota`
  form; the `freelm health` footer; the `freelm serve` start-up line and its
  warning about listening beyond localhost; the notice that no keys were
  found; the "not a free model" and Cloudflare account id errors; and, in
  Node, the first line of `--help` and the error for a runtime without
  `node:http`. Python and Node.
- **README.** NVIDIA NIM is described as a no-cost trial for testing and
  evaluation, which is what NVIDIA's terms allow; the Cloudflare token needs
  two permissions (Workers AI Read and Workers AI Edit); public reports date
  Mistral's change to a paid API to 2026-11-25.

## [0.7.4] - 2026-12-22

### Fixed
- **Groq's lower free limits.** Groq's free plan now allows 10 requests a
  minute and 100 a day per model (its rate-limits page and the live
  `x-ratelimit-limit-requests` header, checked 2026-12-22), down from 30 and
  1,000. freelm counted 1,000 requests a day for a whole key, a figure no model
  allows now; both limits are per model, so that count is gone and a model that
  runs out answers 429 and rests alone while the key's other models keep
  serving. The key's pace stays at 30 a minute, the three built-in chat models'
  10 each. The README states the new figures. Python and Node.
- **A Cerebras 429 rests the model, not the key.** Trial limits are per model
  and far apart (gpt-oss-120b 5 requests a minute, qwen-3.8-27b 300, per
  Cerebras's rate-limits page on 2026-12-22), and freelm cooled the whole key
  when one model ran out. Not checked with a live key: we do not hold one.
  Python and Node.

### Changed
- **Gemini's built-in list follows what answered on 2026-12-22.**
  `gemini-3-flash-preview` is added and leads `chat:large`: it answered every
  check in 1 to 3 seconds, while gemini-3.6-flash answered one in five that
  evening (the rest 503 "high demand" or no answer in 30 seconds).
  `gemini-4-hydrogen`, free of charge on Google's pricing page, is added last:
  it answered four checks of six. `gemini-helium` answered 503 to every check
  and is not added. The lite models still lead `auto`. Python and Node.

## [0.7.3] - 2026-12-22

### Changed
- **Package links and contact address.** The npm and PyPI pages now point to
  <https://shahriarlabs.com/products/freelm/> for the site and the docs, and
  name shihab@shahriarlabs.com as the contact. No code change. Python and Node.

## [0.7.2] - 2026-12-13

### Changed
- **`freelm doctor` is several times faster.** It used to test one provider
  after another and allow each 30 seconds, so a single endpoint that hung
  (a keyless route having a bad minute, usually) could make the command take
  most of a minute. The checks now run side by side, and each is allowed 20
  seconds (`--timeout` changes it), so the whole run takes about as long as
  the slowest provider: 2 to 3 seconds with nine keys on a normal day, against
  12 to 25 before, and never much more than the timeout. Rows still print in
  the same order. Reported by a user on Hacker News. Python and Node.

## [0.7.1] - 2026-12-08

### Changed
- **`freelm claude` and `freelm codex` no longer hand your provider keys to
  the tool.** It reaches the models through the local endpoint and never
  needed them, but it inherited them with the rest of the environment, so an
  `env` or a crash dump inside a session put them into a prompt, and a free
  tier may keep what it is sent. Every variable freelm reads a key from (and
  `FREELM_SERVER_KEY`) is now left out of the tool's environment, and the
  start-up line names the ones held back. `--pass-keys` or
  `FREELM_PASS_KEYS=1` hands them on, for a project whose own scripts need
  one (wrangler and `CLOUDFLARE_API_TOKEN`, say). This is not a sandbox: a
  process running as you can still find the keys elsewhere. Python and Node.

### Added
- The launchers are checked on Windows in CI: both CLIs start a stand-in
  `claude.cmd` / `codex.cmd` the way npm installs them, with a prompt full of
  characters `cmd.exe` would run or expand, and the arguments must arrive
  unchanged.
- A recording of `freelm claude` at the top of the README.

## [0.7.0] - 2026-12-08

### Added
- **`freelm codex`: the Codex CLI on free models.** Starts the router on a
  private local port with a one-time token and runs the `codex` command with
  a model provider that points at it; every other argument is passed through
  (`freelm codex exec "..."`). The provider is a few `-c` overrides on that
  one command: `~/.codex/config.toml` and the ChatGPT login are not touched,
  and the token reaches Codex in an environment variable, not in its
  arguments. `--model` pins every call, `--log FILE` records which model
  served each request. Python and Node (`npx freelm codex`).
- **`freelm serve` speaks the OpenAI Responses API**: `POST /v1/responses`
  (streaming, function tools, images, structured output), next to the chat
  and Anthropic routes, for Codex and the OpenAI SDKs' `responses.create`.
  Codex's tool namespaces are flattened for the model and restored in the
  answer, and its free-text (`custom`) tools are offered as a function with
  one string field. Tool calls are checked and sent whole. When every
  provider is busy the answer is 503 `server_is_overloaded`, which Codex
  retries; a prompt too long for every model is 400
  `context_length_exceeded` and every key refused is 401, so neither is
  retried. The endpoint keeps no state: `previous_response_id` is refused,
  and hosted tools (web search, file search) and reasoning items are dropped.

### Fixed
- **Multi-line tool arguments were thrown away on `/v1/messages`.** A model
  that wrote a real newline or tab inside a JSON string (a multi-line shell
  command, a patch) had its arguments rejected and replaced by `{}`. They are
  now read as written, on both endpoints.
- **A malformed provider reply could drop the connection (Python).** A
  `tool_calls` value that was not a list, or a fault while translating the
  reply, ended the request with no HTTP answer. It is now a 500 in the
  route's error shape, or an error event at the end of a stream.
- **`NaN` or `Infinity` in tool arguments produced invalid JSON (Python)**,
  which no client can parse. Such arguments, and ones nested more than 100
  levels deep, become `{}`.
- **Windows launch rule**: a file name ending in `.cmd.` or `.cmd ` is still
  a batch file, and a `node` that resolves to a `.cmd`/`.bat` shim is refused,
  so arguments never reach a `cmd.exe` command line (`freelm claude` and
  `freelm codex`).

## [0.6.0] - 2026-12-08

### Added
- **`freelm claude`: Claude Code on free models.** Starts the router on a
  private local port with a one-time token and runs the `claude` command
  pointed at it; every other argument is passed through (`freelm claude -p
  "..."`). The redirect is a few environment variables on that one process:
  Claude Code's settings and login are not touched. `--model` pins every call,
  `--fast-model` the small background calls, `--log FILE` records which model
  served each request. Python and Node (`npx freelm claude`).
- **`freelm serve` speaks the Anthropic Messages API**: `POST /v1/messages`
  (streaming, tool use, images) and `POST /v1/messages/count_tokens`, next to
  the OpenAI routes, for the Anthropic SDKs and any tool that takes
  `ANTHROPIC_BASE_URL`. A Claude model id is served by a tool-capable free
  model when the call carries tools, a fast one for Haiku-class background
  calls, else by the fallback model; aliases and listed ids are used as given.
  Tool calls are checked and sent whole; when every provider is busy the
  answer is 529 `overloaded_error`, which Anthropic clients retry; every key
  refused is 401 and a prompt too long for every model is 400 "prompt is too
  long", so neither is retried for minutes. Server-side
  tools (web search), thinking, PDF input and prompt caching are not available
  on free models and are dropped; token counts are estimates.

### Fixed
- **Gemini rejected any conversation holding a tool call it had not signed.**
  Gemini 3 answers 400 "Function call is missing a thought_signature" when a
  tool call in the history arrives without the signature it was issued with.
  That hit every client that does not send `extra_content` back, and every
  failover to Gemini after another provider had made the call. The Google
  provider now adds the placeholder Google documents for this case.
- **`freelm serve` let a web page spend your quota.** The JSON check looked
  for `application/json` anywhere in the Content-Type header, so
  `text/plain; charset=application/json`, which a browser sends cross-origin
  without a preflight, got through to a server running without `--api-key`.
  The media type itself is now compared. The page could not read the answer.
- `freelm serve` (Python) printed a traceback when a client left before the
  answer was ready, and kept reading from the provider when a streaming client
  reset the connection before the first token.
- `freelm serve` logs why a request failed, not only the error class.

Checked with Claude Code 2.1.332, each provider alone, on a task that writes a
file and reads it back: Gemini, NVIDIA NIM, Z.ai, Cohere, OpenRouter and
Requesty complete it. Groq's free tier cannot take Claude Code's main request
(about 17,000 tokens, above the free per-minute token allowance; it answers
413 and the call moves on), and Cloudflare's model wrote the tool call as text.
On Windows the launcher never passes arguments through `cmd.exe`: with npm's
`claude.cmd` it starts the script behind the shim directly. That path is
covered by tests but was not run on a Windows machine.

## [0.5.3] - 2026-12-07

Every built-in model list was re-checked with live keys: each id was sent a
chat, a tool call where it is tagged `tools` and an image where it is tagged
`vision`. Two months after 0.5.2, a quarter of the listed ids were dead.

### Fixed
- **Groq never served a tool call.** Groq's `/models` says nothing about
  capabilities, so discovery replaced the built-in entries with bare ones and
  every Groq model lost its `tools` tag: `chat:tools` skipped Groq, and with
  Groq as the only provider it failed at once with "none ready". Where a
  catalog is silent, a discovered model now keeps the `tools`/`vision` tags of
  the built-in entry with the same id. A catalog that does describe
  capabilities still wins.
- **NVIDIA NIM was close to unusable.** Four of the six built-in ids reached
  end of life between 2026-10-03 and 2026-11-18 (HTTP 410) and a fifth hung, so
  a call ran through dead models into a timeout. The list is now eight ids that
  each answered a chat and a tool call on a free key.
- **OpenRouter and Kilo: `auto` led with a model that cannot chat.**
  `scaledown/toolcall:free` is a tool-call decoder and answers plain chat with
  HTTP 400, costing a round trip on every call. A catalog entry that accepts
  exactly `tools` and `tool_choice` is no longer treated as a chat model. Both
  fallback lists are refreshed (three of OpenRouter's seven and two of Kilo's
  four were gone).
- **Gemini:** `gemini-3.6-flash` leads the large models; `gemini-3.7-flash` is
  removed (it left Google's free list and hung for 25 s or more in three checks
  of four); `gemini-3.8-flash` is added.
- **Cloudflare Workers AI:** the retired `llama-3.1-8b-instruct-fp8` (410) is
  removed, and Gemma 4 loses its `vision` tag (an image request got HTTP 400).
- **Z.ai:** `glm-4.5-flash` is tried first; `glm-4.7-flash` and
  `glm-4.6v-flash` answered 429 code 1305 ("temporarily overloaded") in every
  check.
- **A broken tool call no longer fails the request.** Groq sometimes rejects
  the tool call its own model wrote (400 `tool_use_failed`, "tool call
  validation failed"). That was read as a bad request, so with Groq alone the
  call raised. It is now that model's failure and the next model is tried.
- A model whose whole context is under 8K tokens (Groq's Arabic `allam-2-7b`,
  4K) ranks last for `auto` instead of second.

### Added
- **Requesty** (`REQUESTY_API_KEY`): its zero-priced models, four today (Gemma 4
  31B and three Nemotron models), all with tool calling; 200 requests/day and
  20/minute on a new account with no card. Free-only by guard like OpenRouter:
  a paid id raises `ConfigError`. Discovery reads the catalog's top-level
  prices and `supports_*` flags.

### Changed
- **Mistral is no longer listed as free.** Its free plan stopped covering the
  API: a key from a free account answers HTTP 402 "You need a subscription to
  access this API". A Mistral key still works for an account that pays, but
  `freelm doctor` and the no-keys error no longer suggest signing up for
  Mistral or Cerebras (`ProviderEnv.free` is false for both).
- Cloudflare Workers AI, Z.ai and Cohere are no longer marked beta: each was
  checked with a live key.

## [0.5.2] - 2026-10-10

### Fixed
- **Gemini for new accounts.** Gemini 2.0 is shut down and 2.5 answers new
  accounts with 404 "no longer available to new users". The built-in Gemini
  list is now gemini-3.5-flash-lite, 3.1-flash-lite, flash-lite-latest,
  3.5-flash, 3.7-flash and flash-latest, each verified live on the free tier.
  Free Gemini quotas are per model, so the key-wide daily heuristic is gone.
- **Gemini daily-quota 429s** name a `PerDay` quota id but suggest a ~30 s
  `retryDelay`; freelm now rests that model for an hour instead of retrying
  after 30 s into a spent daily cap.
- "Invalid Auth key." and `ACCESS_TOKEN_TYPE_UNSUPPORTED` (Gemini's newer
  `AQ.` keys) are treated as a dead key.
- Groq's built-in fallback model is qwen/qwen3.8-27b.

### Docs
- README links an error reference: one guide per common free-tier error
  (https://shahriarlabs.com/products/freelm/errors/).

## [0.5.1] - 2026-10-10

Packaging, docs and one header change.

### Added
- `benchmarks/failover.py` and `benchmarks/failover.mjs`: a reproducible
  provider-failure simulation (fake providers on localhost, real HTTP, default
  settings). `--installed` runs it against any installed release, so the
  0.4.0 vs 0.5.0 numbers in `benchmarks/README.md` can be checked by anyone.
- README: setup for OpenCode, OpenClaw and Hermes Agent with `freelm serve`.

### Changed
- OpenRouter requests also send `X-OpenRouter-Title` (the current name of
  `X-Title`, which is kept) and `X-OpenRouter-Categories:
  programming-app,general-chat`, so freelm's page on openrouter.ai/apps is
  categorised. Override any of them with `extra_headers` / `extraHeaders`.
- PyPI and npm listings: shorter keyword-first summaries, the PyPI homepage
  points at the canonical product page, SPDX license expression (PEP 639),
  extra classifiers, and an FAQ in the npm README.

## [0.5.0] - 2026-10-10

### Added — failover that doesn't wait
- **Hedged attempts** (`hedge=True`, the default): when an attempt is still
  running after a few seconds — 3x that key's usual latency, clamped (streams:
  1.5–6 s, 3 s unmeasured; whole answers: 4–12 s, 6 s unmeasured) — the next
  candidate starts in parallel and the first answer wins. The loser is
  cancelled and remembered as slow. Before, a provider that hung (or a host that
  never accepted the connection, or a stream that stalled before its first
  token) held the call for the whole 60 s deadline and the call **failed**
  without trying the healthy provider behind it. Measured on real HTTP: hang
  → 6.3 s (was a 60 s failure), stalled stream → 3.3 s. `hedge=False` restores
  one attempt at a time; a number sets a fixed delay. New event kind: `hedge`.
- **`smart` routing, the new default strategy**: priority tiers first, then the
  fastest measured provider. A provider without a fresh sample counts as
  typical (2 s), so unknown providers get tried and measured; samples expire
  after 10 minutes, so a provider that was slow once is reconsidered. A slow
  provider (8 s) used to cost 8 s on every call; now only the first.
  `strategy="priority"` keeps the old fixed order.

### Changed
- The sync client discovers every provider's models in parallel (the async
  clients already did): first call with 6 catalogs to fetch 4.6 s → 0.3 s.
- Python: a host that won't accept the connection fails within 10 s (connect
  timeout), like Node's fetch, instead of using the whole call deadline.

### Added — three more free providers (beta: not yet verified with live keys)
- **Cloudflare Workers AI** (`CLOUDFLARE_API_TOKEN` + `CLOUDFLARE_ACCOUNT_ID`):
  10,000 Neurons/day free on every account (a few hundred chats), with curated
  Free-plan `@cf/...` models — Llama 4 Scout, Mistral Small 3.1, gpt-oss,
  Qwen 3.8, Gemma 4, GLM-4.7-Flash, Llama 3.3 70B. The account id is part of
  the endpoint, so `CloudflareWorkersAI(token, account_id=...)` /
  `{ accountId }` requires it; from the environment, a token without one is
  skipped with a notice (and `freelm doctor` says what's missing) instead of
  failing the whole setup. Requests carry `max_tokens: 4096` unless you set one
  (many Workers AI models otherwise stop at 256 tokens), and a spent daily
  allowance rests the key for an hour instead of being retried every minute.
- **Z.ai** (`ZAI_API_KEY`): GLM-4.7-Flash, GLM-4.5-Flash and GLM-4.6V-Flash
  (vision) — Z.ai's free models. Every other GLM model is billed against the
  account balance, so the provider is free-only with an explicit list: a paid id
  is refused (`ConfigError`) instead of spending credit.
- **Cohere** (`COHERE_API_KEY` or `CO_API_KEY`) through its OpenAI compatibility
  API: Command A+, Command A (incl. Reasoning and Vision) and Command R7B on a
  free trial key (20 requests/minute per model, 1,000 calls/month,
  non-commercial use). A per-minute 429 benches just that model; the monthly
  cap disables the key.
- `freelm.config.build_provider()` / `buildProvider()` builds one provider from
  the environment and `env_vars()` / `envVars()` lists the variables it needs;
  `ProviderEnv.option_vars` / `optionVars` map extra constructor options to env
  vars. `freelm doctor` now prints every variable a provider needs
  (`export CLOUDFLARE_API_TOKEN=... CLOUDFLARE_ACCOUNT_ID=...`) and shows
  Cloudflare's error messages.
- `Provider.adapt_payload()` / `adaptPayload()`: a hook to adjust the request
  body for a provider's quirks (used by Cloudflare for `max_tokens`).

### Fixed
- **Quota 429s no longer hammer a spent key every minute.** A 429 that says the
  quota is gone for the day (Cloudflare's daily Neurons, OpenRouter's
  `free-models-per-day`) and gives no retry time now rests the key for an hour;
  one that says it's gone for the month (Cohere trial keys) disables the key,
  like a 402.
- A 403 saying a model needs a paid plan (Cloudflare's Workers Paid-only
  models) benches that model for the key instead of disabling the key, and a
  400 "no such model" benches the model instead of retrying it on every call.
- A numeric token sent as a JSON number (`"content": 6`, seen from Workers AI)
  is kept as text — `stream()` used to drop it silently.

## [0.4.0] - 2026-10-09

Python and the JS/TS package both move to 0.4.0 (versions are aligned from now on).

### Fixed — the free tiers changed under us
- **A retired model no longer kills the call.** NVIDIA NIM answers `410 Gone`
  for end-of-life models (all of NIM's previous defaults since 2026-08-26), and
  any status freelm didn't recognise was raised as a caller bug — so with a
  NIM key configured, `chat()`/`stream()` failed even when five other providers
  were healthy. 404/410 (and 400s saying "decommissioned", "no longer
  available", ...) now mean "model gone": the provider *benches* that model for
  an hour and the call fails over. Benched models keep their place in the
  breadth-first interleave, so a provider full of dead models can't starve the
  others.
- **No status aborts a call by itself any more.** All 5xx (incl. Cloudflare
  52x and 501) are transient; 413 / "context too long" try a model with room;
  Google's 400 `API_KEY_INVALID` / location errors disable the key; OpenRouter's
  moderation 403 no longer disables the key. Any other 4xx is a `BadRequest`
  (new) that fails over to the next *provider* and is raised only once two
  providers reject the same request — free tiers disagree about which
  parameters they accept. A rejected request no longer trips the breaker.
- **Concrete model ids work next to OpenRouter.** `model="gemini-2.5-flash"`
  (or any Groq/NIM/Mistral id) raised OpenRouter's free-guard `ConfigError`
  whenever an OpenRouter key was configured. Concrete ids now go only to the
  providers that list them; the guard skips its provider instead of failing
  the call (it still raises when nobody else can serve).
- **Errors delivered with HTTP 200** — `{"error": ...}` bodies, OpenRouter's
  mid-stream error frames, non-JSON 200s — fail over instead of returning
  empty text or crashing with a JSON error.
- **Per-model limits are per-model**: Gemini and Groq 429s bench just that
  model *for that key* (other models, and other keys, keep serving); Gemini's
  "high demand" 503s and OpenRouter's upstream throttles bench the model on
  every key; a model retired for everyone (410 / "end of life") is benched
  provider-wide while "no access" 404s only affect the key that got them;
  Google's `retryDelay` is honoured; `Retry-After: 0` no longer means 60 s.
  A 402 naming a model benches the model, not the key.
- **Fresh default models for every provider** (all of June's fallbacks were
  dead): Gemini verified live on the free tier, Groq's named successors after
  the 2026-08-16 shutdown, NIM/Cerebras/OpenRouter from their live catalogs.
- **`wait=True` no longer spins** until the deadline when every candidate was
  tried or benched; each attempt is bounded by the call's remaining time;
  discovery uses a 10 s timeout, runs once for concurrent first calls (async),
  tries the next key when the first is dead, and `refresh_models()` really
  re-fetches.
- **Discovery tagging**: size words match whole tokens ("gemini" is not
  "mini"), Groq/Mistral metadata (context window, tool/vision capability) is
  read, Google's `models/` prefix is stripped, safety/reward/parse models are
  filtered, and paid OpenRouter entries are never picked for an alias on a
  free-only provider. An explicit `models=[...]` list is no longer overwritten
  by discovery. `chat:tools` / `vision` never fall back to incapable models.
- **Secrets**: `repr()` / `util.inspect` / `JSON.stringify` of keys, candidates
  and errors show masked keys only.
- **Persistence** (`persist=True`): a daily counter from an expired window is
  reset on load, concurrent writers use unique temp files, bad field types are
  tolerated, and a persisted `disabled` flag expires after 24 h.
- **Messages**: OpenAI-SDK message objects (`model_dump()`) are accepted and
  null fields (`"tool_calls": null`) are dropped before sending; content-part
  arrays flatten into `.text`.
- **JS**: a stream consumer slower than `timeout` could hang forever (the
  inactivity timer ran while the generator was paused); timers now only run
  around network reads and never keep the process alive. `[DONE]` closes the
  connection. Caller `signal` (AbortSignal) is supported and no longer leaks
  into the request body. `freelm/compat` in CommonJS no longer bundles a second
  copy of the library (broken `instanceof`). The package imports no `node:`
  built-ins statically, so it bundles for Workers/edge/browsers; disk cache and
  persistence switch on where Node built-ins exist.

### Added
- **Works with zero keys (CLI) — keyless providers.** `Kilo` (Kilo Gateway: free
  routes work without a key, ~200 req/hour per IP; `KILO_API_KEY` optional,
  free-only guard on) and `OVHcloud` (AI Endpoints anonymous tier, 2 req/min per
  IP per model; keys are pay-as-you-go so they are never used). The CLI falls
  back to them when no keys are configured, with a notice; the library only on
  request (`from_env(keyless=True | "auto")`, `FREELM_KEYLESS=1|auto|0`) so
  prompts are never sent to them silently.
- **OpenRouter `openrouter/free`** router as the last fallback model; the free
  guard now accepts any catalog entry priced at zero (and Kilo's `isFree`).
- **`freelm serve`** — the router as a local OpenAI-compatible endpoint
  (`/v1/chat/completions` with SSE streaming, `/v1/models`, `/health`), zero
  dependencies in both languages. Point Cursor, Cline, Continue, Open WebUI,
  n8n, LangChain or the Vercel AI SDK at `http://127.0.0.1:4000/v1`. Optional
  `--api-key`, `--cors`; unknown model ids (a tool's default `gpt-4o`) fall back
  to `auto` unless `--no-fallback`. Also `freelm.serve()` / `serve()` in code.
- **Docker image** for `freelm serve` (`ghcr.io/shihabshahrier/freelm`, amd64 + arm64), published on release tags.
- **`freelm doctor`** — live-checks every configured key with one tiny request
  and says exactly what's wrong and where to get a new free key (`--json` too).
- **`stream_chunks()` / `astream_chunks()` / `streamChunks()`** — raw
  `chat.completion.chunk` streaming with tool-call deltas, finish reasons and
  usage, failover still invisible before the first output.
- `reset_keys()` / `resetKeys()`; `NoProvidersAvailable.status` (one line per
  provider explaining why it's unusable, also in the message).
- **OpenAI compat shim fidelity**: attribute access all the way down
  (`message.tool_calls[0].function.arguments`), `created`/`id`, `model_dump()` /
  `to_dict()` / `model_dump_json()`, streams as context managers with tool-call
  deltas and finish reasons, `models.list()`, `extra_body`, `with` blocks;
  JS: millisecond `timeout`s from openai-node, `create(body, { signal })`,
  `stream.controller`, `models.list()` (awaitable and async-iterable).
- OpenRouter app attribution headers (`HTTP-Referer`, `X-Title`).

### Changed
- **Cerebras is no longer permanently free** (trial credits, card required as of
  2026-10): still supported for existing keys, documented as such.
- Groq free-tier defaults follow its current per-model limits (30 RPM, 1K RPD).
- JS requires Node >= 20 (Node 18 and 20 are end-of-life upstream; CI covers
  20/22/24). Dev tooling: vitest 4 (clears the dev-only audit advisories).
- CI: ruff's rule selection is pinned in `pyproject.toml` (ruff 0.16 widened
  its defaults and turned CI red without a code change); GitHub Actions bumped
  to current majors; release workflows support PyPI/npm Trusted Publishing.

[0.4.0]: https://github.com/shihabshahrier/freelm/releases/tag/v0.4.0

## [0.3.0] - 2026-06-10

Applies to Python 0.3.0 and the JS/TS package 0.2.0 (the two track each other).

### Added
- **Model priority, three ways**: `ModelSpec(priority=)` for static lists;
  provider `prefer=[...]` (exact id or substring) to bias *discovered* lists
  without replacing them; per-call ordered fallback chains
  (`chat(msgs, model=["vendor/id", "chat:fast"])`).
- **Provider priority everywhere**: `priority=` is now the tiebreak in
  `quota_aware` and `latency` and the baseline order for `round_robin`.
- **Free-only guard**: OpenRouter ships `free_only=True` — passing a paid
  (non-`:free`) model id raises `ConfigError` with the opt-out
  (`free_only=False`) instead of silently billing. New README section
  "When can freelm cost money?".
- **Capability aliases**: `chat:tools`, `vision`, `reasoning` route to models
  tagged by discovery; `tools`/`tool_choice`/`response_format` pass through and
  `ChatResponse.tool_calls` (JS: `toolCalls`) surfaces function calls.
- **Observability**: `FreeLLM(on_event=...)` / `{ onEvent }` emits
  `attempt | success | error | wait | discovery` events with masked keys;
  a raising callback never breaks the call.
- **Persistent quota state** (opt-in `persist=True` / `FREELM_PERSIST=1`):
  rpd counters, cooldowns, and disabled keys survive restarts via
  `~/.cache/freelm/state.json` (0600, atomic, key *hashes* only — schema shared
  between the Python and JS packages).
- **CLI**: `freelm chat|models|health` (Python entry point; `npx freelm` in JS).
  Zero new dependencies in both languages.

[0.3.0]: https://github.com/shihabshahrier/freelm/releases/tag/v0.3.0

## [0.2.3] - 2026-06-10

Applies to Python 0.2.3 and the JS/TS package 0.1.1 (the two track each other).

### Fixed
- **Model passthrough**: a concrete model id containing `:` that wasn't in the
  provider's current list (e.g. a new OpenRouter `:free` id) silently resolved
  to *all* chat models instead of the requested one. Unknown ids now pass
  through verbatim, as documented.
- **402 handling**: out-of-credit responses (e.g. OpenRouter below the free
  threshold) aborted the whole call. Now classified as `QuotaExhausted`: the
  key is disabled and the call fails over, like an auth error.
- **OpenAI compat shim** is actually drop-in now: OpenAI-SDK constructor
  arguments (`api_key`, `base_url`, ... / `{ apiKey, baseURL, ... }` in JS) are
  accepted and ignored, and `stream=True` yields `chat.completion.chunk`-shaped
  objects instead of being silently swallowed.
- **Latency stats**: streaming successes recorded 0 ms and decayed the latency
  EWMA toward zero, skewing the `latency` strategy. Streams now record
  time-to-first-token, and zero-latency samples are ignored.
- **OpenRouter 429 scope**: a bare "temporarily" in the body no longer marks a
  429 as model-scoped — account-wide limits cool the key again.
- **Discovery cache**: a cached `/models` list that filters down to zero usable
  chat models no longer blocks the live refetch until TTL expiry.
- **JS timeouts**: response-body reads and SSE streams are now covered by the
  timeout (per-chunk inactivity, mirroring httpx); discovery fetches time out
  after 15 s; an abandoned stream cancels the underlying connection.
- Google fallback models refreshed (`gemini-2.5-flash` family; retired
  `gemini-1.5-flash` dropped).

### Changed
- Version is single-sourced (`freelm._version` / `js/src/version.ts`, enforced
  by a test in JS); the User-Agent strings derive from it.
- CI lints with ruff; the PyPI release workflow runs tests before publishing.

[0.2.3]: https://github.com/shihabshahrier/freelm/releases/tag/v0.2.3

## [0.2.2] - 2026-06-07

### Fixed
- Discovery filters more non-chat models (image-gen + audio/TTS) that some
  providers list without modality metadata (imagen, veo, dall-e, orpheus, ...).
- `auto` deprioritizes reasoning models even when `/models` has no metadata, by
  detecting them from the model id (gpt-oss, deepseek-r1, magistral, ...), so a
  default call leads with a plain instruct model.

### Notes
- **Free-only:** this library covers free-tier providers only. **Groq** (`gsk_…`)
  is supported; **xAI Grok** (`xai-…`) is a different, *paid* service and is
  intentionally not included.
- Live end-to-end tested all **six** free providers (OpenRouter, Google AI Studio,
  NVIDIA NIM, Groq, Cerebras, Mistral): chat + streaming + live model discovery.

[0.2.2]: https://github.com/shihabshahrier/freelm/releases/tag/v0.2.2

## [0.2.1] - 2026-06-07

### Fixed
- Verified provider model IDs against official docs; corrected stale Mistral
  fallback IDs (`open-mistral-nemo` → `-latest` aliases). Groq, Cerebras, and
  Mistral now run live `/models` discovery so their model lists self-correct at
  runtime — the hardcoded lists are offline fallbacks only.
- Discovery filters out non-chat models (whisper / TTS / embedding / rerank /
  guard / OCR) that some providers list without modality metadata.

[0.2.1]: https://github.com/shihabshahrier/freelm/releases/tag/v0.2.1

## [0.2.0] - 2026-06-07

### Added
- **Streaming**: `FreeLLM.stream()` and `AsyncFreeLLM.astream()` yield content
  deltas (SSE), normalized across providers, with failover *before* the first
  token (no mid-stream switching once tokens flow).
- **Three more free providers** (all OpenAI-compatible), with free-tier limits
  verified 2026-06: **Groq** (30 RPM / 14.4K req-day), **Cerebras** (~30 RPM /
  1M tokens-day, 8K ctx), **Mistral** (2 RPM / 500K TPM / 1B-month). Env config:
  `GROQ_API_KEY`, `CEREBRAS_API_KEY`, `MISTRAL_API_KEY`.
- `.env.example` and an env-only `examples/e2e_smoke.py` (keys are never inlined).

### Changed
- Default `auto` model order leads with fast plain instruct models; giant
  (>150B) and reasoning models are deprioritized (they were slow and verbose
  for a default — surfaced by live E2E testing).

[0.2.0]: https://github.com/shihabshahrier/freelm/releases/tag/v0.2.0

## [0.1.1] - 2026-06-07

### Fixed
- **Failover starvation**: candidates are now interleaved breadth-first across
  providers, so a provider with many throttled free models can no longer starve
  the others. Default `max_attempts` raised 6 → 12; added an overall per-call
  deadline derived from `timeout`.
- `wait=True` now retries keys that recover during the sleep (previously it
  skipped any already-tried key).
- `quota_aware` no longer treats unlimited daily quota as infinite, and scores
  cooling/disabled keys as 0 headroom.
- Refund the daily-quota slot when a request fails with 404 `ModelNotFound`.

### Docs
- Documented tuning knobs (`max_attempts` / `timeout` / `wait` / `priority` / ...),
  strategy semantics, error hierarchy, response + `health()` reference, and a
  concurrency note.

## [0.1.0] - 2026-06-07

Initial release.

### Added
- `FreeLLM` (sync) and `AsyncFreeLLM` (async) always-up chat clients.
- Providers (OpenAI-compatible HTTP): OpenRouter, Google AI Studio (Gemini), NVIDIA NIM.
- Fault tolerance: per-key circuit breaker, cross-provider failover, retry classification
  (429 cooldown/rotate, 5xx/timeout backoff, 401 key-disable, model errors → next model).
- Model-scoped vs key-scoped 429 handling (OpenRouter free models throttle per-model upstream).
- Quota guard: per-key requests/minute token bucket + requests/day counter.
- Routing strategies: `priority`, `round_robin`, `quota_aware`, `latency`.
- Virtual models (`auto`, `chat:fast`, `chat:large`, ...) resolved per provider.
- Dynamic model discovery via `GET /models` with disk cache (TTL, `0600`) and
  live → cache → hardcoded fallback. `list_free_models()` helper.
- OpenAI drop-in shim: `freelm.compat.OpenAI` / `AsyncOpenAI`.
- `FreeLLM.from_env()` config from environment; `llm.health()` introspection.

[0.1.1]: https://github.com/shihabshahrier/freelm/releases/tag/v0.1.1
[0.1.0]: https://github.com/shihabshahrier/freelm/releases/tag/v0.1.0
