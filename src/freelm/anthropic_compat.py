"""The Anthropic Messages API on top of the router.

``freelm serve`` also answers ``POST /v1/messages``, the wire format Claude Code
and the Anthropic SDKs speak. This module is the translation and nothing else:
an Anthropic request becomes the OpenAI chat request freelm routes, and the
answer (whole, or as a stream of chunks) becomes an Anthropic message. Pure
functions and one small state machine; no I/O, so both are easy to test.

What a free model cannot do is dropped, not faked: server tools (web search,
code execution), thinking blocks, prompt caching and PDF documents.
"""
from __future__ import annotations

import json
import math
import secrets
from typing import Any, Dict, List, Optional, Tuple

from ._types import ChatResponse
from .errors import AuthError, BadRequest, ConfigError, FreeLLMError, NoProvidersAvailable, ProviderError

Event = Tuple[str, Dict[str, Any]]

# A request sized for Claude (32K or 64K of output) is refused outright by many
# free models, so the output budget is capped before routing.
DEFAULT_MAX_OUTPUT = 16384
# OpenAI finish_reason -> Anthropic stop_reason
_STOP = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use", "function_call": "tool_use"}
# While tool arguments or hidden reasoning arrive nothing reaches the client;
# a ping every this many silent chunks keeps it from deciding the stream died.
_PING_EVERY = 25
_IMAGE_TOKENS = 1500
_NO_PDF = "[A PDF document was attached here. This endpoint cannot read PDF files: ask for the text instead.]"


class InvalidRequest(ValueError):
    """The body is not a Messages request this endpoint can translate."""


# -- request: Anthropic -> OpenAI chat --------------------------------------------

def _plain_text(content: Any) -> str:
    """A ``system`` value or a block list, as text."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = [b.get("text") for b in content if isinstance(b, dict) and b.get("type") == "text"]
    return "\n\n".join(p for p in parts if isinstance(p, str) and p)


def _image_part(block: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    src = block.get("source")
    if not isinstance(src, dict):
        return None
    if src.get("type") == "base64" and isinstance(src.get("data"), str):
        url = f"data:{src.get('media_type') or 'image/png'};base64,{src['data']}"
    elif src.get("type") == "url" and isinstance(src.get("url"), str):
        url = src["url"]
    else:
        return None  # a Files API reference: nothing here can resolve it
    return {"type": "image_url", "image_url": {"url": url}}


def _document_text(block: Dict[str, Any]) -> str:
    src = block.get("source")
    if isinstance(src, dict):
        if src.get("type") == "text" and isinstance(src.get("data"), str):
            return src["data"]
        if src.get("type") == "content":
            return _plain_text(src.get("content"))
    return _NO_PDF


def _collapse(parts: List[Dict[str, Any]]) -> Any:
    """Text-only content goes out as a plain string: every provider takes that."""
    if all(p["type"] == "text" for p in parts):
        return "\n\n".join(p["text"] for p in parts)
    return parts


def _user_messages(content: Any) -> List[Dict[str, Any]]:
    """One Anthropic user turn -> ``tool`` messages (they must directly follow
    the assistant turn that called them), then what the user said."""
    if isinstance(content, str):
        return [{"role": "user", "content": content}]
    if not isinstance(content, list):
        raise InvalidRequest("messages: content must be a string or a list of blocks")
    tools: List[Dict[str, Any]] = []
    parts: List[Dict[str, Any]] = []
    for b in content:
        if not isinstance(b, dict):
            continue
        kind = b.get("type")
        if kind == "text":
            if isinstance(b.get("text"), str) and b["text"]:
                parts.append({"type": "text", "text": b["text"]})
        elif kind == "image":
            img = _image_part(b)
            if img:
                parts.append(img)
        elif kind == "document":
            parts.append({"type": "text", "text": _document_text(b)})
        elif kind == "tool_result":
            inner = b.get("content")
            text = _plain_text(inner)
            if isinstance(inner, list):  # a screenshot or a file read: the picture rides in the user turn
                parts.extend(p for p in (_image_part(x) for x in inner
                                         if isinstance(x, dict) and x.get("type") == "image") if p)
            if b.get("is_error"):
                text = f"Error: {text}" if text else "Error"
            tools.append({"role": "tool", "tool_call_id": str(b.get("tool_use_id") or ""),
                          "content": text or "(no output)"})
    out = tools
    if parts:
        out.append({"role": "user", "content": _collapse(parts)})
    return out


def _assistant_message(content: Any) -> Optional[Dict[str, Any]]:
    if isinstance(content, str):
        return {"role": "assistant", "content": content} if content else None
    if not isinstance(content, list):
        raise InvalidRequest("messages: content must be a string or a list of blocks")
    calls = []
    for b in content:
        if isinstance(b, dict) and b.get("type") == "tool_use" and isinstance(b.get("name"), str):
            calls.append({"id": str(b.get("id") or ""), "type": "function",
                          "function": {"name": b["name"],
                                       "arguments": json.dumps(b.get("input") if isinstance(b.get("input"), dict) else {})}})
    text = _plain_text(content)  # thinking blocks are the other model's own: dropped
    if not text and not calls:
        return None
    msg: Dict[str, Any] = {"role": "assistant", "content": text or None}
    if calls:
        msg["tool_calls"] = calls
    return msg


def _tools(tools: Any) -> List[Dict[str, Any]]:
    out = []
    for t in tools if isinstance(tools, list) else []:
        # only tools the client runs itself; a server tool (web_search_2026...,
        # code_execution_...) has a type and no schema, and nothing here to run it
        if not isinstance(t, dict) or t.get("type") not in (None, "custom") or not isinstance(t.get("name"), str):
            continue
        schema = t.get("input_schema")
        fn: Dict[str, Any] = {"name": t["name"],
                              "parameters": schema if isinstance(schema, dict) else {"type": "object", "properties": {}}}
        if isinstance(t.get("description"), str) and t["description"]:
            fn["description"] = t["description"]
        out.append({"type": "function", "function": fn})
    return out


def _tool_choice(choice: Any) -> Tuple[Any, bool]:
    """-> (OpenAI tool_choice or None, parallel calls disabled?)"""
    if not isinstance(choice, dict):
        return None, False
    kind = choice.get("type")
    single = bool(choice.get("disable_parallel_tool_use"))
    if kind == "any":
        return "required", single
    if kind == "none":
        return "none", single
    if kind == "tool" and isinstance(choice.get("name"), str):
        return {"type": "function", "function": {"name": choice["name"]}}, single
    return ("auto" if kind == "auto" else None), single


def _blocks(content: Any) -> List[Any]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if isinstance(content, list):
        return content
    raise InvalidRequest("messages: content must be a string or a list of blocks")


def _merged(raw: List[Any]) -> List[Dict[str, Any]]:
    """Consecutive turns of one role as a single turn, which is how the Messages
    API reads them. Left apart, a tool result in the second of two user turns
    would land after the first one's text, and every OpenAI-style provider
    wants tool results directly after the call."""
    out: List[Dict[str, Any]] = []
    for m in raw:
        if not isinstance(m, dict):
            raise InvalidRequest("messages: every entry must be an object")
        role, content = m.get("role"), m.get("content")
        if out and out[-1]["role"] == role and role in ("user", "assistant"):
            out[-1]["content"] = _blocks(out[-1]["content"]) + _blocks(content)
        else:
            out.append({"role": role, "content": content})
    return out


def to_chat_request(body: Dict[str, Any], *, max_output: Optional[int] = DEFAULT_MAX_OUTPUT
                    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """An Anthropic Messages body -> ``(messages, keyword arguments)`` for ``chat()``."""
    raw = body.get("messages")
    if not isinstance(raw, list) or not raw:
        raise InvalidRequest("messages: a non-empty list is required")
    messages: List[Dict[str, Any]] = []
    system = _plain_text(body.get("system"))
    if system:
        messages.append({"role": "system", "content": system})
    for m in _merged(raw):
        role, content = m["role"], m["content"]
        if role == "user":
            messages.extend(_user_messages(content))
        elif role == "assistant":
            msg = _assistant_message(content)
            if msg:
                messages.append(msg)
        elif role == "system":
            # an operator note in the middle of the conversation; many chat
            # templates only take a system message first, so it goes in as a marked user turn
            text = _plain_text(content)
            if text:
                messages.append({"role": "user", "content": f"<system>\n{text}\n</system>"})
        else:
            raise InvalidRequest(f"messages: unknown role {role!r}")
    if len(messages) == (1 if system else 0):
        raise InvalidRequest("messages: no content to send")

    kw: Dict[str, Any] = {}
    limit = body.get("max_tokens")
    if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
        kw["max_tokens"] = min(limit, max_output) if max_output else limit
    for src, dst in (("temperature", "temperature"), ("top_p", "top_p")):
        if isinstance(body.get(src), (int, float)) and not isinstance(body.get(src), bool):
            kw[dst] = body[src]
    stops = body.get("stop_sequences")
    stops = [s for s in stops if isinstance(s, str) and s][:4] if isinstance(stops, list) else []
    if stops:
        kw["stop"] = stops
    tools = _tools(body.get("tools"))
    if tools:
        kw["tools"] = tools
        choice, single = _tool_choice(body.get("tool_choice"))
        if choice is not None:
            kw["tool_choice"] = choice
        if single:
            kw["parallel_tool_calls"] = False
    return messages, kw


def estimate_tokens(body: Dict[str, Any]) -> int:
    """A character-based estimate for ``count_tokens``: no free tier exposes a
    tokenizer for someone else's model, and the caller only needs the scale."""
    chars = images = 0
    stack: List[Any] = [body.get("system"), body.get("messages"), body.get("tools")]
    while stack:
        v = stack.pop()
        if isinstance(v, str):
            chars += len(v)
        elif isinstance(v, list):
            stack.extend(v)
        elif isinstance(v, dict):
            if v.get("type") == "image":
                images += 1
                continue  # base64 is not text
            chars += 8  # block and key overhead
            stack.extend(v.values())
    return max(1, math.ceil(chars / 3.5) + images * _IMAGE_TOKENS)


# -- response: OpenAI chat -> Anthropic ---------------------------------------------

def _message_id() -> str:
    return "msg_" + secrets.token_hex(12)


def _no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


_MAX_DEPTH = 100  # tool arguments are a few levels deep; far beyond that is noise or an attack


def _shallow(value: Any) -> bool:
    stack = [(value, 1)]
    while stack:
        v, depth = stack.pop()
        if isinstance(v, (dict, list)):
            if depth > _MAX_DEPTH:
                return False
            stack.extend((child, depth + 1) for child in (v.values() if isinstance(v, dict) else v))
    return True


def _loads(text: str) -> Any:
    """``json.loads`` for what a model wrote as tool arguments: a raw newline or
    tab inside a string is kept, ``NaN`` / ``Infinity`` are refused (Python
    would read them and then write them back out as JSON no client can parse),
    and so is nesting deeper than ``_MAX_DEPTH`` (newer Pythons parse it and
    then overflow writing it back)."""
    value = json.loads(text, strict=False, parse_constant=_no_constant)
    if not _shallow(value):
        raise ValueError("nested too deeply")
    return value


def _tool_input(arguments: Any) -> Dict[str, Any]:
    """Tool arguments as an object. A free model sometimes emits broken JSON;
    an empty object makes the client's own validation tell the model what is missing.
    A raw newline or tab inside a string is read as written (``strict=False``):
    models write multi-line commands and patches that way, and the text is intact."""
    if isinstance(arguments, dict):
        return arguments
    try:
        v = _loads(arguments) if isinstance(arguments, str) and arguments.strip() else {}
    except (ValueError, RecursionError):
        return {}
    return v if isinstance(v, dict) else {}


def _usage(input_tokens: int, output_tokens: int) -> Dict[str, int]:
    return {"input_tokens": input_tokens, "output_tokens": output_tokens,
            "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}


def message_from_response(resp: ChatResponse, model: str, *, input_estimate: int = 0) -> Dict[str, Any]:
    """A finished chat response as an Anthropic ``message``. ``model`` echoes
    what the client asked for; the model that answered is in the response headers."""
    choice = resp.choices[0] if resp.choices else None
    msg = choice.message if choice else None
    content: List[Dict[str, Any]] = []
    if msg is not None and isinstance(msg.content, str) and msg.content:
        content.append({"type": "text", "text": msg.content})
    for tc in msg.tool_calls if msg is not None and isinstance(msg.tool_calls, list) else []:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            continue
        content.append({"type": "tool_use", "id": str(tc.get("id") or "toolu_" + secrets.token_hex(12)),
                        "name": fn["name"], "input": _tool_input(fn.get("arguments"))})
    called = any(b["type"] == "tool_use" for b in content)
    stop = "tool_use" if called else _STOP.get((choice.finish_reason if choice else None) or "", "end_turn")
    if stop == "tool_use" and not called:
        stop = "end_turn"
    return {"id": _message_id(), "type": "message", "role": "assistant", "model": model, "content": content,
            "stop_reason": stop, "stop_sequence": None,
            "usage": _usage(resp.usage.prompt_tokens or input_estimate, resp.usage.completion_tokens)}


class MessageStream:
    """OpenAI ``chat.completion.chunk`` objects in, Anthropic stream events out.

    Text is relayed as it arrives. A tool call is held until the stream ends and
    then sent whole: free models break tool-argument JSON often enough that it
    is worth checking before the client sees it, and providers disagree on how
    they interleave the fragments of parallel calls.
    """

    def __init__(self, model: str, *, input_estimate: int = 0) -> None:
        self.model = model
        self._input = input_estimate
        self._output: Optional[int] = None
        self._chars = 0
        self._index = 0          # next content block index
        self._text_open = False
        self._calls: Dict[int, Dict[str, Any]] = {}
        self._finish: Optional[str] = None
        self._silent = 0

    def start(self) -> List[Event]:
        message = {"id": _message_id(), "type": "message", "role": "assistant", "model": self.model, "content": [],
                   "stop_reason": None, "stop_sequence": None, "usage": _usage(self._input, 0)}
        return [("message_start", {"type": "message_start", "message": message}), ("ping", {"type": "ping"})]

    def feed(self, chunk: Dict[str, Any]) -> List[Event]:
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            if isinstance(usage.get("prompt_tokens"), int) and usage["prompt_tokens"] > 0:
                self._input = usage["prompt_tokens"]
            if isinstance(usage.get("completion_tokens"), int) and usage["completion_tokens"] > 0:
                self._output = usage["completion_tokens"]
        choices = chunk.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
        if choice.get("finish_reason"):
            self._finish = choice["finish_reason"]
        out: List[Event] = []
        text = delta.get("content")
        if isinstance(text, str) and text:
            if not self._text_open:
                self._text_open = True
                out.append(("content_block_start", {"type": "content_block_start", "index": self._index,
                                                    "content_block": {"type": "text", "text": ""}}))
            self._chars += len(text)
            out.append(("content_block_delta", {"type": "content_block_delta", "index": self._index,
                                                "delta": {"type": "text_delta", "text": text}}))
        calls = delta.get("tool_calls")
        for tc in calls if isinstance(calls, list) else []:
            if not isinstance(tc, dict):
                continue
            slot = tc.get("index") if isinstance(tc.get("index"), int) else len(self._calls) - (0 if tc.get("id") else 1)
            call = self._calls.setdefault(max(slot, 0), {"id": "", "name": "", "arguments": ""})
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            if tc.get("id"):
                call["id"] = str(tc["id"])
            if isinstance(fn.get("name"), str) and fn["name"]:
                call["name"] = fn["name"]
            args = fn.get("arguments")
            if isinstance(args, dict):
                call["arguments"] = json.dumps(args)
            elif isinstance(args, str):
                call["arguments"] += args
                self._chars += len(args)
        if not out:
            self._silent += 1
            if self._silent % _PING_EVERY == 0:
                out.append(("ping", {"type": "ping"}))
        return out

    def _close_text(self) -> List[Event]:
        if not self._text_open:
            return []
        self._text_open = False
        self._index += 1
        return [("content_block_stop", {"type": "content_block_stop", "index": self._index - 1})]

    def finish(self) -> List[Event]:
        out = self._close_text()
        called = False
        for slot in sorted(self._calls):
            call = self._calls[slot]
            if not call["name"]:
                continue
            called = True
            block = {"type": "tool_use", "id": call["id"] or "toolu_" + secrets.token_hex(12),
                     "name": call["name"], "input": {}}
            out.append(("content_block_start", {"type": "content_block_start", "index": self._index,
                                                "content_block": block}))
            out.append(("content_block_delta", {"type": "content_block_delta", "index": self._index,
                                                "delta": {"type": "input_json_delta",
                                                          "partial_json": json.dumps(_tool_input(call["arguments"]))}}))
            out.append(("content_block_stop", {"type": "content_block_stop", "index": self._index}))
            self._index += 1
        stop = "tool_use" if called else _STOP.get(self._finish or "", "end_turn")
        if stop == "tool_use" and not called:
            stop = "end_turn"
        output = self._output if self._output is not None else math.ceil(self._chars / 3.5)
        out.append(("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                                      "usage": _usage(self._input, output)}))
        out.append(("message_stop", {"type": "message_stop"}))
        return out

    def fail(self, exc: BaseException) -> List[Event]:
        """The upstream stream broke after output began: close what is open and say so."""
        _, body = error_for(exc)
        return self._close_text() + [("error", body)]


# -- errors ---------------------------------------------------------------------------

def error_body(type_: str, message: str) -> Dict[str, Any]:
    return {"type": "error", "error": {"type": type_, "message": message}}


_TOO_LONG = ("too long", "too large", "context length", "context window", "maximum context",
             "reduce the length", "tokens per minute")


def _too_long(e: BaseException) -> bool:
    return isinstance(e, ProviderError) and (e.status == 413 or any(h in str(e).lower() for h in _TOO_LONG))


def exhausted_kind(e: NoProvidersAvailable) -> Optional[str]:
    """Why every provider failed, when a retry cannot change it: ``"auth"``
    (every key refused) or ``"too_long"`` (the prompt is too long for every
    model that was tried). None when a provider is merely cooling down, or the
    failures are mixed: then waiting is worth it."""
    errors = [x for _, x in e.attempts]
    # the wording of provider_status() in _engine.py
    if not errors or any("cooling down" in s or "no usable model" in s for s in e.status):
        return None
    if all(isinstance(x, AuthError) for x in errors):
        return "auth"
    if all(_too_long(x) for x in errors):
        return "too_long"
    return None


def error_for(e: BaseException) -> Tuple[int, Dict[str, Any]]:
    """A freelm error as an Anthropic HTTP error. Every free provider being busy
    is 529 ``overloaded_error``, which Anthropic clients wait on and retry.

    Two failures are not worth that wait, because the same request fails the
    same way (see ``exhausted_kind``): every key refused (401), and a prompt
    too long for every model that was tried (400 "prompt is too long", which
    Claude Code answers by compacting)."""
    if isinstance(e, (InvalidRequest, ConfigError)):
        return 400, error_body("invalid_request_error", str(e))
    if isinstance(e, BadRequest):
        return 400, error_body("invalid_request_error", str(e))
    if isinstance(e, NoProvidersAvailable):
        kind = exhausted_kind(e)
        if kind == "auth":
            return 401, error_body("authentication_error", str(e))
        if kind == "too_long":
            return 400, error_body("invalid_request_error", f"prompt is too long for the free models available: {e}")
        return 529, error_body("overloaded_error", str(e))
    if isinstance(e, FreeLLMError):
        return 500, error_body("api_error", str(e))
    return 500, error_body("api_error", f"internal error: {type(e).__name__}")
