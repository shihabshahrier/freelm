"""The OpenAI Responses API on top of the router.

``freelm serve`` also answers ``POST /v1/responses``, the wire format the Codex
CLI and the OpenAI SDKs' ``responses.create`` speak. Like ``anthropic_compat``
this module is the translation and nothing else: a Responses request becomes
the chat request freelm routes, and the answer (whole, or as a stream of
chunks) becomes a ``response`` object. No I/O.

The endpoint keeps no state, so ``previous_response_id`` is refused: send the
conversation in ``input``, which is what Codex does. What a free model cannot
do is dropped, not faked: hosted tools (web search, file search, code
interpreter, image generation), reasoning items and files by id.
"""
from __future__ import annotations

import json
import math
import secrets
import time
from typing import Any, Dict, List, Optional, Tuple

from ._types import ChatResponse
from .anthropic_compat import _PING_EVERY, DEFAULT_MAX_OUTPUT, InvalidRequest, _loads, _tool_input, exhausted_kind
from .errors import BadRequest, ConfigError, FreeLLMError, NoProvidersAvailable, ProviderError

Event = Dict[str, Any]
# chat tool name -> (item type the client expects back, its own name, namespace)
ToolTable = Dict[str, Tuple[str, str, Optional[str]]]

_NAME_MAX = 64  # the function-name limit most chat providers enforce
_FREEFORM = {"type": "object", "properties": {"input": {"type": "string", "description": "The raw text input."}},
             "required": ["input"]}
_NO_FILE = "[A file was attached here. This endpoint cannot read files: ask for the text instead.]"


# -- request: Responses -> OpenAI chat ----------------------------------------------

def _parts(content: Any) -> List[Dict[str, Any]]:
    """Message content (a string or a list of ``input_text`` / ``output_text`` /
    ``input_image`` parts) as chat content parts."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    out: List[Dict[str, Any]] = []
    for p in content if isinstance(content, list) else []:
        if not isinstance(p, dict):
            continue
        kind = p.get("type")
        if kind in ("input_text", "output_text", "text"):
            if isinstance(p.get("text"), str) and p["text"]:
                out.append({"type": "text", "text": p["text"]})
        elif kind == "refusal":
            if isinstance(p.get("refusal"), str) and p["refusal"]:
                out.append({"type": "text", "text": p["refusal"]})
        elif kind == "input_image":
            url = p.get("image_url")
            if isinstance(url, dict):  # the chat shape, which some clients send here too
                url = url.get("url")
            if isinstance(url, str) and url:  # an image by file_id has nothing here to resolve it
                out.append({"type": "image_url", "image_url": {"url": url}})
        elif kind == "input_file":
            out.append({"type": "text", "text": _NO_FILE})
    return out


def _text(parts: List[Dict[str, Any]]) -> str:
    return "\n\n".join(p["text"] for p in parts if p["type"] == "text")


def _collapse(parts: List[Dict[str, Any]]) -> Any:
    """Text-only content goes out as a plain string: every provider takes that."""
    return _text(parts) if all(p["type"] == "text" for p in parts) else parts


def _output(output: Any) -> Tuple[str, List[Dict[str, Any]]]:
    """A tool output -> (text, pictures). On the wire it is a string, or a list
    of content parts when the tool returned an image."""
    if isinstance(output, str):
        return output, []
    if isinstance(output, list):
        parts = _parts(output)
        return _text(parts), [p for p in parts if p["type"] == "image_url"]
    if isinstance(output, dict) and isinstance(output.get("content"), str):  # older Codex builds
        return output["content"], []
    return ("" if output is None else json.dumps(output)), []


def _chat_name(name: str, namespace: Optional[str], taken: ToolTable) -> Optional[str]:
    joined = f"{namespace}__{name}" if namespace else name
    for candidate in (joined, name):
        if len(candidate) <= _NAME_MAX and candidate not in taken:
            return candidate
    return None


def _tools(raw: Any) -> Tuple[List[Dict[str, Any]], ToolTable]:
    """Responses tools -> chat tools, and the table that turns a chat tool call
    back into the item the client expects.

    A ``namespace`` (Codex groups its sub-agent and MCP tools that way) is
    flattened to ``namespace__name``. A ``custom`` tool takes free text instead
    of JSON, so it is offered as a function with one string field, ``input``."""
    out: List[Dict[str, Any]] = []
    table: ToolTable = {}

    def add(kind: str, t: Dict[str, Any], namespace: Optional[str], schema: Any, description: Any) -> None:
        if not isinstance(t.get("name"), str) or not t["name"]:
            return
        if (kind, t["name"], namespace) in table.values():
            return  # declared twice (in `tools` and again in an additional_tools item)
        name = _chat_name(t["name"], namespace, table)
        if name is None:
            return
        fn: Dict[str, Any] = {"name": name,
                              "parameters": schema if isinstance(schema, dict) else {"type": "object", "properties": {}}}
        if isinstance(description, str) and description:
            fn["description"] = description
        table[name] = (kind, t["name"], namespace)
        out.append({"type": "function", "function": fn})

    def walk(tools: Any, namespace: Optional[str]) -> None:
        for t in tools if isinstance(tools, list) else []:
            if not isinstance(t, dict):
                continue
            kind = t.get("type")
            if kind == "function":
                fn = t.get("function") if isinstance(t.get("function"), dict) else t  # the chat shape is taken too
                add("function_call", fn, namespace, fn.get("parameters"), fn.get("description"))
            elif kind == "custom":
                description = t.get("description") if isinstance(t.get("description"), str) else ""
                fmt = t.get("format")
                if isinstance(fmt, dict) and isinstance(fmt.get("definition"), str):
                    description += f"\n\nThe `input` string must follow this {fmt.get('syntax') or ''} grammar:\n" \
                                   f"{fmt['definition']}"
                add("custom_tool_call", t, namespace, _FREEFORM, description.strip())
            elif kind == "namespace" and namespace is None and isinstance(t.get("name"), str):
                walk(t.get("tools"), t["name"])
            # anything else is a hosted tool (web_search, file_search, ...): nothing here can run it

    walk(raw, None)
    return out, table


def _tool_choice(choice: Any, table: ToolTable) -> Any:
    if choice in ("auto", "none", "required"):
        return choice
    if isinstance(choice, dict) and choice.get("type") in ("function", "custom"):
        inner = choice.get("function") if isinstance(choice.get("function"), dict) else {}  # the chat shape
        wanted = choice.get("name") if isinstance(choice.get("name"), str) else inner.get("name")
        for chat, (_, name, namespace) in table.items():
            if name == wanted and namespace == choice.get("namespace"):
                return {"type": "function", "function": {"name": chat}}
    return None


def _response_format(text: Any) -> Optional[Dict[str, Any]]:
    fmt = text.get("format") if isinstance(text, dict) else None
    if not isinstance(fmt, dict):
        return None
    if fmt.get("type") == "json_object":
        return {"type": "json_object"}
    if fmt.get("type") == "json_schema" and isinstance(fmt.get("schema"), dict):
        spec = {"name": fmt.get("name") if isinstance(fmt.get("name"), str) and fmt["name"] else "response",
                "schema": fmt["schema"]}
        if isinstance(fmt.get("strict"), bool):
            spec["strict"] = fmt["strict"]
        return {"type": "json_schema", "json_schema": spec}
    return None


def to_chat_request(body: Dict[str, Any], *, max_output: Optional[int] = DEFAULT_MAX_OUTPUT
                    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any], ToolTable]:
    """A Responses body -> ``(messages, keyword arguments, tool table)`` for ``chat()``."""
    if body.get("previous_response_id"):
        raise InvalidRequest("previous_response_id is not supported: this endpoint keeps no state, "
                             "send the conversation in `input`")
    items = body.get("input")
    if isinstance(items, str):
        items = [{"type": "message", "role": "user", "content": items}]
    if not isinstance(items, list) or not items:
        raise InvalidRequest("input: a string or a non-empty list of items is required")

    declared = list(body["tools"]) if isinstance(body.get("tools"), list) else []
    for it in items:  # tools Codex declares part-way through a conversation
        if isinstance(it, dict) and it.get("type") == "additional_tools" and isinstance(it.get("tools"), list):
            declared.extend(it["tools"])
    tools, table = _tools(declared)
    names = {(name, namespace): chat for chat, (_, name, namespace) in table.items()}

    system: List[str] = [body["instructions"]] if isinstance(body.get("instructions"), str) and body["instructions"] else []
    messages: List[Dict[str, Any]] = []
    pictures: List[Dict[str, Any]] = []  # from tool outputs: they ride in a user turn after the results

    def flush() -> None:
        if pictures:
            messages.append({"role": "user", "content": list(pictures)})
            pictures.clear()

    def call(item: Dict[str, Any], arguments: str) -> None:
        name = item.get("name")
        if not isinstance(name, str) or not name:
            return
        ns = item.get("namespace") if isinstance(item.get("namespace"), str) else None
        tc = {"id": str(item.get("call_id") or item.get("id") or ""), "type": "function",
              "function": {"name": names.get((name, ns)) or name, "arguments": arguments}}
        if messages and messages[-1]["role"] == "assistant":
            messages[-1].setdefault("tool_calls", []).append(tc)
        else:
            messages.append({"role": "assistant", "content": None, "tool_calls": [tc]})

    for it in items:
        if not isinstance(it, dict):
            raise InvalidRequest("input: every item must be an object")
        kind = it.get("type") or ("message" if "role" in it else None)
        if kind == "message":
            role, parts = it.get("role"), _parts(it.get("content"))
            if not parts:
                continue
            if role in ("system", "developer"):
                if not _text(parts):
                    continue
                if not messages:
                    system.append(_text(parts))
                else:
                    # a note in the middle of the conversation; many chat templates only
                    # take a system message first, so it goes in as a marked user turn
                    flush()
                    messages.append({"role": "user", "content": f"<system>\n{_text(parts)}\n</system>"})
            elif role == "user":
                flush()
                last = messages[-1] if messages else None
                if last and last["role"] == "user":  # Codex sends its context and the prompt as two turns
                    before = last["content"] if isinstance(last["content"], list) else \
                        [{"type": "text", "text": last["content"]}]
                    last["content"] = _collapse(before + parts)
                else:
                    messages.append({"role": "user", "content": _collapse(parts)})
            elif role == "assistant":
                text = _text(parts)
                if not text:
                    continue
                flush()
                last = messages[-1] if messages else None
                if last and last["role"] == "assistant" and not last.get("tool_calls"):
                    last["content"] = f"{last['content']}\n\n{text}" if last["content"] else text
                else:
                    messages.append({"role": "assistant", "content": text})
            else:
                raise InvalidRequest(f"input: unknown role {role!r}")
        elif kind == "function_call":
            flush()
            args = it.get("arguments")
            call(it, args if isinstance(args, str) and args.strip() else json.dumps(args if isinstance(args, dict) else {}))
        elif kind == "custom_tool_call":
            flush()
            call(it, json.dumps({"input": it.get("input") if isinstance(it.get("input"), str) else ""}))
        elif kind in ("function_call_output", "custom_tool_call_output"):
            text, images = _output(it.get("output"))
            pictures.extend(images)
            messages.append({"role": "tool", "tool_call_id": str(it.get("call_id") or ""),
                             "content": text or "(no output)"})
        # reasoning, item_reference, hosted tool calls: the other model's own, or nothing to resolve them with
    flush()
    if not messages:
        raise InvalidRequest("input: no content to send")
    if system:
        messages.insert(0, {"role": "system", "content": "\n\n".join(system)})

    kw: Dict[str, Any] = {}
    limit = body.get("max_output_tokens")
    if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
        kw["max_tokens"] = min(limit, max_output) if max_output else limit
    for key in ("temperature", "top_p"):
        if isinstance(body.get(key), (int, float)) and not isinstance(body.get(key), bool):
            kw[key] = body[key]
    fmt = _response_format(body.get("text"))
    if fmt:
        kw["response_format"] = fmt
    if tools:
        kw["tools"] = tools
        choice = _tool_choice(body.get("tool_choice"), table)
        if choice is not None and choice != "auto":
            kw["tool_choice"] = choice
        if body.get("parallel_tool_calls") is False:
            kw["parallel_tool_calls"] = False
    return messages, kw, table


def estimate_tokens(body: Dict[str, Any]) -> int:
    """A character-based estimate of the request, for usage when the provider reports none."""
    chars = 0
    stack: List[Any] = [body.get("instructions"), body.get("input"), body.get("tools")]
    while stack:
        v = stack.pop()
        if isinstance(v, str):
            chars += len(v)
        elif isinstance(v, list):
            stack.extend(v)
        elif isinstance(v, dict):
            if v.get("type") == "input_image":
                chars += 5000  # base64 is not text
                continue
            chars += 8
            stack.extend(v.values())
    return max(1, math.ceil(chars / 3.5))


# -- response: OpenAI chat -> Responses ----------------------------------------------

def _id(prefix: str) -> str:
    return prefix + secrets.token_hex(12)


def _usage(input_tokens: int, output_tokens: int) -> Dict[str, Any]:
    return {"input_tokens": input_tokens, "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": output_tokens, "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": input_tokens + output_tokens}


def _skeleton(body: Dict[str, Any], model: str) -> Dict[str, Any]:
    """The response object before any output. ``tools`` is left empty: echoing
    Codex's 40 KB of definitions back in three stream events helps nobody."""
    return {
        "id": _id("resp_"), "object": "response", "created_at": int(time.time()), "status": "in_progress",
        "background": False, "error": None, "incomplete_details": None,
        "instructions": body.get("instructions") if isinstance(body.get("instructions"), str) else None,
        "max_output_tokens": body.get("max_output_tokens"), "model": model, "output": [],
        "parallel_tool_calls": body.get("parallel_tool_calls") is not False, "previous_response_id": None,
        "reasoning": {"effort": None, "summary": None}, "store": False, "temperature": body.get("temperature"),
        "text": body.get("text") if isinstance(body.get("text"), dict) else {"format": {"type": "text"}},
        "tool_choice": body.get("tool_choice") or "auto", "tools": [], "top_p": body.get("top_p"),
        "truncation": "disabled", "usage": None, "metadata": body.get("metadata") if isinstance(body.get("metadata"), dict) else {},
    }


def _message_item(text: str, status: str = "completed") -> Dict[str, Any]:
    return {"id": _id("msg_"), "type": "message", "role": "assistant", "status": status,
            "content": [{"type": "output_text", "text": text, "annotations": [], "logprobs": []}]}


def _whole(arguments: Any) -> bool:
    """Are these tool arguments a complete JSON object (or none at all)?"""
    if isinstance(arguments, dict) or not isinstance(arguments, str) or not arguments.strip():
        return True
    try:
        return isinstance(_loads(arguments), dict)
    except (ValueError, RecursionError):
        return False


def _call_item(table: ToolTable, call_id: str, chat_name: str, arguments: Any) -> Dict[str, Any]:
    """A chat tool call as the item the client declared: a ``function_call``
    (arguments as a JSON string) or a ``custom_tool_call`` (free text). Broken
    JSON from a free model becomes ``{}``, so the client's own validation tells
    the model what is missing."""
    kind, name, namespace = table.get(chat_name, ("function_call", chat_name, None))
    args = _tool_input(arguments)
    if kind == "custom_tool_call":
        text = args.get("input") if isinstance(args.get("input"), str) else ""
        if not text and isinstance(arguments, str) and not arguments.lstrip().startswith("{"):
            text = arguments  # the model wrote the free text itself, with no JSON around it
        item: Dict[str, Any] = {"id": _id("ctc_"), "type": kind, "status": "completed", "call_id": call_id,
                                "name": name, "input": text}
    else:
        item = {"id": _id("fc_"), "type": kind, "status": "completed", "call_id": call_id, "name": name,
                "arguments": json.dumps(args)}
    if namespace:
        item["namespace"] = namespace
    return item


def _uncut(calls: List[Dict[str, Any]], finish_reason: Optional[str], table: ToolTable) -> List[Dict[str, Any]]:
    """The calls worth sending. When the output limit ended the answer, a call
    whose arguments are not whole was cut in the middle: passing it on as ``{}``
    would have the client run, or reject, something the model never finished.
    So was a free-text call with no text at all: its input is never empty."""
    if finish_reason != "length":
        return calls

    def cut(c: Dict[str, Any]) -> bool:
        blank = not isinstance(c["arguments"], dict) and not str(c["arguments"] or "").strip()
        return not _whole(c["arguments"]) or (blank and table.get(c["name"], ("",))[0] == "custom_tool_call")

    return [c for c in calls if not cut(c)]


def _finish(response: Dict[str, Any], output: List[Dict[str, Any]], finish_reason: Optional[str],
            input_tokens: int, output_tokens: int, *, lost_call: bool = False) -> Dict[str, Any]:
    """The response once the model stopped. It is ``incomplete`` when the
    output limit cut off the text, or a tool call (``lost_call``); calls that
    arrived whole with nothing lost are a completed answer."""
    cut = finish_reason == "length" and (lost_call or not any(i["type"] != "message" for i in output))
    done = dict(response, output=output, usage=_usage(input_tokens, output_tokens),
                status="incomplete" if cut else "completed")
    if cut:
        done["incomplete_details"] = {"reason": "max_output_tokens"}
        for item in output:
            if item["type"] == "message":
                item["status"] = "incomplete"
    return done


def response_from_chat(resp: ChatResponse, body: Dict[str, Any], model: str, table: ToolTable, *,
                       input_estimate: int = 0) -> Dict[str, Any]:
    """A finished chat response as a ``response`` object. ``model`` echoes what
    the client asked for; the model that answered is in the response headers."""
    choice = resp.choices[0] if resp.choices else None
    msg = choice.message if choice else None
    output: List[Dict[str, Any]] = []
    if msg is not None and isinstance(msg.content, str) and msg.content:
        output.append(_message_item(msg.content))
    finish = choice.finish_reason if choice else None
    calls = []
    for tc in msg.tool_calls if msg is not None and isinstance(msg.tool_calls, list) else []:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"]:
            calls.append({"id": str(tc.get("id") or ""), "name": fn["name"], "arguments": fn.get("arguments")})
    kept = _uncut(calls, finish, table)
    output.extend(_call_item(table, c["id"] or _id("call_"), c["name"], c["arguments"]) for c in kept)
    return _finish(_skeleton(body, model), output, finish, resp.usage.prompt_tokens or input_estimate,
                   resp.usage.completion_tokens, lost_call=len(kept) < len(calls))


class ResponseStream:
    """OpenAI ``chat.completion.chunk`` objects in, Responses stream events out.

    Text is relayed as it arrives. A tool call is held until the stream ends and
    then sent whole, for the reasons given in ``anthropic_compat.MessageStream``.
    """

    def __init__(self, body: Dict[str, Any], model: str, table: ToolTable, *, input_estimate: int = 0) -> None:
        self._response = _skeleton(body, model)
        self._table = table
        self._input = input_estimate
        self._output: Optional[int] = None
        self._chars = 0
        self._seq = 0
        self._items: List[Dict[str, Any]] = []  # finished output items
        self._message: Optional[Dict[str, Any]] = None  # the text item being written
        self._text = ""
        self._calls: Dict[int, Dict[str, Any]] = {}
        self._finish: Optional[str] = None
        self._silent = 0

    def _event(self, kind: str, **fields: Any) -> Event:
        self._seq += 1
        return {"type": kind, "sequence_number": self._seq - 1, **fields}

    def start(self) -> List[Event]:
        return [self._event("response.created", response=self._response),
                self._event("response.in_progress", response=self._response)]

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
            index = len(self._items)
            if self._message is None:
                self._message = _message_item("", "in_progress")
                out.append(self._event("response.output_item.added", output_index=index,
                                       item=dict(self._message, content=[])))
                out.append(self._event("response.content_part.added", item_id=self._message["id"], output_index=index,
                                       content_index=0, part=dict(self._message["content"][0])))
            self._text += text
            self._chars += len(text)
            out.append(self._event("response.output_text.delta", item_id=self._message["id"], output_index=index,
                                   content_index=0, delta=text, logprobs=[]))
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
            # tool arguments and hidden reasoning reach nobody while they arrive: say the
            # response is still in progress, or the client decides the stream died
            self._silent += 1
            if self._silent % _PING_EVERY == 0:
                out.append(self._event("response.in_progress", response=self._response))
        return out

    def _close_text(self, status: str = "completed") -> List[Event]:
        if self._message is None:
            return []
        item, index = self._message, len(self._items)
        self._message = None
        item["status"] = status
        item["content"][0]["text"] = self._text
        self._items.append(item)
        return [self._event("response.output_text.done", item_id=item["id"], output_index=index, content_index=0,
                            text=self._text, logprobs=[]),
                self._event("response.content_part.done", item_id=item["id"], output_index=index, content_index=0,
                            part=item["content"][0]),
                self._event("response.output_item.done", output_index=index, item=item)]

    def finish(self) -> List[Event]:
        calls = [self._calls[slot] for slot in sorted(self._calls) if self._calls[slot]["name"]]
        named = _uncut(calls, self._finish, self._table)
        lost = len(named) < len(calls)
        cut = self._finish == "length" and (lost or not named)
        out = self._close_text("incomplete" if cut else "completed")
        for call in named:
            item, index = _call_item(self._table, call["id"] or _id("call_"), call["name"], call["arguments"]), len(self._items)
            payload = "input" if item["type"] == "custom_tool_call" else "arguments"
            out.append(self._event("response.output_item.added", output_index=index,
                                   item=dict(item, status="in_progress", **{payload: ""})))
            if payload == "arguments":
                out.append(self._event("response.function_call_arguments.delta", item_id=item["id"],
                                       output_index=index, delta=item["arguments"]))
                out.append(self._event("response.function_call_arguments.done", item_id=item["id"],
                                       output_index=index, name=item["name"], arguments=item["arguments"]))
            else:
                out.append(self._event("response.custom_tool_call_input.delta", item_id=item["id"],
                                       output_index=index, delta=item["input"]))
                out.append(self._event("response.custom_tool_call_input.done", item_id=item["id"],
                                       output_index=index, input=item["input"]))
            out.append(self._event("response.output_item.done", output_index=index, item=item))
            self._items.append(item)
        output = self._output if self._output is not None else math.ceil(self._chars / 3.5)
        done = _finish(self._response, self._items, self._finish, self._input, output, lost_call=lost)
        out.append(self._event("response.incomplete" if done["status"] == "incomplete" else "response.completed",
                               response=done))
        return out

    def fail(self, exc: BaseException) -> List[Event]:
        """The upstream stream broke after output began: close what is open and say so."""
        _, body = error_for(exc)
        err = body["error"]
        failed = dict(self._response, status="failed", output=self._items,
                      error={"code": err.get("code") or "server_error", "message": err["message"]})
        return self._close_text("incomplete") + [self._event("response.failed", response=failed)]


# -- errors ---------------------------------------------------------------------------

def error_body(message: str, type_: str, code: Optional[str] = None) -> Dict[str, Any]:
    return {"error": {"message": message, "type": type_, "param": None, "code": code}}


def error_for(e: BaseException) -> Tuple[int, Dict[str, Any]]:
    """A freelm error as an OpenAI HTTP error.

    Every free provider being busy is 503 ``server_is_overloaded``, which Codex
    and the OpenAI SDKs retry. Two failures are not worth that wait (see
    ``anthropic_compat.exhausted_kind``): every key refused is 401, and a
    prompt too long for every model tried is 400 ``context_length_exceeded``,
    the code Codex answers by compacting the conversation."""
    if isinstance(e, (InvalidRequest, ConfigError)):
        return 400, error_body(str(e), "invalid_request_error")
    if isinstance(e, BadRequest):
        return 400, error_body(str(e), "invalid_request_error", "rejected_by_providers")
    if isinstance(e, NoProvidersAvailable):
        kind = exhausted_kind(e)
        if kind == "auth":
            return 401, error_body(str(e), "invalid_request_error", "invalid_api_key")
        if kind == "too_long":
            return 400, error_body(f"The input exceeds the context window of the free models available: {e}",
                                   "invalid_request_error", "context_length_exceeded")
        return 503, error_body(str(e), "server_error", "server_is_overloaded")
    if isinstance(e, ProviderError):
        return 502, error_body(str(e), "server_error", "provider_error")
    if isinstance(e, FreeLLMError):
        return 500, error_body(str(e), "server_error")
    return 500, error_body(f"internal error: {type(e).__name__}", "server_error")
