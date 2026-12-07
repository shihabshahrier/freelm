"""``freelm claude`` — run Claude Code on free models.

Starts the router as a private endpoint on a random local port, then runs the
``claude`` command with its API pointed there::

    freelm claude                       # interactive Claude Code
    freelm claude -p "explain this repo"

The endpoint lives only as long as that command, takes a one-time token, and
listens on 127.0.0.1. Nothing is written to Claude Code's own configuration:
the redirect is a handful of environment variables on the child process.
"""
from __future__ import annotations

import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ._version import __version__
from .anthropic_compat import DEFAULT_MAX_OUTPUT

INSTALL_HINT = (
    "Claude Code is not installed (no `claude` command on PATH). Install it with\n"
    "  curl -fsSL https://claude.ai/install.sh | bash\n"
    "or  npm install -g @anthropic-ai/claude-code\n"
    "then run `freelm claude` again. FREELM_CLAUDE_BIN points at a binary elsewhere."
)

NO_SAFE_START = (
    "`claude` here is a .cmd script ({exe}), which Windows starts through cmd.exe, and cmd.exe would\n"
    "re-read your arguments as commands. Install the native Claude Code build, or point FREELM_CLAUDE_BIN\n"
    "at claude.exe. `freelm claude` with no arguments works as it is."
)

# Variables that would send the child to another backend, or put a second
# credential next to ours.
_REMOVED = ("ANTHROPIC_API_KEY", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY")
# Applied only where the user has not chosen a value: no background traffic to
# services a local endpoint cannot stand in for, no beta fields or thinking
# (free models take neither), and limits sized for free models, not for Claude.
_DEFAULTS = {
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
    "CLAUDE_CODE_DISABLE_THINKING": "1",
    "DISABLE_PROMPT_CACHING": "1",
    "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(DEFAULT_MAX_OUTPUT),
    "CLAUDE_CODE_AUTO_COMPACT_WINDOW": "100000",
}


# Model variables a parent shell may carry: with no --model they are cleared, so
# Claude Code asks for its own default ids and the endpoint maps them.
_MODEL_VARS = ("ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
               "ANTHROPIC_DEFAULT_FABLE_MODEL", "CLAUDE_CODE_SUBAGENT_MODEL")
_FAST_VARS = ("ANTHROPIC_DEFAULT_HAIKU_MODEL", "ANTHROPIC_SMALL_FAST_MODEL")


def claude_env(environ: Mapping[str, str], base_url: str, token: str, *, model: Optional[str] = None,
               fast_model: Optional[str] = None) -> Dict[str, str]:
    """The environment for a Claude Code process that talks to ``base_url``
    (no ``/v1``: Claude Code adds ``/v1/messages`` itself).

    With no ``model`` Claude Code keeps asking for Claude ids, which the endpoint
    serves with a free model (a tool-capable one when the call carries tools, a
    fast one for Haiku). Naming a model pins every tier to it.
    """
    env = {k: v for k, v in environ.items() if k not in _REMOVED + _MODEL_VARS + _FAST_VARS}
    env["ANTHROPIC_BASE_URL"] = base_url
    env["ANTHROPIC_AUTH_TOKEN"] = token  # takes precedence over a saved claude.ai login
    if model:
        env.update({k: model for k in _MODEL_VARS})
    if fast_model or model:
        env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = fast_model or model or ""
    for k, v in _DEFAULTS.items():
        env.setdefault(k, v)
    return env


def _find_claude(executable: Optional[str]) -> Optional[str]:
    exe = executable or os.getenv("FREELM_CLAUDE_BIN")
    if exe:
        return exe
    if os.name == "nt":  # a real executable before npm's claude.cmd, see _command
        for name in ("claude.exe", "claude.com"):
            hit = shutil.which(name)
            if hit:
                return hit
    return shutil.which("claude")


def _npm_target(shim: str) -> Optional[List[str]]:
    """What npm's ``claude.cmd`` would start, read from the package beside it."""
    here = os.path.dirname(os.path.abspath(shim))
    pkg = os.path.join(here, "node_modules", "@anthropic-ai", "claude-code")
    try:
        with open(os.path.join(pkg, "package.json"), encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, ValueError):
        return None
    entry = manifest.get("bin") if isinstance(manifest, dict) else None
    if isinstance(entry, dict):
        entry = entry.get("claude") or next(iter(entry.values()), None)
    if not isinstance(entry, str):
        return None
    target = os.path.normpath(os.path.join(pkg, entry))
    if not os.path.isfile(target):
        return None
    if target.lower().endswith(".exe"):
        return [target]
    if target.lower().endswith((".js", ".mjs", ".cjs")):
        beside = os.path.join(here, "node.exe")
        node = beside if os.path.isfile(beside) else shutil.which("node")
        return [node, target] if node else None
    return None


def _command(exe: str, args: Sequence[str], *, windows: Optional[bool] = None) -> Optional[List[str]]:
    """The argv to start, or None when there is no safe way to pass ``args``.

    On Windows a ``.cmd`` or ``.bat`` only runs through cmd.exe, which parses
    the whole command line again: a quote, ``&``, ``|`` or ``%NAME%`` inside an
    argument (a prompt, say) is run or expanded, and no quoting rule covers
    all of it. So the script npm's shim points at is started directly."""
    windows = os.name == "nt" if windows is None else windows
    if not windows or not exe.lower().endswith((".cmd", ".bat")):
        return [exe, *args]
    target = _npm_target(exe)
    if target:
        return [*target, *args]
    return [exe] if not args else None


def _forward_signals(proc: "subprocess.Popen[Any]") -> Dict[int, Any]:
    """SIGTERM or SIGHUP for this process ends Claude Code too, or it would run
    on against an endpoint that is gone. Not SIGINT: Ctrl+C reaches the child
    from the terminal already. Returns the handlers to put back."""
    def relay(signum: int, _frame: Any) -> None:
        try:
            proc.send_signal(signum)
        except OSError:
            pass  # already gone

    previous: Dict[int, Any] = {}
    for name in ("SIGTERM", "SIGHUP"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            previous[sig] = signal.signal(sig, relay)
        except ValueError:
            pass  # not the main thread: nothing to install
    return previous


def run_claude(
    claude_args: Sequence[str] = (),
    providers: Optional[Sequence[Any]] = None,
    *,
    model: Optional[str] = None,
    fast_model: Optional[str] = None,
    port: int = 0,
    log_file: Optional[str] = None,
    executable: Optional[str] = None,
    **client_kw: Any,
) -> int:
    """Run Claude Code against a private freelm endpoint; returns its exit code."""
    from .client import AsyncFreeLLM
    from .config import providers_from_env
    from .server import make_server

    exe = _find_claude(executable)
    if not exe:
        print(INSTALL_HINT, file=sys.stderr)
        return 127
    command = _command(exe, claude_args)
    if command is None:
        print(NO_SAFE_START.format(exe=exe), file=sys.stderr)
        return 2
    provs = list(providers) if providers is not None else providers_from_env()
    token = secrets.token_urlsafe(24)
    logf = open(log_file, "a", buffering=1, encoding="utf-8") if log_file else None
    srv = None
    handlers: Dict[int, Any] = {}
    try:
        # the terminal belongs to Claude Code: request lines go to the log file or nowhere
        srv = make_server(AsyncFreeLLM(provs, **client_kw), host="127.0.0.1", port=port, api_key=token,
                          log=(lambda line: print(line, file=logf)) if logf else None)
        threading.Thread(target=srv.serve_forever, name="freelm-claude", daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        names = ", ".join(p.name for p in provs)
        print(f"freelm {__version__}: Claude Code on free models ({names}) via {base}", file=sys.stderr, flush=True)
        proc = subprocess.Popen(command, env=claude_env(os.environ, base, token, model=model, fast_model=fast_model))
        handlers = _forward_signals(proc)
        while True:
            try:
                code = proc.wait()
            except KeyboardInterrupt:
                continue  # Ctrl+C is Claude Code's to handle; it received the same signal
            return 128 - code if code < 0 else code  # killed by signal N: the shell's 128 + N
    finally:
        for sig, old in handlers.items():
            signal.signal(sig, old)
        if srv is not None:
            srv.shutdown()
            srv.server_close()
        if logf:
            logf.close()


def _strip_separator(args: List[str]) -> List[str]:
    """Drop the first ``--``: it ends freelm's own options, wherever it stands.
    A later one is Claude Code's."""
    if "--" not in args:
        return args
    i = args.index("--")
    return args[:i] + args[i + 1:]
