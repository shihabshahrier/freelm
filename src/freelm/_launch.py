"""What ``freelm claude`` and ``freelm codex`` share: find the tool, start it
safely, run it against a private endpoint, and pass on signals and its exit code."""
from __future__ import annotations

import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ._version import __version__

PASS_KEYS_VAR = "FREELM_PASS_KEYS"


def secret_vars() -> Tuple[str, ...]:
    """Every variable a provider key is read from, and the server's own key."""
    from .config import PROVIDER_ENV

    return tuple(v for spec in PROVIDER_ENV for v in spec.key_vars) + ("FREELM_SERVER_KEY",)


def without_keys(environ: Mapping[str, str], *, pass_keys: bool = False) -> Dict[str, str]:
    """The environment the tool starts with, without the provider keys: the
    tool reaches the models through the local endpoint and has no use for
    them, and this way an ``env`` or a crash dump inside the session does not
    carry them into a prompt (a free tier may keep what it is sent). It is not
    a sandbox: anything running as the same user can still find them, in
    freelm's own process or in a shell start-up file. ``pass_keys`` hands them
    on, for a project whose own scripts need one."""
    if pass_keys:
        return dict(environ)
    hidden = set(secret_vars())
    # Windows variable names are case-insensitive: `groq_api_key` is the same variable
    return {k: v for k, v in environ.items() if (k.upper() if os.name == "nt" else k) not in hidden}


def held_back(environ: Mapping[str, str], *, pass_keys: bool = False) -> List[str]:
    """The variables that are set and will not reach the tool, by name."""
    if pass_keys:
        return []
    hidden = set(secret_vars())
    return sorted(k for k, v in environ.items() if v and (k.upper() if os.name == "nt" else k) in hidden)


def keys_note(environ: Mapping[str, str], *, pass_keys: bool = False) -> str:
    """The banner's words about it, with the names: a script that misses one
    should be easy to explain. Empty when nothing was held back."""
    names = held_back(environ, pass_keys=pass_keys)
    if not names:
        return ""
    return "; kept out of its environment (--pass-keys hands them on): " + ", ".join(names)


def pass_keys_default() -> bool:
    return (os.getenv(PASS_KEYS_VAR) or "").strip().lower() in ("1", "true", "yes", "on")


def find_executable(name: str, explicit: Optional[str], env_var: str) -> Optional[str]:
    exe = explicit or os.getenv(env_var)
    if exe:
        return exe
    if os.name == "nt":  # a real executable before npm's .cmd shim, see launch_prefix
        for ext in (".exe", ".com"):
            hit = shutil.which(name + ext)
            if hit:
                return hit
    return shutil.which(name)


def npm_target(shim: str, package: str, bin_name: str) -> Optional[List[str]]:
    """What npm's ``.cmd`` shim would start, read from the package beside it."""
    here = os.path.dirname(os.path.abspath(shim))
    pkg = os.path.join(here, "node_modules", *package.split("/"))
    try:
        with open(os.path.join(pkg, "package.json"), encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, ValueError):
        return None
    entry = manifest.get("bin") if isinstance(manifest, dict) else None
    if isinstance(entry, dict):
        entry = entry.get(bin_name) or next(iter(entry.values()), None)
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
        if not node or node.lower().endswith((".cmd", ".bat")):
            return None  # a version manager's node.cmd would bring cmd.exe back in
        return [node, target]
    return None


def launch_prefix(exe: str, *, package: str, bin_name: str, with_args: bool,
                  windows: Optional[bool] = None) -> Optional[List[str]]:
    """The start of the argv, or None when there is no safe way to pass arguments.

    On Windows a ``.cmd`` or ``.bat`` only runs through cmd.exe, which parses
    the whole command line again: a quote, ``&``, ``|`` or ``%NAME%`` inside an
    argument (a prompt, say) is run or expanded, and no quoting rule covers
    all of it. So the script npm's shim points at is started directly."""
    windows = os.name == "nt" if windows is None else windows
    # Windows ignores dots and spaces at the end of a file name: "codex.cmd." is codex.cmd
    if not windows or not exe.rstrip(". ").lower().endswith((".cmd", ".bat")):
        return [exe]
    target = npm_target(exe, package, bin_name)
    if target:
        return target
    return None if with_args else [exe]


def forward_signals(proc: "subprocess.Popen[Any]") -> Dict[int, Any]:
    """SIGTERM or SIGHUP for this process ends the child too, or it would run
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


def run_child(
    start: Callable[[str, str], Tuple[List[str], Dict[str, str]]],
    providers: Sequence[Any],
    *,
    what: str,
    port: int = 0,
    log_file: Optional[str] = None,
    note: str = "",
    **client_kw: Any,
) -> int:
    """Serve ``providers`` on a private local endpoint, run the command
    ``start(base_url, token)`` returns as ``(argv, environment)``, and return
    its exit code. The endpoint takes a one-time token and lives as long as the child."""
    from .client import AsyncFreeLLM
    from .server import make_server

    token = secrets.token_urlsafe(24)
    logf = open(log_file, "a", buffering=1, encoding="utf-8") if log_file else None
    srv = None
    handlers: Dict[int, Any] = {}
    try:
        # the terminal belongs to the child: request lines go to the log file or nowhere
        srv = make_server(AsyncFreeLLM(list(providers), **client_kw), host="127.0.0.1", port=port, api_key=token,
                          log=(lambda line: print(line, file=logf)) if logf else None)
        threading.Thread(target=srv.serve_forever, name="freelm-launch", daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        names = ", ".join(p.name for p in providers)
        print(f"freelm {__version__}: {what} on free models ({names}) via {base}{note}", file=sys.stderr, flush=True)
        command, env = start(base, token)
        proc = subprocess.Popen(command, env=env)
        handlers = forward_signals(proc)
        while True:
            try:
                code = proc.wait()
            except KeyboardInterrupt:
                continue  # Ctrl+C is the child's to handle; it received the same signal
            return 128 - code if code < 0 else code  # killed by signal N: the shell's 128 + N
    finally:
        for sig, old in handlers.items():
            signal.signal(sig, old)
        if srv is not None:
            srv.shutdown()
            srv.server_close()
        if logf:
            logf.close()


def strip_separator(args: List[str]) -> List[str]:
    """Drop the first ``--``: it ends freelm's own options, wherever it stands.
    A later one is the child's."""
    if "--" not in args:
        return args
    i = args.index("--")
    return args[:i] + args[i + 1:]
