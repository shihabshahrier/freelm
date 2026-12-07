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

import os
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ._launch import find_executable, keys_note, launch_prefix, pass_keys_default, run_child, without_keys
from ._launch import strip_separator as _strip_separator  # noqa: F401 - the CLI imports it from here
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
               fast_model: Optional[str] = None, pass_keys: bool = False) -> Dict[str, str]:
    """The environment for a Claude Code process that talks to ``base_url``
    (no ``/v1``: Claude Code adds ``/v1/messages`` itself).

    With no ``model`` Claude Code keeps asking for Claude ids, which the endpoint
    serves with a free model (a tool-capable one when the call carries tools, a
    fast one for Haiku). Naming a model pins every tier to it. The provider
    keys are left out unless ``pass_keys`` (see ``_launch.without_keys``).
    """
    environ = without_keys(environ, pass_keys=pass_keys)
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


def _command(exe: str, args: Sequence[str], *, windows: Optional[bool] = None) -> Optional[List[str]]:
    """The argv to start, or None when there is no safe way to pass ``args``
    (a Windows ``.cmd`` shim with nothing known behind it, see ``_launch``)."""
    prefix = launch_prefix(exe, package="@anthropic-ai/claude-code", bin_name="claude", with_args=bool(args),
                           windows=windows)
    return None if prefix is None else [*prefix, *args]


def run_claude(
    claude_args: Sequence[str] = (),
    providers: Optional[Sequence[Any]] = None,
    *,
    model: Optional[str] = None,
    fast_model: Optional[str] = None,
    port: int = 0,
    log_file: Optional[str] = None,
    executable: Optional[str] = None,
    pass_keys: Optional[bool] = None,
    **client_kw: Any,
) -> int:
    """Run Claude Code against a private freelm endpoint; returns its exit code.
    ``pass_keys`` None reads FREELM_PASS_KEYS."""
    from .config import providers_from_env

    exe = find_executable("claude", executable, "FREELM_CLAUDE_BIN")
    if not exe:
        print(INSTALL_HINT, file=sys.stderr)
        return 127
    command = _command(exe, claude_args)
    if command is None:
        print(NO_SAFE_START.format(exe=exe), file=sys.stderr)
        return 2
    provs = list(providers) if providers is not None else providers_from_env()

    keep = pass_keys_default() if pass_keys is None else pass_keys

    def start(base: str, token: str) -> Any:
        return command, claude_env(os.environ, base, token, model=model, fast_model=fast_model, pass_keys=keep)

    return run_child(start, provs, what="Claude Code", port=port, log_file=log_file,
                     note=keys_note(os.environ, pass_keys=keep), **client_kw)
