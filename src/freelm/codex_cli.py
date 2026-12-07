"""``freelm codex`` — run the Codex CLI on free models.

Starts the router as a private endpoint on a random local port, then runs the
``codex`` command with a model provider that points there::

    freelm codex                        # interactive Codex
    freelm codex exec "explain this repo"

The endpoint lives only as long as that command, takes a one-time token, and
listens on 127.0.0.1. Nothing is written to ``~/.codex/config.toml``: the
provider is a few ``-c`` overrides on the command line, and the token reaches
Codex in an environment variable, never in its arguments.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ._launch import find_executable, keys_note, launch_prefix, pass_keys_default, run_child, without_keys

INSTALL_HINT = (
    "Codex is not installed (no `codex` command on PATH). Install it with\n"
    "  npm install -g @openai/codex\n"
    "then run `freelm codex` again. FREELM_CODEX_BIN points at a binary elsewhere."
)

NO_SAFE_START = (
    "`codex` here is a .cmd script ({exe}), which Windows starts through cmd.exe, and cmd.exe would\n"
    "re-read the arguments as commands. Point FREELM_CODEX_BIN at codex.exe, or install Codex with npm\n"
    "so the script behind the shim can be started directly."
)

PROVIDER_ID = "freelm"
TOKEN_VAR = "FREELM_CODEX_TOKEN"
# Codex assumes a 272K window for a model it has no metadata for, and compacts
# the conversation only near that. Free models are smaller.
CONTEXT_WINDOW = 100_000


def codex_config(base_url: str, *, model: str = "auto", context_window: Optional[int] = CONTEXT_WINDOW) -> List[str]:
    """The ``-c`` overrides that point Codex at ``base_url`` (no ``/v1``).

    Each value is TOML. They come before the user's own arguments, so a later
    ``-c`` or ``-m`` of theirs wins."""
    provider = (f'{{name="freelm", base_url={json.dumps(base_url + "/v1")}, wire_api="responses", '
                f'env_key="{TOKEN_VAR}"}}')
    out = ["-c", f'model_provider="{PROVIDER_ID}"', "-c", f"model_providers.{PROVIDER_ID}={provider}",
           "-c", f"model={json.dumps(model)}"]
    if context_window:
        out += ["-c", f"model_context_window={int(context_window)}"]
    return out


def codex_env(environ: Mapping[str, str], token: str, *, pass_keys: bool = False) -> Dict[str, str]:
    """The environment for the Codex process: the user's own without the
    provider keys (unless ``pass_keys``, see ``_launch.without_keys``), plus the token."""
    env = without_keys(environ, pass_keys=pass_keys)
    env[TOKEN_VAR] = token
    return env


def run_codex(
    codex_args: Sequence[str] = (),
    providers: Optional[Sequence[Any]] = None,
    *,
    model: Optional[str] = None,
    port: int = 0,
    log_file: Optional[str] = None,
    executable: Optional[str] = None,
    pass_keys: Optional[bool] = None,
    **client_kw: Any,
) -> int:
    """Run Codex against a private freelm endpoint; returns its exit code.
    ``pass_keys`` None reads FREELM_PASS_KEYS."""
    from .config import providers_from_env

    exe = find_executable("codex", executable, "FREELM_CODEX_BIN")
    if not exe:
        print(INSTALL_HINT, file=sys.stderr)
        return 127
    # the provider overrides are arguments, so there are always some
    prefix = launch_prefix(exe, package="@openai/codex", bin_name="codex", with_args=True)
    if prefix is None:
        print(NO_SAFE_START.format(exe=exe), file=sys.stderr)
        return 2
    provs = list(providers) if providers is not None else providers_from_env()

    keep = pass_keys_default() if pass_keys is None else pass_keys

    def start(base: str, token: str) -> Any:
        return ([*prefix, *codex_config(base, model=model or "auto"), *codex_args],
                codex_env(os.environ, token, pass_keys=keep))

    return run_child(start, provs, what="Codex", port=port, log_file=log_file,
                     note=keys_note(os.environ, pass_keys=keep), **client_kw)
