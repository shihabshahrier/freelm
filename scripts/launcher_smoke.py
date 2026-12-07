"""Start ``freelm claude`` and ``freelm codex`` against stand-ins for the real
tools and check what reaches them: the arguments unchanged, a private endpoint
that takes the token it was given and no other, the provider keys held back,
the exit code passed on.

CI runs this on Windows, where npm installs both tools as ``.cmd`` shims and a
shim only runs through cmd.exe, which would run or expand parts of a prompt.
It also runs anywhere else Node.js is installed.

    python scripts/launcher_smoke.py python     # the Python CLI (default)
    python scripts/launcher_smoke.py node       # the built Node CLI (js/dist)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
WINDOWS = os.name == "nt"
# everything cmd.exe would act on, a path that ends in a backslash, an empty argument
RISKY = ["-p", 'say "hi" & echo pwned > pwned.txt | %PATH% ^ 100% done', "C:\\dir with space\\", ""]
TOOLS = {"claude": "@anthropic-ai/claude-code", "codex": "@openai/codex"}

STAND_IN = r"""
const fs = require("node:fs");
const http = require("node:http");
const args = process.argv.slice(2);
const tool = process.env.SMOKE_TOOL;
let base = process.env.ANTHROPIC_BASE_URL;
let token = process.env.ANTHROPIC_AUTH_TOKEN;
if (tool === "codex") {
  const found = args.join("\n").match(/base_url="([^"]+)\/v1"/);
  base = found && found[1];
  token = process.env.FREELM_CODEX_TOKEN;
}
const report = (extra) => {
  const leaked = Object.keys(process.env).filter((k) => k.toUpperCase() === "GROQ_API_KEY");
  fs.writeFileSync(process.env.SMOKE_OUT, JSON.stringify({ args, leaked, ...extra }));
};
// GET /v1 is behind the token (GET /health is not): once with it, once with another
const ask = (bearer, then) =>
  http
    .get(base + "/v1", { headers: { authorization: "Bearer " + bearer } }, (res) => {
      res.resume();
      res.on("end", () => then(res.statusCode));
    })
    .on("error", (e) => {
      report({ error: String(e) });
      process.exit(3);
    });
ask(token, (status) =>
  ask("not-the-token", (denied) => {
    report({ status, denied });
    process.exit(7);
  }),
);
"""

# what `npm install -g` writes next to node_modules on Windows
SHIM = r"""@ECHO off
GOTO start
:find_dp0
SET dp0=%~dp0
EXIT /b
:start
SETLOCAL
CALL :find_dp0
IF EXIST "%dp0%\node.exe" (
  SET "_prog=%dp0%\node.exe"
) ELSE (
  SET "_prog=node"
  SET PATHEXT=%PATHEXT:;.JS;=;%
)
endLocal & goto #_undefined_# 2>NUL || title %COMSPEC% & "%_prog%"  "%dp0%\node_modules\{package}\cli.js" %*
"""


def install(bin_dir: Path, tool: str, *, target: bool = True) -> Path:
    """Put a stand-in for ``tool`` in ``bin_dir`` the way the platform has it."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    package = TOOLS[tool]
    if not WINDOWS:
        exe = bin_dir / tool
        exe.write_text("#!/usr/bin/env node\n" + STAND_IN, encoding="utf-8")
        exe.chmod(0o755)
        return exe
    if target:
        pkg = bin_dir.joinpath("node_modules", *package.split("/"))
        pkg.mkdir(parents=True)
        (pkg / "cli.js").write_text(STAND_IN, encoding="utf-8")
        (pkg / "package.json").write_text(json.dumps({"name": package, "bin": {tool: "cli.js"}}), encoding="utf-8")
    shim = bin_dir / (tool + ".cmd")
    shim.write_text(SHIM.replace("{package}", package.replace("/", "\\")), encoding="utf-8")
    return shim


def launch(cli: List[str], tool: str, exe: Path, work: Path, *, options: List[str], explicit: bool) -> Dict[str, object]:
    """Run ``freelm <tool> <options> <RISKY>`` and return what the stand-in saw."""
    from freelm._launch import without_keys  # the developer's own keys play no part here

    out = work / "seen.json"
    if out.exists():
        out.unlink()
    env = without_keys(os.environ)
    env.pop("FREELM_PASS_KEYS", None)
    # Windows names are case-insensitive: a lower-case one must be held back too
    env.update({"groq_api_key" if WINDOWS else "GROQ_API_KEY": "gsk_smoke_test_not_a_key"},
               SMOKE_OUT=str(out), SMOKE_TOOL=tool)
    if explicit:  # found by FREELM_<TOOL>_BIN
        env[f"FREELM_{tool.upper()}_BIN"] = str(exe)
    else:  # found on PATH
        env["PATH"] = str(exe.parent) + os.pathsep + env.get("PATH", "")
    sent = (["exec"] if tool == "codex" else []) + RISKY
    done = subprocess.run([*cli, tool, *options, *sent], cwd=work, env=env, timeout=120,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    seen = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
    return {"code": done.returncode, "seen": seen, "sent": sent, "stderr": done.stderr.strip()[-600:]}


def check(name: str, ok: bool, detail: object) -> bool:
    print(("ok    " if ok else "FAIL  ") + name + ("" if ok else f"\n      {detail}"))
    return ok


def main(argv: List[str]) -> int:
    which = argv[1] if len(argv) > 1 else "python"
    cli = [sys.executable, "-m", "freelm"] if which == "python" else ["node", str(ROOT / "js" / "bin" / "freelm.mjs")]
    good = True
    with tempfile.TemporaryDirectory(prefix="freelm-smoke-") as tmp:
        for tool in TOOLS:
            work = Path(tmp, tool, "work")
            work.mkdir(parents=True)
            exe = install(Path(tmp, tool, "bin with space"), tool)
            # Claude Code is found on PATH, Codex by its variable: both ways in
            run = launch(cli, tool, exe, work, options=[], explicit=tool == "codex")
            seen = run["seen"] or {}
            label = f"{which} cli, freelm {tool}"
            good &= check(f"{label}: the stand-in ran and its exit code came back", run["code"] == 7, run)
            got = seen.get("args", [])
            ours = got[:-len(run["sent"])]  # Codex only: freelm's own `-c key=value` pairs, nothing else
            framed = len(ours) == (0 if tool == "claude" else len(ours) // 2 * 2) and all(a == "-c" for a in ours[::2])
            good &= check(f"{label}: arguments arrived unchanged", got[len(ours):] == run["sent"] and framed, got)
            good &= check(f"{label}: the private endpoint took its token and refused another",
                          seen.get("status") == 200 and seen.get("denied") == 401, seen)
            good &= check(f"{label}: provider keys held back", seen.get("leaked") == [], seen.get("leaked"))
            good &= check(f"{label}: nothing in the prompt was run", not (work / "pwned.txt").exists(), "pwned.txt exists")
            run = launch(cli, tool, exe, work, options=["--pass-keys"], explicit=tool == "codex")
            leaked = (run["seen"] or {}).get("leaked")
            good &= check(f"{label} --pass-keys: provider keys handed on",
                          run["code"] == 7 and [k.upper() for k in leaked or []] == ["GROQ_API_KEY"], run)
            if WINDOWS:
                bare = install(Path(tmp, tool, "bare"), tool, target=False)
                run = launch(cli, tool, bare, work, options=[], explicit=True)
                good &= check(f"{label}: a .cmd with nothing known behind it is refused, not run through cmd.exe",
                              run["code"] == 2 and "cmd.exe" in str(run["stderr"]) and run["seen"] is None
                              and not (work / "pwned.txt").exists(), run)
    print("all good" if good else "FAILED")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
