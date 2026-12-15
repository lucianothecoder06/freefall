"""Claude plan provider: plans through the user's own Claude Code CLI.

`claude-code:` runs the Claude Code CLI the user already installed and signed
in with (`claude` then /login, or `claude setup-token`), so people with a
Claude Pro or Max plan can run Freefall without an Anthropic API key.

How it is locked down (each `stream()` call is one fresh `claude -p` process):

- The CLI is found the same way as the Codex CLI for `chatgpt:` (trusted
  install folders, then absolute PATH folders; or an absolute `claude_bin` /
  FREEFALL_CLAUDE_BIN). Freefall never installs it.
- It runs with a trimmed environment: no API keys at all, so the CLI signs in
  with the user's subscription and never falls back to ANTHROPIC_API_KEY.
  Freefall never reads the CLI's credentials.
- Every built-in tool is off (`--tools ""`), no MCP server is loaded
  (`--strict-mcp-config` with an empty config), no settings file, hook or
  slash command is loaded, the session is not saved, and the working folder is
  an empty folder. The CLI's first event must report no tools and no MCP
  servers, or the process is killed and the step fails closed. A tool call in
  the reply also fails the step.
- The model writes command lines as plain text, exactly like the Anthropic
  API provider, so they go through the same LineParser, safety gate and mode.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import tempfile
from collections import deque
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Sequence

from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec
from .chatgpt import (
    _LIVE_PIDS,
    _SYSTEM_PATH,
    _candidate_dirs,
    _path_dirs,
    _safe_owner,
    ownership_issue,
    trusted_executable,
)

SIGN_IN_HINT = "Run `claude` in Terminal and sign in with your Claude account (/login)."
INSTALL_HINT = ("Freefall could not find a trusted Claude Code CLI. Install it yourself (see code.claude.com), "
                "sign in, or set claude_bin / FREEFALL_CLAUDE_BIN to its absolute path.")

# Environment the CLI gets. Never ANTHROPIC_API_KEY or any other key: with no
# key in sight, Claude Code uses the subscription the user signed in with.
_ENV_KEEP = {"HOME", "USER", "LOGNAME", "SHELL", "TMPDIR", "LANG", "TERM", "CLAUDE_CONFIG_DIR", "SSL_CERT_FILE",
             "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "ALL_PROXY",
             "https_proxy", "http_proxy", "no_proxy", "all_proxy", "__CF_USER_TEXT_ENCODING"}


def find_claude(config: Any = None, env: dict[str, str] | None = None, home: Path | None = None) -> str | None:
    """Absolute path to the user's Claude Code CLI, or None. Looks only; never installs."""
    if ownership_issue():
        return None
    env = os.environ if env is None else env
    explicit = (getattr(config, "claude_bin", "") or env.get("FREEFALL_CLAUDE_BIN") or "").strip()
    if explicit:
        p = os.path.expanduser(explicit)
        return trusted_executable(p) if os.path.isabs(p) else None
    seen: set[str] = set()
    for folder in [str((home or Path.home()) / ".claude/local"), *_candidate_dirs(home or Path.home()),
                   *_path_dirs(env)]:
        if folder in seen or not _safe_owner(Path(folder)):
            continue
        seen.add(folder)
        found = trusted_executable(os.path.join(folder, "claude"))
        if found:
            return found
    return None


def child_env(claude: str, env: dict[str, str] | None = None, home: Path | None = None) -> dict[str, str]:
    env = os.environ if env is None else env
    out = {k: v for k, v in env.items() if k in _ENV_KEEP or k.startswith("LC_")}
    folders = [os.path.dirname(claude), os.path.dirname(os.path.realpath(claude)),
               *_candidate_dirs(home or Path.home()), *_SYSTEM_PATH]
    path: list[str] = []
    for f in folders:
        if f not in path and os.path.isdir(f) and _safe_owner(Path(f)):
            path.append(f)
    out["PATH"] = os.pathsep.join(path)
    out["DISABLE_AUTOUPDATER"] = "1"
    out["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    return out


def _run(argv: list[str], timeout: float = 15) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL,
                              env=child_env(argv[0]), cwd=str(Path.home()))
    except (OSError, subprocess.SubprocessError):
        return None


def login_status(claude: str, run: Callable[..., Any] = _run) -> str:
    """"subscription", "api-key", "signed-out" or "unknown". Runs
    `claude auth status` and keeps only its category; the output (which names
    the account) is never returned or printed."""
    r = run([claude, "auth", "status"])
    if r is None:
        return "unknown"
    try:
        data = json.loads(r.stdout or "")
    except ValueError:
        return "signed-out" if r.returncode != 0 else "unknown"
    if not isinstance(data, dict) or not data.get("loggedIn"):
        return "signed-out"
    return "subscription" if data.get("authMethod") == "claude.ai" else "api-key"


def launch_argv(claude: str, model: str, system: str) -> list[str]:
    argv = [
        claude, "-p",
        "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
        "--include-partial-messages",
        "--tools", "",
        "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
        "--setting-sources", "",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--system-prompt", system or "You are Freefall's planner.",
    ]
    if model:
        argv += ["--model", model]
    return argv


def user_message(messages: list[Message], images: Sequence[Frame]) -> dict:
    """One stream-json user message: every frame, then the conversation as text."""
    turns = [m for m in messages if m.role != "system"]
    if len(turns) == 1:
        text = turns[0].content
    else:
        text = "\n\n".join(f"[{m.role}]\n{m.content}" for m in turns)
    content: list[dict] = [
        {"type": "image", "source": {"type": "base64", "media_type": f.mime, "data": f.b64()}} for f in images
    ]
    content.append({"type": "text", "text": text or "(no text)"})
    return {"type": "user", "message": {"role": "user", "content": content}}


def check_init(event: dict) -> None:
    """The CLI's init event must show the lockdown held. Fail closed otherwise."""
    if event.get("tools"):
        raise ProviderError("Claude Code started with tools on, so Freefall stopped it")
    if event.get("mcp_servers"):
        raise ProviderError("Claude Code started with MCP servers on, so Freefall stopped it")
    if event.get("apiKeySource") not in (None, "none"):
        raise ProviderError("Claude Code picked up an API key instead of your Claude plan, so Freefall stopped it")


_WORKDIR: str | None = None


def _workdir() -> str:
    global _WORKDIR
    if _WORKDIR is None or not os.path.isdir(_WORKDIR):
        _WORKDIR = tempfile.mkdtemp(prefix="freefall-claude-")
    return _WORKDIR


class ClaudePlanProvider:
    supports_images = True
    supports_audio_in = False

    def __init__(self, model: str, config: Any = None, claude: str | None = None):
        self.model = model
        self.name = f"claude-code:{model}" if model else "claude-code:"
        self._config = config
        self._claude = claude
        self.timing = StreamTiming()

    def _binary(self) -> str:
        if not self._claude:
            self._claude = find_claude(self._config)
        if not self._claude:
            raise ProviderError(ownership_issue() or INSTALL_HINT)
        return self._claude

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        claude = self._binary()
        self.timing = StreamTiming()
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        argv = launch_argv(claude, self.model, system)
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv, cwd=_workdir(), env=child_env(claude), stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, limit=32 * 1024 * 1024,
            )
        except OSError as exc:
            raise ProviderError(f"could not start the Claude Code CLI ({exc.strerror or exc})") from exc
        _LIVE_PIDS.add(proc.pid)
        err: deque[str] = deque(maxlen=20)

        async def drain() -> None:
            assert proc.stderr
            while line := await proc.stderr.readline():
                err.append(line.decode("utf-8", "replace").rstrip())

        err_task = asyncio.create_task(drain())
        finished = False
        try:
            assert proc.stdin and proc.stdout
            proc.stdin.write((json.dumps(user_message(messages, images)) + "\n").encode())
            await proc.stdin.drain()
            proc.stdin.close()
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                kind = ev.get("type")
                if kind == "system" and ev.get("subtype") == "init":
                    check_init(ev)
                    self.timing.mark_headers()
                elif kind == "stream_event":
                    inner = ev.get("event") or {}
                    itype = inner.get("type")
                    if itype == "content_block_start" and (inner.get("content_block") or {}).get("type") in (
                            "tool_use", "server_tool_use"):
                        raise ProviderError("Claude Code tried to use a tool, so Freefall stopped the step")
                    if itype == "content_block_delta":
                        delta = inner.get("delta") or {}
                        text = delta.get("text") if delta.get("type") == "text_delta" else None
                        if text:
                            self.timing.mark_token()
                            yield text
                    elif itype == "message_start":
                        usage = (inner.get("message") or {}).get("usage") or {}
                        self.timing.input_tokens = usage.get("input_tokens")
                    elif itype == "message_delta":
                        self.timing.output_tokens = (inner.get("usage") or {}).get("output_tokens")
                elif kind == "result":
                    if ev.get("is_error"):
                        raise ProviderError(f"Claude Code error: {str(ev.get('result') or ev.get('subtype'))[:200]}")
                    finished = True
                    self.timing.mark_done()
                    return
            if not finished:
                await proc.wait()
                tail = " | ".join(list(err)[-3:])[-400:]
                hint = f" ({tail})" if tail else ""
                raise ProviderError(f"Claude Code exited before finishing the reply{hint}. {SIGN_IN_HINT}")
        finally:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5)
                except (asyncio.TimeoutError, ProcessLookupError):
                    pass
            _LIVE_PIDS.discard(proc.pid)
            err_task.cancel()


def create(model: str, config) -> ClaudePlanProvider:
    return ClaudePlanProvider(model, config)
