"""`claude-code:` provider: the user's own Claude Code CLI on their Claude plan.

Never runs the real Claude CLI or a model: a small Python script stands in for
`claude` and replays stream-json events.
"""
import asyncio
import json
import stat
import sys
from types import SimpleNamespace

import pytest

from freefall.cli import _key_vendor, claude_plan_check
from freefall.config import Config
from freefall.providers import claude_plan, get_provider
from freefall.providers.base import Message, ProviderError
from freefall.types import Frame

MSGS = [Message("system", "SYSTEM PROMPT"), Message("user", "Task: open a new Safari tab")]
FRAME = Frame(b"\xff\xd8jpeg", 64, 40, 0.0)

STUB = r'''
import json, os, sys
cfg = json.load(open(CFG))
with open(cfg["log"], "a") as f:
    f.write(json.dumps({"argv": sys.argv[1:], "env": sorted(os.environ), "stdin": sys.stdin.readline()}) + "\n")
mode = cfg["mode"]
def out(ev):
    print(json.dumps(ev), flush=True)
if mode == "crash":
    print("not logged in", file=sys.stderr); sys.exit(1)
init = {"type": "system", "subtype": "init", "tools": [], "mcp_servers": [], "apiKeySource": "none"}
if mode == "tools":
    init["tools"] = ["Bash"]
if mode == "apikey":
    init["apiKeySource"] = "ANTHROPIC_API_KEY"
out(init)
out({"type": "stream_event", "event": {"type": "message_start", "message": {"usage": {"input_tokens": 7}}}})
if mode == "tool_use":
    out({"type": "stream_event", "event": {"type": "content_block_start", "content_block": {"type": "tool_use"}}})
for t in ["press cmd", "+t\ntype \"hi\"\n", "done \"ok\"\n"]:
    out({"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": t}}})
out({"type": "stream_event", "event": {"type": "message_delta", "usage": {"output_tokens": 12}}})
out({"type": "result", "subtype": "success", "is_error": mode == "error", "result": "boom"})
'''


@pytest.fixture
def claude(tmp_path):
    exe = tmp_path / "bin" / "claude"
    exe.parent.mkdir()
    cfg = tmp_path / "cfg.json"
    log = tmp_path / "log.jsonl"
    exe.write_text(f"#!{sys.executable}\nCFG = {str(cfg)!r}\n{STUB}", encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)

    def mode(value):
        cfg.write_text(json.dumps({"mode": value, "log": str(log)}), encoding="utf-8")

    mode("ok")
    entries = lambda: [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    return SimpleNamespace(exe=str(exe), mode=mode, entries=entries)


def collect(provider):
    async def go():
        return [chunk async for chunk in provider.stream(MSGS, images=[FRAME])]
    return asyncio.run(go())


def test_needs_no_api_key_and_no_model():
    assert _key_vendor("claude-code:") is None
    assert _key_vendor("claude-code:haiku") is None
    p = get_provider("claude-code:", Config())
    assert isinstance(p, claude_plan.ClaudePlanProvider) and p.name == "claude-code:"
    assert get_provider("claude-plan:sonnet", Config()).model == "sonnet"


def test_streams_text_and_locks_the_cli_down(claude, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    p = claude_plan.ClaudePlanProvider("haiku", claude=claude.exe)
    assert "".join(collect(p)) == 'press cmd+t\ntype "hi"\ndone "ok"\n'
    assert p.timing.input_tokens == 7 and p.timing.output_tokens == 12 and p.timing.done_at
    (entry,) = claude.entries()
    argv = entry["argv"]
    assert argv[argv.index("--tools") + 1] == ""
    assert "--strict-mcp-config" in argv and argv[argv.index("--mcp-config") + 1] == '{"mcpServers":{}}'
    assert argv[argv.index("--setting-sources") + 1] == ""
    assert "--no-session-persistence" in argv and "--disable-slash-commands" in argv
    assert argv[argv.index("--system-prompt") + 1] == "SYSTEM PROMPT"
    assert argv[argv.index("--model") + 1] == "haiku"
    assert "ANTHROPIC_API_KEY" not in entry["env"] and "OPENAI_API_KEY" not in entry["env"]
    msg = json.loads(entry["stdin"])["message"]
    assert [b["type"] for b in msg["content"]] == ["image", "text"]
    assert msg["content"][1]["text"] == "Task: open a new Safari tab"


@pytest.mark.parametrize("mode,match", [
    ("tools", "tools on"), ("apikey", "API key"), ("tool_use", "tried to use a tool"),
    ("error", "Claude Code error"), ("crash", "exited before"),
])
def test_fails_closed(claude, mode, match):
    claude.mode(mode)
    with pytest.raises(ProviderError, match=match):
        collect(claude_plan.ClaudePlanProvider("", claude=claude.exe))


def test_missing_cli_fails_with_plain_words(monkeypatch):
    monkeypatch.setattr(claude_plan, "find_claude", lambda cfg: None)
    with pytest.raises(ProviderError, match="Claude Code CLI"):
        collect(claude_plan.ClaudePlanProvider(""))


@pytest.mark.parametrize("rc,out,expected", [
    (0, '{"loggedIn": true, "authMethod": "claude.ai", "email": "x@y.z"}', "subscription"),
    (0, '{"loggedIn": true, "authMethod": "api_key"}', "api-key"),
    (0, '{"loggedIn": false}', "signed-out"),
    (1, "error", "signed-out"),
    (0, "garbage", "unknown"),
])
def test_login_status_is_a_category_never_the_output(rc, out, expected):
    run = lambda argv: SimpleNamespace(returncode=rc, stdout=out, stderr="")
    assert claude_plan.login_status("/bin/claude", run) == expected


def test_doctor_line_never_shows_the_account():
    cfg = Config(provider="claude-code:haiku")
    line, fix = claude_plan_check(cfg, find=lambda c: "/x/claude", status=lambda c: "subscription")
    assert "signed in with a Claude plan" in line and fix is None
    line, fix = claude_plan_check(cfg, find=lambda c: "/x/claude", status=lambda c: "signed-out")
    assert fix and "sign in" in fix
    line, fix = claude_plan_check(cfg, find=lambda c: None)
    assert "not found" in line and fix


def test_a_cloned_repo_config_cannot_choose_the_claude_binary():
    from freefall.config import CWD_CONFIG_UNTRUSTED
    assert "claude_bin" in CWD_CONFIG_UNTRUSTED
