"""ClaudeCliProvider (TEST-ONLY Claude Code CLI backend). Hermetic: the CLI is always faked.

The single real-CLI smoke test is marked ``network`` and deselected by default.
"""

from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, Field

from storyforge.config import StoryForgeConfig
from storyforge.models.enums import Quality
from storyforge.providers import get_provider
from storyforge.providers.base import ProviderError, ProviderSetupError
from storyforge.providers.claude_cli import TEST_ONLY_WARNING, ClaudeCliProvider, resolve_claude_binary

FAKE_KEY = "sk-hopscotch-claude-cli-test-NEVER-0123456789"


class Greeting(BaseModel):
    message: str = Field(min_length=1)
    count: int = Field(ge=1, le=5)


def _envelope(
    structured: dict[str, Any] | None = None,
    *,
    result: str | None = None,
    is_error: bool = False,
    cost: float | None = 0.0123,
) -> str:
    payload: dict[str, Any] = {
        "type": "result",
        "subtype": "success",
        "is_error": is_error,
        "result": result if result is not None else json.dumps(structured or {}),
        "session_id": "sess-123",
        "usage": {
            "input_tokens": 10,
            "cache_creation_input_tokens": 90,
            "cache_read_input_tokens": 0,
            "output_tokens": 20,
        },
    }
    if structured is not None:
        payload["structured_output"] = structured
    if cost is not None:
        payload["total_cost_usd"] = cost
    return json.dumps(payload)


class FakeRunner:
    """Stands in for ``subprocess.run``; records every call."""

    def __init__(self, outputs: list[subprocess.CompletedProcess[str] | BaseException]) -> None:
        self.outputs = list(outputs)
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append((list(argv), kwargs))
        item = self.outputs.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def _done(stdout: str, *, returncode: int = 0, stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=["claude"], returncode=returncode, stdout=stdout, stderr=stderr)


def _provider(runner: FakeRunner, **kwargs: Any) -> ClaudeCliProvider:
    return ClaudeCliProvider(binary="/fake/bin/claude", model="sonnet", timeout_s=5.0, runner=runner, **kwargs)


def _generate(provider: ClaudeCliProvider, prompt: str = "Say hi twice.") -> Any:
    return provider.generate_structured(
        stage="writer", system_prompt="You greet people.", user_prompt=prompt, output_model=Greeting, seed=1
    )


def test_success_parses_structured_output_and_records_usage() -> None:
    runner = FakeRunner([_done(_envelope({"message": "hi", "count": 2}))])
    result = _generate(_provider(runner))
    assert result.value == Greeting(message="hi", count=2)
    call = result.call
    assert call.provider == "claude_cli"
    assert call.model == "sonnet"
    assert call.attempts == 1 and call.success
    assert call.prompt_tokens == 100 and call.completion_tokens == 20 and call.total_tokens == 120
    assert call.estimated_cost_usd == pytest.approx(0.0123)
    assert call.response_id == "sess-123"
    assert len(call.prompt_sha256) == 64


def test_argv_has_no_shell_and_prompt_goes_through_stdin() -> None:
    runner = FakeRunner([_done(_envelope({"message": "hi", "count": 2}))])
    _generate(_provider(runner), prompt="UNIQUE-USER-PROMPT-TEXT")
    argv, kwargs = runner.calls[0]
    assert "shell" not in kwargs
    assert kwargs["input"] == "UNIQUE-USER-PROMPT-TEXT"
    assert kwargs["timeout"] == 5.0
    assert all("UNIQUE-USER-PROMPT-TEXT" not in part for part in argv)
    assert argv[:4] == ["/fake/bin/claude", "-p", "--output-format", "json"]
    assert argv[argv.index("--model") + 1] == "sonnet"
    assert argv[argv.index("--tools") + 1] == ""
    assert "--no-session-persistence" in argv
    assert "--bare" not in argv
    schema = json.loads(argv[argv.index("--json-schema") + 1])
    assert schema["type"] == "object" and set(schema["properties"]) == {"message", "count"}
    system_prompt = argv[argv.index("--system-prompt") + 1]
    assert system_prompt.startswith("You greet people.") and "<output_schema>" in system_prompt


def test_result_text_is_used_when_structured_output_is_missing() -> None:
    text = 'Here you go:\n```json\n{"message": "yo", "count": 3}\n```'
    runner = FakeRunner([_done(_envelope(None, result=text, cost=None))])
    result = _generate(_provider(runner))
    assert result.value.count == 3
    assert result.call.estimated_cost_usd == 0.0


def test_validation_failure_is_retried_with_problems_fed_back() -> None:
    runner = FakeRunner(
        [
            _done(_envelope({"message": "", "count": 9})),
            _done(_envelope({"message": "hello", "count": 4})),
        ]
    )
    result = _generate(_provider(runner))
    assert result.value.count == 4
    assert result.call.attempts == 2
    assert result.call.estimated_cost_usd == pytest.approx(0.0246)
    retry_prompt = runner.calls[1][1]["input"]
    assert retry_prompt.startswith("Say hi twice.")
    assert "did not pass validation" in retry_prompt
    assert "count" in retry_prompt and "message" in retry_prompt


def test_validation_failure_is_bounded() -> None:
    runner = FakeRunner([_done(_envelope({"message": "", "count": 0})) for _ in range(3)])
    with pytest.raises(ProviderError, match="failed validation after 3 attempts"):
        _generate(_provider(runner))
    assert len(runner.calls) == 3


def test_cli_error_envelope_raises_provider_error() -> None:
    envelope = _envelope(None, result="There's an issue with the selected model", is_error=True)
    runner = FakeRunner([_done(envelope, returncode=1)])
    with pytest.raises(ProviderError, match="claude_cli reported an error"):
        _generate(_provider(runner))


def test_nonzero_exit_raises_sanitized_provider_error() -> None:
    from storyforge import credentials

    credentials.register_secret(FAKE_KEY)
    runner = FakeRunner([_done("", returncode=2, stderr=f"boom {FAKE_KEY}")])
    with pytest.raises(ProviderError) as excinfo:
        _generate(_provider(runner))
    assert "exited with status 2" in str(excinfo.value)
    assert FAKE_KEY not in str(excinfo.value)


def test_non_json_stdout_raises_provider_error() -> None:
    runner = FakeRunner([_done("not json at all")])
    with pytest.raises(ProviderError, match="non-JSON"):
        _generate(_provider(runner))


def test_timeout_raises_provider_error() -> None:
    runner = FakeRunner([subprocess.TimeoutExpired(cmd=["claude"], timeout=5.0)])
    with pytest.raises(ProviderError, match="timed out after 5s"):
        _generate(_provider(runner))


def test_timeout_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STORYFORGE_CLAUDE_CLI_TIMEOUT_S", "42")
    monkeypatch.setenv("STORYFORGE_CLAUDE_CLI_MODEL", "haiku")
    provider = ClaudeCliProvider(binary="/fake/bin/claude", runner=FakeRunner([]))
    assert provider.timeout_s == 42.0
    assert provider.model == "haiku"


def test_missing_binary_raises_setup_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("STORYFORGE_CLAUDE_CLI_PATH", str(tmp_path / "no-such-claude"))
    assert resolve_claude_binary() is None
    with pytest.raises(ProviderSetupError, match="Claude Code CLI"):
        ClaudeCliProvider()
    monkeypatch.delenv("STORYFORGE_CLAUDE_CLI_PATH")
    monkeypatch.setattr("storyforge.providers.claude_cli.shutil.which", lambda _name: None)
    with pytest.raises(ProviderSetupError):
        ClaudeCliProvider()


def test_binary_vanishing_at_call_time_raises_setup_error() -> None:
    runner = FakeRunner([FileNotFoundError("claude")])
    with pytest.raises(ProviderSetupError):
        _generate(_provider(runner))


def _fake_cli_script(tmp_path: Path, envelope: str) -> Path:
    """A real executable standing in for ``claude``: records argv and stdin, prints a canned envelope."""
    script = tmp_path / "claude"
    record = tmp_path / "record.json"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "prompt = sys.stdin.read()\n"
        f"with open({str(record)!r}, 'w') as handle:\n"
        "    json.dump({'argv': sys.argv[1:], 'stdin': prompt}, handle)\n"
        f"sys.stdout.write({envelope!r})\n",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


def test_real_subprocess_with_fake_script(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    script = _fake_cli_script(tmp_path, _envelope({"message": "from script", "count": 1}))
    monkeypatch.setenv("STORYFORGE_CLAUDE_CLI_PATH", str(script))
    provider = get_provider(StoryForgeConfig(llm_provider="claude_cli"))
    assert isinstance(provider, ClaudeCliProvider)
    result = _generate(provider, prompt="prompt via stdin")
    assert result.value.message == "from script"
    record = json.loads((tmp_path / "record.json").read_text(encoding="utf-8"))
    assert record["stdin"] == "prompt via stdin"
    assert record["argv"][0] == "-p"
    ping = provider.ping()
    assert ping.provider == "claude_cli" and ping.success


# ---------------------------------------------------------------------------
# Gating: explicit selection only, never a fallback, always labelled non-production
# ---------------------------------------------------------------------------


def test_provider_is_marked_test_only() -> None:
    assert ClaudeCliProvider.production is False
    assert ClaudeCliProvider.name == "claude_cli"


def test_default_provider_is_hopscotch_not_claude_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STORYFORGE_LLM_PROVIDER", raising=False)
    assert StoryForgeConfig.from_env().llm_provider == "hopscotch"
    assert StoryForgeConfig().llm_provider == "hopscotch"


def test_hopscotch_setup_failure_never_falls_back_to_claude_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    from storyforge import credentials

    def _no_key(**_kwargs: Any) -> Any:
        raise credentials.CredentialError("no key")

    monkeypatch.setattr(credentials, "load_hopscotch_key", _no_key)
    monkeypatch.setattr(
        "storyforge.providers.claude_cli.ClaudeCliProvider.__init__",
        lambda *_a, **_k: pytest.fail("claude_cli must never be constructed as a fallback"),
    )
    with pytest.raises(ProviderSetupError):
        get_provider(StoryForgeConfig(llm_provider="hopscotch"))


def test_no_module_references_claude_cli_as_a_fallback() -> None:
    root = Path(__file__).resolve().parents[2] / "storyforge"
    allowed = {"providers/claude_cli.py", "providers/__init__.py", "pipeline/runner.py", "doctor.py"}
    offenders = []
    for path in root.rglob("*.py"):
        relative = path.relative_to(root).as_posix()
        if "claude_cli" in path.read_text(encoding="utf-8") and relative not in allowed:
            offenders.append(relative)
    assert offenders == []


def test_runner_labels_claude_cli_runs_non_production(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from storyforge.pipeline.runner import GenerateOptions, Pipeline

    monkeypatch.delenv("STORYFORGE_TESTING", raising=False)
    monkeypatch.setenv("STORYFORGE_LLM_PROVIDER", "claude_cli")
    monkeypatch.setenv("STORYFORGE_CLAUDE_CLI_MODEL", "sonnet")
    monkeypatch.setenv("STORYFORGE_CLAUDE_CLI_PATH", str(_fake_cli_script(tmp_path, _envelope({}))))
    monkeypatch.setattr("storyforge.pipeline.runner.hopscotch_key_present", lambda: False)
    runner = Pipeline(GenerateOptions(prompt="A town of lies", output_dir=tmp_path / "out"))
    # No Hopscotch key is required when claude_cli is selected explicitly.
    assert runner._check_llm_ready() == "claude_cli"
    assert runner.production_run("claude_cli") is False
    assert runner.llm_model_label() == "sonnet"
    assert isinstance(runner.provider, ClaudeCliProvider)


def test_runner_hopscotch_without_key_still_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from storyforge.pipeline.runner import GenerateOptions, Pipeline, PipelineError

    monkeypatch.delenv("STORYFORGE_TESTING", raising=False)
    monkeypatch.delenv("STORYFORGE_LLM_PROVIDER", raising=False)
    monkeypatch.setattr("storyforge.pipeline.runner.hopscotch_key_present", lambda: False)
    runner = Pipeline(GenerateOptions(prompt="A town of lies", output_dir=tmp_path / "out"))
    with pytest.raises(PipelineError):
        runner._check_llm_ready()
    assert runner.production_run("hopscotch") is True


def test_plan_with_claude_cli_records_non_production(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A plan-only run through claude_cli (CLI faked by the fixture generator) is labelled test-only."""
    from storyforge.pipeline.runner import GenerateOptions, run_plan
    from storyforge.providers.fixture import FixtureProvider

    fixture = FixtureProvider()

    def _fake_generate(self: ClaudeCliProvider, **kwargs: Any) -> Any:
        result = fixture.generate_structured(**kwargs)
        return type(result)(value=result.value, call=result.call.model_copy(update={"provider": "claude_cli"}))

    monkeypatch.setenv("STORYFORGE_TESTING", "1")
    monkeypatch.setenv("STORYFORGE_LLM_PROVIDER", "claude_cli")
    monkeypatch.setenv("STORYFORGE_TTS_PROVIDER", "fixture")
    monkeypatch.setenv("STORYFORGE_CLAUDE_CLI_PATH", str(_fake_cli_script(tmp_path, _envelope({}))))
    monkeypatch.delenv("HOPSCOTCH_API_KEY", raising=False)
    monkeypatch.setattr("storyforge.pipeline.runner.hopscotch_key_present", lambda: False)
    monkeypatch.setattr(ClaudeCliProvider, "generate_structured", _fake_generate)
    output = tmp_path / "plan"
    outcome = run_plan(
        GenerateOptions(
            prompt="In this town, every lie appears as a number above your head",
            duration_s=90.0,
            seed=7,
            quality=Quality.PREVIEW,
            renderer="stub",
            output_dir=output,
            json_events=True,
            event_stream=io.StringIO(),
        )
    )
    assert TEST_ONLY_WARNING in capsys.readouterr().err
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert manifest["llm_provider"] == "claude_cli"
    assert manifest["production_run"] is False
    assert metrics["llm_provider"] == "claude_cli"
    assert metrics["production_run"] is False
    assert all(call["provider"] == "claude_cli" for call in manifest["model_calls"])
    assert outcome is not None


@pytest.mark.network
def test_real_claude_cli_smoke() -> None:
    """Opt-in (``-m network``): one tiny structured request through the real local Claude Code CLI."""
    if not resolve_claude_binary():
        pytest.skip("Claude Code CLI not installed")
    provider = ClaudeCliProvider(timeout_s=float(os.environ.get("STORYFORGE_CLAUDE_CLI_TIMEOUT_S", "180")))
    result = _generate(provider, prompt="Return message 'hi' and count 2.")
    assert result.value.count == 2
    assert result.call.provider == "claude_cli"


def test_doctor_warns_when_claude_cli_selected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from storyforge import doctor

    script = tmp_path / "claude"
    script.write_text(f"#!{sys.executable}\nprint('2.1.325 (Claude Code)')\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("STORYFORGE_CLAUDE_CLI_PATH", str(script))
    check = doctor.check_claude_cli()
    assert check.status == "warn"
    assert "test-only provider selected" in check.detail
    assert "2.1.325" in check.detail
    monkeypatch.setenv("STORYFORGE_CLAUDE_CLI_PATH", str(tmp_path / "missing"))
    assert doctor.check_claude_cli().status == "fail"


def test_doctor_skips_claude_cli_check_by_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from storyforge import doctor

    monkeypatch.delenv("STORYFORGE_LLM_PROVIDER", raising=False)
    names = [check.name for check in doctor.run_doctor(output_root=tmp_path).checks]
    assert "llm provider" not in names
    monkeypatch.setenv("STORYFORGE_LLM_PROVIDER", "claude_cli")
    monkeypatch.setenv("STORYFORGE_CLAUDE_CLI_PATH", str(tmp_path / "missing"))
    names = [check.name for check in doctor.run_doctor(output_root=tmp_path).checks]
    assert "llm provider" in names
