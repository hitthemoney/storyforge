"""Claude Code CLI provider: a TEST-ONLY language-model backend.

This provider drives the locally installed Claude Code CLI (``claude -p``) with the
developer's own Claude Code login. It exists so the pipeline (including a real Blender
render) can be exercised while Hopscotch is unavailable. It is never selected
automatically and never used as a fallback: it is returned only when
``STORYFORGE_LLM_PROVIDER=claude_cli`` is set explicitly. ``production`` is False, so
runs that use it are recorded as non-production in the manifest and metrics, and they
never count as acceptance runs.

Each call runs ``claude -p --output-format json --json-schema <schema>`` with every tool
disabled, the user prompt on stdin and the system prompt (plus a schema summary) as the
session system prompt. The CLI returns one JSON envelope; the structured object is read
from ``structured_output`` (falling back to the ``result`` text). The value is validated
with Pydantic and invalid output is retried (at most twice) with the validation errors
fed back, mirroring the Hopscotch provider. The subprocess is always started from an
argv list (never through a shell).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from storyforge import credentials
from storyforge.models.reports import ModelCallRecord
from storyforge.providers.base import (
    LLMProvider,
    OutputModel,
    ProviderError,
    ProviderSetupError,
    StructuredResult,
)
from storyforge.providers.hopscotch import (
    describe_schema,
    extract_json_text,
    format_validation_errors,
    hopscotch_json_schema,
    wire_schema,
)

logger = logging.getLogger(__name__)

CLAUDE_CLI_PROVIDER_NAME = "claude_cli"
MAX_VALIDATION_RETRIES = 2
DEFAULT_CLAUDE_CLI_MODEL = "sonnet"
DEFAULT_CLAUDE_CLI_TIMEOUT_S = 600.0
TEST_ONLY_WARNING = "claude_cli is a TEST-ONLY provider; this run is not a production/acceptance run"

Runner = Callable[..., subprocess.CompletedProcess[str]]


def resolve_claude_binary() -> str | None:
    """``STORYFORGE_CLAUDE_CLI_PATH`` when it points at a file, else ``claude`` on PATH."""
    explicit = os.environ.get("STORYFORGE_CLAUDE_CLI_PATH", "").strip()
    if explicit:
        return explicit if Path(explicit).is_file() else None
    return shutil.which("claude")


def resolve_claude_model() -> str:
    return os.environ.get("STORYFORGE_CLAUDE_CLI_MODEL", "").strip() or DEFAULT_CLAUDE_CLI_MODEL


def resolve_claude_timeout() -> float:
    raw = os.environ.get("STORYFORGE_CLAUDE_CLI_TIMEOUT_S", "").strip()
    if not raw:
        return DEFAULT_CLAUDE_CLI_TIMEOUT_S
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_CLAUDE_CLI_TIMEOUT_S
    return value if value > 0 else DEFAULT_CLAUDE_CLI_TIMEOUT_S


def claude_cli_version(binary: str, *, runner: Runner = subprocess.run, timeout_s: float = 30.0) -> str | None:
    try:
        completed = runner(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return (completed.stdout or "").strip().splitlines()[0] if (completed.stdout or "").strip() else None


def _short(text: object, limit: int = 600) -> str:
    return credentials.sanitize(str(text or "").strip())[:limit]


class _CliUsage:
    def __init__(self) -> None:
        self.prompt_tokens: int | None = None
        self.completion_tokens: int | None = None
        self.cost_usd: float | None = None

    def add(self, envelope: dict[str, Any]) -> None:
        usage = envelope.get("usage")
        if isinstance(usage, dict):
            prompt = 0
            seen_prompt = False
            for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
                value = usage.get(key)
                if isinstance(value, int):
                    prompt += value
                    seen_prompt = True
            if seen_prompt:
                self.prompt_tokens = (self.prompt_tokens or 0) + prompt
            output = usage.get("output_tokens")
            if isinstance(output, int):
                self.completion_tokens = (self.completion_tokens or 0) + output
        cost = envelope.get("total_cost_usd")
        if isinstance(cost, int | float) and not isinstance(cost, bool):
            self.cost_usd = (self.cost_usd or 0.0) + float(cost)

    @property
    def total_tokens(self) -> int | None:
        if self.prompt_tokens is None and self.completion_tokens is None:
            return None
        return (self.prompt_tokens or 0) + (self.completion_tokens or 0)


class ClaudeCliProvider(LLMProvider):
    """TEST-ONLY provider backed by the local Claude Code CLI. Never a production fallback."""

    name = CLAUDE_CLI_PROVIDER_NAME
    production = False

    def __init__(
        self,
        *,
        model: str | None = None,
        binary: str | None = None,
        timeout_s: float | None = None,
        runner: Runner = subprocess.run,
    ) -> None:
        super().__init__(model or resolve_claude_model())
        resolved = binary or resolve_claude_binary()
        if not resolved:
            raise ProviderSetupError(
                "The claude_cli test-only provider needs the Claude Code CLI: install it and log in, put "
                "`claude` on PATH or set STORYFORGE_CLAUDE_CLI_PATH. Unset STORYFORGE_LLM_PROVIDER to use Hopscotch."
            )
        self.binary = resolved
        self.timeout_s = timeout_s if timeout_s is not None else resolve_claude_timeout()
        self._runner = runner

    def __repr__(self) -> str:
        return f"ClaudeCliProvider(model={self.model!r}, binary={self.binary!r}, test_only=True)"

    __str__ = __repr__

    # -- transport -----------------------------------------------------------

    def build_argv(self, *, system_prompt: str, schema: dict[str, Any] | None) -> list[str]:
        argv = [
            self.binary,
            "-p",
            "--output-format",
            "json",
            "--model",
            self.model,
            "--system-prompt",
            system_prompt,
            "--tools",
            "",
            "--strict-mcp-config",
            "--safe-mode",
            "--disable-slash-commands",
            "--no-session-persistence",
        ]
        if schema is not None:
            argv.extend(["--json-schema", json.dumps(schema, separators=(",", ":"))])
        return argv

    def _invoke(self, argv: list[str], prompt: str, usage: _CliUsage) -> dict[str, Any]:
        """Run the CLI once and return its parsed JSON envelope. Raises ProviderError on failure."""
        with tempfile.TemporaryDirectory(prefix="storyforge-claude-cli-") as workdir:
            try:
                completed = self._runner(
                    argv,
                    input=prompt,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                    cwd=workdir,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                raise ProviderError(f"claude_cli call timed out after {self.timeout_s:.0f}s") from None
            except FileNotFoundError:
                raise ProviderSetupError(f"claude_cli binary not found: {self.binary}") from None
            except OSError as error:
                raise ProviderError(_short(f"claude_cli could not be started: {error}")) from None
        stdout = completed.stdout or ""
        envelope: dict[str, Any] | None = None
        if stdout.strip():
            try:
                parsed = json.loads(stdout)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                envelope = parsed
        if envelope is not None:
            usage.add(envelope)
        if envelope is not None and envelope.get("is_error"):
            detail = envelope.get("result") or envelope.get("subtype") or "unknown error"
            status = envelope.get("api_error_status")
            suffix = f" (status {status})" if status else ""
            raise ProviderError(_short(f"claude_cli reported an error{suffix}: {detail}"))
        if completed.returncode != 0:
            detail = completed.stderr or stdout or "no output"
            raise ProviderError(_short(f"claude_cli exited with status {completed.returncode}: {detail}"))
        if envelope is None:
            raise ProviderError(_short(f"claude_cli returned a non-JSON envelope: {stdout or completed.stderr}"))
        return envelope

    @staticmethod
    def _payload_of(envelope: dict[str, Any]) -> tuple[Any, str]:
        """Return (structured payload or None, result text)."""
        result_text = envelope.get("result")
        text = result_text if isinstance(result_text, str) else ""
        structured = envelope.get("structured_output")
        if isinstance(structured, dict):
            return structured, text
        return None, text

    # -- structured generation ----------------------------------------------

    def generate_structured(
        self,
        *,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        output_model: type[OutputModel],
        seed: int,
        temperature: float = 0.7,
        max_tokens: int = 8000,
    ) -> StructuredResult[OutputModel]:
        # seed, temperature and max_tokens cannot be set through the CLI; they are accepted for
        # interface compatibility only.
        del seed, temperature, max_tokens
        schema_summary = describe_schema(output_model)
        system_message = (
            f"{system_prompt}\n\n<output_schema>\nReturn exactly one JSON object with this shape "
            f"(fields marked ? are optional; strings in quotes separated by | are the only allowed values):\n"
            f"{schema_summary}\n</output_schema>\n\nDo not use any tools. Answer with the JSON object only."
        )
        schema = wire_schema(hopscotch_json_schema(output_model))
        argv = self.build_argv(system_prompt=system_message, schema=schema)
        prompt_sha = hashlib.sha256((system_message + "\n\n" + user_prompt).encode("utf-8")).hexdigest()
        usage = _CliUsage()
        started = time.monotonic()
        prompt = user_prompt
        last_problems: list[str] = []
        response_id: str | None = None
        for validation_attempt in range(MAX_VALIDATION_RETRIES + 1):
            envelope = self._invoke(argv, prompt, usage)
            session = envelope.get("session_id")
            response_id = str(session) if session else None
            structured, text = self._payload_of(envelope)
            try:
                if structured is not None:
                    payload = structured
                else:
                    if not text.strip():
                        raise ValueError("the response was empty")
                    payload = json.loads(extract_json_text(text))
                value = output_model.model_validate(payload)
            except json.JSONDecodeError as error:
                last_problems = [f"the response was not valid JSON ({error.msg} at position {error.pos})"]
            except ValidationError as error:
                last_problems = format_validation_errors(error)
            except ValueError as error:
                last_problems = [str(error)]
            else:
                record = ModelCallRecord(
                    stage=stage,
                    provider=self.name,
                    model=self.model,
                    attempts=validation_attempt + 1,
                    success=True,
                    prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens,
                    total_tokens=usage.total_tokens,
                    estimated_cost_usd=round(usage.cost_usd, 6) if usage.cost_usd is not None else 0.0,
                    latency_s=round(time.monotonic() - started, 3),
                    prompt_sha256=prompt_sha,
                    response_id=response_id,
                )
                return StructuredResult(value=value, call=record)
            logger.warning(
                "%s: claude_cli structured output invalid (attempt %d/%d): %s",
                stage,
                validation_attempt + 1,
                MAX_VALIDATION_RETRIES + 1,
                credentials.sanitize("; ".join(last_problems[:5])),
            )
            previous = json.dumps(structured) if structured is not None else text
            prompt = (
                f"{user_prompt}\n\n<previous_answer>\n{previous[:60000] or '(empty)'}\n</previous_answer>\n\n"
                "Your previous JSON did not pass validation. Fix every problem below and return the complete "
                "corrected JSON object only (no commentary):\n" + "\n".join(f"- {problem}" for problem in last_problems)
            )
        raise ProviderError(
            credentials.sanitize(
                f"{stage}: claude_cli output failed validation after {MAX_VALIDATION_RETRIES + 1} attempts: "
                + "; ".join(last_problems[:8])
            )
        )

    def ping(self) -> ModelCallRecord:
        usage = _CliUsage()
        started = time.monotonic()
        argv = self.build_argv(system_prompt="Reply with the single word OK.", schema=None)
        envelope = self._invoke(argv, "Reply with the single word OK.", usage)
        session = envelope.get("session_id")
        return ModelCallRecord(
            stage="ping",
            provider=self.name,
            model=self.model,
            attempts=1,
            success=True,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            estimated_cost_usd=round(usage.cost_usd, 6) if usage.cost_usd is not None else 0.0,
            latency_s=round(time.monotonic() - started, 3),
            response_id=str(session) if session else None,
        )


__all__ = [
    "CLAUDE_CLI_PROVIDER_NAME",
    "TEST_ONLY_WARNING",
    "ClaudeCliProvider",
    "claude_cli_version",
    "resolve_claude_binary",
    "resolve_claude_model",
]
