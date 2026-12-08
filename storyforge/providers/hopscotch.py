"""Hopscotch provider: OpenAI-compatible chat completions with strict structured output.

Hopscotch rejects ``response_format={"type": "json_object"}`` but accepts
``{"type": "json_schema", "json_schema": {"name", "schema", "strict": false}}``. The
schema is generated from the output Pydantic model with every ``$ref`` inlined, and a
compact human-readable summary of the same schema is appended to the system prompt.

Every response is parsed and validated with Pydantic. Invalid output is retried
(at most twice) with the exact validation errors fed back to the model. Transport
failures (429, 5xx, timeouts, connection errors) are retried with exponential
backoff and jitter. The API key is registered with ``credentials.register_secret``
so it is scrubbed from every error message and log line.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import random
import re
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import httpx
import openai
from pydantic import BaseModel, ValidationError

from storyforge import credentials
from storyforge.config import StoryForgeConfig, model_pricing
from storyforge.models.reports import ModelCallRecord
from storyforge.providers.base import (
    LLMProvider,
    OutputModel,
    ProviderError,
    ProviderSetupError,
    StructuredResult,
)

logger = logging.getLogger(__name__)

MAX_VALIDATION_RETRIES = 2
MAX_TOKENS_CEILING = 64000
TRUNCATION_GROWTH = 1.75
BACKOFF_BASE_S = 1.0
BACKOFF_CAP_S = 30.0
# A request that timed out will usually time out again (the response is simply long), so retry it once only.
MAX_TIMEOUT_RETRIES = 1


def streaming_enabled() -> bool:
    """HOPSCOTCH_STREAM (default on); 0/false/no/off sends plain, non-streamed requests."""
    return os.environ.get("HOPSCOTCH_STREAM", "1").strip().lower() not in {"0", "false", "no", "off"}


RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529})

_SCHEMA_DROP_KEYS = frozenset({"title"})
_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)


# ---------------------------------------------------------------------------
# Schema helpers
# ---------------------------------------------------------------------------


def _inline(node: Any, definitions: dict[str, Any], stack: tuple[str, ...]) -> Any:
    if isinstance(node, dict):
        reference = node.get("$ref")
        if isinstance(reference, str):
            name = reference.rsplit("/", 1)[-1]
            if name in stack:
                raise ValueError(f"recursive schema reference {name!r} cannot be inlined")
            target = copy.deepcopy(definitions[name])
            siblings = {key: value for key, value in node.items() if key != "$ref"}
            merged = _inline(target, definitions, (*stack, name))
            if siblings:
                merged = {**merged, **_inline(siblings, definitions, stack)}
            return merged
        result: dict[str, Any] = {}
        for key, value in node.items():
            if key == "$defs":
                continue
            if key in _SCHEMA_DROP_KEYS and not isinstance(value, dict):
                continue
            result[key] = _inline(value, definitions, stack)
        return result
    if isinstance(node, list):
        return [_inline(item, definitions, stack) for item in node]
    return node


def hopscotch_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON schema for ``model`` with all ``$defs`` references inlined (Hopscotch-compatible)."""
    raw = model.model_json_schema()
    definitions = raw.get("$defs", {})
    schema = _inline(raw, definitions, ())
    if schema.get("type") != "object":
        raise ValueError("structured output models must be JSON objects")
    return schema


# Keywords Anthropic structured outputs (behind Hopscotch) refuse. Pydantic still enforces
# every one of them locally, and ``describe_schema`` states them in the system prompt.
_WIRE_UNSUPPORTED_KEYS = frozenset(
    {
        "maxItems",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "pattern",
        "uniqueItems",
        "minProperties",
        "maxProperties",
    }
)
_SCHEMA_MAP_KEYS = frozenset({"properties", "patternProperties"})


def wire_schema(node: Any) -> Any:
    """Copy of an inlined schema without constraints the upstream structured-output API rejects.

    ``minItems`` survives only as 0 or 1 (larger minimums become 1), ``additionalProperties``
    survives only as ``false``. Every property is listed as required, because the upstream
    grammar compiler caps optional parameters (24); defaults still apply when Pydantic
    validates locally. Property names are never touched, only schema keywords.
    """
    if isinstance(node, list):
        return [wire_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    result: dict[str, Any] = {}
    for key, value in node.items():
        if key in _SCHEMA_MAP_KEYS and isinstance(value, dict):
            result[key] = {name: wire_schema(child) for name, child in value.items()}
        elif key in _WIRE_UNSUPPORTED_KEYS:
            continue
        elif key == "minItems":
            if isinstance(value, int) and value >= 1:
                result[key] = 1
        elif key == "additionalProperties":
            if value is False:
                result[key] = False
        elif key == "format" and value not in {"date-time", "date", "time", "email", "uri", "uuid"}:
            continue
        else:
            result[key] = wire_schema(value)
    properties = result.get("properties")
    if isinstance(properties, dict) and properties:
        result["required"] = list(properties)
    return result


def response_format_for(model: type[BaseModel]) -> dict[str, Any]:
    name = re.sub(r"[^A-Za-z0-9_-]", "_", model.__name__)[:64] or "output"
    return {
        "type": "json_schema",
        "json_schema": {"name": name, "schema": wire_schema(hopscotch_json_schema(model)), "strict": False},
    }


def _describe_type(schema: dict[str, Any], indent: int) -> str:
    if "enum" in schema:
        return "|".join(json.dumps(value) for value in schema["enum"])
    if "const" in schema:
        return json.dumps(schema["const"])
    for combinator in ("anyOf", "oneOf"):
        if combinator in schema:
            options = [option for option in schema[combinator] if option.get("type") != "null"]
            nullable = len(options) != len(schema[combinator])
            rendered = " or ".join(_describe_type(option, indent) for option in options) or "null"
            return f"{rendered} (optional)" if nullable else rendered
    schema_type = schema.get("type")
    if schema_type == "object" or "properties" in schema:
        return _describe_object(schema, indent)
    if schema_type == "array":
        items = schema.get("items", {})
        bounds = []
        if "minItems" in schema:
            bounds.append(f"min {schema['minItems']}")
        if "maxItems" in schema:
            bounds.append(f"max {schema['maxItems']}")
        suffix = f" ({', '.join(bounds)})" if bounds else ""
        return f"[{_describe_type(items, indent)}]{suffix}"
    parts = [str(schema_type or "any")]
    constraints = []
    if "pattern" in schema:
        constraints.append(f"pattern {schema['pattern']}")
    if "maxLength" in schema:
        constraints.append(f"<= {schema['maxLength']} chars")
    if "minimum" in schema:
        constraints.append(f">= {schema['minimum']}")
    if "maximum" in schema:
        constraints.append(f"<= {schema['maximum']}")
    if constraints:
        parts.append(f"({', '.join(constraints)})")
    return " ".join(parts)


def _describe_object(schema: dict[str, Any], indent: int) -> str:
    properties: dict[str, Any] = schema.get("properties", {})
    if not properties:
        return "object"
    required = set(schema.get("required", []))
    pad = "  " * (indent + 1)
    lines = ["{"]
    for name, child in properties.items():
        marker = "" if name in required else "?"
        description = child.get("description")
        comment = f"  // {description}" if description else ""
        lines.append(f"{pad}{name}{marker}: {_describe_type(child, indent + 1)}{comment}")
    lines.append("  " * indent + "}")
    return "\n".join(lines)


def describe_schema(model: type[BaseModel]) -> str:
    """Compact, readable summary of the output schema (``?`` marks optional fields)."""
    return _describe_type(hopscotch_json_schema(model), 0)


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------


def extract_json_text(content: str) -> str:
    """Strip code fences and surrounding prose from a model response."""
    text = content.strip()
    fenced = _FENCE_RE.match(text)
    if fenced:
        text = fenced.group(1).strip()
    if text.startswith("{"):
        return text
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return text


def format_validation_errors(error: ValidationError, limit: int = 25) -> list[str]:
    problems: list[str] = []
    for item in error.errors()[:limit]:
        location = ".".join(str(part) for part in item.get("loc", ())) or "(root)"
        problems.append(f"{location}: {item.get('msg', 'invalid value')}")
    remaining = len(error.errors()) - limit
    if remaining > 0:
        problems.append(f"... and {remaining} more validation errors of the same kinds")
    return problems


# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------


class _UsageTotals:
    def __init__(self) -> None:
        self.prompt_tokens: int | None = None
        self.completion_tokens: int | None = None
        self.total_tokens: int | None = None
        self.reported_cost: float | None = None

    def add(self, usage: Any) -> None:
        if usage is None:
            return
        for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = getattr(usage, name, None)
            if isinstance(value, int):
                setattr(self, name, (getattr(self, name) or 0) + value)
        extra = getattr(usage, "model_extra", None) or {}
        cost = extra.get("cost", getattr(usage, "cost", None))
        if isinstance(cost, int | float):
            self.reported_cost = (self.reported_cost or 0.0) + float(cost)

    def estimated_cost(self) -> float | None:
        if self.reported_cost is not None:
            return round(self.reported_cost, 6)
        if self.prompt_tokens is None and self.completion_tokens is None:
            return None
        pricing = model_pricing()
        cost = (self.prompt_tokens or 0) * pricing.input_per_mtok_usd / 1_000_000
        cost += (self.completion_tokens or 0) * pricing.output_per_mtok_usd / 1_000_000
        return round(cost, 6)


class _TransportFailure(Exception):
    def __init__(
        self,
        message: str,
        *,
        retryable: bool,
        status: int | None = None,
        retry_after: float | None = None,
        timed_out: bool = False,
    ):
        super().__init__(message)
        self.retryable = retryable
        self.status = status
        self.retry_after = retry_after
        self.timed_out = timed_out


class HopscotchProvider(LLMProvider):
    """Production provider for every storyteller, story editor, writer, director, critic and repair call."""

    name = "hopscotch"
    production = True

    def __init__(
        self,
        config: StoryForgeConfig,
        *,
        http_client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        key_search_dirs: list[Any] | None = None,
        stream: bool | None = None,
    ) -> None:
        super().__init__(config.model)
        self.config = config
        self._sleep = sleep
        self._rng = random.Random()
        try:
            secret = credentials.load_hopscotch_key(search_dirs=key_search_dirs)
        except credentials.CredentialError as error:
            raise ProviderSetupError(credentials.SETUP_INSTRUCTIONS) from error
        credentials.register_secret(secret.reveal())
        self._key_source = secret.source
        self._send_seed = True
        self._send_temperature = True
        self._use_response_format = True
        self._schema_rejected: set[str] = set()
        # Streaming keeps tokens flowing on long calls (the director writes ~40 shots in one response):
        # Hopscotch cuts a non-streamed request off after about 300 s and answers it with HTTP 401.
        self._stream = stream if stream is not None else streaming_enabled()
        self._client = openai.OpenAI(
            api_key=secret.reveal(),
            base_url=config.base_url,
            timeout=config.timeout_s,
            max_retries=0,
            http_client=http_client,
        )

    def __repr__(self) -> str:
        return f"HopscotchProvider(model={self.model!r}, base_url={self.config.base_url!r}, key='***')"

    __str__ = __repr__

    # -- transport -----------------------------------------------------------

    def _backoff_delay(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None and retry_after >= 0:
            return min(BACKOFF_CAP_S, retry_after)
        delay = BACKOFF_BASE_S * (2**attempt)
        jitter = self._rng.uniform(0.0, delay * 0.25 + 0.25)
        return min(BACKOFF_CAP_S, delay + jitter)

    @staticmethod
    def _retry_after(error: openai.APIStatusError) -> float | None:
        try:
            header = error.response.headers.get("retry-after")
        except AttributeError:
            return None
        if not header:
            return None
        try:
            return float(header)
        except ValueError:
            return None

    def _stream_once(self, request: dict[str, Any]) -> Any:
        """Send ``request`` as a stream and assemble a response shaped like a non-streamed completion."""
        stream = self._client.chat.completions.create(**request, stream=True, stream_options={"include_usage": True})
        parts: list[str] = []
        finish_reason: str | None = None
        usage: Any = None
        with stream:
            for chunk in stream:
                if getattr(chunk, "usage", None) is not None:
                    usage = chunk.usage
                for choice in getattr(chunk, "choices", None) or []:
                    delta = getattr(choice, "delta", None)
                    text = getattr(delta, "content", None)
                    if text:
                        parts.append(text)
                    if getattr(choice, "finish_reason", None):
                        finish_reason = choice.finish_reason
        message = SimpleNamespace(content="".join(parts))
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)], usage=usage)

    def _request_once(self, request: dict[str, Any]) -> Any:
        try:
            if self._stream:
                return self._stream_once(request)
            return self._client.chat.completions.create(**request)
        except openai.APITimeoutError as error:
            raise _TransportFailure(
                f"request timed out after {self.config.timeout_s:.0f}s", retryable=True, timed_out=True
            ) from error
        except openai.APIConnectionError as error:
            raise _TransportFailure(f"connection error: {error}", retryable=True) from error
        except openai.APIStatusError as error:
            status = error.status_code
            body = ""
            try:
                body = error.response.text[:600]
            except (AttributeError, httpx.ResponseNotRead):
                body = str(error)[:600]
            raise _TransportFailure(
                f"HTTP {status}: {body}",
                retryable=status in RETRYABLE_STATUS or status >= 500,
                status=status,
                retry_after=self._retry_after(error),
            ) from error
        except (openai.APIError, httpx.TransportError) as error:
            # A stream that breaks part-way (an error event or a dropped connection) is worth a retry.
            raise _TransportFailure(f"stream interrupted: {error}", retryable=True) from error

    def _adapt_to_rejection(self, failure: _TransportFailure, request: dict[str, Any]) -> bool:
        """Drop an optional parameter the endpoint rejected (400/422). Returns True when the request changed."""
        if failure.status not in (400, 422):
            return False
        message = str(failure).lower()
        if "seed" in message and "seed" in request:
            request.pop("seed")
            self._send_seed = False
            return True
        if "temperature" in message and "temperature" in request:
            request.pop("temperature")
            self._send_temperature = False
            return True
        if any(token in message for token in ("response_format", "json_schema", "schema")) and (
            "response_format" in request
        ):
            # Only this output model's schema is dropped; validation retries and the prompt's
            # schema summary still enforce the structure.
            rejected = request.pop("response_format")
            self._schema_rejected.add(str(rejected.get("json_schema", {}).get("name", "")))
            return True
        return False

    def _complete(self, request: dict[str, Any], usage: _UsageTotals, counter: list[int]) -> Any:
        """Send one logical request, retrying transient failures with exponential backoff and jitter."""
        transient_attempt = 0
        adaptations = 0
        timeouts = 0
        while True:
            counter[0] += 1
            try:
                response = self._request_once(request)
            except _TransportFailure as failure:
                if self._adapt_to_rejection(failure, request) and adaptations < 3:
                    adaptations += 1
                    logger.info("hopscotch rejected an optional parameter; retrying without it")
                    continue
                if failure.status in (401, 403):
                    raise ProviderSetupError(
                        credentials.sanitize(
                            f"Hopscotch rejected the API key (HTTP {failure.status}). The key was found but refused: "
                            "check that it is valid and that the account has credit or spend limit left. "
                            f"Response: {failure}"
                        )
                    ) from failure
                if failure.timed_out:
                    timeouts += 1
                    if timeouts > MAX_TIMEOUT_RETRIES:
                        raise ProviderError(
                            credentials.sanitize(
                                f"Hopscotch request failed: {failure} (twice). Raise HOPSCOTCH_TIMEOUT_S if the "
                                "model needs longer to answer."
                            )
                        ) from None
                if failure.retryable and transient_attempt < self.config.max_retries:
                    delay = self._backoff_delay(transient_attempt, failure.retry_after)
                    transient_attempt += 1
                    logger.warning(
                        "hopscotch transient failure (%s); retry %d/%d in %.1fs",
                        credentials.sanitize(failure),
                        transient_attempt,
                        self.config.max_retries,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                raise ProviderError(credentials.sanitize(f"Hopscotch request failed: {failure}")) from None
            usage.add(getattr(response, "usage", None))
            return response

    # -- structured generation ----------------------------------------------

    def _base_request(self, messages: list[dict[str, str]], output_model: type[BaseModel], **options: Any) -> dict:
        request: dict[str, Any] = {"model": self.model, "messages": messages, "max_tokens": options["max_tokens"]}
        if self._send_temperature:
            request["temperature"] = options["temperature"]
        if self._send_seed:
            request["seed"] = options["seed"]
        if self._use_response_format:
            response_format = response_format_for(output_model)
            if response_format["json_schema"]["name"] not in self._schema_rejected:
                request["response_format"] = response_format
        return request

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
        schema_summary = describe_schema(output_model)
        system_message = (
            f"{system_prompt}\n\n<output_schema>\nReturn exactly one JSON object with this shape "
            f"(fields marked ? are optional; strings in quotes separated by | are the only allowed values):\n"
            f"{schema_summary}\n</output_schema>"
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_prompt},
        ]
        prompt_sha = hashlib.sha256((system_message + "\n\n" + user_prompt).encode("utf-8")).hexdigest()
        usage = _UsageTotals()
        counter = [0]
        started = time.monotonic()
        last_problems: list[str] = []
        response_id: str | None = None
        base_messages = list(messages)
        token_budget = max_tokens
        for validation_attempt in range(MAX_VALIDATION_RETRIES + 1):
            request = self._base_request(
                messages, output_model, max_tokens=token_budget, temperature=temperature, seed=seed
            )
            response = self._complete(request, usage, counter)
            response_id = getattr(response, "id", None)
            content, finish_reason = self._content_of(response)
            truncated = finish_reason == "length"
            try:
                if not content.strip():
                    raise ValueError(
                        "the response was empty (the token limit was reached before any output)"
                        if truncated
                        else "the response was empty"
                    )
                payload = json.loads(extract_json_text(content))
                value = output_model.model_validate(payload)
            except json.JSONDecodeError as error:
                last_problems = [f"the response was not valid JSON ({error.msg} at position {error.pos})"]
                if finish_reason == "length":
                    last_problems.append("the response was cut off; be more concise so it fits")
            except ValidationError as error:
                last_problems = format_validation_errors(error)
            except ValueError as error:
                last_problems = [str(error)]
            else:
                record = ModelCallRecord(
                    stage=stage,
                    provider=self.name,
                    model=self.model,
                    attempts=counter[0],
                    success=True,
                    prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens,
                    total_tokens=usage.total_tokens,
                    estimated_cost_usd=usage.estimated_cost(),
                    latency_s=round(time.monotonic() - started, 3),
                    prompt_sha256=prompt_sha,
                    response_id=response_id,
                )
                return StructuredResult(value=value, call=record)
            logger.warning(
                "%s: structured output invalid (attempt %d/%d): %s",
                stage,
                validation_attempt + 1,
                MAX_VALIDATION_RETRIES + 1,
                credentials.sanitize("; ".join(last_problems[:5])),
            )
            if truncated:
                # The model ran out of tokens (often on internal reasoning): give it more room and ask
                # for a compact answer, without echoing the partial output back into the prompt.
                token_budget = min(MAX_TOKENS_CEILING, max(token_budget + 1, int(token_budget * TRUNCATION_GROWTH)))
                messages = [
                    *base_messages,
                    {
                        "role": "user",
                        "content": (
                            "Your previous answer was cut off at the output token limit before the JSON was "
                            "complete. Think briefly, keep every free-text field short, and return the complete "
                            "JSON object only (no commentary)."
                        ),
                    },
                ]
                continue
            messages = [
                *messages,
                {"role": "assistant", "content": content[:60000] or "(empty)"},
                {
                    "role": "user",
                    "content": (
                        "Your JSON did not pass validation. Fix every problem below and return the complete "
                        "corrected JSON object only (no commentary):\n"
                        + "\n".join(f"- {problem}" for problem in last_problems)
                    ),
                },
            ]
        raise ProviderError(
            credentials.sanitize(
                f"{stage}: model output failed validation after {MAX_VALIDATION_RETRIES + 1} attempts: "
                + "; ".join(last_problems[:8])
            )
        )

    @staticmethod
    def _content_of(response: Any) -> tuple[str, str | None]:
        choices = getattr(response, "choices", None) or []
        if not choices:
            return "", None
        choice = choices[0]
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None) or ""
        return str(content), getattr(choice, "finish_reason", None)

    def ping(self) -> ModelCallRecord:
        usage = _UsageTotals()
        counter = [0]
        started = time.monotonic()
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": "Reply with the single word OK."}],
            "max_tokens": 5,
        }
        response = self._complete(request, usage, counter)
        return ModelCallRecord(
            stage="ping",
            provider=self.name,
            model=self.model,
            attempts=counter[0],
            success=True,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            estimated_cost_usd=usage.estimated_cost(),
            latency_s=round(time.monotonic() - started, 3),
            response_id=getattr(response, "id", None),
        )
