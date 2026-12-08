"""HopscotchProvider with mocked HTTP (httpx.MockTransport). No network access."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel, Field

from storyforge import credentials
from storyforge.agents.drafts import CriticOutput, RepairOutput, StoryboardDraft, WriterOutput
from storyforge.config import StoryForgeConfig
from storyforge.providers import get_provider
from storyforge.providers.base import ProviderError, ProviderSetupError
from storyforge.providers.hopscotch import (
    HopscotchProvider,
    describe_schema,
    extract_json_text,
    hopscotch_json_schema,
    response_format_for,
    streaming_enabled,
)

FAKE_KEY = "hs-test-FAKEKEY-abcdef0123456789"
BASE_URL = "https://hopscotch.test/v1"


class Greeting(BaseModel):
    message: str = Field(min_length=1)
    count: int = Field(ge=1, le=5)


Handler = Callable[[httpx.Request], httpx.Response]


def _completion(content: str, *, usage: dict | None = None, finish_reason: str = "stop") -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": "anthropic/claude-sonnet-5",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}],
        "usage": usage or {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    }


class Recorder:
    def __init__(self, responses: list[httpx.Response | Exception]) -> None:
        self.responses = list(responses)
        self.requests: list[dict] = []
        self.headers: list[httpx.Headers] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        self.headers.append(request.headers)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture(autouse=True)
def fake_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOPSCOTCH_API_KEY", FAKE_KEY)
    monkeypatch.chdir(tmp_path)


def _provider(
    recorder: Recorder, sleeps: list[float] | None = None, *, stream: bool = False, **config_overrides: object
) -> HopscotchProvider:
    config = StoryForgeConfig(
        model="anthropic/claude-sonnet-5", base_url=BASE_URL, timeout_s=5.0, max_retries=3, **config_overrides
    )
    client = httpx.Client(transport=httpx.MockTransport(recorder))
    record = sleeps if sleeps is not None else []
    return HopscotchProvider(config, http_client=client, sleep=record.append, stream=stream)


def _sse(
    content: str, *, finish_reason: str = "stop", usage: dict | None = None, pieces: int = 3, error: bool = False
) -> httpx.Response:
    """A streamed chat completion: the content split over several chunks, then a usage chunk."""
    step = max(1, len(content) // pieces)
    chunks = [content[i : i + step] for i in range(0, len(content), step)] or [""]
    lines = []
    for index, piece in enumerate(chunks):
        last = index == len(chunks) - 1
        lines.append(
            {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "anthropic/claude-sonnet-5",
                "choices": [
                    {"index": 0, "delta": {"content": piece}, "finish_reason": finish_reason if last else None}
                ],
            }
        )
    if error:
        lines.append({"error": {"message": "upstream stream reset", "type": "server_error"}})
    else:
        lines.append(
            {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "anthropic/claude-sonnet-5",
                "choices": [],
                "usage": usage or {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            }
        )
    body = "".join(f"data: {json.dumps(line)}\n\n" for line in lines) + ("" if error else "data: [DONE]\n\n")
    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


def _generate(provider: HopscotchProvider):
    return provider.generate_structured(
        stage="writer",
        system_prompt="You write greetings.",
        user_prompt="Say hello.",
        output_model=Greeting,
        seed=42,
        temperature=0.5,
        max_tokens=200,
    )


# -- schema generation ---------------------------------------------------------


@pytest.mark.parametrize("model", [WriterOutput, StoryboardDraft, CriticOutput, RepairOutput])
def test_schema_is_hopscotch_compatible(model: type[BaseModel]) -> None:
    schema = hopscotch_json_schema(model)
    encoded = json.dumps(schema)
    assert "$ref" not in encoded
    assert "$defs" not in encoded
    assert schema["type"] == "object"
    assert schema["properties"]
    response_format = response_format_for(model)
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is False
    assert response_format["json_schema"]["name"] == model.__name__
    summary = describe_schema(model)
    assert summary.startswith("{")
    assert "$ref" not in summary


def _walk_schema(node: object, seen: list[tuple[str, object]]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "properties" and isinstance(value, dict):
                for child in value.values():
                    _walk_schema(child, seen)
                continue
            seen.append((key, value))
            _walk_schema(value, seen)
    elif isinstance(node, list):
        for item in node:
            _walk_schema(item, seen)


@pytest.mark.parametrize("model", [WriterOutput, StoryboardDraft, CriticOutput, RepairOutput])
def test_wire_schema_has_only_upstream_supported_constraints(model: type[BaseModel]) -> None:
    """Anthropic structured outputs refuse minItems > 1, length/number bounds and non-false additionalProperties."""
    seen: list[tuple[str, object]] = []
    _walk_schema(response_format_for(model)["json_schema"]["schema"], seen)
    forbidden = {"maxItems", "minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"}
    assert not [key for key, _ in seen if key in forbidden]
    assert all(value in (0, 1) for key, value in seen if key == "minItems")
    assert all(value is False for key, value in seen if key == "additionalProperties")
    # The local schema (and the prompt summary) keep the full constraints.
    full = json.dumps(hopscotch_json_schema(model))
    assert "minItems" in full or "maxLength" in full or "minimum" in full


def test_schema_inlines_nested_enums() -> None:
    schema = hopscotch_json_schema(StoryboardDraft)
    shot = schema["properties"]["shots"]["items"]
    assert "establishing_wide" in shot["properties"]["camera"]["properties"]["preset"]["enum"]


def test_extract_json_text_strips_fences() -> None:
    assert extract_json_text('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert extract_json_text('Here you go: {"a": 1} thanks') == '{"a": 1}'


# -- success path ------------------------------------------------------------------


def test_success_parses_validates_and_tracks_usage() -> None:
    usage = {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500}
    recorder = Recorder([httpx.Response(200, json=_completion('{"message": "hi", "count": 2}', usage=usage))])
    result = _generate(_provider(recorder))
    assert result.value == Greeting(message="hi", count=2)
    request = recorder.requests[0]
    assert request["model"] == "anthropic/claude-sonnet-5"
    assert request["seed"] == 42
    assert request["temperature"] == 0.5
    assert request["response_format"]["type"] == "json_schema"
    assert "json_object" not in json.dumps(request["response_format"])
    assert "<output_schema>" in request["messages"][0]["content"]
    assert recorder.headers[0]["authorization"] == f"Bearer {FAKE_KEY}"
    call = result.call
    assert call.provider == "hopscotch"
    assert call.attempts == 1
    assert (call.prompt_tokens, call.completion_tokens, call.total_tokens) == (1000, 500, 1500)
    assert call.estimated_cost_usd == pytest.approx(1000 * 3.0 / 1e6 + 500 * 15.0 / 1e6)
    assert call.response_id == "chatcmpl-test"
    assert len(call.prompt_sha256) == 64


def test_reported_cost_is_preferred() -> None:
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.0123}
    recorder = Recorder([httpx.Response(200, json=_completion('{"message": "hi", "count": 1}', usage=usage))])
    assert _generate(_provider(recorder)).call.estimated_cost_usd == pytest.approx(0.0123)


def test_code_fenced_response_is_accepted() -> None:
    recorder = Recorder([httpx.Response(200, json=_completion('```json\n{"message": "yo", "count": 3}\n```'))])
    assert _generate(_provider(recorder)).value.count == 3


# -- validation retry ------------------------------------------------------------------


def test_validation_errors_are_fed_back_and_retried() -> None:
    recorder = Recorder(
        [
            httpx.Response(200, json=_completion('{"message": "hi", "count": 99}')),
            httpx.Response(200, json=_completion("not json at all")),
            httpx.Response(200, json=_completion('{"message": "hi", "count": 4}')),
        ]
    )
    result = _generate(_provider(recorder))
    assert result.value.count == 4
    assert result.call.attempts == 3
    assert result.call.total_tokens == 360
    second = recorder.requests[1]["messages"]
    assert second[-2]["role"] == "assistant"
    assert second[-2]["content"] == '{"message": "hi", "count": 99}'
    assert second[-1]["role"] == "user"
    assert "count" in second[-1]["content"]
    assert "less than or equal to 5" in second[-1]["content"]
    third = recorder.requests[2]["messages"]
    assert "not valid JSON" in third[-1]["content"]


def test_validation_failure_after_three_attempts_raises() -> None:
    bad = httpx.Response(200, json=_completion('{"message": ""}'))
    recorder = Recorder([bad, bad, bad])
    with pytest.raises(ProviderError, match="failed validation after 3 attempts"):
        _generate(_provider(recorder))
    assert len(recorder.requests) == 3


# -- transport retry ------------------------------------------------------------------


def test_server_errors_retry_with_exponential_backoff() -> None:
    sleeps: list[float] = []
    recorder = Recorder(
        [
            httpx.Response(500, json={"error": {"message": "upstream exploded"}}),
            httpx.Response(503, json={"error": {"message": "busy"}}),
            httpx.Response(200, json=_completion('{"message": "ok", "count": 1}')),
        ]
    )
    result = _generate(_provider(recorder, sleeps))
    assert result.value.message == "ok"
    assert len(sleeps) == 2
    assert 1.0 <= sleeps[0] < 2.0
    assert 2.0 <= sleeps[1] < 3.0
    assert result.call.attempts == 3


def test_rate_limit_honors_retry_after() -> None:
    sleeps: list[float] = []
    recorder = Recorder(
        [
            httpx.Response(429, headers={"retry-after": "7"}, json={"error": {"message": "slow down"}}),
            httpx.Response(200, json=_completion('{"message": "ok", "count": 1}')),
        ]
    )
    _generate(_provider(recorder, sleeps))
    assert sleeps == [7.0]


def test_connection_errors_retry_then_fail_sanitized() -> None:
    sleeps: list[float] = []
    failures = [httpx.ConnectError(f"cannot reach host with key {FAKE_KEY}") for _ in range(4)]
    recorder = Recorder(failures)
    with pytest.raises(ProviderError) as raised:
        _generate(_provider(recorder, sleeps))
    assert len(sleeps) == 3
    assert FAKE_KEY not in str(raised.value)
    assert FAKE_KEY not in repr(raised.value)


def test_error_message_never_contains_key() -> None:
    body = {"error": {"message": f"Invalid request; api_key={FAKE_KEY} Authorization: Bearer {FAKE_KEY}"}}
    recorder = Recorder([httpx.Response(400, json=body)])
    with pytest.raises(ProviderError) as raised:
        _generate(_provider(recorder))
    text = str(raised.value)
    assert "HTTP 400" in text
    assert FAKE_KEY not in text
    assert FAKE_KEY not in credentials.sanitize(f"leak {FAKE_KEY}")


def test_auth_failure_is_setup_error() -> None:
    recorder = Recorder([httpx.Response(401, json={"error": {"message": "bad key"}})])
    with pytest.raises(ProviderSetupError) as raised:
        _generate(_provider(recorder))
    assert FAKE_KEY not in str(raised.value)


def test_seed_is_dropped_when_rejected() -> None:
    recorder = Recorder(
        [
            httpx.Response(400, json={"error": {"message": "Unsupported parameter: 'seed'"}}),
            httpx.Response(200, json=_completion('{"message": "ok", "count": 1}')),
            httpx.Response(200, json=_completion('{"message": "ok", "count": 1}')),
        ]
    )
    provider = _provider(recorder)
    _generate(provider)
    assert "seed" in recorder.requests[0]
    assert "seed" not in recorder.requests[1]
    _generate(provider)
    assert "seed" not in recorder.requests[2]


def test_timeout_is_retried() -> None:
    sleeps: list[float] = []
    recorder = Recorder(
        [
            httpx.ReadTimeout("timed out"),
            httpx.Response(200, json=_completion('{"message": "ok", "count": 1}')),
        ]
    )
    assert _generate(_provider(recorder, sleeps)).value.message == "ok"
    assert len(sleeps) == 1


def test_repeated_timeout_fails_fast_instead_of_burning_every_retry() -> None:
    # A long response (the director) that times out once will time out again; retrying 4 times wasted ~15 min.
    recorder = Recorder([httpx.ReadTimeout("timed out") for _ in range(5)])
    with pytest.raises(ProviderError, match="HOPSCOTCH_TIMEOUT_S"):
        _generate(_provider(recorder))
    assert len(recorder.requests) == 2


def test_default_timeout_fits_a_long_director_response() -> None:
    assert StoryForgeConfig().timeout_s >= 600


def test_rejected_key_message_does_not_claim_the_key_is_missing() -> None:
    recorder = Recorder([httpx.Response(401, json={"error": {"message": "bad key"}})])
    with pytest.raises(ProviderSetupError) as raised:
        _generate(_provider(recorder))
    assert "found but refused" in str(raised.value)
    assert "not found" not in str(raised.value)


# -- setup ------------------------------------------------------------------------------


def test_ping_uses_minimal_request() -> None:
    recorder = Recorder([httpx.Response(200, json=_completion("OK"))])
    record = _provider(recorder).ping()
    assert record.stage == "ping"
    assert record.success
    assert recorder.requests[0]["max_tokens"] <= 5
    assert "response_format" not in recorder.requests[0]


def test_missing_key_raises_setup_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("HOPSCOTCH_API_KEY", raising=False)
    monkeypatch.setattr(credentials, "project_root", lambda: tmp_path)
    with pytest.raises(ProviderSetupError) as raised:
        HopscotchProvider(StoryForgeConfig(base_url=BASE_URL))
    assert str(raised.value) == credentials.SETUP_INSTRUCTIONS


def test_repr_hides_key() -> None:
    provider = _provider(Recorder([]))
    assert FAKE_KEY not in repr(provider)
    assert FAKE_KEY not in str(provider)
    assert FAKE_KEY not in repr(vars(provider).get("config"))


def test_get_provider_returns_hopscotch() -> None:
    provider = get_provider(StoryForgeConfig(base_url=BASE_URL, llm_provider="hopscotch"))
    assert isinstance(provider, HopscotchProvider)
    assert provider.production is True


def test_truncated_response_retries_with_larger_budget() -> None:
    recorder = Recorder(
        [
            httpx.Response(200, json=_completion("", finish_reason="length")),
            httpx.Response(200, json=_completion('{"message": "hi", "cou', finish_reason="length")),
            httpx.Response(200, json=_completion('{"message": "hi", "count": 2}')),
        ]
    )
    result = _generate(_provider(recorder))
    assert result.value.count == 2
    budgets = [request["max_tokens"] for request in recorder.requests]
    assert budgets[0] == 200
    assert budgets[0] < budgets[1] < budgets[2]
    for request in recorder.requests[1:]:
        messages = request["messages"]
        assert len(messages) == 3
        assert all(message["role"] != "assistant" for message in messages)
        assert "cut off" in messages[-1]["content"]


# -- streaming -------------------------------------------------------------------


def test_streaming_is_on_by_default_and_can_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HOPSCOTCH_STREAM", raising=False)
    assert streaming_enabled()
    for value in ("0", "false", "No", "off"):
        monkeypatch.setenv("HOPSCOTCH_STREAM", value)
        assert not streaming_enabled()
    monkeypatch.setenv("HOPSCOTCH_STREAM", "1")
    assert streaming_enabled()


def test_streamed_response_is_assembled_validated_and_counted() -> None:
    recorder = Recorder([_sse('{"message": "hello there", "count": 2}', pieces=5)])
    result = _generate(_provider(recorder, stream=True))
    assert result.value == Greeting(message="hello there", count=2)
    assert recorder.requests[0]["stream"] is True
    assert recorder.requests[0]["stream_options"] == {"include_usage": True}
    assert result.call.prompt_tokens == 100
    assert result.call.completion_tokens == 20


def test_streamed_truncation_retries_with_larger_budget() -> None:
    recorder = Recorder(
        [
            _sse('{"message": "hel', finish_reason="length"),
            _sse('{"message": "hello", "count": 1}'),
        ]
    )
    result = _generate(_provider(recorder, stream=True))
    assert result.value.count == 1
    assert recorder.requests[1]["max_tokens"] > recorder.requests[0]["max_tokens"]


def test_interrupted_stream_is_retried() -> None:
    sleeps: list[float] = []
    recorder = Recorder(
        [
            _sse('{"message": "hello", "count": 1}', error=True),
            _sse('{"message": "hello", "count": 1}'),
        ]
    )
    result = _generate(_provider(recorder, sleeps, stream=True))
    assert result.value.count == 1
    assert len(recorder.requests) == 2
    assert len(sleeps) == 1


def test_rejected_key_reports_the_response_body_without_the_key() -> None:
    recorder = Recorder([httpx.Response(401, json={"error": {"message": f"spend limit reached for {FAKE_KEY}"}})])
    with pytest.raises(ProviderSetupError) as raised:
        _generate(_provider(recorder, stream=True))
    message = str(raised.value)
    assert "HTTP 401" in message
    assert "spend limit reached" in message
    assert FAKE_KEY not in message
