"""Tests for llm_service.stream_estimation with fake SDK clients (no network, no keys)."""

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace as NS

import anthropic
import httpx
import httpx2
import openai
import pytest

from app.services import llm_service
from app.services.llm_service import (
    GenerationOptions,
    LLMServiceError,
    stream_estimation,
    system_prompt_for,
)

REQUEST = httpx.Request("POST", "https://api.example.test")


def _use_provider(monkeypatch: pytest.MonkeyPatch, provider: str) -> None:
    """Make the service use `provider` regardless of the developer's .env."""
    settings = NS(
        LLM_PROVIDER=provider,
        LLM_MODEL="test-model",
        OPENAI_API_KEY="dummy-key",
        ANTHROPIC_API_KEY="dummy-key",
    )
    monkeypatch.setattr(llm_service, "get_settings", lambda: settings)


def _openai_chunk(content=None, finish_reason=None, usage=None, choices=True) -> NS:
    return NS(
        model="gpt-real",
        usage=usage,
        choices=[NS(finish_reason=finish_reason, delta=NS(content=content))] if choices else [],
    )


def _fake_openai(monkeypatch: pytest.MonkeyPatch, chunks: Iterator[NS]) -> dict:
    """Replace openai.OpenAI; return a dict that records how it was called."""
    seen: dict = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            seen["client"] = kwargs
            self.chat = NS(completions=NS(create=self._create))

        def _create(self, **kwargs):
            seen["request"] = kwargs
            return chunks

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    return seen


def _fake_anthropic(monkeypatch: pytest.MonkeyPatch, texts, stop_reason="end_turn", fail=None):
    seen: dict = {}

    class FakeAnthropic:
        def __init__(self, **kwargs):
            seen["client"] = kwargs
            self.messages = NS(stream=self._stream)

        @contextmanager
        def _stream(self, **kwargs):
            seen["request"] = kwargs
            if fail is not None:
                raise fail
            yield NS(
                text_stream=iter(texts),
                get_final_message=lambda: NS(
                    model="claude-real",
                    stop_reason=stop_reason,
                    usage=NS(input_tokens=321, output_tokens=12),
                ),
            )

    monkeypatch.setattr(anthropic, "Anthropic", FakeAnthropic)
    return seen


def test_openai_streams_text_and_fills_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_provider(monkeypatch, "openai")
    chunks = iter(
        [
            _openai_chunk(content=None),  # first chunk: role only
            _openai_chunk(content="## Resumen"),
            _openai_chunk(content=" del proyecto"),
            _openai_chunk(finish_reason="stop"),
            _openai_chunk(usage=NS(prompt_tokens=1234, completion_tokens=56), choices=False),
        ]
    )
    seen = _fake_openai(monkeypatch, chunks)
    metrics: dict = {}

    text = "".join(stream_estimation("transcripción", GenerationOptions(), metrics))

    assert text == "## Resumen del proyecto"
    assert metrics == {
        "provider": "openai",
        "model": "gpt-real",
        "input_tokens": 1234,
        "output_tokens": 56,
        "finish_reason": "stop",
    }
    assert seen["request"]["stream"] is True
    assert seen["request"]["stream_options"] == {"include_usage": True}
    assert seen["request"]["messages"][0]["content"] == system_prompt_for(GenerationOptions())
    assert seen["client"]["timeout"] == llm_service.STREAM_TIMEOUT_S
    assert seen["client"]["max_retries"] == llm_service.STREAM_MAX_RETRIES


def test_openai_reports_truncation(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_provider(monkeypatch, "openai")
    _fake_openai(
        monkeypatch,
        iter([_openai_chunk(content="Texto cortado"), _openai_chunk(finish_reason="length")]),
    )
    metrics: dict = {}

    list(stream_estimation("transcripción", metrics=metrics))

    assert metrics["finish_reason"] == "length"


def test_openai_error_mid_stream_becomes_service_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_provider(monkeypatch, "openai")

    def chunks():
        yield _openai_chunk(content="Texto parcial")
        raise openai.APIError("connection lost", REQUEST, body=None)

    _fake_openai(monkeypatch, chunks())
    received: list[str] = []

    with pytest.raises(LLMServiceError, match="connection lost"):
        for chunk in stream_estimation("transcripción"):
            received.append(chunk)  # noqa: PERF402 - keep the chunks yielded before the error

    assert received == ["Texto parcial"]


def test_anthropic_streams_text_and_fills_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_provider(monkeypatch, "anthropic")
    seen = _fake_anthropic(monkeypatch, ["## Resumen", " del proyecto"], stop_reason="max_tokens")
    metrics: dict = {}

    text = "".join(stream_estimation("transcripción", GenerationOptions(), metrics))

    assert text == "## Resumen del proyecto"
    assert metrics == {
        "provider": "anthropic",
        "model": "claude-real",
        "input_tokens": 321,
        "output_tokens": 12,
        "finish_reason": "max_tokens",
    }
    assert seen["request"]["system"] == system_prompt_for(GenerationOptions())
    assert seen["client"]["timeout"] == llm_service.STREAM_TIMEOUT_S


def test_anthropic_api_error_becomes_service_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_provider(monkeypatch, "anthropic")
    _fake_anthropic(monkeypatch, [], fail=anthropic.APIError("model not found", REQUEST, body=None))

    with pytest.raises(LLMServiceError, match="model not found"):
        list(stream_estimation("transcripción"))


@pytest.mark.parametrize(
    ("transport_error", "message"),
    [
        (httpx2.ReadTimeout("timed out"), "dejó de responder"),
        (httpx2.RemoteProtocolError("peer closed connection"), "se perdió la conexión"),
    ],
)
def test_anthropic_transport_error_mid_stream_becomes_service_error(
    monkeypatch: pytest.MonkeyPatch, transport_error: Exception, message: str
) -> None:
    """The Anthropic SDK lets transport errors escape unwrapped while reading the stream."""
    _use_provider(monkeypatch, "anthropic")

    def texts():
        yield "Texto parcial"
        raise transport_error

    _fake_anthropic(monkeypatch, texts())
    received: list[str] = []

    with pytest.raises(LLMServiceError, match=message):
        for chunk in stream_estimation("transcripción"):
            received.append(chunk)  # noqa: PERF402 - keep the chunks yielded before the error

    assert received == ["Texto parcial"]


@pytest.mark.parametrize(
    "opts",
    [GenerationOptions(preprocessing="two_phase"), GenerationOptions(thinking_budget=1024)],
)
def test_unsupported_options_are_rejected(
    monkeypatch: pytest.MonkeyPatch, opts: GenerationOptions
) -> None:
    _use_provider(monkeypatch, "openai")

    with pytest.raises(ValueError):
        list(stream_estimation("transcripción", opts))
