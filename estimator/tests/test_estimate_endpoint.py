from collections.abc import Iterator
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.context.examples import CANONICAL_EXAMPLES
from app.services import llm_service

WELL_FORMED_MD = CANONICAL_EXAMPLES[0].estimation_markdown

# What each provider reports on a normal end and when it hits max_tokens.
FINISH_REASONS = {
    "openai": {"ok": "stop", "truncated": "length"},
    "anthropic": {"ok": "end_turn", "truncated": "max_tokens"},
}


def _fake_response(provider: str, finish_reason: str) -> dict:
    return {
        "estimation": WELL_FORMED_MD,
        "model": "fake-model",
        "provider": provider,
        "finish_reason": finish_reason,
        "usage": {"input_tokens": 1234, "output_tokens": 567, "total_tokens": 1801},
    }


@pytest.fixture(params=["openai", "anthropic"])
def provider(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Run each test once per provider, whatever LLM_PROVIDER the developer's .env sets."""
    settings = SimpleNamespace(
        LLM_PROVIDER=request.param,
        LLM_MODEL="default-model",
        OPENAI_API_KEY="dummy-key",
        ANTHROPIC_API_KEY="dummy-key",
    )
    monkeypatch.setattr(llm_service, "get_settings", lambda: settings)
    return request.param


@pytest.fixture
def call_log(provider: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict]]:
    """Replace both provider calls with recording fakes. Returns the list of calls made.

    Anthropic calls are recorded in the OpenAI messages format (system first, then
    user), so the tests can check the prompt the same way for both providers.
    """
    calls: list[dict] = []
    reasons = FINISH_REASONS[provider]

    def record(messages: list[dict], model: str, max_tokens: int) -> dict:
        calls.append({"messages": messages, "model": model, "max_tokens": max_tokens})
        # Mirror the real providers: a low max_tokens truncates the answer.
        truncated = max_tokens <= 200
        return _fake_response(provider, reasons["truncated" if truncated else "ok"])

    def fake_openai(messages: list[dict], model: str, max_tokens: int) -> dict:
        assert provider == "openai", "OpenAI was called with LLM_PROVIDER=anthropic"
        return record(messages, model, max_tokens)

    def fake_anthropic(
        system: str, user_message: str, model: str, max_tokens: int, thinking_budget: int | None
    ) -> dict:
        assert provider == "anthropic", "Anthropic was called with LLM_PROVIDER=openai"
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_message},
        ]
        return record(messages, model, max_tokens)

    monkeypatch.setattr(llm_service, "_call_openai", fake_openai)
    monkeypatch.setattr(llm_service, "_call_anthropic", fake_anthropic)
    yield calls


def test_default_request_returns_validation(
    client: TestClient, call_log: list[dict], provider: str
) -> None:
    payload = {"transcription": "We need a small CRM with auth, contacts and roles. MVP six weeks."}
    response = client.post("/api/v1/estimate", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["preprocessing"] == "none"
    assert body["finish_reason"] == FINISH_REASONS[provider]["ok"]
    assert body["validation"] is not None
    assert body["validation"]["score"] == 1.0
    assert body["extracted_requirements"] is None
    assert len(call_log) == 1


def test_two_phase_invokes_llm_twice_and_fills_extracted(
    client: TestClient, call_log: list[dict]
) -> None:
    payload = {
        "transcription": "We need a small CRM with auth, contacts and roles. MVP six weeks.",
        "preprocessing": "two_phase",
    }
    response = client.post("/api/v1/estimate", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["preprocessing"] == "two_phase"
    assert body["extracted_requirements"] is not None
    assert len(call_log) == 2
    # The second call's user message should be the extracted requirements,
    # not the original transcription.
    second_user_msg = call_log[1]["messages"][-1]["content"]
    assert second_user_msg == body["extracted_requirements"]


def test_max_tokens_low_propagates_truncation(
    client: TestClient, call_log: list[dict], provider: str
) -> None:
    payload = {
        "transcription": "We need a small CRM with auth, contacts and roles. MVP six weeks.",
        "max_tokens": 200,
    }
    response = client.post("/api/v1/estimate", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["finish_reason"] == FINISH_REASONS[provider]["truncated"]
    assert body["validation"]["finish_reason_ok"] is False
    assert any("truncated" in m.lower() for m in body["validation"]["issues"])


def test_example_format_json_returns_200(client: TestClient, call_log: list[dict]) -> None:
    payload = {
        "transcription": "We need a small CRM with auth, contacts and roles. MVP six weeks.",
        "example_format": "json",
        "num_examples": 2,
    }
    response = client.post("/api/v1/estimate", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["usage"]["input_tokens"] > 0
    # The system prompt sent to the provider should contain the JSON examples block
    system_msg = call_log[0]["messages"][0]["content"]
    assert "Reference examples (JSON):" in system_msg


def test_model_override_is_passed_to_provider(client: TestClient, call_log: list[dict]) -> None:
    payload = {
        "transcription": "We need a small CRM with auth, contacts and roles. MVP six weeks.",
        "model": "gpt-4o",
    }
    response = client.post("/api/v1/estimate", json=payload)
    assert response.status_code == 200
    assert call_log[0]["model"] == "gpt-4o"


def test_use_examples_false_omits_examples_block(client: TestClient, call_log: list[dict]) -> None:
    payload = {
        "transcription": "We need a small CRM with auth, contacts and roles. MVP six weeks.",
        "use_examples": False,
    }
    response = client.post("/api/v1/estimate", json=payload)
    assert response.status_code == 200
    system_msg = call_log[0]["messages"][0]["content"]
    assert "EXAMPLE 1" not in system_msg
    assert "Reference examples" not in system_msg
