import json
import logging
import socket

import httpx
import pytest

from desk.config import Settings
from desk.llm import LLM, LLMError, LLMUnavailable
from my_project.agents import ProjectOrchestrator
from my_project.env import ProjectEnv
from my_project.scenarios import ALL_SCENARIOS
from my_project.tools import build_registry


MESSAGES = [{"role": "user", "content": "Synthetic diagnostic prompt."}]


def client_for(handler, **kwargs):
    return LLM(
        Settings(base_url="https://gateway.test", api_key="test-secret"),
        transport=httpx.MockTransport(handler), cache=False, **kwargs,
    )


def test_gateway_logs_retry_and_recovery_without_bodies_or_credentials(caplog):
    replies = iter([
        httpx.Response(429, headers={"Retry-After": "2"}, json={"error": "private response"}),
        httpx.Response(200, json={"content": [{"type": "text", "text": "OK"}]}),
    ])
    waits = []
    client = client_for(lambda request: next(replies), sleep=waits.append)

    with caplog.at_level(logging.INFO, logger="desk.llm.gateway"):
        assert client.chat(MESSAGES).text == "OK"

    audit = [json.loads(record.getMessage()) for record in caplog.records if record.name == "desk.llm.gateway"]
    assert [event["event"] for event in audit] == ["http_attempt", "retry_scheduled", "http_attempt"]
    assert [event["http_status"] for event in audit] == [429, 429, 200]
    assert "elapsed_s" in audit[0] and "elapsed_s" in audit[2]
    assert audit[1]["retry_after_s"] == audit[1]["wait_s"] == 2
    assert waits == [2]
    assert all(value not in caplog.text for value in ("test-secret", "private response", "diagnostic prompt"))


def test_gateway_preserves_transport_cause_and_attempt_count():
    def failed_lookup(request):
        raise httpx.ConnectError("private connection context", request=request) from socket.gaierror()

    client = client_for(failed_lookup, max_retries=1, sleep=lambda delay: None)
    with pytest.raises(LLMUnavailable) as raised:
        client.chat(MESSAGES)

    assert raised.value.gateway_details == {
        "http_status": None, "transport_error": "ConnectError", "transport_cause": "dns",
        "retry_after_s": None, "attempts": 2,
    }
    assert "private connection context" not in str(raised.value)


def test_authentication_error_is_not_retried_and_is_in_the_episode_trace():
    requests = []

    def unauthorized(request):
        requests.append(request)
        return httpx.Response(401, json={"error": "private auth response"})

    client = client_for(unauthorized, max_retries=4)
    with pytest.raises(LLMError, match="HTTP 401"):
        client.chat(MESSAGES)

    result = ProjectOrchestrator().run_episode(
        ProjectEnv(), build_registry(), client, ALL_SCENARIOS["s02"],
    ).to_trace_record()
    assert len(requests) == 2  # One for the direct call, one for the episode.
    assert result["fallback_triggered"]
    assert result["gateway_failures"] == [{
        "role": "technical", "round": 1, "call": 1, "error_type": "LLMError",
        "http_status": 401, "transport_error": None, "transport_cause": None,
        "retry_after_s": None, "attempts": 1,
    }]
