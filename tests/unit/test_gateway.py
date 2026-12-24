from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from services.api_gateway import main as gateway_main
from services.api_gateway.security import rate_limiter
from services.routing_engine.models import TierTelemetry
from shared.config import Settings, get_settings
from shared.schemas import ModelTier


def _test_settings() -> Settings:
    return Settings(
        app_env="test",
        api_keys="valid-test-key",
        rate_limit_requests_per_minute=5,
        request_timeout_seconds=5.0,
        classifier_mode="heuristic",
    )


@pytest.fixture(autouse=True)
def override_dependencies() -> Generator[None, None, None]:
    rate_limiter.reset()
    gateway_main.routing_engine.circuit_breaker.reset()
    gateway_main.app.dependency_overrides[get_settings] = _test_settings
    yield
    gateway_main.app.dependency_overrides.clear()
    rate_limiter.reset()
    gateway_main.routing_engine.circuit_breaker.reset()


client = TestClient(gateway_main.app)


def test_health_and_readiness_endpoints() -> None:
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    ready_resp = client.get("/ready")
    assert ready_resp.status_code == 200
    assert ready_resp.json()["status"] == "ready"


def test_infer_rejects_missing_api_key() -> None:
    resp = client.post("/v1/infer", json={"prompt": "Hello"})
    assert resp.status_code == 401


def test_infer_rejects_invalid_api_key() -> None:
    resp = client.post(
        "/v1/infer",
        headers={"Authorization": "Bearer wrong-key"},
        json={"prompt": "Hello"},
    )
    assert resp.status_code == 401


@pytest.mark.parametrize(
    ("prompt", "expected_tier", "expected_model"),
    [
        ("What is the capital of Japan?", "small", "Qwen2.5-3B-Instruct-AWQ"),
        ("Explain how Kubernetes KEDA works.", "medium", "Qwen2.5-7B-Instruct-AWQ"),
        (
            "Design a multi-region distributed architecture with consensus and failover.",
            "large",
            "Qwen2.5-14B-Instruct-AWQ",
        ),
    ],
)
def test_infer_routes_prompts_to_matching_model_tier(
    prompt: str,
    expected_tier: str,
    expected_model: str,
) -> None:
    resp = client.post(
        "/v1/infer",
        headers={"Authorization": "Bearer valid-test-key"},
        json={"prompt": prompt, "max_tokens": 128},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["request_id"].startswith("req_")
    assert resp.headers["X-Request-ID"] == body["request_id"]
    assert resp.headers["X-Selected-Model"] == expected_model
    assert resp.headers["X-Routing-Tier"] == expected_tier
    assert body["metadata"]["selected_tier"] == expected_tier
    assert body["metadata"]["model_name"] == expected_model
    assert body["metadata"]["estimated_cost_usd"] > 0.0


def test_infer_returns_503_when_all_tiers_unhealthy(monkeypatch: pytest.MonkeyPatch) -> None:
    unhealthy = {
        tier: TierTelemetry(tier=tier, healthy=False)
        for tier in (ModelTier.SMALL, ModelTier.MEDIUM, ModelTier.LARGE)
    }
    monkeypatch.setattr(gateway_main, "get_tier_telemetry", lambda: unhealthy)

    resp = client.post(
        "/v1/infer",
        headers={"Authorization": "Bearer valid-test-key"},
        json={"prompt": "What is DNS?"},
    )
    assert resp.status_code == 503


def test_infer_rejects_invalid_payload() -> None:
    resp = client.post(
        "/v1/infer",
        headers={"Authorization": "Bearer valid-test-key"},
        json={"prompt": "   ", "unknown_field": True},
    )
    assert resp.status_code == 422


def test_infer_enforces_rate_limit() -> None:
    headers = {"Authorization": "Bearer valid-test-key"}
    payload = {"prompt": "Ping"}

    for _ in range(5):
        assert client.post("/v1/infer", headers=headers, json=payload).status_code == 200

    sixth = client.post("/v1/infer", headers=headers, json=payload)
    assert sixth.status_code == 429
    assert "Retry-After" in sixth.headers
