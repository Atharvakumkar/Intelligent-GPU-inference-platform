from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from services.api_gateway.main import app
from services.api_gateway.security import rate_limiter
from shared.config import Settings, get_settings


def _test_settings() -> Settings:
    return Settings(
        app_env="test",
        api_keys="valid-test-key",
        rate_limit_requests_per_minute=2,
        request_timeout_seconds=5.0,
    )


@pytest.fixture(autouse=True)
def override_dependencies() -> Generator[None, None, None]:
    rate_limiter.reset()
    app.dependency_overrides[get_settings] = _test_settings
    yield
    app.dependency_overrides.clear()
    rate_limiter.reset()


client = TestClient(app)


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


def test_infer_succeeds_with_valid_key_and_headers() -> None:
    resp = client.post(
        "/v1/infer",
        headers={"Authorization": "Bearer valid-test-key"},
        json={"prompt": "Explain Kubernetes pods.", "max_tokens": 128},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["request_id"].startswith("req_")
    assert resp.headers["X-Request-ID"] == body["request_id"]
    assert resp.headers["X-Selected-Model"] == "stub-medium-placeholder"
    assert body["metadata"]["selected_tier"] == "medium"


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

    assert client.post("/v1/infer", headers=headers, json=payload).status_code == 200
    assert client.post("/v1/infer", headers=headers, json=payload).status_code == 200

    third = client.post("/v1/infer", headers=headers, json=payload)
    assert third.status_code == 429
    assert "Retry-After" in third.headers
