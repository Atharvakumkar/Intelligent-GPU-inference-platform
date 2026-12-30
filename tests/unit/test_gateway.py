from collections.abc import AsyncIterator

import fakeredis.aioredis
import httpx
import pytest
from fastapi import FastAPI

from services.api_gateway import main as gateway_main
from services.api_gateway.security import rate_limiter
from services.model_serving.mock_vllm import create_mock_vllm_app
from services.model_serving.vllm_client import VLLMClient
from services.routing_engine.models import TierTelemetry
from shared.config import Settings, get_settings
from shared.postgres_store import PostgresStore
from shared.redis_store import RedisStore
from shared.schemas import ModelTier


class MultiTierTransport(httpx.AsyncBaseTransport):
    """Routes in-process HTTP calls by origin to each tier's mock vLLM ASGI app."""

    def __init__(self, transports: dict[str, httpx.ASGITransport]) -> None:
        self._transports = transports

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        origin = f"{request.url.scheme}://{request.url.host}:{request.url.port}"
        return await self._transports[origin].handle_async_request(request)


def _test_settings() -> Settings:
    return Settings(
        app_env="test",
        api_keys="valid-test-key",
        rate_limit_requests_per_minute=10,
        request_timeout_seconds=5.0,
        classifier_mode="heuristic",
        vllm_small_url="http://localhost:8001",
        vllm_medium_url="http://localhost:8002",
        vllm_large_url="http://localhost:8003",
    )


@pytest.fixture
async def test_redis_store() -> AsyncIterator[RedisStore]:
    fake_client = fakeredis.aioredis.FakeRedis()
    store = RedisStore(client=fake_client)
    yield store
    await fake_client.aclose()


@pytest.fixture
async def test_postgres_store() -> AsyncIterator[PostgresStore]:
    store = PostgresStore(database_url="sqlite+aiosqlite:///:memory:")
    await store.init_schema()
    yield store
    await store.close()


@pytest.fixture
def mock_vllm_apps() -> dict[ModelTier, FastAPI]:
    return {
        ModelTier.SMALL: create_mock_vllm_app(
            model_name="Qwen2.5-3B-Instruct-AWQ",
            tier="small",
            latency_ms=0.0,
        ),
        ModelTier.MEDIUM: create_mock_vllm_app(
            model_name="Qwen2.5-7B-Instruct-AWQ",
            tier="medium",
            latency_ms=0.0,
        ),
        ModelTier.LARGE: create_mock_vllm_app(
            model_name="Qwen2.5-14B-Instruct-AWQ",
            tier="large",
            latency_ms=0.0,
        ),
    }


@pytest.fixture
async def api_client(
    test_redis_store: RedisStore,
    test_postgres_store: PostgresStore,
    mock_vllm_apps: dict[ModelTier, FastAPI],
) -> AsyncIterator[httpx.AsyncClient]:
    rate_limiter.reset()
    gateway_main.routing_engine.circuit_breaker.reset()

    multi_transport = MultiTierTransport(
        {
            "http://localhost:8001": httpx.ASGITransport(app=mock_vllm_apps[ModelTier.SMALL]),
            "http://localhost:8002": httpx.ASGITransport(app=mock_vllm_apps[ModelTier.MEDIUM]),
            "http://localhost:8003": httpx.ASGITransport(app=mock_vllm_apps[ModelTier.LARGE]),
        }
    )
    async with httpx.AsyncClient(transport=multi_transport) as backend_http:
        vllm_client = VLLMClient(timeout_seconds=5.0, http_client=backend_http)

        gateway_main.app.dependency_overrides[get_settings] = _test_settings
        gateway_main.app.dependency_overrides[gateway_main.get_redis_store] = (
            lambda: test_redis_store
        )
        gateway_main.app.dependency_overrides[gateway_main.get_postgres_store] = (
            lambda: test_postgres_store
        )
        gateway_main.app.dependency_overrides[gateway_main.get_vllm_client] = (
            lambda: vllm_client
        )

        transport = httpx.ASGITransport(app=gateway_main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client

        gateway_main.app.dependency_overrides.clear()
        rate_limiter.reset()
        gateway_main.routing_engine.circuit_breaker.reset()


async def test_health_and_readiness_endpoints(api_client: httpx.AsyncClient) -> None:
    health_resp = await api_client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    ready_resp = await api_client.get("/ready")
    assert ready_resp.status_code == 200
    assert ready_resp.json()["status"] == "ready"


async def test_infer_rejects_missing_api_key(api_client: httpx.AsyncClient) -> None:
    resp = await api_client.post("/v1/infer", json={"prompt": "Hello"})
    assert resp.status_code == 401


async def test_infer_rejects_invalid_api_key(api_client: httpx.AsyncClient) -> None:
    resp = await api_client.post(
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
async def test_infer_routes_and_persists_state_and_audit(
    api_client: httpx.AsyncClient,
    prompt: str,
    expected_tier: str,
    expected_model: str,
) -> None:
    headers = {"Authorization": "Bearer valid-test-key"}
    resp = await api_client.post(
        "/v1/infer",
        headers=headers,
        json={"prompt": prompt, "max_tokens": 128},
    )
    assert resp.status_code == 200
    body = resp.json()
    request_id = body["request_id"]
    assert request_id.startswith("req_")
    assert f"vllm:{expected_tier}" in body["output"]
    assert resp.headers["X-Request-ID"] == request_id
    assert resp.headers["X-Selected-Model"] == expected_model
    assert resp.headers["X-Routing-Tier"] == expected_tier
    assert body["metadata"]["selected_tier"] == expected_tier

    status_resp = await api_client.get(f"/v1/requests/{request_id}", headers=headers)
    assert status_resp.status_code == 200
    status_body = status_resp.json()
    assert status_body["state"]["status"] == "COMPLETED"
    assert status_body["state"]["selected_tier"] == expected_tier
    assert status_body["result"]["output"] == body["output"]

    audit_resp = await api_client.get(f"/v1/audit/{request_id}", headers=headers)
    assert audit_resp.status_code == 200
    audit_body = audit_resp.json()
    assert audit_body["request_id"] == request_id
    assert audit_body["selected_tier"] == expected_tier
    assert audit_body["model_name"] == expected_model
    assert audit_body["status"] == "COMPLETED"
    assert "prompt" not in audit_body


async def test_analytics_summary_reflects_inferred_requests(
    api_client: httpx.AsyncClient,
) -> None:
    headers = {"Authorization": "Bearer valid-test-key"}
    await api_client.post(
        "/v1/infer",
        headers=headers,
        json={"prompt": "What is DNS?", "max_tokens": 64},
    )
    await api_client.post(
        "/v1/infer",
        headers=headers,
        json={"prompt": "Explain how Kubernetes KEDA works.", "max_tokens": 128},
    )

    summary_resp = await api_client.get("/v1/analytics/summary", headers=headers)
    assert summary_resp.status_code == 200
    summary = summary_resp.json()
    assert summary["total_requests"] == 2
    assert summary["by_tier"]["small"]["requests"] == 1
    assert summary["by_tier"]["medium"]["requests"] == 1
    assert summary["total_estimated_cost_usd"] > 0.0


async def test_infer_respects_live_redis_telemetry_overload(
    api_client: httpx.AsyncClient,
    test_redis_store: RedisStore,
) -> None:
    await test_redis_store.update_tier_telemetry(
        TierTelemetry(
            tier=ModelTier.SMALL,
            healthy=True,
            queue_depth=0,
            gpu_utilization_pct=96.0,
            vram_utilization_pct=92.0,
            p95_latency_ms=1500.0,
        )
    )
    resp = await api_client.post(
        "/v1/infer",
        headers={"Authorization": "Bearer valid-test-key"},
        json={"prompt": "What is DNS?", "max_tokens": 64},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["metadata"]["selected_tier"] == "medium"
    assert body["metadata"]["fallback_used"] is True


async def test_infer_falls_back_to_medium_when_small_vllm_fails(
    api_client: httpx.AsyncClient,
    mock_vllm_apps: dict[ModelTier, FastAPI],
) -> None:
    mock_vllm_apps[ModelTier.SMALL].state.force_fail = True
    headers = {"Authorization": "Bearer valid-test-key"}

    resp = await api_client.post(
        "/v1/infer",
        headers=headers,
        json={"prompt": "What is DNS?", "max_tokens": 64},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "vllm:medium" in body["output"]
    assert body["metadata"]["selected_tier"] == "medium"
    assert body["metadata"]["fallback_used"] is True

    audit_resp = await api_client.get(f"/v1/audit/{body['request_id']}", headers=headers)
    assert audit_resp.status_code == 200
    audit = audit_resp.json()
    assert audit["fallback_used"] is True
    assert audit["selected_tier"] == "medium"
    assert audit["status"] == "COMPLETED"


async def test_infer_returns_503_when_all_attempted_vllm_tiers_fail(
    api_client: httpx.AsyncClient,
    mock_vllm_apps: dict[ModelTier, FastAPI],
    test_postgres_store: PostgresStore,
) -> None:
    for tier_app in mock_vllm_apps.values():
        tier_app.state.force_fail = True

    resp = await api_client.post(
        "/v1/infer",
        headers={"Authorization": "Bearer valid-test-key"},
        json={"prompt": "What is DNS?", "max_tokens": 64},
    )
    assert resp.status_code == 503

    summary = await test_postgres_store.get_analytics_summary()
    assert summary["total_requests"] == 1
    assert summary["fallback_count"] == 1


async def test_infer_returns_503_when_all_tiers_unhealthy_in_redis(
    api_client: httpx.AsyncClient,
    test_redis_store: RedisStore,
    test_postgres_store: PostgresStore,
) -> None:
    for tier in (ModelTier.SMALL, ModelTier.MEDIUM, ModelTier.LARGE):
        await test_redis_store.update_tier_telemetry(
            TierTelemetry(tier=tier, healthy=False)
        )

    resp = await api_client.post(
        "/v1/infer",
        headers={"Authorization": "Bearer valid-test-key"},
        json={"prompt": "What is DNS?"},
    )
    assert resp.status_code == 503

    summary = await test_postgres_store.get_analytics_summary()
    assert summary["total_requests"] == 1


async def test_lookup_endpoints_return_404_for_unknown_id(
    api_client: httpx.AsyncClient,
) -> None:
    headers = {"Authorization": "Bearer valid-test-key"}
    req_resp = await api_client.get("/v1/requests/req_doesnotexist", headers=headers)
    assert req_resp.status_code == 404

    audit_resp = await api_client.get("/v1/audit/req_doesnotexist", headers=headers)
    assert audit_resp.status_code == 404


async def test_infer_rejects_invalid_payload(api_client: httpx.AsyncClient) -> None:
    resp = await api_client.post(
        "/v1/infer",
        headers={"Authorization": "Bearer valid-test-key"},
        json={"prompt": "   ", "unknown_field": True},
    )
    assert resp.status_code == 422


async def test_infer_enforces_rate_limit(api_client: httpx.AsyncClient) -> None:
    headers = {"Authorization": "Bearer valid-test-key"}
    payload = {"prompt": "Ping"}

    for _ in range(10):
        resp = await api_client.post("/v1/infer", headers=headers, json=payload)
        assert resp.status_code == 200

    eleventh = await api_client.post("/v1/infer", headers=headers, json=payload)
    assert eleventh.status_code == 429
    assert "Retry-After" in eleventh.headers
