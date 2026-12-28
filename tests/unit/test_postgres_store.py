from collections.abc import AsyncIterator

import pytest

from shared.postgres_store import PostgresStore, RequestAuditLog


@pytest.fixture
async def pg_store() -> AsyncIterator[PostgresStore]:
    store = PostgresStore(database_url="sqlite+aiosqlite:///:memory:")
    await store.init_schema()
    yield store
    await store.close()


async def test_postgres_store_ping_and_log_round_trip(pg_store: PostgresStore) -> None:
    assert await pg_store.ping() is True

    saved = await pg_store.log_request(
        request_id="req_pg_1",
        complexity="Simple",
        selected_tier="small",
        model_name="Qwen2.5-3B-Instruct-AWQ",
        routing_preference="balanced",
        fallback_used=False,
        status="COMPLETED",
        prompt_length=28,
        max_tokens=128,
        latency_ms=42.5,
        estimated_cost_usd=0.00002,
        routing_score=0.94,
    )
    assert saved["request_id"] == "req_pg_1"
    assert saved["selected_tier"] == "small"

    fetched = await pg_store.get_request_log("req_pg_1")
    assert fetched is not None
    assert fetched["model_name"] == "Qwen2.5-3B-Instruct-AWQ"
    assert fetched["latency_ms"] == 42.5


def test_audit_schema_does_not_store_raw_prompts() -> None:
    column_names = set(RequestAuditLog.__table__.columns.keys())
    assert "prompt" not in column_names
    assert "output" not in column_names
    assert "prompt_length" in column_names


async def test_get_request_log_returns_none_when_missing(pg_store: PostgresStore) -> None:
    assert await pg_store.get_request_log("req_unknown") is None


async def test_analytics_summary_aggregates_tiers_and_costs(pg_store: PostgresStore) -> None:
    await pg_store.log_request(
        request_id="req_a1",
        complexity="Simple",
        selected_tier="small",
        model_name="Qwen2.5-3B-Instruct-AWQ",
        routing_preference="balanced",
        fallback_used=False,
        status="COMPLETED",
        prompt_length=20,
        max_tokens=64,
        latency_ms=100.0,
        estimated_cost_usd=0.00010,
    )
    await pg_store.log_request(
        request_id="req_a2",
        complexity="Simple",
        selected_tier="medium",
        model_name="Qwen2.5-7B-Instruct-AWQ",
        routing_preference="balanced",
        fallback_used=True,
        status="COMPLETED",
        prompt_length=25,
        max_tokens=128,
        latency_ms=300.0,
        estimated_cost_usd=0.00030,
    )

    summary = await pg_store.get_analytics_summary()
    assert summary["total_requests"] == 2
    assert summary["fallback_count"] == 1
    assert summary["fallback_rate"] == 0.5
    assert summary["avg_latency_ms"] == 200.0
    assert summary["total_estimated_cost_usd"] == 0.0004
    assert summary["by_tier"]["small"]["requests"] == 1
    assert summary["by_tier"]["medium"]["requests"] == 1
