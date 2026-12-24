import fakeredis.aioredis
import pytest

from services.routing_engine.models import TierTelemetry
from shared.redis_store import RedisStore, RequestStatus
from shared.schemas import ModelTier


@pytest.fixture
async def redis_store() -> RedisStore:
    fake_client = fakeredis.aioredis.FakeRedis()
    store = RedisStore(client=fake_client)
    yield store
    await fake_client.aclose()


async def test_enqueue_dequeue_and_state_tracking(redis_store: RedisStore) -> None:
    depth = await redis_store.enqueue_request(
        request_id="req_r1",
        tier=ModelTier.SMALL,
        payload={"max_tokens": 64},
    )
    assert depth == 1
    assert await redis_store.get_queue_depth(ModelTier.SMALL) == 1

    state = await redis_store.get_request_state("req_r1")
    assert state is not None
    assert state["status"] == RequestStatus.QUEUED.value
    assert state["selected_tier"] == "small"

    job = await redis_store.dequeue_request(ModelTier.SMALL)
    assert job is not None
    assert job["request_id"] == "req_r1"
    assert await redis_store.get_queue_depth(ModelTier.SMALL) == 0


async def test_get_all_queue_depths(redis_store: RedisStore) -> None:
    await redis_store.enqueue_request("req_a", ModelTier.SMALL, {})
    await redis_store.enqueue_request("req_b", ModelTier.SMALL, {})
    await redis_store.enqueue_request("req_c", ModelTier.LARGE, {})

    depths = await redis_store.get_all_queue_depths()
    assert depths == {
        ModelTier.SMALL: 2,
        ModelTier.MEDIUM: 0,
        ModelTier.LARGE: 1,
    }


async def test_temp_result_storage_round_trip(redis_store: RedisStore) -> None:
    await redis_store.store_temp_result("req_res_1", {"output": "Paris", "tier": "small"})
    cached = await redis_store.get_temp_result("req_res_1")
    assert cached == {"output": "Paris", "tier": "small"}
    assert await redis_store.get_temp_result("req_missing") is None


async def test_telemetry_cache_merges_with_live_queue_depth(redis_store: RedisStore) -> None:
    await redis_store.enqueue_request("req_q1", ModelTier.MEDIUM, {})
    await redis_store.enqueue_request("req_q2", ModelTier.MEDIUM, {})

    await redis_store.update_tier_telemetry(
        TierTelemetry(
            tier=ModelTier.MEDIUM,
            healthy=True,
            queue_depth=0,
            gpu_utilization_pct=78.5,
            vram_utilization_pct=81.0,
            p95_latency_ms=620.0,
        )
    )

    snapshots = await redis_store.get_all_tier_telemetry()
    med = snapshots[ModelTier.MEDIUM]
    assert med.healthy is True
    assert med.queue_depth == 2
    assert med.gpu_utilization_pct == 78.5
    assert med.vram_utilization_pct == 81.0
    assert med.p95_latency_ms == 620.0
