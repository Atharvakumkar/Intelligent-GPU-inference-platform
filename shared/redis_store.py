import json
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from redis.asyncio import Redis

from services.routing_engine.models import TierTelemetry
from shared.schemas import ModelTier


class RequestStatus(StrEnum):
    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class RedisStore:
    """Async Redis manager for per-tier queues, request state, results, and GPU telemetry."""

    def __init__(
        self,
        client: Redis,
        state_ttl_seconds: int = 3600,
        result_ttl_seconds: int = 300,
        telemetry_ttl_seconds: int = 60,
    ) -> None:
        self.client = client
        self.state_ttl_seconds = state_ttl_seconds
        self.result_ttl_seconds = result_ttl_seconds
        self.telemetry_ttl_seconds = telemetry_ttl_seconds

    @staticmethod
    def queue_key(tier: ModelTier) -> str:
        return f"queue:tier:{tier.value}"

    @staticmethod
    def state_key(request_id: str) -> str:
        return f"request:state:{request_id}"

    @staticmethod
    def result_key(request_id: str) -> str:
        return f"request:result:{request_id}"

    @staticmethod
    def telemetry_key(tier: ModelTier) -> str:
        return f"telemetry:tier:{tier.value}"

    async def ping(self) -> bool:
        """Verify Redis connectivity."""
        return bool(await self.client.ping())

    async def enqueue_request(
        self,
        request_id: str,
        tier: ModelTier,
        payload: dict[str, Any],
    ) -> int:
        """Push a job onto a tier's FIFO queue and mark request state as QUEUED."""
        job = json.dumps({"request_id": request_id, "tier": tier.value, "payload": payload})
        queue_len = await self.client.rpush(self.queue_key(tier), job)
        await self.set_request_state(
            request_id=request_id,
            status=RequestStatus.QUEUED,
            selected_tier=tier,
        )
        return int(queue_len)

    async def dequeue_request(self, tier: ModelTier) -> dict[str, Any] | None:
        """Pop the next pending job from a tier's FIFO queue (non-blocking)."""
        raw = await self.client.lpop(self.queue_key(tier))
        if raw is None:
            return None
        decoded = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
        return json.loads(decoded)

    async def get_queue_depth(self, tier: ModelTier) -> int:
        """Return the number of pending requests in a single tier queue."""
        return int(await self.client.llen(self.queue_key(tier)))

    async def get_all_queue_depths(self) -> dict[ModelTier, int]:
        """Fetch queue depths for all tiers in a single Redis pipeline round-trip."""
        tiers = (ModelTier.SMALL, ModelTier.MEDIUM, ModelTier.LARGE)
        async with self.client.pipeline(transaction=False) as pipe:
            for tier in tiers:
                pipe.llen(self.queue_key(tier))
            counts = await pipe.execute()
        return {tier: int(count) for tier, count in zip(tiers, counts, strict=True)}

    async def set_request_state(
        self,
        request_id: str,
        status: RequestStatus,
        selected_tier: ModelTier,
        extra: dict[str, str] | None = None,
    ) -> None:
        """Update request lifecycle state in Redis with automatic TTL expiration."""
        mapping: dict[str, str] = {
            "request_id": request_id,
            "status": status.value,
            "selected_tier": selected_tier.value,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        if extra:
            mapping.update(extra)

        key = self.state_key(request_id)
        async with self.client.pipeline(transaction=True) as pipe:
            pipe.hset(key, mapping=mapping)
            pipe.expire(key, self.state_ttl_seconds)
            await pipe.execute()

    async def get_request_state(self, request_id: str) -> dict[str, str] | None:
        """Retrieve current request state hash, or None if missing/expired."""
        raw = await self.client.hgetall(self.state_key(request_id))
        if not raw:
            return None
        return {
            (k.decode("utf-8") if isinstance(k, bytes) else str(k)): (
                v.decode("utf-8") if isinstance(v, bytes) else str(v)
            )
            for k, v in raw.items()
        }

    async def store_temp_result(self, request_id: str, result_payload: dict[str, Any]) -> None:
        """Temporarily store inference output with a short TTL."""
        await self.client.set(
            self.result_key(request_id),
            json.dumps(result_payload),
            ex=self.result_ttl_seconds,
        )

    async def get_temp_result(self, request_id: str) -> dict[str, Any] | None:
        """Retrieve temporarily cached inference output if still present."""
        raw = await self.client.get(self.result_key(request_id))
        if raw is None:
            return None
        decoded = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
        return json.loads(decoded)

    async def update_tier_telemetry(self, telemetry: TierTelemetry) -> None:
        """Cache live GPU/VRAM/latency/health telemetry for a model tier."""
        key = self.telemetry_key(telemetry.tier)
        mapping = {
            "healthy": "1" if telemetry.healthy else "0",
            "gpu_utilization_pct": str(telemetry.gpu_utilization_pct),
            "vram_utilization_pct": str(telemetry.vram_utilization_pct),
            "p95_latency_ms": str(telemetry.p95_latency_ms),
        }
        async with self.client.pipeline(transaction=True) as pipe:
            pipe.hset(key, mapping=mapping)
            pipe.expire(key, self.telemetry_ttl_seconds)
            await pipe.execute()

    async def get_all_tier_telemetry(self) -> dict[ModelTier, TierTelemetry]:
        """Build complete TierTelemetry snapshots combining cached GPU stats and live queues."""
        tiers = (ModelTier.SMALL, ModelTier.MEDIUM, ModelTier.LARGE)
        depths = await self.get_all_queue_depths()

        async with self.client.pipeline(transaction=False) as pipe:
            for tier in tiers:
                pipe.hgetall(self.telemetry_key(tier))
            raw_snapshots = await pipe.execute()

        result: dict[ModelTier, TierTelemetry] = {}
        for tier, raw in zip(tiers, raw_snapshots, strict=True):
            if not raw:
                result[tier] = TierTelemetry(tier=tier, queue_depth=depths[tier])
                continue

            decoded = {
                (k.decode("utf-8") if isinstance(k, bytes) else str(k)): (
                    v.decode("utf-8") if isinstance(v, bytes) else str(v)
                )
                for k, v in raw.items()
            }
            result[tier] = TierTelemetry(
                tier=tier,
                healthy=decoded.get("healthy", "1") == "1",
                queue_depth=depths[tier],
                gpu_utilization_pct=float(decoded.get("gpu_utilization_pct", "0.0")),
                vram_utilization_pct=float(decoded.get("vram_utilization_pct", "0.0")),
                p95_latency_ms=float(decoded.get("p95_latency_ms", "100.0")),
            )

        return result
