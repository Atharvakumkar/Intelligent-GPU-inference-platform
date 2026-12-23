import logging

from services.routing_engine.circuit_breaker import TierCircuitBreaker
from services.routing_engine.models import (
    ModelTierConfig,
    RoutingDecision,
    TierTelemetry,
    default_tier_configs,
)
from shared.schemas import ClassificationResult, ModelTier, RoutingPreference

logger = logging.getLogger("routing_engine")


class NoAvailableModelError(RuntimeError):
    """Raised when no healthy, unvisited model tier is available to serve a request."""


WEIGHT_PROFILES: dict[RoutingPreference, dict[str, float]] = {
    RoutingPreference.BALANCED: {
        "complexity": 0.35,
        "queue": 0.20,
        "gpu": 0.20,
        "latency": 0.15,
        "cost": 0.10,
    },
    RoutingPreference.COST_OPTIMIZED: {
        "complexity": 0.30,
        "queue": 0.15,
        "gpu": 0.15,
        "latency": 0.10,
        "cost": 0.30,
    },
    RoutingPreference.LOW_LATENCY: {
        "complexity": 0.25,
        "queue": 0.25,
        "gpu": 0.20,
        "latency": 0.25,
        "cost": 0.05,
    },
}


class IntelligentRoutingEngine:
    """Multi-factor routing engine evaluating complexity, queue, GPU, latency, cost, and health."""

    def __init__(
        self,
        tier_configs: dict[ModelTier, ModelTierConfig] | None = None,
        circuit_breaker: TierCircuitBreaker | None = None,
    ) -> None:
        self.tier_configs = tier_configs or default_tier_configs()
        self.circuit_breaker = circuit_breaker or TierCircuitBreaker()
        self._max_cost_rate = max(
            cfg.cost_per_1k_tokens_usd for cfg in self.tier_configs.values()
        )

    @staticmethod
    def estimate_tokens(prompt: str, max_tokens: int) -> int:
        """Rough token estimate (~4 chars per token) plus expected output budget."""
        prompt_tokens = max(1, len(prompt) // 4)
        return prompt_tokens + max_tokens

    def estimate_cost_usd(self, tier: ModelTier, total_tokens: int) -> float:
        """Estimate request infrastructure cost in USD for a given tier."""
        cfg = self.tier_configs[tier]
        return round((total_tokens / 1000.0) * cfg.cost_per_1k_tokens_usd, 6)

    @staticmethod
    def _score_complexity_fit(candidate_rank: int, target_rank: int) -> float:
        diff = candidate_rank - target_rank
        if diff == 0:
            return 1.0
        if diff == 1:
            return 0.70  # Spillover upward (safe quality preservation)
        if diff == 2:
            return 0.45  # Two tiers upward (high cost overhead)
        if diff == -1:
            return 0.35  # One tier downward (emergency fallback only)
        return 0.10      # Two tiers downward (last resort)

    @staticmethod
    def _score_queue(queue_depth: int, max_queue_depth: int) -> float:
        ratio = queue_depth / max(1, max_queue_depth)
        return max(0.0, 1.0 - min(ratio, 1.0))

    @staticmethod
    def _score_gpu(gpu_util_pct: float, vram_util_pct: float) -> float:
        gpu_headroom = max(0.0, 1.0 - (gpu_util_pct / 100.0))
        vram_headroom = max(0.0, 1.0 - (vram_util_pct / 100.0))
        score = (0.40 * gpu_headroom) + (0.60 * vram_headroom)
        if vram_util_pct >= 85.0:
            score *= 0.40  # Steep penalty near VRAM OOM / KV-cache eviction zone
        return max(0.0, min(1.0, score))

    @staticmethod
    def _score_latency(p95_latency_ms: float, target_p95_ms: float) -> float:
        if p95_latency_ms <= target_p95_ms:
            return 1.0
        overage_ratio = (p95_latency_ms - target_p95_ms) / max(1.0, target_p95_ms)
        return max(0.0, 1.0 - min(overage_ratio, 1.0))

    def _score_cost(self, cost_per_1k_usd: float) -> float:
        relative = cost_per_1k_usd / max(1e-9, self._max_cost_rate)
        return max(0.0, 1.0 - relative + 0.15) if relative < 1.0 else 0.15

    def _compute_tier_score(
        self,
        cfg: ModelTierConfig,
        telemetry: TierTelemetry,
        target_rank: int,
        preference: RoutingPreference,
    ) -> float:
        weights = WEIGHT_PROFILES[preference]
        complexity_s = self._score_complexity_fit(cfg.capability_rank, target_rank)
        queue_s = self._score_queue(telemetry.queue_depth, cfg.max_queue_depth)
        gpu_s = self._score_gpu(telemetry.gpu_utilization_pct, telemetry.vram_utilization_pct)
        latency_s = self._score_latency(telemetry.p95_latency_ms, cfg.target_p95_latency_ms)
        cost_s = min(1.0, self._score_cost(cfg.cost_per_1k_tokens_usd))

        composite = (
            weights["complexity"] * complexity_s
            + weights["queue"] * queue_s
            + weights["gpu"] * gpu_s
            + weights["latency"] * latency_s
            + weights["cost"] * cost_s
        )
        return round(max(0.0, min(1.0, composite)), 4)

    def select_model(
        self,
        request_id: str,
        classification: ClassificationResult,
        telemetry_map: dict[ModelTier, TierTelemetry],
        prompt: str,
        max_tokens: int,
        preference: RoutingPreference = RoutingPreference.BALANCED,
        visited_tiers: set[ModelTier] | None = None,
    ) -> RoutingDecision:
        """Select the highest-scoring healthy, unvisited model tier for a request."""
        excluded = visited_tiers or set()
        preferred_tier = classification.recommended_tier
        target_rank = self.tier_configs[preferred_tier].capability_rank
        total_tokens = self.estimate_tokens(prompt, max_tokens)

        candidate_scores: dict[ModelTier, float] = {}

        for tier, cfg in self.tier_configs.items():
            if tier in excluded:
                continue
            if not self.circuit_breaker.is_available(tier):
                continue

            telemetry = telemetry_map.get(tier, TierTelemetry(tier=tier))
            if not telemetry.healthy:
                continue

            candidate_scores[tier] = self._compute_tier_score(
                cfg=cfg,
                telemetry=telemetry,
                target_rank=target_rank,
                preference=preference,
            )

        if not candidate_scores:
            logger.error(
                "No healthy or unvisited model tiers available",
                extra={
                    "request_id": request_id,
                    "context": {"excluded_tiers": [t.value for t in excluded]},
                },
            )
            raise NoAvailableModelError("All eligible model tiers are unavailable or exhausted.")

        selected_tier = max(
            candidate_scores,
            key=lambda t: (candidate_scores[t], -self.tier_configs[t].capability_rank),
        )
        selected_cfg = self.tier_configs[selected_tier]
        fallback_used = (selected_tier != preferred_tier) or bool(excluded)
        estimated_cost = self.estimate_cost_usd(selected_tier, total_tokens)

        reason = (
            f"Matched preferred tier '{preferred_tier.value}'."
            if not fallback_used
            else (
                f"Fallback from '{preferred_tier.value}' to '{selected_tier.value}' "
                f"based on live health/load/cost scoring."
            )
        )

        decision = RoutingDecision(
            selected_tier=selected_tier,
            model_name=selected_cfg.model_name,
            endpoint_url=selected_cfg.endpoint_url,
            complexity=classification.complexity,
            score=candidate_scores[selected_tier],
            fallback_used=fallback_used,
            estimated_cost_usd=estimated_cost,
            candidate_scores={t.value: s for t, s in candidate_scores.items()},
            reason=reason,
        )

        logger.info(
            "Routing decision finalized",
            extra={
                "request_id": request_id,
                "context": {
                    "preferred_tier": preferred_tier.value,
                    "selected_tier": selected_tier.value,
                    "fallback_used": fallback_used,
                    "score": decision.score,
                    "candidate_scores": decision.candidate_scores,
                },
            },
        )
        return decision
