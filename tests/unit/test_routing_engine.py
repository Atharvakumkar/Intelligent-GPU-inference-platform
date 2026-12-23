import pytest

from services.routing_engine.circuit_breaker import CircuitState, TierCircuitBreaker
from services.routing_engine.engine import IntelligentRoutingEngine, NoAvailableModelError
from services.routing_engine.models import TierTelemetry
from shared.schemas import (
    ClassificationResult,
    ComplexityLevel,
    ModelTier,
    RoutingPreference,
)


def _healthy_idle_telemetry() -> dict[ModelTier, TierTelemetry]:
    return {
        ModelTier.SMALL: TierTelemetry(
            tier=ModelTier.SMALL,
            healthy=True,
            queue_depth=0,
            gpu_utilization_pct=15.0,
            vram_utilization_pct=30.0,
            p95_latency_ms=150.0,
        ),
        ModelTier.MEDIUM: TierTelemetry(
            tier=ModelTier.MEDIUM,
            healthy=True,
            queue_depth=0,
            gpu_utilization_pct=20.0,
            vram_utilization_pct=35.0,
            p95_latency_ms=400.0,
        ),
        ModelTier.LARGE: TierTelemetry(
            tier=ModelTier.LARGE,
            healthy=True,
            queue_depth=0,
            gpu_utilization_pct=20.0,
            vram_utilization_pct=40.0,
            p95_latency_ms=900.0,
        ),
    }


@pytest.mark.parametrize(
    ("complexity", "expected_tier"),
    [
        (ComplexityLevel.SIMPLE, ModelTier.SMALL),
        (ComplexityLevel.MODERATE, ModelTier.MEDIUM),
        (ComplexityLevel.COMPLEX, ModelTier.LARGE),
    ],
)
def test_routes_by_complexity_when_tiers_are_healthy_and_idle(
    complexity: ComplexityLevel,
    expected_tier: ModelTier,
) -> None:
    engine = IntelligentRoutingEngine()
    classification = ClassificationResult(
        complexity=complexity,
        recommended_tier=expected_tier,
        confidence=0.95,
        reason="Test complexity match.",
    )
    decision = engine.select_model(
        request_id="req_test_1",
        classification=classification,
        telemetry_map=_healthy_idle_telemetry(),
        prompt="Test prompt",
        max_tokens=128,
    )
    assert decision.selected_tier == expected_tier
    assert decision.fallback_used is False
    assert decision.estimated_cost_usd > 0.0


def test_queue_and_gpu_overload_triggers_spillover_to_medium() -> None:
    engine = IntelligentRoutingEngine()
    telemetry = _healthy_idle_telemetry()
    telemetry[ModelTier.SMALL] = TierTelemetry(
        tier=ModelTier.SMALL,
        healthy=True,
        queue_depth=30,
        gpu_utilization_pct=96.0,
        vram_utilization_pct=92.0,
        p95_latency_ms=1200.0,
    )
    classification = ClassificationResult(
        complexity=ComplexityLevel.SIMPLE,
        recommended_tier=ModelTier.SMALL,
        confidence=0.92,
        reason="Simple query.",
    )
    decision = engine.select_model(
        request_id="req_test_2",
        classification=classification,
        telemetry_map=telemetry,
        prompt="What is DNS?",
        max_tokens=64,
    )
    assert decision.selected_tier == ModelTier.MEDIUM
    assert decision.fallback_used is True


def test_low_latency_preference_avoids_slow_tier() -> None:
    engine = IntelligentRoutingEngine()
    telemetry = _healthy_idle_telemetry()
    telemetry[ModelTier.MEDIUM].p95_latency_ms = 2500.0
    telemetry[ModelTier.MEDIUM].queue_depth = 18

    classification = ClassificationResult(
        complexity=ComplexityLevel.MODERATE,
        recommended_tier=ModelTier.MEDIUM,
        confidence=0.88,
        reason="Moderate query.",
    )
    decision = engine.select_model(
        request_id="req_test_3",
        classification=classification,
        telemetry_map=telemetry,
        prompt="Summarize HTTP/2 multiplexing.",
        max_tokens=128,
        preference=RoutingPreference.LOW_LATENCY,
    )
    assert decision.selected_tier == ModelTier.LARGE
    assert decision.fallback_used is True


def test_unhealthy_tier_is_skipped() -> None:
    engine = IntelligentRoutingEngine()
    telemetry = _healthy_idle_telemetry()
    telemetry[ModelTier.LARGE].healthy = False

    classification = ClassificationResult(
        complexity=ComplexityLevel.COMPLEX,
        recommended_tier=ModelTier.LARGE,
        confidence=0.96,
        reason="Complex architectural analysis.",
    )
    decision = engine.select_model(
        request_id="req_test_4",
        classification=classification,
        telemetry_map=telemetry,
        prompt="Design a distributed consensus protocol.",
        max_tokens=512,
    )
    assert decision.selected_tier == ModelTier.MEDIUM
    assert decision.fallback_used is True


def test_circuit_breaker_isolates_failing_tier() -> None:
    breaker = TierCircuitBreaker(failure_threshold=3, recovery_timeout_seconds=60.0)
    engine = IntelligentRoutingEngine(circuit_breaker=breaker)

    assert breaker.record_failure(ModelTier.SMALL) == CircuitState.CLOSED
    assert breaker.record_failure(ModelTier.SMALL) == CircuitState.CLOSED
    assert breaker.record_failure(ModelTier.SMALL) == CircuitState.OPEN

    classification = ClassificationResult(
        complexity=ComplexityLevel.SIMPLE,
        recommended_tier=ModelTier.SMALL,
        confidence=0.99,
        reason="Simple query.",
    )
    decision = engine.select_model(
        request_id="req_test_5",
        classification=classification,
        telemetry_map=_healthy_idle_telemetry(),
        prompt="Define TCP.",
        max_tokens=64,
    )
    assert decision.selected_tier == ModelTier.MEDIUM
    assert decision.fallback_used is True


def test_visited_tiers_prevents_routing_loops_and_raises_when_exhausted() -> None:
    engine = IntelligentRoutingEngine()
    classification = ClassificationResult(
        complexity=ComplexityLevel.MODERATE,
        recommended_tier=ModelTier.MEDIUM,
        confidence=0.90,
        reason="Moderate query.",
    )

    decision = engine.select_model(
        request_id="req_test_6",
        classification=classification,
        telemetry_map=_healthy_idle_telemetry(),
        prompt="Explain Redis pub/sub.",
        max_tokens=128,
        visited_tiers={ModelTier.MEDIUM, ModelTier.LARGE},
    )
    assert decision.selected_tier == ModelTier.SMALL
    assert decision.fallback_used is True

    with pytest.raises(NoAvailableModelError):
        engine.select_model(
            request_id="req_test_7",
            classification=classification,
            telemetry_map=_healthy_idle_telemetry(),
            prompt="Explain Redis pub/sub.",
            max_tokens=128,
            visited_tiers={ModelTier.SMALL, ModelTier.MEDIUM, ModelTier.LARGE},
        )
