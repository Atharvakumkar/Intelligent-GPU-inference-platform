import pytest
from pydantic import ValidationError

from shared.config import Settings
from shared.schemas import (
    ClassificationResult,
    ComplexityLevel,
    InferenceRequest,
    ModelTier,
    RoutingPreference,
)


def test_inference_request_valid_defaults() -> None:
    req = InferenceRequest(prompt="  What is Kubernetes?  ")
    assert req.prompt == "What is Kubernetes?"
    assert req.max_tokens == 256
    assert req.temperature == 0.3
    assert req.routing_preference == RoutingPreference.BALANCED


def test_inference_request_rejects_blank_prompt() -> None:
    with pytest.raises(ValidationError):
        InferenceRequest(prompt="    ")


def test_inference_request_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        InferenceRequest(prompt="Hello", unexpected_field="malicious")


def test_inference_request_enforces_token_bounds() -> None:
    with pytest.raises(ValidationError):
        InferenceRequest(prompt="Hello", max_tokens=5000)


def test_classification_result_validates_confidence_range() -> None:
    valid = ClassificationResult(
        complexity=ComplexityLevel.SIMPLE,
        recommended_tier=ModelTier.SMALL,
        confidence=0.95,
        reason="Direct factual lookup.",
    )
    assert valid.recommended_tier == ModelTier.SMALL

    with pytest.raises(ValidationError):
        ClassificationResult(
            complexity=ComplexityLevel.COMPLEX,
            recommended_tier=ModelTier.LARGE,
            confidence=1.5,
            reason="Out of range confidence.",
        )


def test_settings_parses_comma_separated_api_keys() -> None:
    settings = Settings(api_keys="key-one, key-two , ,key-three")
    assert settings.api_key_set == {"key-one", "key-two", "key-three"}
