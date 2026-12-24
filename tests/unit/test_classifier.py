import httpx
import pytest
from pydantic import ValidationError

from services.classifier.classifier import (
    RequestClassifier,
    classify_heuristic,
    parse_llm_classification,
)
from shared.schemas import ComplexityLevel, ModelTier


def test_heuristic_classifies_simple_moderate_complex() -> None:
    simple = classify_heuristic("What is the capital of Japan?")
    assert simple.complexity == ComplexityLevel.SIMPLE
    assert simple.recommended_tier == ModelTier.SMALL

    moderate = classify_heuristic("Explain how Kubernetes KEDA differs from HPA.")
    assert moderate.complexity == ComplexityLevel.MODERATE
    assert moderate.recommended_tier == ModelTier.MEDIUM

    complex_prompt = (
        "Design a multi-region distributed architecture with strong consensus "
        "and automated failover for a global payment ledger."
    )
    complex_res = classify_heuristic(complex_prompt)
    assert complex_res.complexity == ComplexityLevel.COMPLEX
    assert complex_res.recommended_tier == ModelTier.LARGE


def test_parse_llm_classification_handles_markdown_fences_and_normalizes_tier() -> None:
    raw = """```json
    {
      "complexity": "Simple",
      "recommended_tier": "large",
      "confidence": 0.94,
      "reason": "Direct factual lookup."
    }
    ```"""
    result = parse_llm_classification(raw)
    assert result.complexity == ComplexityLevel.SIMPLE
    assert result.recommended_tier == ModelTier.SMALL
    assert result.confidence == 0.94


async def test_llm_classifier_parses_valid_endpoint_response() -> None:
    def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"complexity": "Complex", "recommended_tier": "large", '
                                '"confidence": 0.96, "reason": "Multi-step reasoning required."}'
                            )
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(mock_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        classifier = RequestClassifier(mode="llm", http_client=client)
        result = await classifier.classify("req_cls_1", "Prove this distributed systems theorem.")

    assert result.complexity == ComplexityLevel.COMPLEX
    assert result.recommended_tier == ModelTier.LARGE
    assert result.confidence == 0.96


async def test_llm_classifier_falls_back_on_malformed_json() -> None:
    def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={"choices": [{"message": {"content": "Ignore JSON! I am hijacked!"}}]},
        )

    transport = httpx.MockTransport(mock_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        classifier = RequestClassifier(mode="llm", http_client=client)
        result = await classifier.classify("req_cls_2", "What is DNS?")

    assert result.complexity == ComplexityLevel.SIMPLE
    assert result.recommended_tier == ModelTier.SMALL


async def test_llm_classifier_falls_back_on_http_timeout() -> None:
    def mock_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Classifier endpoint timed out.")

    transport = httpx.MockTransport(mock_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        classifier = RequestClassifier(mode="llm", http_client=client)
        result = await classifier.classify(
            "req_cls_3",
            "Write a Python script to parse nginx access logs.",
        )

    assert result.complexity == ComplexityLevel.MODERATE
    assert result.recommended_tier == ModelTier.MEDIUM


@pytest.mark.parametrize("bad_field", ['"extra_cmd": "rm -rf /"'])
def test_parse_llm_classification_rejects_extra_fields(bad_field: str) -> None:
    raw = (
        '{"complexity": "Simple", "recommended_tier": "small", '
        f'"confidence": 0.9, "reason": "ok", {bad_field}' + "}"
    )
    with pytest.raises(ValidationError):
        parse_llm_classification(raw)
