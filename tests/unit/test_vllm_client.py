import httpx
import pytest

from services.model_serving.mock_vllm import create_mock_vllm_app
from services.model_serving.vllm_client import VLLMClient, VLLMClientError


async def test_vllm_client_generates_completion_from_mock_server() -> None:
    mock_app = create_mock_vllm_app(
        model_name="Qwen2.5-7B-Instruct-AWQ",
        tier="medium",
        latency_ms=0.0,
    )
    transport = httpx.ASGITransport(app=mock_app)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = VLLMClient(http_client=http_client)
        assert await client.check_health("http://mock-medium") is True

        output = await client.generate(
            request_id="req_vllm_1",
            endpoint_url="http://mock-medium",
            model_name="Qwen2.5-7B-Instruct-AWQ",
            prompt="Explain vLLM PagedAttention.",
            max_tokens=128,
            temperature=0.2,
        )

    assert "vllm:medium" in output
    assert "Qwen2.5-7B-Instruct-AWQ" in output


async def test_mock_vllm_exposes_openai_models_endpoint() -> None:
    mock_app = create_mock_vllm_app(
        model_name="Qwen2.5-14B-Instruct-AWQ",
        tier="large",
        latency_ms=0.0,
    )
    transport = httpx.ASGITransport(app=mock_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://mock-large") as client:
        resp = await client.get("/v1/models")
        assert resp.status_code == 200
        body = resp.json()
        assert body["object"] == "list"
        assert body["data"][0]["id"] == "Qwen2.5-14B-Instruct-AWQ"


async def test_vllm_client_raises_on_503_and_reports_unhealthy() -> None:
    failing_app = create_mock_vllm_app(
        model_name="Qwen2.5-3B-Instruct-AWQ",
        tier="small",
        latency_ms=0.0,
        force_fail=True,
    )
    transport = httpx.ASGITransport(app=failing_app)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = VLLMClient(http_client=http_client)
        assert await client.check_health("http://mock-small") is False

        with pytest.raises(VLLMClientError, match="HTTP 503"):
            await client.generate(
                request_id="req_vllm_2",
                endpoint_url="http://mock-small",
                model_name="Qwen2.5-3B-Instruct-AWQ",
                prompt="Ping",
                max_tokens=32,
                temperature=0.0,
            )


async def test_vllm_client_raises_on_timeout() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Backend timed out.")

    transport = httpx.MockTransport(timeout_handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = VLLMClient(timeout_seconds=1.0, http_client=http_client)
        with pytest.raises(VLLMClientError, match="timed out"):
            await client.generate(
                request_id="req_vllm_3",
                endpoint_url="http://mock-small",
                model_name="Qwen2.5-3B-Instruct-AWQ",
                prompt="Ping",
                max_tokens=32,
                temperature=0.0,
            )


async def test_vllm_client_raises_on_malformed_response() -> None:
    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=200, json={"unexpected": True})

    transport = httpx.MockTransport(bad_json_handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = VLLMClient(http_client=http_client)
        with pytest.raises(VLLMClientError, match="Invalid response"):
            await client.generate(
                request_id="req_vllm_4",
                endpoint_url="http://mock-small",
                model_name="Qwen2.5-3B-Instruct-AWQ",
                prompt="Ping",
                max_tokens=32,
                temperature=0.0,
            )
