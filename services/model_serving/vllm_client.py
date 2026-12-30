import logging
from typing import Any

import httpx

logger = logging.getLogger("vllm_client")


class VLLMClientError(RuntimeError):
    """Raised when a vLLM backend fails, times out, or returns an invalid payload."""


class VLLMClient:
    """Async OpenAI-compatible HTTP client for vLLM model serving pods."""

    def __init__(
        self,
        timeout_seconds: float = 20.0,
        api_key: str = "",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.api_key = api_key.strip()
        self._external_client = http_client

    def _build_headers(self, request_id: str) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "X-Request-ID": request_id,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def generate(
        self,
        *,
        request_id: str,
        endpoint_url: str,
        model_name: str,
        prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        """Send a chat completion request to a vLLM OpenAI-compatible endpoint."""
        url = f"{endpoint_url.rstrip('/')}/v1/chat/completions"
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        headers = self._build_headers(request_id)

        try:
            if self._external_client is not None:
                response = await self._external_client.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=self.timeout_seconds,
                )
            else:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                    response = await client.post(url, json=payload, headers=headers)

            response.raise_for_status()
            body = response.json()
            content = body["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise VLLMClientError("vLLM returned an empty completion content.")
            return content
        except VLLMClientError:
            raise
        except httpx.TimeoutException as exc:
            logger.warning(
                "vLLM request timed out",
                extra={
                    "request_id": request_id,
                    "context": {"endpoint_url": endpoint_url, "model_name": model_name},
                },
            )
            raise VLLMClientError(f"vLLM endpoint '{endpoint_url}' timed out.") from exc
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            logger.warning(
                "vLLM returned HTTP error",
                extra={
                    "request_id": request_id,
                    "context": {
                        "endpoint_url": endpoint_url,
                        "status_code": status_code,
                    },
                },
            )
            raise VLLMClientError(
                f"vLLM endpoint '{endpoint_url}' returned HTTP {status_code}."
            ) from exc
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise VLLMClientError(
                f"Invalid response or transport error from '{endpoint_url}': {exc}"
            ) from exc

    async def check_health(self, endpoint_url: str) -> bool:
        """Check whether a vLLM server's /health endpoint returns HTTP 200."""
        url = f"{endpoint_url.rstrip('/')}/health"
        try:
            if self._external_client is not None:
                response = await self._external_client.get(url, timeout=3.0)
            else:
                async with httpx.AsyncClient(timeout=3.0) as client:
                    response = await client.get(url)
            return response.status_code == 200
        except httpx.HTTPError:
            return False
