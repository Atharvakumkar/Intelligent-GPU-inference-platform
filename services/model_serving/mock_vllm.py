import asyncio
import os
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage] = Field(..., min_length=1)
    max_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


def create_mock_vllm_app(
    *,
    model_name: str = "Qwen2.5-3B-Instruct-AWQ",
    tier: str = "small",
    latency_ms: float = 20.0,
    force_fail: bool = False,
) -> FastAPI:
    """Create a local OpenAI-compatible mock vLLM server for CPU testing and CI."""
    mock_app = FastAPI(
        title=f"Mock vLLM Server ({tier})",
        version="0.1.0",
    )
    mock_app.state.force_fail = force_fail

    @mock_app.get("/health")
    async def health() -> dict[str, str]:
        if mock_app.state.force_fail:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Simulated GPU pod failure.",
            )
        return {"status": "ok", "tier": tier, "model": model_name}

    @mock_app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": model_name,
                    "object": "model",
                    "owned_by": f"mock-vllm-{tier}",
                }
            ],
        }

    @mock_app.post("/v1/chat/completions")
    async def chat_completions(payload: ChatCompletionRequest) -> dict[str, Any]:
        if mock_app.state.force_fail:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Simulated inference failure on tier '{tier}'.",
            )

        if latency_ms > 0:
            await asyncio.sleep(latency_ms / 1000.0)

        user_prompt = payload.messages[-1].content
        prompt_tokens = max(1, len(user_prompt) // 4)
        completion_text = (
            f"[vllm:{tier} | {model_name}] "
            f"Completed request ({len(user_prompt)} chars, max_tokens={payload.max_tokens})."
        )
        completion_tokens = max(1, len(completion_text) // 4)

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": completion_text,
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    return mock_app


app = create_mock_vllm_app(
    model_name=os.getenv("MOCK_MODEL_NAME", "Qwen2.5-3B-Instruct-AWQ"),
    tier=os.getenv("MOCK_TIER", "small"),
    latency_ms=float(os.getenv("MOCK_LATENCY_MS", "20")),
    force_fail=os.getenv("MOCK_FORCE_FAIL", "false").lower() == "true",
)
