from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "intelligent-gpu-inference-platform"
    app_env: str = "local"
    log_level: str = "INFO"

    # Security & Gateway limits
    api_keys: str = "dev-local-key-change-me"
    rate_limit_requests_per_minute: int = 60
    request_timeout_seconds: float = 30.0

    # Request Classifier settings
    classifier_mode: str = "heuristic"  # "heuristic" or "llm"
    classifier_endpoint_url: str = "http://localhost:8004/v1/chat/completions"
    classifier_model_name: str = "Qwen2.5-1.5B-Instruct"
    classifier_timeout_seconds: float = 2.0

    # Redis settings
    redis_url: str = "redis://localhost:6379/0"
    redis_state_ttl_seconds: int = 3600
    redis_result_ttl_seconds: int = 300
    redis_telemetry_ttl_seconds: int = 60

    # PostgreSQL settings
    postgres_url: str = (
        "postgresql+asyncpg://inference_user:inference_pass@localhost:5432/inference_db"
    )
    postgres_pool_size: int = 5

    # Model Serving (vLLM OpenAI-compatible endpoints)
    vllm_small_url: str = "http://localhost:8001"
    vllm_medium_url: str = "http://localhost:8002"
    vllm_large_url: str = "http://localhost:8003"
    vllm_timeout_seconds: float = 20.0
    vllm_api_key: str = ""

    @property
    def api_key_set(self) -> set[str]:
        """Parse comma-separated API keys into a clean lookup set."""
        return {key.strip() for key in self.api_keys.split(",") if key.strip()}


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
