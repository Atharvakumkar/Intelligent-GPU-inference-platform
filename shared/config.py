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

    @property
    def api_key_set(self) -> set[str]:
        """Parse comma-separated API keys into a clean lookup set."""
        return {key.strip() for key in self.api_keys.split(",") if key.strip()}


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
