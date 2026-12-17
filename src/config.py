"""Configuration settings for PostMortemOS."""

from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Gemini LLM
    gemini_api_key: Optional[str] = None
    gemini_model: str = "gemini-2.5-flash"
    gemini_reasoning_model: str = "gemini-2.5-pro"

    # Hindsight memory
    hindsight_api_url: str = "https://api.hindsight.vectorize.io"
    hindsight_api_key: Optional[str] = None
    hindsight_bank_prefix: str = "postmortemos"

    # Band AI Desktop
    band_agent_id: Optional[str] = None
    band_api_key: Optional[str] = None
    band_ws_url: Optional[str] = None
    band_rest_url: Optional[str] = None

    # Runtime
    enable_offline_mirror: bool = False
    app_host: str = "127.0.0.1"
    app_port: int = 8000

    @property
    def has_gemini(self) -> bool:
        return bool(self.gemini_api_key and not self.gemini_api_key.startswith("your-"))

    @property
    def has_hindsight_cloud_key(self) -> bool:
        return bool(self.hindsight_api_key and not self.hindsight_api_key.startswith("your-"))

    @property
    def is_local_hindsight(self) -> bool:
        return "localhost" in self.hindsight_api_url or "127.0.0.1" in self.hindsight_api_url

    @property
    def has_band_credentials(self) -> bool:
        return bool(self.band_agent_id and self.band_api_key)


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
