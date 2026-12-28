from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server settings
    host: str = "127.0.0.1"
    port: int = 8000
    database_path: str = "interview_platform.db"
    db_busy_timeout_ms: int = 5000
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    max_upload_size_mb: int = 10

    @property
    def cors_origins_list(self) -> list[str]:
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        return origins or ["http://localhost:5173", "http://127.0.0.1:5173"]

    # Voice Gateway settings (see CONNECTING_AGENTS.md)
    voice_gateway_http_url: str = "http://127.0.0.1:7860"
    voice_gateway_ws_url: str = "ws://127.0.0.1:7860/ws/agent"
    voice_gateway_agent_id: str = "interview"
    voice_gateway_agent_key: str = "dev-interview-key"
    voice_gateway_admin_key: str = "dev-admin-key-change-me"
    voice_gateway_enabled: bool = True

    # Optional OpenAI-compatible LLM configuration
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    gemini_api_key: str = ""
    google_api_key: str = ""
    gemini_model: str = "gemini-3.1-flash-lite-preview"
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "openai/gpt-oss-20b"
    groq_fallback_model: str = "qwen/qwen3.8-27b"


settings = Settings()
