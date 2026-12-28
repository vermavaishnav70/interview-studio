from __future__ import annotations

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Environment & Server settings
    environment: Literal["development", "staging", "production"] = "development"
    host: str = "127.0.0.1"
    port: int = 8000
    database_path: str = "interview_platform.db"
    db_busy_timeout_ms: int = 5000
    log_level: str = "INFO"
    log_format: Literal["text", "json"] = "text"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    max_upload_size_mb: int = 10
    enforce_https: bool = False

    # Supabase Auth & RBAC
    auth_enabled: bool = False
    supabase_url: str = ""
    supabase_anon_key: str = ""
    supabase_jwt_secret: str = ""
    supabase_jwt_audience: str = "authenticated"
    admin_user_ids: str = ""

    # Database & Redis
    database_url: str = ""
    postgres_host: str = ""
    postgres_port: int = 5432
    postgres_user: str = ""
    postgres_password: str = ""
    postgres_db: str = ""
    redis_url: str = ""
    cache_max_entries: int = 500
    cache_ttl_seconds: int = 900

    # Rate Limiting & WebSocket Caps
    rate_limit_enabled: bool = True
    rate_limit_llm_requests: int = 30
    rate_limit_window_seconds: int = 60
    ws_max_connections_per_user: int = 5
    ws_max_connections_global: int = 500
    trusted_proxy_hosts: str = "127.0.0.1,::1,testclient"

    # OpenTelemetry
    otel_enabled: bool = False
    otel_service_name: str = "interview-studio-api"
    otel_exporter_otlp_endpoint: str = ""
    otel_exporter_otlp_headers: str = ""
    otel_exporter_otlp_metrics_headers: str = ""

    @property
    def cors_origins_list(self) -> list[str]:
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        return origins or ["http://localhost:5173", "http://127.0.0.1:5173"]

    @property
    def admin_user_id_set(self) -> set[str]:
        return {uid.strip() for uid in self.admin_user_ids.split(",") if uid.strip()}

    @property
    def effective_database_url(self) -> str:
        url = self.database_url.strip()
        if not url and self.postgres_host.strip():
            built = URL.create(
                drivername="postgresql+asyncpg",
                username=self.postgres_user or None,
                password=self.postgres_password or None,
                host=self.postgres_host.strip(),
                port=self.postgres_port,
                database=self.postgres_db or None,
            )
            return built.render_as_string(hide_password=False)
        if not url:
            return f"sqlite+aiosqlite:///{self.database_path}"
        if url.startswith("postgres://"):
            return "postgresql+asyncpg://" + url[len("postgres://") :]
        if url.startswith("postgresql://"):
            return "postgresql+asyncpg://" + url[len("postgresql://") :]
        return url

    def validate_production_settings(self) -> None:
        """Fail fast on insecure defaults or missing credentials in production."""
        if self.environment != "production":
            return

        errors: list[str] = []
        if self.voice_gateway_enabled and (
            self.voice_gateway_agent_key == "dev-interview-key"
            or self.voice_gateway_admin_key == "dev-admin-key-change-me"
        ):
            errors.append(
                "VOICE_GATEWAY_AGENT_KEY and VOICE_GATEWAY_ADMIN_KEY must not use dev defaults when VOICE_GATEWAY_ENABLED=true in production"
            )
        if self.auth_enabled and not (
            self.supabase_jwt_secret.strip() or self.supabase_url.strip()
        ):
            errors.append(
                "SUPABASE_JWT_SECRET or SUPABASE_URL must be set when AUTH_ENABLED=true in production"
            )
        if self.effective_database_url.startswith("sqlite"):
            errors.append(
                "DATABASE_URL must be configured for a non-SQLite database in production"
            )
        if "*" in self.cors_origins_list:
            errors.append(
                "CORS_ORIGINS must not contain '*' wildcard in production"
            )

        if errors:
            raise ValueError("; ".join(errors))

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
