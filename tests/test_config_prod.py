from __future__ import annotations

import pytest

from backend.config import Settings


def _make_settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def _valid_prod_overrides() -> dict:
    return {
        "environment": "production",
        "voice_gateway_enabled": True,
        "voice_gateway_agent_key": "prod-agent-secret-key",
        "voice_gateway_admin_key": "prod-admin-secret-key",
        "auth_enabled": True,
        "supabase_jwt_secret": "prod-supabase-jwt-secret",
        "database_url": "postgresql://user:pass@db.example.com:5432/interview",
        "cors_origins": "https://app.example.com",
    }


def test_default_production_related_settings() -> None:
    cfg = _make_settings()
    assert cfg.environment == "development"
    assert cfg.auth_enabled is False
    assert cfg.supabase_jwt_audience == "authenticated"
    assert cfg.database_url == ""
    assert cfg.redis_url == ""
    assert cfg.cache_max_entries == 500
    assert cfg.cache_ttl_seconds == 900
    assert cfg.rate_limit_enabled is True
    assert cfg.rate_limit_llm_requests == 30
    assert cfg.rate_limit_window_seconds == 60
    assert cfg.ws_max_connections_per_user == 5
    assert cfg.ws_max_connections_global == 500
    assert cfg.otel_enabled is False
    assert cfg.otel_service_name == "interview-studio-api"
    assert cfg.otel_exporter_otlp_endpoint == ""
    assert cfg.log_format == "text"
    assert cfg.enforce_https is False


def test_effective_database_url_normalization() -> None:
    assert (
        _make_settings(database_path="custom.db", database_url="").effective_database_url
        == "sqlite+aiosqlite:///custom.db"
    )
    assert (
        _make_settings(database_url="   ").effective_database_url
        == "sqlite+aiosqlite:///interview_platform.db"
    )
    assert (
        _make_settings(
            database_url="postgres://user:pass@host:5432/dbname"
        ).effective_database_url
        == "postgresql+asyncpg://user:pass@host:5432/dbname"
    )
    assert (
        _make_settings(
            database_url="postgresql://user:pass@host:5432/dbname"
        ).effective_database_url
        == "postgresql+asyncpg://user:pass@host:5432/dbname"
    )
    assert (
        _make_settings(
            database_url="postgresql+asyncpg://user:pass@host:5432/dbname"
        ).effective_database_url
        == "postgresql+asyncpg://user:pass@host:5432/dbname"
    )


def test_admin_user_id_set_parsing() -> None:
    assert _make_settings(admin_user_ids="").admin_user_id_set == set()
    assert _make_settings(admin_user_ids=" ,  , ").admin_user_id_set == set()
    assert _make_settings(
        admin_user_ids="user-1, user-2 ,user-3,user-1"
    ).admin_user_id_set == {"user-1", "user-2", "user-3"}


@pytest.mark.parametrize("env", ["development", "staging"])
def test_validate_production_settings_skips_non_production(env: str) -> None:
    cfg = _make_settings(
        environment=env,
        auth_enabled=True,
        supabase_jwt_secret="",
        supabase_url="",
        database_url="",
        cors_origins="*",
    )
    cfg.validate_production_settings()


def test_validate_production_settings_passes_with_valid_jwt_secret() -> None:
    cfg = _make_settings(**_valid_prod_overrides())
    cfg.validate_production_settings()


def test_validate_production_settings_passes_with_supabase_url_only() -> None:
    overrides = _valid_prod_overrides()
    overrides["supabase_jwt_secret"] = ""
    overrides["supabase_url"] = "https://project.supabase.co"
    cfg = _make_settings(**overrides)
    cfg.validate_production_settings()


def test_validate_production_settings_passes_when_auth_and_gateway_disabled() -> None:
    cfg = _make_settings(
        environment="production",
        voice_gateway_enabled=False,
        auth_enabled=False,
        database_url="postgresql+asyncpg://user:pass@db.example.com:5432/interview",
        cors_origins="https://app.example.com",
    )
    cfg.validate_production_settings()


def test_validate_production_settings_fails_on_default_gateway_agent_key() -> None:
    overrides = _valid_prod_overrides()
    overrides["voice_gateway_agent_key"] = "dev-interview-key"
    cfg = _make_settings(**overrides)
    with pytest.raises(ValueError, match="VOICE_GATEWAY"):
        cfg.validate_production_settings()


def test_validate_production_settings_fails_on_default_gateway_admin_key() -> None:
    overrides = _valid_prod_overrides()
    overrides["voice_gateway_admin_key"] = "dev-admin-key-change-me"
    cfg = _make_settings(**overrides)
    with pytest.raises(ValueError, match="VOICE_GATEWAY"):
        cfg.validate_production_settings()


def test_validate_production_settings_fails_on_missing_supabase_auth_config() -> None:
    overrides = _valid_prod_overrides()
    overrides["auth_enabled"] = True
    overrides["supabase_jwt_secret"] = "   "
    overrides["supabase_url"] = ""
    cfg = _make_settings(**overrides)
    with pytest.raises(ValueError, match="SUPABASE"):
        cfg.validate_production_settings()


@pytest.mark.parametrize(
    "bad_db_url",
    [
        "",
        "   ",
        "sqlite+aiosqlite:///prod.db",
        "sqlite:///prod.db",
    ],
)
def test_validate_production_settings_fails_on_missing_or_sqlite_database_url(
    bad_db_url: str,
) -> None:
    overrides = _valid_prod_overrides()
    overrides["database_url"] = bad_db_url
    cfg = _make_settings(**overrides)
    with pytest.raises(ValueError, match="DATABASE_URL"):
        cfg.validate_production_settings()


@pytest.mark.parametrize("bad_cors", ["*", "https://app.example.com, *"])
def test_validate_production_settings_fails_on_wildcard_cors(bad_cors: str) -> None:
    overrides = _valid_prod_overrides()
    overrides["cors_origins"] = bad_cors
    cfg = _make_settings(**overrides)
    with pytest.raises(ValueError, match="CORS_ORIGINS"):
        cfg.validate_production_settings()
