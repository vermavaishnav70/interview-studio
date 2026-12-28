from __future__ import annotations

import asyncio
import secrets
import time
from functools import lru_cache
from typing import Any

import jwt
from fastapi import Depends, HTTPException, WebSocket
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from backend.config import settings

_bearer_scheme = HTTPBearer(auto_error=False)


class AuthenticatedUser(BaseModel):
    user_id: str
    email: str = ""
    role: str = "authenticated"
    is_admin: bool = False


DEV_LOCAL_USER = AuthenticatedUser(
    user_id="dev-local",
    email="dev@local",
    role="admin",
    is_admin=True,
)


@lru_cache(maxsize=8)
def _get_jwks_client(jwks_url: str) -> jwt.PyJWKClient:
    return jwt.PyJWKClient(jwks_url, timeout=5)


def _decode_jwt_payload(token: str) -> dict[str, Any]:
    try:
        header = jwt.get_unverified_header(token)
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=401,
            detail="Invalid authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    alg = str(header.get("alg") or "")
    audience = settings.supabase_jwt_audience.strip() or None
    decode_options: dict[str, Any] = {"require": ["exp"]}
    decode_kwargs: dict[str, Any] = {"options": decode_options}
    if audience:
        decode_kwargs["audience"] = audience
    else:
        decode_options["verify_aud"] = False

    try:
        if alg == "HS256" and settings.supabase_jwt_secret.strip():
            payload = jwt.decode(
                token,
                settings.supabase_jwt_secret,
                algorithms=["HS256"],
                **decode_kwargs,
            )
        elif alg in {"RS256", "ES256"} and settings.supabase_url.strip():
            jwks_url = f"{settings.supabase_url.rstrip('/')}/auth/v1/.well-known/jwks.json"
            signing_key = _get_jwks_client(jwks_url).get_signing_key_from_jwt(token)
            payload = jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256", "ES256"],
                **decode_kwargs,
            )
        else:
            raise HTTPException(
                status_code=401,
                detail="Authentication verification is not configured",
                headers={"WWW-Authenticate": "Bearer"},
            )
    except HTTPException:
        raise
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=401,
            detail="Authentication token has expired",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=401,
            detail="Invalid authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=401,
            detail="Invalid authentication token payload",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return payload


def verify_supabase_token(token: str) -> AuthenticatedUser:
    cleaned = (token or "").strip()
    if not cleaned:
        raise HTTPException(
            status_code=401,
            detail="Missing authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload = _decode_jwt_payload(cleaned)
    user_id = str(payload.get("sub") or "").strip()
    if not user_id:
        raise HTTPException(
            status_code=401,
            detail="Authentication token missing subject claim",
            headers={"WWW-Authenticate": "Bearer"},
        )

    email = str(payload.get("email") or "")
    role = str(payload.get("role") or "authenticated")
    app_metadata = payload.get("app_metadata")
    app_role = app_metadata.get("role") if isinstance(app_metadata, dict) else None
    is_admin = (app_role == "admin") or (user_id in settings.admin_user_id_set)

    return AuthenticatedUser(
        user_id=user_id,
        email=email,
        role=role,
        is_admin=is_admin,
    )


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> AuthenticatedUser:
    if not settings.auth_enabled:
        return DEV_LOCAL_USER
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=401,
            detail="Missing authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return verify_supabase_token(credentials.credentials)


async def require_admin(
    user: AuthenticatedUser = Depends(get_current_user),
) -> AuthenticatedUser:
    if not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin privileges required")
    return user


_ws_tickets: dict[str, tuple[AuthenticatedUser, str, float]] = {}
_MAX_WS_TICKETS = 4096


def issue_ws_ticket(
    user: AuthenticatedUser,
    interview_id: str,
    ttl_seconds: float = 30.0,
) -> str:
    now = time.monotonic()
    expired = [k for k, (_, _, exp) in _ws_tickets.items() if exp <= now]
    for k in expired:
        _ws_tickets.pop(k, None)
    if len(_ws_tickets) >= _MAX_WS_TICKETS:
        _ws_tickets.pop(next(iter(_ws_tickets)), None)
    ticket = secrets.token_urlsafe(24)
    _ws_tickets[ticket] = (user, interview_id, now + ttl_seconds)
    return ticket


def consume_ws_ticket(ticket: str, interview_id: str) -> AuthenticatedUser | None:
    entry = _ws_tickets.pop(ticket, None)
    if entry is None:
        return None
    user, bound_interview_id, expires_at = entry
    if time.monotonic() > expires_at or bound_interview_id != interview_id:
        return None
    return user


async def authenticate_websocket(
    websocket: WebSocket,
    interview_id: str | None = None,
) -> AuthenticatedUser:
    if not settings.auth_enabled:
        return DEV_LOCAL_USER

    ticket = (websocket.query_params.get("ticket") or "").strip()
    if ticket and interview_id:
        user = consume_ws_ticket(ticket, interview_id)
        if user is not None:
            return user
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired WebSocket ticket",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = (websocket.query_params.get("token") or "").strip()
    if not token:
        auth_header = (websocket.headers.get("authorization") or "").strip()
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()

    if not token:
        raise HTTPException(
            status_code=401,
            detail="Missing authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return await asyncio.to_thread(verify_supabase_token, token)
