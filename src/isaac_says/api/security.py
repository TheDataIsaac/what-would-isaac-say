"""Protects the API: the admin key check, the per-visitor rate limit and the daily cap."""

import ipaddress
import secrets
from datetime import UTC, datetime

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader

from isaac_says.api.deps import Resources, get_resources
from isaac_says.api.limiter import SlidingWindowLimiter

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def require_admin(
    api_key: str | None = Depends(_api_key_header),
    resources: Resources = Depends(get_resources),
) -> None:
    """Allow the request only if it has the right admin key."""
    expected = resources.settings.admin_api_key
    if expected is None:
        # With no key set, the admin endpoints stay switched off.
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Admin access is not configured.")
    # compare_digest takes the same time however many characters match, so timing cannot leak the key.
    # Encode to UTF-8 bytes so non-ASCII header values return 401 instead of raising TypeError.
    if api_key is None or not secrets.compare_digest(
        api_key.encode("utf-8"), expected.get_secret_value().encode("utf-8")
    ):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid API key.")


def normalize_client_ip(raw: str) -> str:
    """Collapse IPv6 addresses to their /64 prefix and unwrap IPv4-mapped IPv6 addresses."""
    value = raw.strip()
    if not value:
        return "unknown"
    try:
        addr = ipaddress.ip_address(value)
    except ValueError:
        return value[:64]
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            return str(addr.ipv4_mapped)
        return str(ipaddress.IPv6Network(f"{addr}/64", strict=False))
    return str(addr)


def client_address(request: Request, resources: Resources) -> str:
    """The visitor's address: from the proxy's header if we trust it, otherwise the direct caller."""
    raw = ""
    if resources.settings.trust_client_ip_header:
        headers = getattr(request, "headers", None)
        forwarded = headers.get("x-real-ip") if headers is not None else None
        if forwarded:
            raw = forwarded.strip()
    if not raw:
        client = getattr(request, "client", None)
        raw = client.host if client else "unknown"
    return normalize_client_ip(raw)


async def rate_limit(request: Request, resources: Resources = Depends(get_resources)) -> None:
    client = client_address(request, resources)
    wait = resources.limiter.check(client)
    if wait > 0:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Too many requests. Please slow down.",
            headers={"Retry-After": str(int(wait) + 1)},
        )


async def admin_rate_limit(request: Request, resources: Resources = Depends(get_resources)) -> None:
    """Rate-limit /admin/* with its own allowance so admin polling never blocks chat."""
    limiter = getattr(resources, "admin_limiter", None)
    if limiter is None:
        limiter = SlidingWindowLimiter(resources.settings.admin_rate_limit_per_minute)
        resources.admin_limiter = limiter
    client = client_address(request, resources)
    wait = limiter.check(client)
    if wait > 0:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Too many admin requests. Please slow down.",
            headers={"Retry-After": str(int(wait) + 1)},
        )


async def daily_limit(resources: Resources, request: Request | None = None) -> None:
    """Count this chat turn against the per-visitor and global daily caps.

    The turn is counted before the agent runs, not after the reply, so a turn that errors or that
    the visitor cuts off still uses up a place. The chat routes call this inside the handler, not
    as a dependency, so a request with an invalid body (422) does not use up a place.
    """
    global_limit = resources.settings.daily_question_limit
    per_ip_limit = resources.settings.max_daily_turns_per_ip
    if global_limit == 0 and per_ip_limit == 0:
        return
    today = datetime.now(UTC).date().isoformat()
    client = client_address(request, resources) if request is not None else None
    outcome = await resources.repo.reserve_turn_status(
        today, global_limit, client=client, client_limit=per_ip_limit
    )
    if outcome == "client_limit":
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "You have reached your question limit for today. Please come back tomorrow.",
        )
    if outcome == "global_limit":
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "The assistant has reached its question limit for today. Please come back tomorrow.",
        )
