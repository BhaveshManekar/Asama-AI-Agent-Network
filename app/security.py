"""Small protections for a local demo: CSRF, rate limit, optional API key.

These are the right ideas for production, not a finished production setup.
A public deployment still needs HTTPS, a real identity system, and a shared
rate-limit store. The README says that in plain language.
"""

from __future__ import annotations

import hmac
import secrets
import time
from collections import defaultdict

from flask import jsonify, request, session

from app.errors import AppError


class RateLimiter:
    def __init__(self):
        self._hits: dict[str, list[float]] = defaultdict(list)

    def allow(self, key: str, limit: int, window_seconds: int = 60) -> bool:
        now = time.time()
        recent = [stamp for stamp in self._hits[key] if now - stamp < window_seconds]
        if len(recent) >= limit:
            self._hits[key] = recent
            return False
        recent.append(now)
        self._hits[key] = recent
        return True


def current_csrf() -> str:
    token = session.get("csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["csrf_token"] = token
    return token


def _same(left: str, right: str) -> bool:
    if not isinstance(left, str) or not isinstance(right, str):
        return False
    if len(left) != len(right):
        return False
    return hmac.compare_digest(left, right)


def validate_csrf() -> None:
    expected = session.get("csrf_token", "")
    sent = request.form.get("csrf_token", "")
    if not _same(expected, sent):
        raise AppError("The form expired. Refresh the page and try again.", 400)


def enforce_api_key(settings) -> None:
    """Browser pages stay open. The JSON API can require a key."""
    if not settings.api_key:
        return
    if request.path == "/health" or not request.path.startswith("/api/"):
        return
    sent = request.headers.get("X-API-Key", "")
    if not _same(settings.api_key, sent):
        # compare_digest rejects different lengths, so a missing key lands here.
        raise AppError("Invalid or missing API key.", 401)


def rate_limit_or_response(limiter: RateLimiter, settings):
    if request.path == "/health" or request.path.startswith("/static"):
        return None
    key = request.remote_addr or "local"
    if limiter.allow(key, settings.rate_limit_per_minute):
        return None
    message = "Too many requests. Wait a minute and try again."
    if request.path.startswith("/api/"):
        return jsonify({"error": message}), 429
    return message
