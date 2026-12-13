"""Webhook checks and HMAC signatures.

Delivery is a real HTTP POST. A 2xx status means the URL answered, not that
a partner company agreed to the offer. Sample URLs on example.com are not
real agents. The UI shows the HTTP result in those words.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import socket
import time
from urllib.parse import urlparse

import requests

from app.errors import AppError


def sign_body(secret: str, timestamp: str, body: bytes) -> str:
    message = timestamp.encode("utf-8") + b"." + body
    return hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()


def verify_signature(secret: str, timestamp: str, body: bytes, header_value: str) -> bool:
    if not header_value.startswith("sha256="):
        return False
    expected = sign_body(secret, timestamp, body)
    provided = header_value.removeprefix("sha256=")
    if len(expected) != len(provided):
        return False
    return hmac.compare_digest(expected, provided)


def _ips_for_host(hostname: str) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    try:
        return [ipaddress.ip_address(hostname)]
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror as exc:
        raise AppError(
            "The webhook host could not be resolved.",
            400,
            {"webhook_url": "Use a public host name that resolves."},
        ) from exc
    found = []
    for info in infos:
        try:
            found.append(ipaddress.ip_address(info[4][0]))
        except ValueError:
            continue
    if not found:
        raise AppError("The webhook host has no usable address.", 400, {"webhook_url": "Invalid host."})
    return found


def _blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return any(
        [
            ip.is_private,
            ip.is_loopback,
            ip.is_link_local,
            ip.is_multicast,
            ip.is_reserved,
            ip.is_unspecified,
        ]
    )


def assert_webhook_allowed(url: str, settings) -> str:
    if not isinstance(url, str):
        raise AppError("webhook_url must be text.", 400, {"webhook_url": "Must be a URL."})
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.username or parsed.password:
        raise AppError("webhook_url must not contain a username or password.", 400, {"webhook_url": "Remove credentials from the URL."})
    if parsed.scheme not in {"https", "http"}:
        raise AppError("webhook_url must start with https://", 400, {"webhook_url": "Use https://"})
    if parsed.scheme == "http" and not settings.allow_insecure_webhooks:
        raise AppError("webhook_url must use https.", 400, {"webhook_url": "Use https://"})
    if not parsed.hostname:
        raise AppError("webhook_url needs a host name.", 400, {"webhook_url": "Missing host."})
    for ip in _ips_for_host(parsed.hostname):
        if _blocked_ip(ip) and not settings.allow_local_webhooks:
            raise AppError(
                "webhook_url must point at a public server. Local and private addresses are blocked.",
                400,
                {"webhook_url": "Use a public https URL."},
            )
    return cleaned


def deliver_webhook(url: str, payload: dict, settings) -> dict:
    if not settings.webhooks_enabled:
        return {
            "delivery_status": "SKIPPED",
            "delivery_error": "Webhook delivery is turned off in the environment.",
        }
    try:
        assert_webhook_allowed(url, settings)
    except AppError as exc:
        return {"delivery_status": "FAILED", "delivery_error": exc.message}
    body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    timestamp = str(int(time.time()))
    signature = sign_body(settings.webhook_secret, timestamp, body)
    headers = {
        "Content-Type": "application/json",
        "X-Asama-Timestamp": timestamp,
        "X-Asama-Signature": f"sha256={signature}",
        "User-Agent": "AsamaWebhook/1.0",
    }
    try:
        # Redirects are off so a public URL cannot bounce the POST at an internal address.
        response = requests.post(
            url,
            data=body,
            headers=headers,
            timeout=3,
            allow_redirects=False,
        )
    except requests.RequestException:
        return {
            "delivery_status": "FAILED",
            "delivery_error": "Could not reach the webhook host.",
        }
    if 200 <= response.status_code < 300:
        return {"delivery_status": "DELIVERED", "delivery_error": None, "http_status": response.status_code}
    return {
        "delivery_status": "FAILED",
        "delivery_error": f"Webhook returned HTTP {response.status_code}.",
        "http_status": response.status_code,
    }
