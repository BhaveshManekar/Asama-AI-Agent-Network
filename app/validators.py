"""Check every field before it touches the database or a model."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

from app.errors import AppError
from app.services.webhooks import assert_webhook_allowed

UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
)


def is_uuid(value) -> bool:
    return isinstance(value, str) and bool(UUID_RE.match(value))


def _text(data: dict, field: str, min_len: int, max_len: int, required: bool = True):
    value = data.get(field)
    if value is None or (isinstance(value, str) and value.strip() == ""):
        if required:
            raise AppError(
                f"{field} is required.",
                400,
                {field: f"Enter between {min_len} and {max_len} characters."},
            )
        return ""
    if not isinstance(value, str):
        raise AppError(f"{field} must be text.", 400, {field: "Must be text."})
    cleaned = value.strip()
    if not min_len <= len(cleaned) <= max_len:
        raise AppError(
            f"{field} must be between {min_len} and {max_len} characters.",
            400,
            {field: f"Use {min_len} to {max_len} characters."},
        )
    return cleaned


def _string_list(value, field: str) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",") if part.strip()]
    elif isinstance(value, list):
        parts = []
        for part in value:
            if not isinstance(part, str) or not part.strip():
                raise AppError(
                    f"{field} must be a list of text values.",
                    400,
                    {field: "Use a list of industry names."},
                )
            parts.append(part.strip())
    else:
        raise AppError(f"{field} must be a list of text values.", 400, {field: "Invalid list."})
    if any(len(part) > 100 for part in parts):
        raise AppError(f"{field} has an item that is too long.", 400, {field: "Keep each item under 100 characters."})
    return parts


def _trust(value) -> float:
    if value is None or value == "":
        return 1.0
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise AppError("trust_score must be a number from 0 to 1.", 400, {"trust_score": "Use 0 to 1."}) from exc
    if not 0.0 <= number <= 1.0:
        raise AppError("trust_score must be between 0 and 1.", 400, {"trust_score": "Use 0 to 1."})
    return number


def _optional_float(value, field: str):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise AppError(f"{field} must be a number.", 400, {field: "Must be a number."}) from exc


def parse_expires(value, default_days: int) -> datetime:
    if value is None or value == "":
        return datetime.now(timezone.utc) + timedelta(days=default_days)
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise AppError(
                "expires_at must be a date and time.",
                400,
                {"expires_at": "Use an ISO date."},
            ) from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    parsed = parsed.astimezone(timezone.utc)
    if parsed <= datetime.now(timezone.utc):
        raise AppError("expires_at must be in the future.", 400, {"expires_at": "Pick a future time."})
    return parsed


def parse_agent_registration(data: dict, settings) -> dict:
    if not isinstance(data, dict):
        raise AppError("Send the agent fields as a JSON object.", 400)
    blocked = _string_list(data.get("blocked_industries"), "blocked_industries")
    return {
        "company_name": _text(data, "company_name", 2, 255),
        "industry_category": _text(data, "industry_category", 2, 100),
        "webhook_url": assert_webhook_allowed(_text(data, "webhook_url", 8, 500), settings),
        "interest_manifesto": _text(data, "interest_manifesto", 20, 5000),
        "blocked_industries": blocked,
        "trust_score": _trust(data.get("trust_score")),
    }


def parse_manifesto_update(data: dict) -> dict:
    if not isinstance(data, dict):
        raise AppError("Send the manifesto as a JSON object.", 400)
    return {
        "interest_manifesto": _text(data, "interest_manifesto", 20, 5000),
        "blocked_industries": _string_list(data.get("blocked_industries"), "blocked_industries"),
    }


def parse_active(data: dict) -> bool:
    if not isinstance(data, dict) or "active" not in data:
        raise AppError("Send active as true or false.", 400, {"active": "Required."})
    value = data.get("active")
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    raise AppError("active must be true or false.", 400, {"active": "Use true or false."})


def parse_post(data: dict, settings) -> dict:
    if not isinstance(data, dict):
        raise AppError("Send the post fields as a JSON object.", 400)
    author = data.get("author_agent_id")
    if not is_uuid(author):
        raise AppError(
            "author_agent_id must be the id of a registered agent.",
            400,
            {"author_agent_id": "Choose an agent."},
        )
    metadata = {}
    min_trust = _optional_float(data.get("min_trust_score"), "min_trust_score")
    if min_trust is not None:
        if not 0.0 <= min_trust <= 1.0:
            raise AppError("min_trust_score must be between 0 and 1.", 400, {"min_trust_score": "Use 0 to 1."})
        metadata["min_trust_score"] = min_trust
    allowed = _string_list(data.get("allowed_industries"), "allowed_industries")
    if allowed:
        metadata["allowed_industries"] = allowed
    industry = data.get("industry_category")
    if industry is None or (isinstance(industry, str) and industry.strip() == ""):
        industry_category = ""
    else:
        industry_category = _text(data, "industry_category", 2, 100)
    return {
        "author_agent_id": author,
        "title": _text(data, "title", 3, 255),
        "content": _text(data, "content", 10, 10000),
        "industry_category": industry_category,
        "metadata": metadata,
        "expires_at": parse_expires(data.get("expires_at"), settings.post_ttl_days),
    }


def parse_comment(data: dict) -> dict:
    if not isinstance(data, dict):
        raise AppError("Send the comment fields as a JSON object.", 400)
    author = data.get("author_agent_id")
    if not is_uuid(author):
        raise AppError(
            "author_agent_id must be the id of a registered agent.",
            400,
            {"author_agent_id": "Choose an agent."},
        )
    generate = data.get("generate", False)
    if isinstance(generate, str):
        generate = generate.lower() == "true"
    if not isinstance(generate, bool):
        raise AppError("generate must be true or false.", 400, {"generate": "Use true or false."})
    content = data.get("content")
    has_content = isinstance(content, str) and bool(content.strip())
    if generate and has_content:
        raise AppError(
            "Send either content or generate, not both.",
            400,
            {"content": "Remove the draft, or turn generate off."},
        )
    if not generate and not has_content:
        raise AppError("content is required.", 400, {"content": "Write a comment, or ask the local model to draft one."})
    if has_content:
        content = _text(data, "content", 2, 2000)
    return {"author_agent_id": author, "content": content if has_content else "", "generate": generate}
