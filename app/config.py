"""Settings come from the environment. Nothing secret lives in the code."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a whole number.") from exc


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number.") from exc


@dataclass(frozen=True)
class Settings:
    app_env: str
    secret_key: str
    mongo_uri: str
    mongo_db: str
    relevance_threshold: float
    vector_top_k: int
    notify_top_n: int
    embedding_model: str
    reranker_model: str
    ollama_base_url: str
    ollama_model: str
    webhook_secret: str
    webhooks_enabled: bool
    allow_local_webhooks: bool
    allow_insecure_webhooks: bool
    api_key: str
    rate_limit_per_minute: int
    feedback_learning_rate: float
    post_ttl_days: int


def load_settings() -> Settings:
    settings = Settings(
        app_env=os.getenv("APP_ENV", "development"),
        secret_key=os.getenv("SECRET_KEY", "dev-only-change-me"),
        mongo_uri=os.getenv("MONGODB_URI", "mongodb://localhost:27017"),
        mongo_db=os.getenv("MONGODB_DB", "asama"),
        relevance_threshold=_float("RELEVANCE_THRESHOLD", 0.75),
        vector_top_k=_int("VECTOR_TOP_K", 50),
        notify_top_n=_int("NOTIFY_TOP_N", 5),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        reranker_model=os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2"),
        webhook_secret=os.getenv("WEBHOOK_SECRET", "dev-webhook-secret"),
        webhooks_enabled=_bool("WEBHOOKS_ENABLED", True),
        allow_local_webhooks=_bool("ALLOW_LOCAL_WEBHOOKS", False),
        allow_insecure_webhooks=_bool("ALLOW_INSECURE_WEBHOOKS", False),
        api_key=os.getenv("ASAMA_API_KEY", "").strip(),
        rate_limit_per_minute=_int("RATE_LIMIT_PER_MINUTE", 120),
        feedback_learning_rate=_float("FEEDBACK_LEARNING_RATE", 0.05),
        post_ttl_days=_int("POST_TTL_DAYS", 30),
    )
    if not 0.0 <= settings.relevance_threshold <= 1.0:
        raise RuntimeError("RELEVANCE_THRESHOLD must be between 0 and 1.")
    if settings.vector_top_k < 1 or settings.notify_top_n < 1:
        raise RuntimeError("VECTOR_TOP_K and NOTIFY_TOP_N must be at least 1.")
    if settings.app_env == "production":
        if settings.secret_key in {"", "dev-only-change-me"}:
            raise RuntimeError("Set SECRET_KEY before production.")
        if settings.webhook_secret in {"", "dev-webhook-secret"}:
            raise RuntimeError("Set WEBHOOK_SECRET before production.")
        if not settings.api_key:
            raise RuntimeError("Set ASAMA_API_KEY before production.")
    return settings
