"""Tie the three stages together, then store logs and notifications."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

from pymongo.errors import DuplicateKeyError

from app.services.routing.hard_filter import apply_hard_filter
from app.services.routing.select import select_notifications
from app.services.routing.text import agent_text, post_text
from app.services.routing.vector_search import NumpyCosineIndex

logger = logging.getLogger(__name__)


def _now():
    return datetime.now(timezone.utc)


def build_routing_decision(post: dict, agents: list[dict], reranker, settings, index=None) -> dict:
    """Run stage 1, stage 2, and stage 3. This function does not write to MongoDB."""
    index = index or NumpyCosineIndex()
    eligible, stage1 = apply_hard_filter(agents, post)
    candidates = index.search(
        post["embedding"],
        eligible,
        settings.vector_top_k,
    )
    documents = [agent_text(item["agent"]) for item in candidates]
    pair_scores = reranker.score_pairs(post_text(post), documents)
    if len(pair_scores) != len(candidates):
        raise RuntimeError("The reranker returned a different number of scores than candidates.")
    scored = []
    for item, pair in zip(candidates, pair_scores):
        scored.append(
            {
                "agent": item["agent"],
                "vector_score": item["vector_score"],
                "rerank_raw": float(pair["raw"]),
                "rerank_score": float(pair["normalized"]),
            }
        )
    decisions = select_notifications(
        scored,
        settings.relevance_threshold,
        settings.notify_top_n,
    )
    above = sum(1 for item in decisions if item["rerank_score"] >= settings.relevance_threshold)
    notified = [item for item in decisions if item["status"] == "NOTIFIED"]
    summary = {
        "stage1": stage1,
        "stage2_candidates": len(candidates),
        "stage3_above_threshold": above,
        "notified_count": len(notified),
        "threshold": settings.relevance_threshold,
        "top_k": settings.vector_top_k,
        "top_n": settings.notify_top_n,
        "embedding_model": getattr(reranker, "embedding_model", None),
        "reranker_model": getattr(reranker, "name", "reranker"),
        "vector_index": getattr(index, "name", "numpy-cosine"),
    }
    return {"summary": summary, "decisions": decisions}


def public_results(decisions: list[dict]) -> list[dict]:
    return [
        {
            "agent_id": item["agent"]["_id"],
            "company_name": item["agent"].get("company_name", ""),
            "industry_category": item["agent"].get("industry_category", ""),
            "vector_score": item["vector_score"],
            "rerank_score": item["rerank_score"],
            "rerank_raw": round(float(item.get("rerank_raw", 0.0)), 4),
            "status": item["status"],
        }
        for item in decisions
    ]


def persist_routing(db, post: dict, decisions: list[dict], settings, deliver) -> list[dict]:
    """Store one routing log per scored candidate and one notification per pick.

    The unique index on (post_id, target_agent_id) makes a second run a no-op
    for agents we already recorded.
    """
    notifications = []
    for item in decisions:
        agent = item["agent"]
        log = {
            "_id": str(uuid.uuid4()),
            "post_id": post["_id"],
            "target_agent_id": agent["_id"],
            "vector_score": item["vector_score"],
            "rerank_score": item["rerank_score"],
            "rerank_raw": round(float(item.get("rerank_raw", 0.0)), 4),
            "status": item["status"],
            "created_at": _now(),
        }
        try:
            db.routing_logs.insert_one(log)
        except DuplicateKeyError:
            logger.info("Routing log already exists for %s", agent.get("company_name"))
            continue
        if item["status"] != "NOTIFIED":
            continue
        notification = {
            "_id": str(uuid.uuid4()),
            "post_id": post["_id"],
            "target_agent_id": agent["_id"],
            "vector_score": item["vector_score"],
            "rerank_score": item["rerank_score"],
            "status": "NOTIFIED",
            "delivery_status": "SKIPPED",
            "delivery_error": None,
            "feedback_applied": False,
            "created_at": _now(),
        }
        try:
            db.notifications.insert_one(notification)
        except DuplicateKeyError:
            continue
        payload = {
            "event": "post.notified",
            "post_id": post["_id"],
            "title": post.get("title", ""),
            "content": post.get("content", ""),
            "industry_category": post.get("industry_category", ""),
            "author_agent_id": post.get("author_agent_id"),
            "target_agent_id": agent["_id"],
            "vector_score": item["vector_score"],
            "rerank_score": item["rerank_score"],
        }
        delivery = deliver(agent.get("webhook_url", ""), payload, settings)
        notification["delivery_status"] = delivery.get("delivery_status", "FAILED")
        notification["delivery_error"] = delivery.get("delivery_error")
        db.notifications.update_one(
            {"_id": notification["_id"]},
            {
                "$set": {
                    "delivery_status": notification["delivery_status"],
                    "delivery_error": notification["delivery_error"],
                }
            },
        )
        notifications.append(notification)
    return notifications
