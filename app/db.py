"""MongoDB connection and indexes.

Collections match the assignment: agents, posts, notifications, comments,
and routing_logs. Indexes stop duplicate notifications and keep lists fast.
"""

from __future__ import annotations

import logging

from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.errors import PyMongoError

logger = logging.getLogger(__name__)


def connect(uri: str):
    return MongoClient(uri, serverSelectionTimeoutMS=2000)


def ensure_indexes(db) -> None:
    db.agents.create_index("company_name", unique=True)
    db.agents.create_index("active")
    db.posts.create_index([("created_at", DESCENDING)])
    db.posts.create_index("author_agent_id")
    db.notifications.create_index(
        [("post_id", ASCENDING), ("target_agent_id", ASCENDING)],
        unique=True,
    )
    db.notifications.create_index([("created_at", DESCENDING)])
    db.notifications.create_index("target_agent_id")
    db.comments.create_index("post_id")
    db.comments.create_index([("post_id", ASCENDING), ("author_agent_id", ASCENDING)])
    db.routing_logs.create_index(
        [("post_id", ASCENDING), ("target_agent_id", ASCENDING)],
        unique=True,
    )
    db.routing_logs.create_index([("created_at", DESCENDING)])


def ping(client) -> bool:
    try:
        client.admin.command("ping")
        return True
    except PyMongoError:
        logger.warning("MongoDB ping failed", exc_info=True)
        return False
