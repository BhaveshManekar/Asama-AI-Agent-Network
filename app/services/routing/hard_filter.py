"""Stage 1. Plain rules, no machine learning.

An agent is eligible only when every guardrail passes. The order matches
the way we explain it: inactive, the author, blocked industries, then
metadata such as trust and an allowed-industry list.
"""


def apply_hard_filter(agents: list[dict], post: dict) -> tuple[list[dict], dict]:
    counts = {
        "seen": 0,
        "inactive": 0,
        "author": 0,
        "blocked_industry": 0,
        "low_trust": 0,
        "industry_not_allowed": 0,
        "missing_embedding": 0,
        "eligible": 0,
    }
    author_id = str(post.get("author_agent_id", ""))
    industry = (post.get("industry_category") or "").strip()
    metadata = post.get("metadata") or {}
    min_trust = metadata.get("min_trust_score")
    allowed = metadata.get("allowed_industries") or []
    eligible = []

    for agent in agents:
        counts["seen"] += 1
        if not agent.get("active", False):
            counts["inactive"] += 1
            continue
        if str(agent.get("_id")) == author_id:
            counts["author"] += 1
            continue
        blocked = agent.get("blocked_industries") or []
        if not isinstance(blocked, list):
            blocked = []
        if industry and industry in blocked:
            counts["blocked_industry"] += 1
            continue
        if min_trust is not None and float(agent.get("trust_score", 0)) < float(min_trust):
            counts["low_trust"] += 1
            continue
        if allowed and agent.get("industry_category") not in allowed:
            counts["industry_not_allowed"] += 1
            continue
        embedding = agent.get("interest_embedding")
        if not isinstance(embedding, list) or not embedding:
            counts["missing_embedding"] += 1
            continue
        counts["eligible"] += 1
        eligible.append(agent)
    return eligible, counts
