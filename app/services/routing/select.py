"""Stage 3 selection.

The reranker has already scored every stage-2 candidate. This function only
applies the rule: normalized score >= threshold, and at most top_n agents.
"""


def select_notifications(scored: list[dict], threshold: float, top_n: int) -> list[dict]:
    ordered = sorted(
        scored,
        key=lambda item: (
            -item["rerank_score"],
            -item["vector_score"],
            item["agent"].get("company_name", ""),
        ),
    )
    chosen = 0
    decided = []
    for item in ordered:
        score = round(float(item["rerank_score"]), 4)
        copy = dict(item)
        copy["rerank_score"] = score
        copy["vector_score"] = round(float(item["vector_score"]), 4)
        if score >= threshold and chosen < top_n:
            copy["status"] = "NOTIFIED"
            chosen += 1
        elif score < threshold:
            copy["status"] = "BELOW_THRESHOLD"
        else:
            copy["status"] = "ABOVE_THRESHOLD_NOT_SELECTED"
        decided.append(copy)
    return decided
