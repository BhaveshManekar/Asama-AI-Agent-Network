"""The words we embed and the words we rerank are the same words.

If search used only the manifesto and the reranker also saw the company name,
the two stages would be judging different texts.
"""


def agent_text(agent: dict) -> str:
    return (
        f"{agent.get('company_name', '').strip()}. "
        f"Industry: {agent.get('industry_category', '').strip()}. "
        f"Interests: {agent.get('interest_manifesto', '').strip()}"
    )


def post_text(post: dict) -> str:
    return (
        f"{post.get('title', '').strip()}\n"
        f"{post.get('content', '').strip()}\n"
        f"Industry: {post.get('industry_category', '').strip()}"
    )
