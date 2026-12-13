"""Non-generative, parameter-free diagnostic on the ranker's exact input."""


def rank(payload):
    pool = [item["ISIN"] for item in payload["candidate_assets"]]
    allowed = set(pool)
    recent = [row["ISIN"] for row in reversed(payload["recent_buy_events_oldest_to_newest"])]
    counts = {row["ISIN"]: row["buy_count"] for row in payload["buy_history_counts"]}
    # Use the same truncated counts and chronology visible to the LLM.
    frequent = sorted(counts, key=lambda i: (-counts[i], i))
    return list(dict.fromkeys(i for i in recent + frequent + pool if i in allowed))[:10]
