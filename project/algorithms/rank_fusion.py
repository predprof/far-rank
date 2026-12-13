"""Weighted Borda fusion of two top tens from the same ordered shortlist."""


def fuse(candidates, recency, qwen, recency_pct):
    """Top-to-bottom points are 10 through 1. Missing assets get zero.

    Integer weights avoid rounding near ties. Stable sorting preserves the
    original candidate order for ties, independently of the two rankers.
    """
    if type(recency_pct) is not int or not 0 <= recency_pct <= 100:
        raise ValueError("Expected an integer Recency percentage from 0 to 100")
    points = dict.fromkeys(candidates, 0)
    if len(points) != len(candidates):
        raise ValueError("Candidates must be distinct")
    for ranking, weight in ((recency, recency_pct), (qwen, 100 - recency_pct)):
        if len(ranking) != 10 or len(set(ranking)) != 10 or not set(ranking) <= points.keys():
            raise ValueError("Each component must rank ten distinct in-pool assets")
        for i, asset in enumerate(ranking):
            points[asset] += weight * (10 - i)
    return sorted(points, key=points.get, reverse=True)[:10]
