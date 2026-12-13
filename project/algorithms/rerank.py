"""Ranking policies over one fixed candidate pool.

Both policies read the same generations, so the only difference between the
two reported LLM methods is this file. `strict` replicates the provided
adaptation: an unparseable generation becomes the pool's first ten, which is
exactly the initial-order control, so invalid users mechanically drag the
score toward the baseline. `repair` salvages the candidate ISINs the model
did emit and completes deterministically from the pool (Session 2).

The policies themselves are imported from the Session 2 archive rather than
reimplemented here; a reimplementation would risk measuring a new parser
instead of the policy under test.
"""

from project.algorithms import controls

_repair = controls.load_module("session2_repair",
                               controls.ROOT / "session2-ranker/repair.py")

RANK_LENGTH = _repair.RANK_LENGTH
salvage = _repair.salvage
repair = _repair.repair_and_complete

POLICIES = ("llm_strict", "llm_repair")


def strict(raw, candidates, parse_ranking):
    """The provided policy: parse or fall back to the pool's first ten.

    Returns the ranking and whether the fallback fired, so the report can
    state how many rows of the strict method are the control rather than a
    model output.
    """
    if len(candidates) < RANK_LENGTH:
        raise ValueError("candidate pool shorter than ten")
    try:
        ranking, _ = parse_ranking(raw, set(candidates))
    except (ValueError, TypeError):
        return list(candidates[:RANK_LENGTH]), True
    if len(ranking) != RANK_LENGTH or len(set(ranking)) != RANK_LENGTH:
        return list(candidates[:RANK_LENGTH]), True
    return list(ranking), False


def apply(raw, candidates, parse_ranking):
    """Both policies over one generation, as {method: ranking}."""
    ranking, fell_back = strict(raw, candidates, parse_ranking)
    return {"llm_strict": ranking, "llm_repair": repair(raw, candidates)}, fell_back
