"""Box: Claimed false in any sources?

A post is claimed false when its document is a near paraphrase of a claim that a fact-check source recorded.
Every claim a fact-checker recorded counts as a known hoax, whatever its verdict label. Fact-check sources are
variadic, so main.py can comment one out.

Output: one row per post, in posts order. Columns: post_id, claimed_false (bool),
matched_fact_check_url (source_url of the best-matching claim when claimed_false, else NaN).
"""

import numpy as np
import pandas as pd

from pipeline.hf import embed

# Minimum cosine similarity between a post document and a known hoax to call the post claimed false.
CLAIMED_FALSE_SIMILARITY = 0.85


def known_hoaxes(fact_checks: tuple[pd.DataFrame, ...]) -> pd.DataFrame:
    """Columns: claim_text, source_url. Every claim of every fact-check source, deduplicated and sorted."""
    claims = pd.concat([source[["claim_text", "source_url"]] for source in fact_checks], ignore_index=True)
    claims = claims.dropna(subset=["claim_text"]).drop_duplicates()
    return claims.sort_values(["claim_text", "source_url"], kind="stable").reset_index(drop=True)


def best_match(posts: pd.DataFrame, claims: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Per post: highest cosine similarity to any claim, and that claim's source_url."""
    similarity = embed(posts["document"].tolist()) @ embed(claims["claim_text"].tolist()).T
    best = similarity.argmax(axis=1)
    return similarity.max(axis=1), claims["source_url"].to_numpy()[best]


def run(posts: pd.DataFrame, *fact_checks: pd.DataFrame) -> pd.DataFrame:
    max_similarity, best_url = best_match(posts, known_hoaxes(fact_checks))
    claimed = max_similarity >= CLAIMED_FALSE_SIMILARITY
    return pd.DataFrame(
        {
            "post_id": posts["post_id"].to_numpy(),
            "claimed_false": claimed,
            "matched_fact_check_url": pd.Series(best_url, dtype="str").where(claimed),
        }
    )
