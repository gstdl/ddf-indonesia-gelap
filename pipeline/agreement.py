"""Shared helper: chance-corrected agreement between two reviewers' codes."""

import pandas as pd


def cohen_kappa(a: pd.Series, b: pd.Series) -> float | None:
    """Cohen's kappa of two equally indexed code columns; None when both used one shared code (expected agreement 1)."""
    if not a.index.equals(b.index):
        raise ValueError("Both code columns must cover the same items in the same order.")
    observed = a.eq(b).mean()
    expected = sum(a.eq(code).mean() * b.eq(code).mean() for code in set(a) | set(b))
    if expected == 1:
        return None
    return float((observed - expected) / (1 - expected))
