"""Slide 2: which words in debunked hoax claims became more and less common after generative AI arrived?

Run: PYTHONPATH=. uv run --with matplotlib python presentations/2026-12-03/keywords.py
Writes presentations/2026-12-03/02_keywords.png and prints every number it plots.

Data: the Komdigi hoax archive (pipeline.fact_check_archive.load_archive, source == "Komdigi"); every
row is a debunk. Only claim_text (the debunked claim, title without the "[HOAKS]" label) is read.

Decision rules
- BEFORE = published 1 Jan 2019 - 30 Nov 2022 (Asia/Jakarta); AFTER = 1 Dec 2022 (just after
  ChatGPT's 30 Nov 2022 release) - latest item. 2018 items are excluded.
- Words: lowercase runs of letters (digits and punctuation split words), counted once per fact-check.
- Words of one letter are dropped: they are fragments ("ma'ruf" -> "ma", "ruf") or initials. Two-letter
  words are kept because Indonesian claims use content-bearing abbreviations (pj = acting regional
  head, rp = rupiah, rs = hospital). No stopword list: function words such as "di" or "yang" can rank
  when their use shifts, and they are reported as they come.
- A word needs at least MIN_CHECKS fact-checks containing it across both periods.
- Ranking: log-odds ratio with an informative Dirichlet prior (Monroe, Colaresi & Quinn 2008), the
  formula in pipeline/layer2_label/track1_hoax/google_fact_check.py:derive_queries; the prior for each
  word is its count in both periods together. Positive z = distinctive of AFTER, negative = BEFORE.
  Ties break alphabetically.
- Bars = z-score (absolute value for BEFORE); labels = share of that period's fact-checks containing
  the word, then the other period's share.
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pipeline.fact_check_archive import load_archive

OUT = Path(__file__).parent / "02_keywords.png"
TZ = "Asia/Jakarta"
START = pd.Timestamp("2019-01-01", tz=TZ)
CUTOFF = pd.Timestamp("2022-12-01", tz=TZ)
MIN_CHECKS = 30
MIN_LETTERS = 2
TOP = 10
WORD = re.compile(r"[^\W\d_]+")

BEFORE_COLOR = "#9CA3AF"
AFTER_COLOR = "#4FC3F7"
MUTED = "#6B7280"
WHITE = "#FFFFFF"


def load() -> pd.DataFrame:
    archive = load_archive(Path("data"))
    komdigi = archive[archive["source"] == "Komdigi"]
    if komdigi.empty:
        raise ValueError("no Komdigi rows in the archive")
    if str(komdigi["published_at"].dt.tz) != TZ:
        raise ValueError(f"published_at is not {TZ}: {komdigi['published_at'].dt.tz}")
    if komdigi["claim_text"].isna().any() or (komdigi["claim_text"].str.strip() == "").any():
        raise ValueError("Komdigi rows with empty claim_text")
    early = komdigi["published_at"] < START
    if (komdigi.loc[early, "year"] != 2018).any():
        raise ValueError("items before 2019 that are not from 2018")
    print(f"Komdigi items: {len(komdigi)}; excluded 2018: {early.sum()}")
    kept = komdigi[~early]
    return pd.DataFrame({
        "after": (kept["published_at"] >= CUTOFF).to_numpy(),
        "words": kept["claim_text"].map(
            lambda t: sorted({w for w in WORD.findall(t.casefold()) if len(w) >= MIN_LETTERS})
        ).to_numpy(),
        "published_at": kept["published_at"].to_numpy(),
    })


def rank(checks: pd.DataFrame) -> pd.DataFrame:
    words = checks.explode("words").dropna(subset=["words"])
    counts = words.groupby(["words", "after"]).size().unstack(fill_value=0).reindex(columns=[True, False], fill_value=0)
    after, before = counts[True], counts[False]
    # Informative Dirichlet prior: each word's count in both periods together.
    prior = after + before
    prior_total = prior.sum()
    after_odds = (after + prior) / (after.sum() + prior_total - after - prior)
    before_odds = (before + prior) / (before.sum() + prior_total - before - prior)
    z_score = (np.log(after_odds) - np.log(before_odds)) / np.sqrt(1 / (after + prior) + 1 / (before + prior))
    n_after, n_before = checks["after"].sum(), (~checks["after"]).sum()
    ranked = pd.DataFrame({
        "word": counts.index,
        "z": z_score.to_numpy(),
        "after_n": after.to_numpy(),
        "before_n": before.to_numpy(),
        "after_share": (after / n_after).to_numpy(),
        "before_share": (before / n_before).to_numpy(),
    })
    eligible = ranked[(prior >= MIN_CHECKS).to_numpy()]
    print(f"distinct words: {len(ranked)}; with >= {MIN_CHECKS} fact-checks: {len(eligible)}")
    return eligible


def panel(ax, top: pd.DataFrame, color: str, own: str, other: str, label: str, xmax: float) -> None:
    y = np.arange(len(top))[::-1]
    values = top["z"].abs().to_numpy()
    ax.barh(y, values, color=color, height=0.7)
    for yi, v, s_own, s_other in zip(y, values, top[own], top[other]):
        ax.text(v + 0.2, yi, f"{s_own:.1%} vs {s_other:.1%}", va="center", ha="left", fontsize=9, color=WHITE)
    ax.set_yticks(y, top["word"])
    ax.set_xlim(0, xmax)
    ax.set_xlabel(f"distinctiveness of {label} (|z|)")
    ax.tick_params(axis="y", length=0)
    ax.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)


def main() -> None:
    checks = load()
    n_after, n_before = int(checks["after"].sum()), int((~checks["after"]).sum())
    last = pd.Timestamp(checks["published_at"].max()).tz_convert(TZ)
    last_month = last.strftime("%b %Y")
    print(f"BEFORE n={n_before} (Jan 2019-Nov 2022); AFTER n={n_after} (Dec 2022-{last_month}, last {last})")

    ranked = rank(checks)
    top_after = ranked.sort_values(["z", "word"], ascending=[False, True], kind="stable").head(TOP)
    top_before = ranked.sort_values(["z", "word"], ascending=[True, True], kind="stable").head(TOP)
    if (top_after["z"] <= 0).any() or (top_before["z"] >= 0).any():
        raise ValueError("a top-10 list contains a word that leans the other way")
    pd.set_option("display.width", 200)
    fmt = {"z": "{:.2f}".format, "after_share": "{:.2%}".format, "before_share": "{:.2%}".format}
    print("\nTop 10 distinctive of BEFORE (z < 0):")
    print(top_before.to_string(index=False, formatters=fmt))
    print("\nTop 10 distinctive of AFTER (z > 0):")
    print(top_after.to_string(index=False, formatters=fmt))

    plt.rcParams.update({"font.size": 13, "text.color": WHITE, "axes.labelcolor": WHITE,
                         "xtick.color": WHITE, "ytick.color": WHITE})
    xmax = max(top_after["z"].abs().max(), top_before["z"].abs().max()) * 1.45
    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 4.5), dpi=200)
    panel(left, top_before, BEFORE_COLOR, "before_share", "after_share", "before", xmax)
    panel(right, top_after, AFTER_COLOR, "after_share", "before_share", "after", xmax)
    left.set_title("Before ChatGPT", color=BEFORE_COLOR, fontsize=13, loc="left")
    right.set_title("After ChatGPT", color=AFTER_COLOR, fontsize=13, loc="left")
    fig.text(0.01, 0.01,
             f"Komdigi hoax archive, false-rated claims; before = Jan 2019–Nov 2022 (n={n_before}), "
             f"after = Dec 2022–{last_month} (n={n_after}).\nShows Komdigi's coverage, not hoax prevalence. "
             f"Claim-title words, once per fact-check, ≥{MIN_CHECKS} fact-checks.\n"
             f"Log-odds z with Dirichlet prior. Labels: % of that period's fact-checks with the word vs the other period.",
             fontsize=9, color=BEFORE_COLOR, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.15, 1, 1), w_pad=2)
    fig.savefig(OUT, dpi=200, transparent=True)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
