"""Slide 6: how many days after a claim circulates does AFP Periksa Fakta publish its fact-check?

Run: PYTHONPATH=. uv run --with matplotlib python presentations/2026-12-03/delay.py
Writes presentations/2026-12-03/06_factcheck_delay.png and prints every number it plots.

Data: data/layer2_label/track1_hoax/google_fact_check.parquet, AFP Periksa Fakta rows
(publisher_site == "periksafakta.afp.com") with a false rating (is_false_rating).

Decision rules
- One row per review (source_url). A review URL with more than one review date or more than one
  non-missing claim date raises; the claim date is the fact-checker's own ClaimReview claimDate.
- delay_days = Asia/Jakarta calendar date of the review minus Asia/Jakarta calendar date of the claim.
- Reviews without a claim date are dropped and counted.
- Negative delays (claim dated after its review) are data errors: counted, printed, excluded.
- Zero-day delays are kept (they may be publishers setting claimDate = review date, an artifact), and
  their share is reported. Delays > 365 days (old claims re-debunked) are kept and their share reported.
- Summaries use the median and IQR (25th-75th percentile), not the mean.
- Review year = Jakarta year of the review date, 2019-2026.
- AI split (2023-2026 pooled): mentions_ai(review_title + "\n" + claim_text), printed only. It is not
  charted: the medians differ by about 2 days with overlapping IQRs, too little to show on a slide.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pipeline.fact_check_archive import mentions_ai
from pipeline.layer2_label.track1_hoax.claimed_false import is_false_rating

DATA = Path("data/layer2_label/track1_hoax/google_fact_check.parquet")
OUT = Path(__file__).parent / "06_factcheck_delay.png"
SITE = "periksafakta.afp.com"
TZ = "Asia/Jakarta"
YEARS = range(2019, 2027)
POOLED = range(2023, 2027)

COLOR = "#4FC3F7"
MUTED = "#6B7280"
GRAY = "#9CA3AF"
WHITE = "#FFFFFF"


def load() -> pd.DataFrame:
    df = pd.read_parquet(DATA)
    afp = df[(df["publisher_site"] == SITE) & df["textual_rating"].map(is_false_rating)]
    if afp.empty:
        raise ValueError(f"no false-rated rows for {SITE}")
    per_url = afp.groupby("source_url").agg(
        review_dates=("published_at", "nunique"), claim_dates=("claim_date", "nunique")
    )
    bad = per_url[(per_url["review_dates"] > 1) | (per_url["claim_dates"] > 1)]
    if not bad.empty:
        raise ValueError(f"review URLs with several review or claim dates: {bad.index.tolist()[:5]}")
    if afp["published_at"].isna().any():
        raise ValueError("rows without a review date")
    # Same review date and at most one claim date per URL: keep the row with the claim date if any.
    afp = afp.sort_values(["source_url", "claim_date"], na_position="last", kind="stable")
    afp = afp.drop_duplicates("source_url").reset_index(drop=True)
    review_day = afp["published_at"].dt.tz_convert(TZ).dt.normalize()
    claim_day = afp["claim_date"].dt.tz_convert(TZ).dt.normalize()
    return pd.DataFrame(
        {
            "year": review_day.dt.year,
            "month": review_day.dt.month,
            "delay_days": (review_day - claim_day).dt.days,
            "ai": mentions_ai(afp["review_title"].fillna("") + "\n" + afp["claim_text"].fillna("")),
        }
    )


def summary(delay: pd.Series) -> dict:
    return {
        "n": len(delay),
        "median": delay.median(),
        "q25": delay.quantile(0.25),
        "q75": delay.quantile(0.75),
        "within_1d": (delay <= 1).mean(),
        "within_7d": (delay <= 7).mean(),
        "zero_day": (delay == 0).mean(),
        "over_365d": (delay > 365).mean(),
    }


def main() -> None:
    reviews = load()
    print(f"AFP Periksa Fakta false-rated reviews (one per URL): {len(reviews)}")
    missing = reviews["delay_days"].isna()
    print(f"missing claim date (dropped): {missing.sum()}")
    reviews = reviews[~missing].astype({"delay_days": int})
    negative = reviews["delay_days"] < 0
    print(f"negative delays (data errors, excluded): {negative.sum()}; values: "
          f"{sorted(reviews.loc[negative, 'delay_days'].tolist())}")
    reviews = reviews[~negative]
    print(f"zero-day delays (kept): {(reviews['delay_days'] == 0).sum()}")
    print(f"delays > 365 days (kept): {(reviews['delay_days'] > 365).sum()}; max {reviews['delay_days'].max()}")
    outside = ~reviews["year"].isin(YEARS)
    if outside.any():
        raise ValueError(f"review years outside {YEARS}: {sorted(reviews.loc[outside, 'year'].unique())}")
    print(f"kept: {len(reviews)}\n")

    by_year = pd.DataFrame({y: summary(reviews.loc[reviews["year"] == y, "delay_days"]) for y in YEARS}).T
    if (by_year["n"] == 0).any():
        raise ValueError(f"years without reviews: {by_year.index[by_year['n'] == 0].tolist()}")
    pd.set_option("display.width", 200)
    print("Per review year (delay in days; shares of kept reviews):")
    print(by_year.to_string(float_format=lambda v: f"{v:.3f}"))

    pooled = reviews[reviews["year"].isin(POOLED)]
    overall = summary(pooled["delay_days"])
    print(f"\n{POOLED.start}-{POOLED.stop - 1} pooled: " + ", ".join(f"{k}={v:.3f}" for k, v in overall.items()))
    split = {flag: summary(pooled.loc[pooled["ai"] == flag, "delay_days"]) for flag in (True, False)}
    for flag, s in split.items():
        print(f"  AI-flagged={flag}: n={s['n']}, median={s['median']:.1f}, IQR={s['q25']:.1f}-{s['q75']:.1f}")
    n_title = overall["median"]
    print(f"\nSlide title N (2023-2026 median): {n_title:g}")
    last_month = reviews.loc[reviews["year"] == YEARS[-1], "month"].max()
    last_month_name = pd.Timestamp(year=2026, month=last_month, day=1).strftime("%b")
    print(f"2026 coverage: Jan-{last_month_name}")

    plt.rcParams.update({"font.size": 13, "text.color": WHITE, "axes.labelcolor": WHITE,
                         "xtick.color": WHITE, "ytick.color": WHITE})
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    years = list(YEARS)
    ax.fill_between(years, by_year["q25"].astype(float), by_year["q75"].astype(float),
                    color=COLOR, alpha=0.25, linewidth=0, label="middle half (IQR)")
    ax.plot(years, by_year["median"].astype(float), color=COLOR, marker="o", linewidth=2.5)
    for y in years:
        ax.annotate(f"{by_year.at[y, 'median']:g} d", (y, by_year.at[y, "median"]), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=10, color=WHITE)
    ax.text(years[-1] + 0.2, by_year.at[years[-1], "q75"], "middle half\n(IQR)", color=COLOR,
            fontsize=9, va="bottom", ha="left")
    ax.set_xticks(years, [str(y) for y in years])
    ax.set_xlim(years[0] - 0.4, years[-1] + 0.9)
    ax.set_ylim(0, by_year["q75"].max() * 1.2)
    for y in years:
        ax.annotate(f"n={by_year.at[y, 'n']:g}", (y, 0), xycoords=("data", "axes fraction"),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    fontsize=8, color=GRAY)
    ax.set_ylabel("days from claim to fact-check")
    ax.grid(axis="y", color=MUTED, alpha=0.3)
    ax.grid(axis="x", visible=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    fig.text(0.01, 0.01, f"AFP Periksa Fakta via Google Fact Check (claim date set by the fact-checker). "
             f"Excludes {negative.sum()} negative delays. 2026 = Jan–{last_month_name}.",
             fontsize=9, color=GRAY, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT, dpi=200, transparent=True)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
