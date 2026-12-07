"""Findings 4 slide chart: reach and content profile of hoaxes without AI vs documented AI posts.

Run from the repo root: uv run --with matplotlib python scripts/findings4_hoax_reach.py
Reads data/kanzi/rebuilt_hoax_dataset_exact.xlsx (hand-coded columns ai_provenance, in_scope, spam, claim_stance);
writes presentations/findings4_hoax_reach.png and prints every number it plots.

Groups:
- Hoax, not AI: ai_provenance == "Hoax but not AI".
- Hoax + AI: ai_provenance == "documented AI", in scope, not spam, not promotion or monetisation, and a fact-check
  result other than "no match found"; any claim stance.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "kanzi" / "rebuilt_hoax_dataset_exact.xlsx"
OUT = ROOT / "presentations" / "findings4_hoax_reach.png"
BACKGROUND, WHITE, MUTED, GRAY, ACCENT = "#000000", "#FFFFFF", "#9CA3AF", "#A3A3A3", "#4FC3F7"
TITLE = "Findings 4. Hoaxes without AI reach further than documented\nAI hoaxes"


def groups(posts: pd.DataFrame) -> dict[str, pd.DataFrame]:
    not_ai = posts[posts["ai_provenance"] == "Hoax but not AI"]
    ai = posts[
        (posts["ai_provenance"] == "documented AI")
        & (posts["in_scope"] == "yes")
        & (posts["spam"] == "no")
        & (posts["promotion_monetization"] == "no")
        & (posts["fact_check_result"] != "no match found")
    ]
    return {f"Hoax, not AI (n={len(not_ai)})": not_ai, f"Hoax + AI (n={len(ai)})": ai}


def metrics(group: pd.DataFrame) -> dict[str, float]:
    return {
        "Median reach": group["Reach (new)"].median(),
        "Mean reach": group["Reach (new)"].mean(),
        "Posts asserting a claim": (group["claim_stance"] == "asserts").mean(),
        "Negative sentiment": (group["Sentiment"] == "negative").mean(),
    }


def section(ax, header: str, rows: list[str], values: pd.DataFrame, label) -> None:
    """Paired horizontal bars per row, scaled to the section's largest value, labelled at the bar end."""
    bar_height, pair_gap = 0.32, 0.06
    top = values.loc[rows].to_numpy().max()
    for i, row in enumerate(rows):
        for j, (name, color) in enumerate(zip(values.columns, (GRAY, ACCENT))):
            value = values.at[row, name]
            y = -i - j * (bar_height + pair_gap)
            width = max(value / top, 0.004)  # a zero still shows as a sliver, as on the original slide
            ax.barh(y, width, height=bar_height, color=color, label=name if i == 0 else None)
            ax.text(width + 0.012, y, label(value), va="center", color=WHITE, fontsize=12, fontweight="bold")
        ax.text(-0.38, -i - (bar_height + pair_gap) / 2, row, va="center", color=WHITE, fontsize=14)
    ax.text(-0.38, 0.55, header, va="bottom", color=MUTED, fontsize=12, fontweight="bold")
    ax.set_xlim(0, 1.15)
    ax.set_ylim(-len(rows) + 0.35, 0.95)
    ax.axis("off")


def main() -> None:
    posts = pd.read_excel(DATASET)
    table = pd.DataFrame({name: metrics(group) for name, group in groups(posts).items()})
    print(table.to_string())

    fig = plt.figure(figsize=(15.68, 8.77), facecolor=BACKGROUND)
    fig.text(0.04, 0.93, TITLE, color=WHITE, fontsize=28, fontweight="bold", va="top", linespacing=1.3)
    reach_ax = fig.add_axes((0.215, 0.49, 0.55, 0.24))
    profile_ax = fig.add_axes((0.215, 0.2, 0.55, 0.24))
    section(reach_ax, "Reach per post (people reached)", ["Median reach", "Mean reach"], table, lambda v: f"{v:,.0f}")
    section(profile_ax, "Content profile (% of posts)", ["Posts asserting a claim", "Negative sentiment"], table,
            lambda v: f"{v:.0%}")
    profile_ax.legend(loc="upper right", bbox_to_anchor=(1.15, -0.02), ncol=2, frameon=False, labelcolor=WHITE,
                      fontsize=12, handlelength=1, handleheight=1)
    fig.savefig(OUT, dpi=100, facecolor=BACKGROUND, metadata={"Software": None})
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
