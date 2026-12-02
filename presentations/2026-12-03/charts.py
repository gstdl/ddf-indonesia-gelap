"""Charts for the 2026-12-03 Data & Democracy Fellowship deck (slides 1-4).

Run: PYTHONPATH=. uv run --with matplotlib python presentations/2026-12-03/charts.py

Writes 01_export_timeline.png, 02_archive_ai_share.png, 03_archive_forms.png next to this file and prints
every number it plots, plus the slide-4 DPR-wave AI counts. Aggregates only; no post text or accounts.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.fact_check_archive import GOOGLE_FACT_CHECK_PATH, load_archive, media_form, mentions_ai  # noqa: E402
from pipeline.layer2_label.track1_hoax.claimed_false import is_false_rating  # noqa: E402

DATA = Path("data")
OUT = Path(__file__).parent
TZ = "Asia/Jakarta"
WHITE, MUTED, GRAY = "#FFFFFF", "#6B7280", "#9CA3AF"
COLORS = {"Komdigi": "#4FC3F7", "TurnBackHoax": "#FFB74D", "AFP Periksa Fakta": "#81C784", "Tirto": "#CE93D8"}
plt.rcParams.update(
    {
        "font.size": 13,
        "text.color": WHITE,
        "axes.labelcolor": WHITE,
        "xtick.color": WHITE,
        "ytick.color": WHITE,
        "axes.edgecolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": MUTED,
        "grid.alpha": 0.3,
        "legend.frameon": False,
        "svg.hashsalt": "deck",
    }
)


def new_figure():
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    return fig, ax


def save(fig, name: str, caption: str) -> None:
    fig.text(0.01, 0.01, caption, color=GRAY, fontsize=9, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / name, dpi=200, transparent=True, metadata={"Software": None})
    plt.close(fig)


def export_timeline() -> None:
    x = pd.read_parquet(DATA / "layer1_prepare" / "x_only.parquet", columns=["created_at", "engagement_type"])
    if x["created_at"].isna().any() or str(x["created_at"].dt.tz) != "UTC":
        raise ValueError("x_only created_at must be non-missing UTC timestamps.")
    day = x["created_at"].dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    kind = x["engagement_type"].map({"REPLY": "Replies", "QUOTE": "Quotes"}).fillna("Other")
    daily = pd.crosstab(day, kind).reindex(columns=["Replies", "Quotes", "Other"], fill_value=0)
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max()), fill_value=0)
    total = daily.sum(axis=1)
    peak = total.idxmax()
    wave = total[(total.index >= "2025-08-25") & (total.index <= "2025-09-10")].sum()
    print(f"[01] total posts {total.sum()}; days {daily.index.min().date()}..{daily.index.max().date()}")
    print(f"[01] by type {daily.sum().to_dict()}")
    print(f"[01] peak {peak.date()} = {total[peak]} posts")
    print(f"[01] 25 Aug-10 Sep 2025: {wave} posts = {wave / total.sum():.1%}")
    fig, ax = new_figure()
    bottom = pd.Series(0, index=daily.index)
    for col, color in zip(daily.columns, ["#4FC3F7", "#FFB74D", GRAY]):
        ax.bar(daily.index, daily[col], bottom=bottom, color=color, width=0.9, label=col)
        bottom = bottom + daily[col]
    ax.annotate(
        f"{peak:%-d %b %Y}: {total[peak]:,} posts",
        xy=(peak, total[peak]),
        xytext=(15, -5),
        textcoords="offset points",
        color=WHITE,
        fontsize=11,
        va="top",
    )
    ax.set_ylabel("X posts per day")
    ax.legend(loc="upper right", fontsize=10)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%-d %b"))
    save(
        fig,
        "01_export_timeline.png",
        "Brandwatch export, X posts, 1 Aug–31 Oct 2025 (Jakarta time). Counts what the query captured, not all of X.",
    )


def archive_ai_share(archive: pd.DataFrame) -> None:
    last = archive["published_at"].max()
    print(f"[02] archive max published_at {last}")
    a = archive[archive["year"].between(2019, 2026)].assign(ai=mentions_ai(archive["text"]))
    table = a.groupby(["source", "year"])["ai"].agg(items="size", flagged="sum")
    table["share"] = table["flagged"] / table["items"]
    print(table.to_string(formatters={"share": "{:.1%}".format}))
    fig, ax = new_figure()
    for source in ["Komdigi", "TurnBackHoax", "AFP Periksa Fakta"]:
        s = table.loc[source, "share"] * 100
        ax.plot(s.index, s.values, marker="o", color=COLORS[source], lw=2)
        ax.annotate(
            f"{source} {s.iloc[-1]:.1f}%",
            xy=(s.index[-1], s.iloc[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            color=COLORS[source],
            fontsize=10,
            va="center",
        )
    ax.axvline(2022 + 10.5 / 12, color=GRAY, ls=":", lw=1)
    ax.text(2022 + 10.5 / 12 - 0.08, ax.get_ylim()[1] * 0.95, "ChatGPT (Nov 2022)", color=GRAY, fontsize=10, ha="right", va="top")
    ax.set_xlim(2018.7, 2028.3)
    ax.set_xticks(range(2019, 2027))
    ax.set_ylabel("Share mentioning AI (%)")
    save(
        fig,
        "02_archive_ai_share.png",
        "Komdigi, TurnBackHoax, AFP Periksa Fakta (via Google Fact Check). Keyword-based, not yet validated; "
        f"shows fact-checker coverage, not hoax prevalence. 2026 = 1 Jan–{last:%-d %b} (latest item).",
    )


def archive_forms(archive: pd.DataFrame) -> None:
    a = archive[archive["year"].between(2023, 2026)]
    forms = media_form(a["title"]).value_counts()
    none = int(forms.pop("unspecified"))
    forms = forms.sort_values()
    print(f"[03] forms 2023-2026 {forms[::-1].to_dict()}; unspecified {none} of {len(a)}")
    fig, ax = new_figure()
    ax.barh(forms.index, forms.values, color="#4FC3F7")
    for i, v in enumerate(forms.values):
        ax.text(v, i, f" {v:,}", va="center", color=WHITE, fontsize=12)
    ax.grid(False)
    ax.set_xlabel("Fact-checks naming the form")
    ax.set_xlim(0, forms.max() * 1.15)
    save(
        fig,
        "03_archive_forms.png",
        f"Komdigi, TurnBackHoax, AFP, 2023–2026: form named in the fact-check title; {none:,} of {len(a):,} titles name no form.",
    )


def dpr_wave_ai(archive: pd.DataFrame) -> None:
    start, end = pd.Timestamp("2025-08-01", tz=TZ), pd.Timestamp("2025-11-01", tz=TZ)
    w = archive[(archive["published_at"] >= start) & (archive["published_at"] < end)]
    w = w.assign(ai=mentions_ai(w["text"]))
    print("[04] false-rated fact-checks 1 Aug-31 Oct 2025 (Jakarta):")
    print(w.groupby("source")["ai"].agg(items="size", flagged="sum").to_string())
    print(f"[04] total {len(w)} items, {int(w['ai'].sum())} flagged")
    for row in w[w["ai"]].itertuples():
        print(f"  {row.source} {row.published_at:%Y-%m-%d}: {row.title}")
    g = pd.read_parquet(DATA / GOOGLE_FACT_CHECK_PATH)
    t = g[g["publisher_site"].eq("tirto.id") & g["textual_rating"].map(is_false_rating)]
    claim_day = t["claim_date"].dt.tz_convert(TZ)
    t = t[(claim_day >= start) & (claim_day < end)]
    if t[["review_title", "claim_text"]].isna().any().any():
        raise ValueError("Tirto rows lack review_title or claim_text.")
    t = t.assign(ai=mentions_ai(t["review_title"] + "\n" + t["claim_text"]))
    print(f"[04] Tirto (Google Fact Check, claim_date in window): {len(t)} claims, "
          f"{t['source_url'].nunique()} review URLs, {int(t['ai'].sum())} claims flagged")
    for row in t[t["ai"]].itertuples():
        print(f"  Tirto {row.claim_date:%Y-%m-%d}: {row.review_title}")


def main() -> None:
    export_timeline()
    archive = load_archive(DATA)
    archive_ai_share(archive)
    archive_forms(archive)
    dpr_wave_ai(archive)


if __name__ == "__main__":
    main()
