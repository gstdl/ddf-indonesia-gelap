"""Slide 3: topic composition of Komdigi hoax debunks before vs after generative AI.

Run: PYTHONPATH=. uv run --with matplotlib python presentations/2026-12-03/topics.py
Writes presentations/2026-12-03/03_topics.png and prints every number it plots.

Data: load_archive(Path("data")), Komdigi rows (every row is a debunk); reads claim_text.
Periods (Asia/Jakarta): BEFORE = 2019-01-01 to 2022-11-30; AFTER = 2022-12-01 to the latest item.
2018 is excluded.

Method: the board's narrative method (pipeline/layer2_label/track5_narrative/narrative_coding.py).
The unique claim_texts of both periods together are embedded with IndoBERT (embed_indobert) and clustered
with KMeans(NARRATIVE_CLUSTERS, random_state=SEED, n_init=10), as in narrative_coding.run. Each cluster is
labelled by its top TF-IDF terms (themes). A cluster's share = its fact-checks / all fact-checks in the period.
"""

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from pipeline.fact_check_archive import load_archive
from pipeline.layer2_label.track5_narrative.narrative_coding import (
    NARRATIVE_CLUSTERS,
    SEED,
    embed_indobert,
    themes,
)

OUT = Path(__file__).parent / "03_topics.png"
TZ = "Asia/Jakarta"
START = pd.Timestamp("2019-01-01", tz=TZ)
CUTOFF = pd.Timestamp("2022-12-01", tz=TZ)  # just after ChatGPT's 30 Nov 2022 release
EXAMPLES = 5
# Topic names for the chart, keyed by each cluster's top TF-IDF terms; assigned by reading the example titles
# the script prints. A different clustering raises instead of mislabelling.
TOPIC_NAMES = {
    "presiden, jokowi, prabowo": "Politicians and elections",
    "tautan, mengatasnamakan, pendaftaran": "Fake registration links",
    "akun, mengatasnamakan, whatsapp": "Impersonated official accounts",
    "covid, 19, vaksin": "COVID and health",
    "lowongan, kerja, pt": "Fake job vacancies",
    "video, gempa, banjir": "Local disasters and incidents",
    "video, corona, foto": "Viral videos (mixed)",
    "indonesia, foto, jokowi": "Miscellaneous",
}

BEFORE_COLOR = "#9CA3AF"
AFTER_COLOR = "#4FC3F7"
MUTED = "#6B7280"
GRAY = "#9CA3AF"
WHITE = "#FFFFFF"


def load() -> pd.DataFrame:
    archive = load_archive(Path("data"))
    komdigi = archive[archive["source"] == "Komdigi"]
    if komdigi.empty:
        raise ValueError("no Komdigi rows in the archive")
    if (komdigi["claim_text"].str.strip() == "").any():
        raise ValueError("Komdigi rows with empty claim_text")
    if str(komdigi["published_at"].dt.tz) != TZ:
        raise ValueError(f"published_at must be in {TZ}")
    komdigi = komdigi[komdigi["published_at"] >= START].copy()
    komdigi["period"] = np.where(komdigi["published_at"] < CUTOFF, "before", "after")
    return komdigi.sort_values(["published_at", "source_url"], kind="stable", ignore_index=True)


def main() -> None:
    started = time.perf_counter()
    rows = load()
    n = rows["period"].value_counts()
    last = rows["published_at"].max()
    print(f"Komdigi debunks: before n={n['before']}, after n={n['after']}; latest item {last:%Y-%m-%d}")

    documents = sorted(rows["claim_text"].unique())
    print(f"unique claim_texts embedded: {len(documents)}")
    embed_start = time.perf_counter()
    vectors = embed_indobert(documents)
    print(f"embedding time: {time.perf_counter() - embed_start:.0f} s")
    kmeans = KMeans(n_clusters=NARRATIVE_CLUSTERS, random_state=SEED, n_init=10)
    clusters = kmeans.fit_predict(vectors)
    theme_of = themes(documents, clusters)
    rows["cluster"] = rows["claim_text"].map(dict(zip(documents, clusters.tolist()))).astype(int)

    counts = rows.groupby(["cluster", "period"]).size().unstack("period", fill_value=0)
    table = pd.DataFrame(
        {
            "terms": counts.index.map(theme_of),
            "n_before": counts["before"],
            "share_before": counts["before"] / n["before"],
            "n_after": counts["after"],
            "share_after": counts["after"] / n["after"],
        }
    )
    table["change_pp"] = 100 * (table["share_after"] - table["share_before"])
    unnamed = sorted(set(table["terms"]) - set(TOPIC_NAMES))
    if unnamed:
        raise ValueError(f"clusters without a topic name: {unnamed}")
    table["name"] = table["terms"].map(TOPIC_NAMES)
    table = table.sort_values(["share_after", "terms"], ascending=[False, True], kind="stable")

    print("\nPer cluster (sorted by after share):")
    for cluster, r in table.iterrows():
        print(
            f"\ncluster {cluster}: {r['name']} [{r['terms']}] | before n={r['n_before']} ({100 * r['share_before']:.1f}%) | "
            f"after n={r['n_after']} ({100 * r['share_after']:.1f}%) | change {r['change_pp']:+.1f} pp"
        )
        members = rows[rows["cluster"] == cluster]
        for period in ("before", "after"):
            sample = members[members["period"] == period]
            sample = sample.sample(min(EXAMPLES, len(sample)), random_state=SEED)
            for _, item in sample.iterrows():
                print(f"  [{period} {item['published_at']:%Y-%m-%d}] {item['title']}")

    plt.rcParams.update({"font.size": 13, "text.color": WHITE, "xtick.color": WHITE, "ytick.color": WHITE})
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    y = np.arange(len(table))
    height = 0.38
    before = ax.barh(y - height / 2, 100 * table["share_before"], height, color=BEFORE_COLOR,
                     label=f"Before ChatGPT (n={n['before']:,})")
    after = ax.barh(y + height / 2, 100 * table["share_after"], height, color=AFTER_COLOR,
                    label=f"After ChatGPT (n={n['after']:,})")
    for bars in (before, after):
        ax.bar_label(bars, fmt="%.0f%%", padding=3, color=WHITE, fontsize=9)
    ax.set_yticks(y, table["name"].tolist(), fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Share of period's debunks (%)", color=WHITE)
    ax.set_xlim(0, 100 * max(table["share_before"].max(), table["share_after"].max()) * 1.15)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=WHITE)
    legend = ax.legend(loc="lower right", frameon=False, fontsize=10)
    for text in legend.get_texts():
        text.set_color(WHITE)
    fig.text(
        0.01, 0.01,
        f"Komdigi hoax archive, debunked claims; before = Jan 2019–Nov 2022 (n={n['before']:,}), "
        f"after = Dec 2022–{last:%b %Y} (n={n['after']:,}).\nShows Komdigi's coverage, not hoax prevalence.\n"
        f"Topics: IndoBERT embeddings of claim titles, KMeans k={NARRATIVE_CLUSTERS}; "
        "names assigned by reading example titles.",
        color=GRAY, fontsize=9, ha="left", va="bottom",
    )
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(OUT, transparent=True)
    print(f"\nwrote {OUT}")
    print(f"total run time: {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
