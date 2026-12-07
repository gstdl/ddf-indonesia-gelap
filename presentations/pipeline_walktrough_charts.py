"""Charts for the step slides of pipeline-walktrough.html, from the full-export pipeline run.

Run from the repo root: PYTHONPATH=. uv run --with matplotlib python presentations/pipeline_walktrough_charts.py
Reads data/full_export; writes one PNG per chart to presentations/pipeline-walktrough-charts/ and prints every
number it plots. build_pipeline_walktrough.py embeds each PNG as $chart_<file name>. Aggregates only; no post text
or accounts. The hoax similarity chart re-embeds all posts and claims (about two minutes).
"""

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

from pipeline.hf import embed  # noqa: E402
from pipeline.layer1_prepare.cluster import MAX_PHASH_DISTANCE, MIN_DOCUMENT_COSINE  # noqa: E402
from pipeline.layer2_label.track1_hoax.claimed_false import (  # noqa: E402
    CLAIMED_FALSE_SIMILARITY,
    best_match,
    known_hoaxes,
)
from pipeline.layer2_label.track1_hoax.similar_to_known_hoax import KNOWN_HOAX_SIMILARITY  # noqa: E402
from pipeline.layer2_label.track2_ai_generated.quorum import AI_PROBABILITY_THRESHOLD  # noqa: E402

RUN = Path(__file__).resolve().parents[1] / "data" / "full_export"
OUT = Path(__file__).resolve().parent / "pipeline-walktrough-charts"
# Deck colours (2026-12-03 theme): accent blue, amber for problems, green for authentic, grey for the rest.
WHITE, MUTED, GRAY, ACCENT, AMBER, GREEN = "#FFFFFF", "#6B7280", "#9CA3AF", "#4FC3F7", "#FFB74D", "#81C784"
# Louvain and spring-layout seed, so reruns draw the same network.
SEED = 42
# Chart size in inches at 100 px per inch: the width of a step slide's output column.
SIZE = (5.9, 2.7)
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": WHITE,
        "axes.labelcolor": WHITE,
        "xtick.color": WHITE,
        "ytick.color": WHITE,
        "axes.edgecolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "legend.frameon": False,
    }
)


def table(path: str, columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(RUN / f"{path}.parquet", columns=columns)


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=200, transparent=True, metadata={"Software": None})
    plt.close(fig)


def bar_labels(ax, bars, texts: list[str]) -> None:
    for bar, text in zip(bars, texts):
        ax.text(bar.get_x() + bar.get_width(), bar.get_y() + bar.get_height() / 2, f"  {text}", va="center", fontsize=10)


def stacked_shares(ax, rows: pd.DataFrame, colors: dict[str, str]) -> None:
    """100% horizontal bars, one per row of `rows` (counts per column), labelled with shares of 4% or more."""
    shares = rows.div(rows.sum(axis=1), axis=0)
    left = np.zeros(len(rows))
    for column in rows.columns:
        bars = ax.barh(rows.index, shares[column], left=left, color=colors[column], label=column, height=0.6)
        for bar, value in zip(bars, shares[column]):
            if value >= 0.04:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_y() + bar.get_height() / 2, f"{value:.0%}",
                        ha="center", va="center", color="#111111", fontsize=10, fontweight="bold")
        left += shares[column].to_numpy()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=len(rows.columns), fontsize=10)


def export_platforms() -> None:
    sources = table("layer1_prepare/export", ["Content Source Name"])["Content Source Name"]
    platform = sources.replace({"Facebook Public": "Facebook", "Instagram Public": "Instagram"})
    rows = platform.value_counts().sort_values()
    print("[export_platforms]", rows.to_dict())
    fig, ax = plt.subplots(figsize=SIZE)
    bars = ax.barh(rows.index, rows.values, color=[ACCENT if name == "X" else GRAY for name in rows.index])
    bar_labels(ax, bars, [f"{value:,}" + ("  kept" if name == "X" else "  dropped") for name, value in rows.items()])
    ax.set_xlim(0, rows.max() * 1.35)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    save(fig, "export_platforms")


def media_survival() -> None:
    posts = table("layer1_prepare/download_media", ["brandwatch_media_type", "media_type", "media_url"])
    listed = posts[posts["brandwatch_media_type"].isin(["photo", "video"])]
    status = np.select(
        [listed["media_type"] != "text", listed["media_url"].isna()],
        ["Still on X", "No media link in export"],
        "Removed from X",
    )
    rows = pd.crosstab(listed["brandwatch_media_type"].map({"photo": "Photo posts", "video": "Video posts"}), status)
    rows = rows[["Still on X", "No media link in export", "Removed from X"]]
    rows.index = [f"{name}\n({total:,})" for name, total in zip(rows.index, rows.sum(axis=1))]
    print("[media_survival]", rows.to_dict("index"))
    fig, ax = plt.subplots(figsize=SIZE)
    stacked_shares(ax, rows, {"Still on X": ACCENT, "No media link in export": GRAY, "Removed from X": AMBER})
    save(fig, "media_survival")


def image_text() -> None:
    words = table("layer1_prepare/image", ["media_ocr"])["media_ocr"].fillna("").str.split().str.len()
    buckets = pd.cut(words, [-1, 4, 19, np.inf], labels=["0–4 words", "5–19 words", "20+ words"])
    rows = buckets.value_counts().sort_index()
    print("[image_text]", rows.to_dict(), "of", len(words))
    fig, ax = plt.subplots(figsize=SIZE)
    bars = ax.bar(rows.index.astype(str), rows.values, color=[GRAY, ACCENT, ACCENT], width=0.6)
    for bar, value in zip(bars, rows.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}\n{value / len(words):.0%}", ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, rows.max() * 1.3)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Words of text read from the image (OCR)")
    save(fig, "image_text")


def image_reuse() -> None:
    phash = table("layer1_prepare/image", ["phash"])["phash"]
    copies = phash.map(phash.value_counts())
    buckets = pd.cut(copies, [0, 1, 9, 99, np.inf], labels=["Only this post", "2–9 posts", "10–99 posts", "100+ posts"])
    rows = buckets.value_counts().sort_index()
    print("[image_reuse] image posts by posts sharing their exact pHash:", rows.to_dict(), "of", len(phash),
          "| distinct hashes:", phash.nunique())
    fig, ax = plt.subplots(figsize=SIZE)
    bars = ax.bar(rows.index.astype(str), rows.values, color=[GRAY, ACCENT, ACCENT, AMBER], width=0.6)
    for bar, value in zip(bars, rows.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}\n{value / len(phash):.0%}", ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, rows.max() * 1.3)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Image posts, by how many posts carry the same image (exact pHash)")
    save(fig, "image_reuse")


def giant_cluster_links(posts: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Row pairs (i < j) of `posts` linked by step 0.7's rule: by document embedding, and by pHash distance."""
    embeddings = embed(posts["document"].tolist())
    text = np.argwhere(np.triu(embeddings @ embeddings.T >= MIN_DOCUMENT_COSINE, 1))
    rows = np.flatnonzero(posts["phash"].notna().to_numpy())
    hashes = np.array([int(value, 16) for value in posts["phash"].iloc[rows]], dtype=np.uint64)
    distance = np.bitwise_count(hashes[:, None] ^ hashes[None, :])
    close = np.argwhere(np.triu(distance <= MAX_PHASH_DISTANCE, 1))
    return text, rows[close]


def cluster_network() -> None:
    """The largest cluster as a network of its Louvain communities: how one cluster is several groups chained."""
    link = table("layer1_prepare/link", ["cluster_id", "document", "phash", "media_type"])
    posts = link[link["cluster_id"] == link["cluster_id"].value_counts().index[0]].reset_index(drop=True)
    text, image = giant_cluster_links(posts)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(posts)))
    graph.add_edges_from(map(tuple, text), kind="text")
    graph.add_edges_from(map(tuple, image), kind="image")
    if not nx.is_connected(graph):
        raise ValueError("recomputed links do not reproduce the cluster: it should be one connected component")
    # Double sweep: a BFS from any post, then from the farthest post found; a lower bound on the diameter.
    far = max(nx.single_source_shortest_path_length(graph, 0).items(), key=lambda item: item[1])[0]
    span = max(nx.single_source_shortest_path_length(graph, far).values())
    communities = sorted(nx.community.louvain_communities(graph, seed=SEED), key=len, reverse=True)
    community_of = {node: number for number, members in enumerate(communities) for node in members}
    groups = nx.Graph()
    for number, members in enumerate(communities):
        image_share = (posts["media_type"].iloc[list(members)] != "text").mean()
        groups.add_node(number, posts=len(members), image_share=image_share)
    for a, b, data in graph.edges(data=True):
        ca, cb = community_of[a], community_of[b]
        if ca != cb:
            edge = groups.get_edge_data(ca, cb, default={"text": 0, "image": 0})
            edge[data["kind"]] += 1
            groups.add_edge(ca, cb, **edge)
    print(f"[cluster_network] {len(posts)} posts, {len(text)} text links, {len(image)} image links; "
          f"{len(communities)} communities, sizes {[len(c) for c in communities]}; "
          f"{groups.number_of_edges()} community pairs linked; farthest posts found {span} links apart")
    # Kamada-Kawai places groups by how many links apart they are, so chains read as chains.
    layout = nx.kamada_kawai_layout(groups, weight=None)
    fig, ax = plt.subplots(figsize=(SIZE[0], 2.9))
    for a, b, data in groups.edges(data=True):
        (xa, ya), (xb, yb) = layout[a], layout[b]
        ax.plot([xa, xb], [ya, yb], color=ACCENT if data["image"] >= data["text"] else WHITE, alpha=0.5,
                linewidth=0.5 + np.log10(data["text"] + data["image"]), zorder=1)
    for number, data in groups.nodes(data=True):
        x, y = layout[number]
        ax.scatter(x, y, s=20 + data["posts"] / 3, color=ACCENT if data["image_share"] >= 0.5 else GRAY,
                   edgecolor="#000000", linewidth=0.5, zorder=2)
        if data["posts"] >= 2000:
            ax.text(x, y, f"{data['posts']:,}", ha="center", va="center", fontsize=8, color="#111111", fontweight="bold", zorder=3)
    ax.set_axis_off()
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=ACCENT, label="Group of mostly image posts"),
        plt.Line2D([], [], marker="o", linestyle="", color=GRAY, label="Group of mostly text posts"),
        plt.Line2D([], [], color=ACCENT, label="Linked by a similar image"),
        plt.Line2D([], [], color=WHITE, alpha=0.6, label="Linked by similar text"),
    ]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    save(fig, "cluster_network")


def hoax_similarity() -> None:
    posts = table("layer1_prepare/link", ["post_id", "document"])
    claims = known_hoaxes((table("layer2_label/track1_hoax/komdigi"), table("layer2_label/track1_hoax/google_fact_check"),
                           table("layer2_label/track1_hoax/turnbackhoax")))
    similarity, _ = best_match(posts, claims)
    labels = table("layer2_label/track1_hoax/similar_to_known_hoax")
    loose, strict = int((similarity >= KNOWN_HOAX_SIMILARITY).sum()), int((similarity >= CLAIMED_FALSE_SIMILARITY).sum())
    if (loose, strict) != (int(labels["similar_to_known_hoax"].sum()), int(labels["claimed_false"].sum())):
        raise ValueError("re-embedded similarities do not reproduce the saved hoax labels")
    print(f"[hoax_similarity] median best similarity {np.median(similarity):.2f}; >= 0.70: {loose}; >= 0.85: {strict}")
    fig, ax = plt.subplots(figsize=SIZE)
    bins = np.arange(0.2, 1.0001, 0.01)
    counts, edges = np.histogram(similarity, bins=bins)
    colors = [AMBER if edge >= KNOWN_HOAX_SIMILARITY - 1e-9 else GRAY for edge in edges[:-1]]
    ax.bar(edges[:-1], counts, width=0.01, align="edge", color=colors)
    for cutoff, count in ((KNOWN_HOAX_SIMILARITY, loose), (CLAIMED_FALSE_SIMILARITY, strict)):
        ax.axvline(cutoff, color=WHITE, linewidth=1, linestyle="--")
        ax.text(cutoff + 0.005, counts.max() * (0.95 if cutoff == KNOWN_HOAX_SIMILARITY else 0.6),
                f"{cutoff:.2f}: {count:,} posts", fontsize=10, va="top")
    ax.set_xlabel("Each post's similarity to its closest fact-checked claim")
    ax.set_ylabel("Posts")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    save(fig, "hoax_similarity")


def detector_votes(box: str, prefix: str, names: dict[str, str]) -> None:
    detector = table(f"layer2_label/track2_ai_generated/{box}")
    shares = {label: float((detector[prefix + column] >= AI_PROBABILITY_THRESHOLD).mean()) for column, label in names.items()}
    shares["Two-of-three vote"] = float((detector["media_signal"] == "synthetic").mean())
    rows = pd.Series(shares)
    print(f"[{box}_votes] share voting AI of {len(detector)}:", rows.round(3).to_dict())
    fig, ax = plt.subplots(figsize=SIZE)
    bars = ax.barh(rows.index, rows.values, color=[GRAY] * len(names) + [ACCENT], height=0.6)
    bar_labels(ax, bars, [f"{value:.1%}" for value in rows.values])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Share of posts each detector calls AI")
    save(fig, f"{box}_votes")


def ai_label_by_post_type() -> None:
    labels = table("layer2_label/track2_ai_generated/signals_agree", ["post_id", "ai_label"])
    posts = labels.merge(table("layer1_prepare/link", ["post_id", "post_type"]), on="post_id", validate="one_to_one")
    names = {"ai_generated": "AI-generated", "authentic": "Authentic", "uncertain": "Uncertain"}
    types = {"original": "Originals", "quote": "Quotes", "reply": "Replies"}
    rows = pd.crosstab(posts["post_type"].map(types), posts["ai_label"].map(names))
    rows = rows.loc[list(types.values()), list(names.values())]
    rows.index = [f"{name}\n({total:,})" for name, total in zip(rows.index, rows.sum(axis=1))]
    print("[ai_label_by_post_type]", rows.to_dict("index"))
    fig, ax = plt.subplots(figsize=SIZE)
    stacked_shares(ax, rows, {"AI-generated": AMBER, "Authentic": GREEN, "Uncertain": GRAY})
    save(fig, "ai_label_by_post_type")


def buzzer_shares() -> None:
    scores = table("layer2_label/track4_buzzer/score_accounts", ["post_id", "buzzer_label"])
    posts = scores.merge(table("layer1_prepare/link", ["post_id", "author"]), on="post_id", validate="one_to_one")
    order = ["buzzer", "uncertain", "organic"]
    rows = pd.DataFrame({
        "Accounts": posts.drop_duplicates("author")["buzzer_label"].value_counts(),
        "Posts": posts["buzzer_label"].value_counts(),
    }).T[order]
    rows.columns = ["Buzzer", "Uncertain", "Organic"]
    rows.index = [f"{name}\n({total:,})" for name, total in zip(rows.index, rows.sum(axis=1))]
    print("[buzzer_shares]", rows.to_dict("index"))
    fig, ax = plt.subplots(figsize=SIZE)
    stacked_shares(ax, rows, {"Buzzer": AMBER, "Uncertain": GRAY, "Organic": ACCENT})
    accounts_share = rows.iloc[0, 0] / rows.iloc[0].sum()
    ax.annotate(f"{accounts_share:.1%}", xy=(accounts_share, 0), xytext=(0, 20), textcoords="offset points",
                ha="left", va="bottom", fontsize=10, color=AMBER, fontweight="bold", arrowprops={"arrowstyle": "-", "color": AMBER})
    save(fig, "buzzer_shares")


def engagement_concentration() -> None:
    engagement = table("layer2_label/track6_traction/traction_signals", ["engagement"])["engagement"]
    print(f"[engagement_concentration] posts without a like count (left out): {engagement.isna().sum()}")
    ordered = np.sort(engagement.dropna().to_numpy())[::-1]
    cumulative = np.cumsum(ordered) / ordered.sum()
    post_share = np.arange(1, len(ordered) + 1) / len(ordered)
    top1 = cumulative[len(ordered) // 100 - 1]
    print(f"[engagement_concentration] top 1% of posts: {top1:.1%} of engagement; posts with none: {(ordered == 0).mean():.1%}")
    fig, ax = plt.subplots(figsize=SIZE)
    ax.plot(post_share, cumulative, color=ACCENT, linewidth=2)
    ax.scatter([0.01], [top1], color=AMBER, zorder=3)
    ax.annotate(f"Top 1% of posts: {top1:.0%} of engagement", xy=(0.01, top1), xytext=(2e-4, 0.9), fontsize=10,
                arrowprops={"arrowstyle": "-", "color": WHITE})
    ax.set_xscale("log")
    ax.set_xlim(1 / len(ordered), 1)
    ax.set_ylim(0, 1.02)
    ax.set_xticks([0.001, 0.01, 0.1, 1])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1%}".replace(".0%", "%")))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Most-engaged posts, as a share of all posts (log scale)")
    ax.set_ylabel("Share of all engagement")
    save(fig, "engagement_concentration")


def community_sizes() -> None:
    network = table("layer3_analyze/network_analysis", ["post_id", "community_id"])
    authors = network.merge(table("layer1_prepare/link", ["post_id", "author"]), on="post_id", validate="one_to_one")
    authors = authors.assign(author=authors["author"].str.lower()).drop_duplicates("author")
    size = authors.groupby("community_id")["author"].transform("size")
    bucket = pd.cut(size, [0, 1, 9, 99, np.inf], labels=["Alone (1)", "2–9", "10–99", "100+"])
    rows = bucket.value_counts().sort_index()
    print("[community_sizes] accounts by size of their community:", rows.to_dict(), "of", len(authors))
    fig, ax = plt.subplots(figsize=SIZE)
    bars = ax.bar(rows.index.astype(str), rows.values, color=[AMBER, ACCENT, ACCENT, ACCENT], width=0.65)
    for bar, value in zip(bars, rows.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}\n{value / len(authors):.0%}", ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, rows.max() * 1.3)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Accounts, by the size of their community (accounts)")
    save(fig, "community_sizes")


SPREADER_GROUPS = {"ai_hoax": "Posted an AI hoax candidate", "other_hoax": "Posted other hoaxes only",
                   "not_hoax": "Posted no hoax"}
BUZZER_COLORS = {"buzzer": AMBER, "uncertain": GRAY, "organic": ACCENT}


def rq1b_paid_accounts() -> None:
    rows = table("layer3_analyze/analysis/rq1b_monetization")
    totals = rows.assign(paid=rows["paid_share"] * rows["authors"]).groupby("spreader_group")[["paid", "authors"]].sum()
    overall = totals["paid"] / totals["authors"]
    print("[rq1b_paid_accounts] paid share per spreader group:", overall.round(3).to_dict(),
          "| accounts:", totals["authors"].astype(int).to_dict())
    fig, ax = plt.subplots(figsize=(SIZE[0], 3.0))
    groups = list(SPREADER_GROUPS)
    height = 0.26
    for offset, (label, color) in enumerate(BUZZER_COLORS.items()):
        part = rows[rows["buzzer_label"] == label].set_index("spreader_group").reindex(groups)
        bars = ax.barh(np.arange(len(groups)) + (offset - 1) * height, part["paid_share"], height=height, color=color,
                       label=f"{label.capitalize()} accounts")
        for bar, share, authors in zip(bars, part["paid_share"], part["authors"]):
            ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f"  {share:.0%} of {authors:,}", va="center", fontsize=8)
    ax.set_yticks(np.arange(len(groups)), [f"{SPREADER_GROUPS[group]}\n{overall[group]:.0%} overall" for group in groups], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.5)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Accounts shown with X's paid checkmark")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "rq1b_paid_accounts")


HOAX_GROUPS = {"ai_hoax": "AI hoax candidates", "other_hoax": "Other hoaxes", "not_hoax": "Not hoax"}


def rq1c_narrative_shares() -> None:
    rows = table("layer3_analyze/analysis/rq1c_narratives")
    posts = rows.groupby(["narrative_theme", "hoax_group"])["posts"].sum().unstack(fill_value=0)[list(HOAX_GROUPS)]
    shares = (posts / posts.sum()).sort_values("ai_hoax")
    print("[rq1c_narrative_shares] share of each group's posts:", shares.round(3).to_dict("index"),
          "| posts:", posts.sum().to_dict())
    fig, ax = plt.subplots(figsize=(SIZE[0], 3.4))
    height = 0.26
    for offset, ((group, name), color) in enumerate(zip(HOAX_GROUPS.items(), [AMBER, ACCENT, GRAY])):
        bars = ax.barh(np.arange(len(shares)) + (1 - offset) * height, shares[group], height=height, color=color,
                       label=f"{name} ({posts[group].sum():,} posts)")
        if group == "ai_hoax":
            for bar, share in zip(bars, shares[group]):
                ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {share:.0%}", va="center", fontsize=8, color=AMBER)
    ax.set_yticks(np.arange(len(shares)), [textwrap.fill(name, 26) for name in shares.index], fontsize=9)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Share of the group's posts")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "rq1c_narrative_shares")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    export_platforms()
    media_survival()
    image_text()
    image_reuse()
    cluster_network()
    detector_votes("text_detector", "text_ai_probability_",
                   {"multilingual_xlmr": "XLM-RoBERTa", "indobert": "IndoBERT", "german_academic_mmbert": "mmBERT"})
    detector_votes("image_detector", "image_ai_probability_",
                   {"community_forensics": "Community Forensics", "openfake": "OpenFake", "mkk_convnext": "ConvNeXt"})
    ai_label_by_post_type()
    buzzer_shares()
    engagement_concentration()
    community_sizes()
    rq1b_paid_accounts()
    rq1c_narrative_shares()
    hoax_similarity()


if __name__ == "__main__":
    main()
